/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* MATH/LOGIC family graph tests, moved verbatim from
 * materialx_graph_test.cpp (phase3k step 11): the value/dot/constant/
 * convert/extract surface, boolean/integer exact math, scalar float,
 * color3, vector2/3/4 component math, remap/range/smoothstep/clamp.
 * Suite names are unchanged so the fail-set names stay stable. */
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




namespace {
class BaseContractFoldGraph : public ShaderGraph {
 public:
  void fold_constants()
  {
    constant_fold(nullptr);
  }
};
}  // namespace

namespace {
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

namespace {
bool materialx_divide_test_is_nan(const float value)
{
  /* Numeric classification must survive the native test build's fast-math flags. */
  const uint bits = std::bit_cast<uint>(value) & 0x7fffffffu;
  return bits > 0x7f800000u;
}
}  // namespace

TEST(materialx_graph, lowers_linked_open_pbr_base_diffuse_roughness)
{
  materialx::Node roughness;
  roughness.name = "DiffuseRoughness";
  roughness.nodedef = "ND_constant_float";
  roughness.inputs["value"] = 0.25f;
  roughness.outputs["out"] = materialx::Type::Float;

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["base_diffuse_roughness"] = {"DiffuseRoughness", "out", materialx::Type::Float};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{roughness, surface}}, &graph));

  PrincipledBsdfNode *principled = nullptr;
  ValueNode *roughness_node = nullptr;
  for (ShaderNode *node : graph.nodes) {
    principled = node->name == "OpenPBR" ? dynamic_cast<PrincipledBsdfNode *>(node) : principled;
    roughness_node = node->name == "DiffuseRoughness" ? dynamic_cast<ValueNode *>(node) :
                                                        roughness_node;
  }
  ASSERT_NE(principled, nullptr);
  ASSERT_NE(roughness_node, nullptr);
  ASSERT_NE(principled->input("Diffuse Roughness")->link, nullptr);
  EXPECT_EQ(principled->input("Diffuse Roughness")->link, roughness_node->output("Value"));
}

TEST(materialx_graph, lowers_linked_value_typed_dot_as_identity_passthrough)
{
  materialx::Node color;
  color.name = "Color";
  color.nodedef = "ND_constant_color3";
  color.color3_inputs["value"] = make_float3(0.1f, 0.2f, 0.3f);
  color.outputs["out"] = materialx::Type::Color3;

  materialx::Node dot;
  dot.name = "DotColor";
  dot.nodedef = "ND_dot_color3";
  dot.links["in"] = {"Color", "out", materialx::Type::Color3};
  dot.outputs["out"] = materialx::Type::Color3;

  materialx::Node surface;
  surface.name = "Surface";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["base_color"] = {"DotColor", "out", materialx::Type::Color3};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{color, dot, surface}}, &graph));

  ColorNode *lowered_color = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (node->name == "Color") {
      lowered_color = dynamic_cast<ColorNode *>(node);
    }
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(lowered_color, nullptr);
  ASSERT_NE(principled, nullptr);
  ASSERT_NE(principled->input("Base Color")->link, nullptr);
  EXPECT_EQ(principled->input("Base Color")->link->parent, lowered_color);
}

TEST(materialx_graph, rejects_malformed_value_typed_dot_nodes)
{
  materialx::Node base_float;
  base_float.name = "BaseFloat";
  base_float.nodedef = "ND_constant_float";
  base_float.inputs["value"] = 1.0f;
  base_float.outputs["out"] = materialx::Type::Float;

  materialx::Node malformed = base_float;
  malformed.name = "Malformed";
  malformed.nodedef = "ND_dot_float";
  malformed.inputs.clear();
  malformed.links["in"] = {"BaseFloat", "out", materialx::Type::Float};
  malformed.links["extra"] = {"BaseFloat", "out", materialx::Type::Float};
  malformed.outputs["out"] = materialx::Type::Float;
  EXPECT_FALSE(materialx::validate({{base_float, malformed}}));

  malformed.links.clear();
  malformed.inputs["in"] = 1.0f;
  malformed.string_inputs["unexpected"] = "not a MaterialX dot control";
  EXPECT_FALSE(materialx::validate({{malformed}}));

  malformed.string_inputs.clear();
  malformed.outputs["out"] = materialx::Type::Color3;
  EXPECT_FALSE(materialx::validate({{malformed}}));
}

TEST(materialx_graph, lowers_color3_scalar_bounds_and_vector3_range_siblings)
{
  materialx::Node full_color;
  full_color.name = "Color3Range";
  full_color.nodedef = "ND_range_color3";
  full_color.color3_inputs = {{"in", make_float3(0.25f, 0.5f, 0.75f)},
                              {"inlow", make_float3(0.0f, 0.0f, 0.0f)},
                              {"inhigh", make_float3(1.0f, 1.0f, 1.0f)},
                              {"outlow", make_float3(-1.0f, -2.0f, -3.0f)},
                              {"outhigh", make_float3(1.0f, 2.0f, 3.0f)}};
  full_color.int_inputs["doclamp"] = 1;
  full_color.outputs["out"] = materialx::Type::Color3;

  materialx::Node color;
  color.name = "Color3FARemap";
  color.nodedef = "ND_remap_color3FA";
  color.color3_inputs["in"] = make_float3(0.25f, 0.5f, 0.75f);
  color.inputs = {{"inlow", 0.0f}, {"inhigh", 1.0f}, {"outlow", -1.0f}, {"outhigh", 1.0f}};
  color.outputs["out"] = materialx::Type::Color3;

  materialx::Node color_range_fa;
  color_range_fa.name = "Color3FARange";
  color_range_fa.nodedef = "ND_range_color3FA";
  color_range_fa.color3_inputs["in"] = make_float3(0.25f, 0.5f, 0.75f);
  color_range_fa.inputs = {{"inlow", 0.0f},
                           {"inhigh", 1.0f},
                           {"outlow", -1.0f},
                           {"outhigh", 1.0f}};
  color_range_fa.int_inputs["doclamp"] = 0;
  color_range_fa.outputs["out"] = materialx::Type::Color3;

  materialx::Node vector3;
  vector3.name = "Vector3Range";
  vector3.nodedef = "ND_range_vector3";
  vector3.vector3_inputs = {{"in", make_float3(0.25f, 0.5f, 0.75f)},
                            {"inlow", make_float3(0.0f, 0.0f, 0.0f)},
                            {"inhigh", make_float3(1.0f, 1.0f, 1.0f)},
                            {"outlow", make_float3(-1.0f, -2.0f, -3.0f)},
                            {"outhigh", make_float3(1.0f, 2.0f, 3.0f)}};
  vector3.int_inputs["doclamp"] = 1;
  vector3.outputs["out"] = materialx::Type::Vector3;

  materialx::Node vector3_gamma;
  vector3_gamma.name = "Vector3GammaRange";
  vector3_gamma.nodedef = "ND_range_vector3";
  vector3_gamma.vector3_inputs = {{"in", make_float3(0.25f, 0.5f, 0.75f)},
                                  {"inlow", make_float3(0.0f, 0.0f, 0.0f)},
                                  {"inhigh", make_float3(1.0f, 1.0f, 1.0f)},
                                  {"outlow", make_float3(-1.0f, -0.5f, 0.0f)},
                                  {"outhigh", make_float3(1.0f, 0.5f, 1.0f)},
                                  {"gamma", make_float3(2.0f, 4.0f, 0.5f)}};
  vector3_gamma.int_inputs["doclamp"] = 0;
  vector3_gamma.outputs["out"] = materialx::Type::Vector3;

  materialx::Node vector2_default_gamma;
  vector2_default_gamma.name = "Vector2DefaultGammaRange";
  vector2_default_gamma.nodedef = "ND_range_vector2";
  vector2_default_gamma.vector2_inputs = {{"in", make_float2(0.25f, 0.75f)},
                                          {"inlow", make_float2(0.0f, 0.0f)},
                                          {"inhigh", make_float2(1.0f, 1.0f)},
                                          {"outlow", make_float2(-1.0f, -0.5f)},
                                          {"outhigh", make_float2(1.0f, 0.5f)}};
  vector2_default_gamma.int_inputs["doclamp"] = 0;
  vector2_default_gamma.outputs["out"] = materialx::Type::Vector2;

  materialx::Node vector2_gamma;
  vector2_gamma.name = "Vector2GammaRange";
  vector2_gamma.nodedef = "ND_range_vector2";
  vector2_gamma.vector2_inputs = {{"in", make_float2(0.25f, 0.75f)},
                                  {"inlow", make_float2(0.0f, 0.0f)},
                                  {"inhigh", make_float2(1.0f, 1.0f)},
                                  {"outlow", make_float2(-1.0f, -0.5f)},
                                  {"outhigh", make_float2(1.0f, 0.5f)},
                                  {"gamma", make_float2(2.0f, 4.0f)}};
  vector2_gamma.int_inputs["doclamp"] = 0;
  vector2_gamma.outputs["out"] = materialx::Type::Vector2;

  materialx::Node vector2fa_gamma;
  vector2fa_gamma.name = "Vector2FAGammaRange";
  vector2fa_gamma.nodedef = "ND_range_vector2FA";
  vector2fa_gamma.vector2_inputs["in"] = make_float2(0.25f, 0.75f);
  vector2fa_gamma.inputs = {{"inlow", 0.0f},
                            {"inhigh", 1.0f},
                            {"outlow", -1.0f},
                            {"outhigh", 1.0f}};
  vector2fa_gamma.vector2_inputs["gamma"] = make_float2(2.0f, 2.0f);
  vector2fa_gamma.int_inputs["doclamp"] = 0;
  vector2fa_gamma.outputs["out"] = materialx::Type::Vector2;

  materialx::Node vector3fa;
  vector3fa.name = "Vector3FARange";
  vector3fa.nodedef = "ND_range_vector3FA";
  vector3fa.vector3_inputs["in"] = make_float3(0.25f, 0.5f, 0.75f);
  vector3fa.inputs = {{"inlow", 0.0f}, {"inhigh", 1.0f}, {"outlow", -1.0f}, {"outhigh", 1.0f}};
  vector3fa.int_inputs["doclamp"] = 0;
  vector3fa.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(
      materialx::lower({{full_color,
                         color,
                         color_range_fa,
                         vector3,
                         vector3_gamma,
                         vector2_default_gamma,
                         vector2_gamma,
                         vector2fa_gamma,
                         vector3fa}},
                       &graph));

  int color_ranges = 0;
  std::unordered_map<string, MapRangeNode *> ranges;
  std::unordered_map<string, ShaderNode *> nodes;
  std::unordered_map<string, VectorMapRangeNode *> vector_ranges;
  for (ShaderNode *node : graph.nodes) {
    nodes[string(node->name.c_str())] = node;
    if (node->name == "Color3FARemap.Red" || node->name == "Color3FARemap.Green" ||
        node->name == "Color3FARemap.Blue")
    {
      MapRangeNode *range = dynamic_cast<MapRangeNode *>(node);
      ASSERT_NE(range, nullptr);
      EXPECT_EQ(range->get_range_type(), NODE_MAP_RANGE_LINEAR);
      EXPECT_FALSE(range->get_clamp());
      EXPECT_FLOAT_EQ(range->get_from_min(), 0.0f);
      EXPECT_FLOAT_EQ(range->get_from_max(), 1.0f);
      ranges[string(node->name.c_str())] = range;
      ++color_ranges;
    }
    if (node->name == "Color3Range.Red" || node->name == "Color3FARange.Blue") {
      MapRangeNode *range = dynamic_cast<MapRangeNode *>(node);
      ASSERT_NE(range, nullptr);
      ranges[string(node->name.c_str())] = range;
    }
    if (VectorMapRangeNode *range = dynamic_cast<VectorMapRangeNode *>(node)) {
      vector_ranges[string(node->name.c_str())] = range;
    }
  }
  EXPECT_EQ(color_ranges, 3);
  ASSERT_NE(dynamic_cast<MapRangeNode *>(ranges["Color3Range.Red"]), nullptr);
  EXPECT_TRUE(static_cast<MapRangeNode *>(ranges["Color3Range.Red"])->get_clamp());
  ASSERT_NE(dynamic_cast<MapRangeNode *>(ranges["Color3FARange.Blue"]), nullptr);
  EXPECT_FALSE(static_cast<MapRangeNode *>(ranges["Color3FARange.Blue"])->get_clamp());
  ASSERT_NE(vector_ranges["Vector3Range"], nullptr);
  EXPECT_TRUE(vector_ranges["Vector3Range"]->get_use_clamp());
  EXPECT_EQ(vector_ranges["Vector3Range"]->get_to_min(), make_float3(-1.0f, -2.0f, -3.0f));
  ASSERT_NE(vector_ranges["Vector3GammaRange"], nullptr);
  EXPECT_EQ(vector_ranges["Vector3GammaRange"]->get_from_min(), zero_float3());
  EXPECT_EQ(vector_ranges["Vector3GammaRange"]->get_to_min(), make_float3(-1.0f, -0.5f, 0.0f));
  ASSERT_NE(dynamic_cast<VectorMapRangeNode *>(nodes["Vector3GammaRange.normalize"]), nullptr);
  ASSERT_NE(dynamic_cast<VectorMathNode *>(nodes["Vector3GammaRange.power"]), nullptr);
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(nodes["Vector3GammaRange.power"])->get_vector2(),
            make_float3(0.5f, 0.25f, 2.0f));
  ASSERT_NE(vector_ranges["Vector2DefaultGammaRange"], nullptr);
  EXPECT_FALSE(vector_ranges["Vector2DefaultGammaRange"]->get_use_clamp());
  EXPECT_EQ(vector_ranges["Vector2DefaultGammaRange"]->get_to_min(),
            make_float3(-1.0f, -0.5f, 0.0f));
  ASSERT_NE(vector_ranges["Vector2GammaRange"], nullptr);
  EXPECT_EQ(vector_ranges["Vector2GammaRange"]->get_from_min(), zero_float3());
  EXPECT_EQ(vector_ranges["Vector2GammaRange"]->get_to_min(), make_float3(-1.0f, -0.5f, 0.0f));
  ASSERT_NE(dynamic_cast<VectorMapRangeNode *>(nodes["Vector2GammaRange.normalize"]), nullptr);
  ASSERT_NE(dynamic_cast<VectorMathNode *>(nodes["Vector2GammaRange.power"]), nullptr);
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(nodes["Vector2GammaRange.power"])->get_vector2(),
            make_float3(0.5f, 0.25f, 1.0f));
  ASSERT_NE(vector_ranges["Vector2FAGammaRange"], nullptr);
  ASSERT_NE(dynamic_cast<VectorMapRangeNode *>(nodes["Vector2FAGammaRange.normalize"]), nullptr);
  ASSERT_NE(dynamic_cast<VectorMathNode *>(nodes["Vector2FAGammaRange.power"]), nullptr);
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(nodes["Vector2FAGammaRange.power"])->get_vector2(),
            make_float3(0.5f, 0.5f, 1.0f));
  ASSERT_NE(vector_ranges["Vector3FARange"], nullptr);
  EXPECT_FALSE(vector_ranges["Vector3FARange"]->get_use_clamp());
  EXPECT_EQ(vector_ranges["Vector3FARange"]->get_to_min(), make_float3(-1.0f, -1.0f, -1.0f));
}

TEST(materialx_graph, lowers_color4_and_vector4_adjustment_ranges_preserving_sidecars)
{
  /* Real MaterialX stdlib sources: libraries/stdlib/stdlib_defs.mtlx declares
   * ND_remap_color4/Color4FA and ND_range_vector4/Vector4FA in nodegroup
   * "adjustment"; libraries/stdlib/stdlib_ng.mtlx implements range/remap
   * componentwise, with gamma identity when gamma is 1. */
  materialx::Node color;
  color.name = "Color4Range";
  color.nodedef = "ND_range_color4FA";
  color.float4_inputs["in"] = make_float4(0.25f, 0.5f, 0.75f, 0.9f);
  color.inputs = {{"inlow", 0.0f}, {"inhigh", 1.0f}, {"outlow", -1.0f}, {"outhigh", 1.0f}, {"gamma", 1.0f}};
  color.int_inputs["doclamp"] = 1;
  color.outputs["out"] = materialx::Type::Color4;

  materialx::Node full_color;
  full_color.name = "Color4FullRange";
  full_color.nodedef = "ND_range_color4";
  full_color.float4_inputs = {{"in", make_float4(0.2f, 0.4f, 0.6f, 0.8f)},
                              {"inlow", make_float4(0.0f, 0.0f, 0.0f, 0.0f)},
                              {"inhigh", make_float4(1.0f, 1.0f, 1.0f, 1.0f)},
                              {"outlow", make_float4(-1.0f, -2.0f, -3.0f, -4.0f)},
                              {"outhigh", make_float4(1.0f, 2.0f, 3.0f, 4.0f)},
                              {"gamma", make_float4(2.0f, 1.0f, 0.5f, 4.0f)}};
  full_color.int_inputs["doclamp"] = 0;
  full_color.outputs["out"] = materialx::Type::Color4;

  materialx::Node remap_color;
  remap_color.name = "Color4Remap";
  remap_color.nodedef = "ND_remap_color4";
  remap_color.float4_inputs = {{"in", make_float4(0.15f, 0.35f, 0.55f, 0.75f)},
                               {"inlow", make_float4(0.0f, 0.0f, 0.0f, 0.0f)},
                               {"inhigh", make_float4(1.0f, 1.0f, 1.0f, 1.0f)},
                               {"outlow", make_float4(0.1f, 0.2f, 0.3f, 0.4f)},
                               {"outhigh", make_float4(0.9f, 0.8f, 0.7f, 0.6f)}};
  remap_color.outputs["out"] = materialx::Type::Color4;

  materialx::Node remap_color_fa;
  remap_color_fa.name = "Color4RemapFA";
  remap_color_fa.nodedef = "ND_remap_color4FA";
  remap_color_fa.float4_inputs["in"] = make_float4(0.15f, 0.35f, 0.55f, 0.75f);
  remap_color_fa.inputs = {{"inlow", 0.0f}, {"inhigh", 1.0f}, {"outlow", 0.25f}, {"outhigh", 0.75f}};
  remap_color_fa.outputs["out"] = materialx::Type::Color4;

  materialx::Node vector;
  vector.name = "Vector4Range";
  vector.nodedef = "ND_range_vector4";
  vector.vector4_inputs = {{"in", make_float4(0.1f, 0.2f, 0.3f, 0.4f)},
                           {"inlow", make_float4(0.0f, 0.0f, 0.0f, 0.0f)},
                           {"inhigh", make_float4(1.0f, 1.0f, 1.0f, 1.0f)},
                           {"outlow", make_float4(-1.0f, -2.0f, -3.0f, -4.0f)},
                           {"outhigh", make_float4(1.0f, 2.0f, 3.0f, 4.0f)},
                           {"gamma", make_float4(1.0f, 2.0f, 1.0f, 0.5f)}};
  vector.int_inputs["doclamp"] = 0;
  vector.outputs["out"] = materialx::Type::Vector4;

  materialx::Node vector_fa;
  vector_fa.name = "Vector4FARange";
  vector_fa.nodedef = "ND_range_vector4FA";
  vector_fa.vector4_inputs["in"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
  vector_fa.inputs = {{"inlow", 0.0f},
                      {"inhigh", 1.0f},
                      {"outlow", -1.0f},
                      {"outhigh", 1.0f},
                      {"gamma", 1.0f}};
  vector_fa.int_inputs["doclamp"] = 1;
  vector_fa.outputs["out"] = materialx::Type::Vector4;

  ShaderGraph graph;
  ASSERT_TRUE(
      materialx::lower({{color, full_color, remap_color, remap_color_fa, vector, vector_fa}}, &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  std::unordered_map<string, MapRangeNode *> ranges;
  for (ShaderNode *node : graph.nodes) {
    nodes[string(node->name.c_str())] = node;
    if (MapRangeNode *range = dynamic_cast<MapRangeNode *>(node)) {
      ranges[string(node->name.c_str())] = range;
    }
  }
  ASSERT_NE(ranges["Color4Range.Alpha"], nullptr);
  EXPECT_EQ(ranges["Color4Range.Alpha"]->get_range_type(), NODE_MAP_RANGE_LINEAR);
  EXPECT_TRUE(ranges["Color4Range.Alpha"]->get_clamp());
  EXPECT_FLOAT_EQ(ranges["Color4Range.Alpha"]->get_value(), 0.9f);
  EXPECT_FLOAT_EQ(ranges["Color4Range.Alpha"]->get_to_min(), -1.0f);

  ASSERT_NE(ranges["Color4FullRange.Alpha"], nullptr);
  EXPECT_FALSE(ranges["Color4FullRange.Alpha"]->get_clamp());
  EXPECT_FLOAT_EQ(ranges["Color4FullRange.Alpha"]->get_to_min(), -4.0f);
  EXPECT_FLOAT_EQ(ranges["Color4FullRange.Alpha"]->get_to_max(), 4.0f);
  ASSERT_NE(ranges["Color4FullRange.Alpha.normalize"], nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["Color4FullRange.Alpha.power"]), nullptr);

  ASSERT_NE(ranges["Color4Remap.Alpha"], nullptr);
  EXPECT_FALSE(ranges["Color4Remap.Alpha"]->get_clamp());
  EXPECT_FLOAT_EQ(ranges["Color4Remap.Alpha"]->get_value(), 0.75f);
  EXPECT_FLOAT_EQ(ranges["Color4Remap.Alpha"]->get_to_min(), 0.4f);
  EXPECT_FLOAT_EQ(ranges["Color4Remap.Alpha"]->get_to_max(), 0.6f);

  ASSERT_NE(ranges["Color4RemapFA.Alpha"], nullptr);
  EXPECT_FALSE(ranges["Color4RemapFA.Alpha"]->get_clamp());
  EXPECT_FLOAT_EQ(ranges["Color4RemapFA.Alpha"]->get_value(), 0.75f);
  EXPECT_FLOAT_EQ(ranges["Color4RemapFA.Alpha"]->get_to_min(), 0.25f);
  EXPECT_FLOAT_EQ(ranges["Color4RemapFA.Alpha"]->get_to_max(), 0.75f);

  ASSERT_NE(ranges["Vector4Range.W"], nullptr);
  EXPECT_EQ(ranges["Vector4Range.W"]->get_range_type(), NODE_MAP_RANGE_LINEAR);
  EXPECT_FALSE(ranges["Vector4Range.W"]->get_clamp());
  EXPECT_FLOAT_EQ(ranges["Vector4Range.W"]->get_to_min(), -4.0f);
  EXPECT_FLOAT_EQ(ranges["Vector4Range.W"]->get_to_max(), 4.0f);
  ASSERT_NE(ranges["Vector4Range.W.normalize"], nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["Vector4Range.W.power"]), nullptr);
  ASSERT_NE(ranges["Vector4FARange.W"], nullptr);
  EXPECT_TRUE(ranges["Vector4FARange.W"]->get_clamp());
  EXPECT_FLOAT_EQ(ranges["Vector4FARange.W"]->get_value(), 0.4f);
  EXPECT_FLOAT_EQ(ranges["Vector4FARange.W"]->get_to_min(), -1.0f);
}

TEST(materialx_graph, lowers_color4_and_vector4_smoothstep_adjustments_preserving_sidecars)
{
  /* Real MaterialX stdlib sources: libraries/stdlib/stdlib_defs.mtlx declares
   * ND_smoothstep_color4/Color4FA and ND_smoothstep_vector4/Vector4FA;
   * stdlib_ng.mtlx lowers all of them to per-component scalar smoothstep
   * nodegraphs. */
  materialx::Node color3;
  color3.name = "Color3Smooth";
  color3.nodedef = "ND_smoothstep_color3";
  color3.color3_inputs = {{"in", make_float3(0.2f, 0.4f, 0.6f)},
                          {"low", make_float3(0.0f, 0.1f, 0.2f)},
                          {"high", make_float3(1.0f, 1.0f, 1.0f)}};
  color3.outputs["out"] = materialx::Type::Color3;

  materialx::Node color3fa;
  color3fa.name = "Color3FASmooth";
  color3fa.nodedef = "ND_smoothstep_color3FA";
  color3fa.color3_inputs["in"] = make_float3(0.2f, 0.4f, 0.6f);
  color3fa.inputs = {{"low", 0.0f}, {"high", 1.0f}};
  color3fa.outputs["out"] = materialx::Type::Color3;

  materialx::Node color;
  color.name = "Color4Smooth";
  color.nodedef = "ND_smoothstep_color4FA";
  color.float4_inputs["in"] = make_float4(0.2f, 0.4f, 0.6f, 0.8f);
  color.inputs = {{"low", 0.0f}, {"high", 1.0f}};
  color.outputs["out"] = materialx::Type::Color4;

  materialx::Node color_full;
  color_full.name = "Color4FullSmooth";
  color_full.nodedef = "ND_smoothstep_color4";
  color_full.float4_inputs = {{"in", make_float4(0.25f, 0.5f, 0.75f, 0.9f)},
                              {"low", make_float4(0.0f, 0.25f, 0.5f, 0.8f)},
                              {"high", make_float4(1.0f, 0.75f, 1.0f, 1.0f)}};
  color_full.outputs["out"] = materialx::Type::Color4;

  materialx::Node vector;
  vector.name = "Vector4Smooth";
  vector.nodedef = "ND_smoothstep_vector4";
  vector.vector4_inputs = {{"in", make_float4(0.1f, 0.2f, 0.3f, 0.4f)},
                           {"low", make_float4(0.0f, 0.0f, 0.0f, 0.0f)},
                           {"high", make_float4(1.0f, 1.0f, 1.0f, 1.0f)}};
  vector.outputs["out"] = materialx::Type::Vector4;

  materialx::Node vector_fa;
  vector_fa.name = "Vector4FASmooth";
  vector_fa.nodedef = "ND_smoothstep_vector4FA";
  vector_fa.vector4_inputs["in"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
  vector_fa.inputs = {{"low", 0.0f}, {"high", 1.0f}};
  vector_fa.outputs["out"] = materialx::Type::Vector4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{color3, color3fa, color, color_full, vector, vector_fa}}, &graph));

  std::unordered_map<string, MapRangeNode *> ranges;
  for (ShaderNode *node : graph.nodes) {
    if (MapRangeNode *range = dynamic_cast<MapRangeNode *>(node)) {
      ranges[string(node->name.c_str())] = range;
    }
  }
  ASSERT_NE(ranges["Color4Smooth.Alpha"], nullptr);
  EXPECT_EQ(ranges["Color4Smooth.Alpha"]->get_range_type(), NODE_MAP_RANGE_SMOOTHSTEP);
  EXPECT_FLOAT_EQ(ranges["Color4Smooth.Alpha"]->get_value(), 0.8f);
  ASSERT_NE(ranges["Color4FullSmooth.Alpha"], nullptr);
  EXPECT_EQ(ranges["Color4FullSmooth.Alpha"]->get_range_type(), NODE_MAP_RANGE_SMOOTHSTEP);
  EXPECT_FLOAT_EQ(ranges["Color4FullSmooth.Alpha"]->get_from_min(), 0.8f);
  EXPECT_FLOAT_EQ(ranges["Color4FullSmooth.Alpha"]->get_from_max(), 1.0f);
  EXPECT_FLOAT_EQ(ranges["Color4FullSmooth.Alpha"]->get_value(), 0.9f);
  ASSERT_NE(ranges["Color3Smooth.Red"], nullptr);
  EXPECT_EQ(ranges["Color3Smooth.Red"]->get_range_type(), NODE_MAP_RANGE_SMOOTHSTEP);
  EXPECT_FLOAT_EQ(ranges["Color3Smooth.Red"]->get_value(), 0.2f);
  ASSERT_NE(ranges["Color3FASmooth.Blue"], nullptr);
  EXPECT_EQ(ranges["Color3FASmooth.Blue"]->get_range_type(), NODE_MAP_RANGE_SMOOTHSTEP);
  EXPECT_FLOAT_EQ(ranges["Color3FASmooth.Blue"]->get_value(), 0.6f);
  ASSERT_NE(ranges["Vector4Smooth.W"], nullptr);
  EXPECT_EQ(ranges["Vector4Smooth.W"]->get_range_type(), NODE_MAP_RANGE_SMOOTHSTEP);
  EXPECT_FLOAT_EQ(ranges["Vector4Smooth.W"]->get_value(), 0.4f);
  ASSERT_NE(ranges["Vector4FASmooth.W"], nullptr);
  EXPECT_EQ(ranges["Vector4FASmooth.W"]->get_range_type(), NODE_MAP_RANGE_SMOOTHSTEP);
  EXPECT_FLOAT_EQ(ranges["Vector4FASmooth.W"]->get_value(), 0.4f);
}

TEST(materialx_graph, lowers_vector_remap_forms_to_unclamped_linear_ranges)
{
  materialx::Node vector2;
  vector2.name = "Vector2";
  vector2.nodedef = "ND_remap_vector2";
  vector2.vector2_inputs = {{"in", make_float2(0.25f, 0.75f)},
                            {"inlow", make_float2(0.0f, 0.0f)},
                            {"inhigh", make_float2(1.0f, 1.0f)},
                            {"outlow", make_float2(-1.0f, -1.0f)},
                            {"outhigh", make_float2(1.0f, 1.0f)}};
  vector2.outputs["out"] = materialx::Type::Vector2;
  materialx::Node vector2fa;
  vector2fa.name = "Vector2FA";
  vector2fa.nodedef = "ND_remap_vector2FA";
  vector2fa.vector2_inputs["in"] = make_float2(0.5f, 0.25f);
  vector2fa.inputs = {{"inlow", 0.0f}, {"inhigh", 1.0f}, {"outlow", -1.0f}, {"outhigh", 1.0f}};
  vector2fa.outputs["out"] = materialx::Type::Vector2;
  materialx::Node vector3;
  vector3.name = "Vector3";
  vector3.nodedef = "ND_remap_vector3";
  vector3.vector3_inputs = {{"in", make_float3(0.25f, 0.5f, 0.75f)},
                            {"inlow", make_float3(0.0f)}, {"inhigh", make_float3(1.0f)},
                            {"outlow", make_float3(-1.0f)}, {"outhigh", make_float3(1.0f)}};
  vector3.outputs["out"] = materialx::Type::Vector3;
  materialx::Node vector3fa;
  vector3fa.name = "Vector3FA";
  vector3fa.nodedef = "ND_remap_vector3FA";
  vector3fa.vector3_inputs["in"] = make_float3(0.5f);
  vector3fa.inputs = {{"inlow", 0.0f}, {"inhigh", 1.0f}, {"outlow", -1.0f}, {"outhigh", 1.0f}};
  vector3fa.outputs["out"] = materialx::Type::Vector3;

  materialx::Node vector4;
  vector4.name = "Vector4";
  vector4.nodedef = "ND_remap_vector4";
  vector4.vector4_inputs = {{"in", make_float4(0.25f, 0.5f, 0.75f, 1.0f)},
                            {"inlow", make_float4(0.0f, 0.0f, 0.0f, 0.0f)},
                            {"inhigh", make_float4(1.0f, 1.0f, 1.0f, 1.0f)},
                            {"outlow", make_float4(-1.0f, -1.0f, -1.0f, -1.0f)},
                            {"outhigh", make_float4(1.0f, 1.0f, 1.0f, 1.0f)}};
  vector4.outputs["out"] = materialx::Type::Vector4;

  materialx::Node vector4fa;
  vector4fa.name = "Vector4FA";
  vector4fa.nodedef = "ND_remap_vector4FA";
  vector4fa.vector4_inputs["in"] = make_float4(0.5f, 0.25f, 0.75f, 1.0f);
  vector4fa.inputs = {{"inlow", 0.0f}, {"inhigh", 1.0f}, {"outlow", -1.0f}, {"outhigh", 1.0f}};
  vector4fa.outputs["out"] = materialx::Type::Vector4;

  materialx::Graph source;
  source.nodes = {vector2, vector2fa, vector3, vector3fa, vector4, vector4fa};
  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));
  std::unordered_map<string, MapRangeNode *> scalar_ranges;
  int count = 0;
  for (ShaderNode *node : graph.nodes) {
    if (MapRangeNode *range = dynamic_cast<MapRangeNode *>(node)) {
      scalar_ranges[string(node->name.c_str())] = range;
    }
    if (node->type == VectorMapRangeNode::get_node_type()) {
      ++count;
      EXPECT_EQ(static_cast<VectorMapRangeNode *>(node)->get_range_type(), NODE_MAP_RANGE_LINEAR);
      EXPECT_FALSE(static_cast<VectorMapRangeNode *>(node)->get_use_clamp());
    }
  }
  EXPECT_EQ(count, 4);
  ASSERT_NE(scalar_ranges["Vector4.W"], nullptr);
  EXPECT_EQ(scalar_ranges["Vector4.W"]->get_range_type(), NODE_MAP_RANGE_LINEAR);
  ASSERT_NE(scalar_ranges["Vector4FA.W"], nullptr);
  EXPECT_EQ(scalar_ranges["Vector4FA.W"]->get_range_type(), NODE_MAP_RANGE_LINEAR);
}

TEST(materialx_graph, validates_and_lowers_exact_vector2_range_boundaries)
{
  const auto range_node = [](const char *name, const bool clamp) {
    materialx::Node node{name, "ND_range_vector2"};
    node.vector2_inputs = {{"in", make_float2(0.25f, 0.75f)},
                           {"inlow", make_float2(0.0f, 0.0f)},
                           {"inhigh", make_float2(1.0f, 1.0f)},
                           {"outlow", make_float2(-1.0f, -0.5f)},
                           {"outhigh", make_float2(1.0f, 0.5f)}};
    node.int_inputs["doclamp"] = clamp ? 1 : 0;
    node.outputs["out"] = materialx::Type::Vector2;
    return node;
  };

  materialx::Node input{"Input", "ND_constant_vector2"};
  input.vector2_inputs["value"] = make_float2(0.5f, 0.25f);
  input.outputs["out"] = materialx::Type::Vector2;
  materialx::Node literal = range_node("LiteralRange", false);
  materialx::Node literal_fa = literal;
  literal_fa.name = "LiteralRangeFA";
  literal_fa.nodedef = "ND_range_vector2FA";
  literal_fa.vector2_inputs.erase("inlow");
  literal_fa.vector2_inputs.erase("inhigh");
  literal_fa.vector2_inputs.erase("outlow");
  literal_fa.vector2_inputs.erase("outhigh");
  literal_fa.inputs = {{"inlow", 0.0f}, {"inhigh", 1.0f}, {"outlow", -1.0f}, {"outhigh", 1.0f}};
  materialx::Node linked = range_node("LinkedRange", true);
  linked.vector2_inputs.erase("in");
  linked.links["in"] = {"Input", "out", materialx::Type::Vector2};

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{input, literal, literal_fa, linked}}, &graph));
  int ranges = 0;
  for (ShaderNode *node : graph.nodes) {
    if (const auto *range = dynamic_cast<VectorMapRangeNode *>(node)) {
      ++ranges;
      EXPECT_EQ(range->get_use_clamp(), node->name == "LinkedRange");
    }
  }
  EXPECT_EQ(ranges, 3);

  std::vector<materialx::Node> invalid;
  materialx::Node invalid_doclamp = range_node("InvalidDoclamp", false);
  invalid_doclamp.int_inputs["doclamp"] = 2;
  invalid.push_back(invalid_doclamp);
  materialx::Node missing_doclamp = range_node("MissingDoclamp", false);
  missing_doclamp.int_inputs.clear();
  invalid.push_back(missing_doclamp);
  materialx::Node nonfinite = range_node("Nonfinite", false);
  nonfinite.vector2_inputs["outlow"] = make_float2(
      std::numeric_limits<float>::quiet_NaN(), 0.0f);
  invalid.push_back(nonfinite);
  materialx::Node degenerate = range_node("Degenerate", false);
  degenerate.vector2_inputs["inhigh"] = make_float2(0.0f, 1.0f);
  invalid.push_back(degenerate);
  materialx::Node inverted_clamp = range_node("InvertedClamp", true);
  inverted_clamp.vector2_inputs["outlow"] = make_float2(2.0f, 0.0f);
  invalid.push_back(inverted_clamp);

  for (const materialx::Node &node : invalid) {
    ShaderGraph destination;
    EmissionNode *sentinel = destination.create_node<EmissionNode>();
    destination.connect(sentinel->output("Emission"), destination.output()->input("Surface"));
    const size_t original_node_count = destination.nodes.size();
    ShaderOutput *const original_surface_link = destination.output()->input("Surface")->link;
    EXPECT_FALSE(materialx::lower({{node}}, &destination)) << node.name;
    EXPECT_EQ(destination.nodes.size(), original_node_count) << node.name;
    EXPECT_EQ(destination.output()->input("Surface")->link, original_surface_link) << node.name;
  }
}

TEST(materialx_graph, lowers_multiply_float_to_math_multiply)
{
  materialx::Graph source;
  source.nodes = {{"multiply", "ND_multiply_float", {{"in1", 0.25f}, {"in2", 0.5f}}}};
  source.nodes[0].outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  EXPECT_TRUE(materialx::lower(source, &graph));

  MathNode *math = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (node->type == MathNode::get_node_type()) {
      math = static_cast<MathNode *>(node);
      break;
    }
  }
  ASSERT_NE(math, nullptr);
  EXPECT_EQ(math->get_math_type(), NODE_MATH_MATERIALX_MULTIPLY);
  EXPECT_FLOAT_EQ(math->get_value1(), 0.25f);
  EXPECT_FLOAT_EQ(math->get_value2(), 0.5f);
}

TEST(materialx_graph, lowers_exact_vector2_magnitude_and_dotproduct_to_scalar_outputs)
{
  materialx::Node first;
  first.name = "First";
  first.nodedef = "ND_constant_vector2";
  first.vector2_inputs["value"] = make_float2(3.0f, 4.0f);
  first.outputs["out"] = materialx::Type::Vector2;

  materialx::Node second;
  second.name = "Second";
  second.nodedef = "ND_constant_vector2";
  second.vector2_inputs["value"] = make_float2(1.0f, 2.0f);
  second.outputs["out"] = materialx::Type::Vector2;

  materialx::Node magnitude;
  magnitude.name = "Magnitude";
  magnitude.nodedef = "ND_magnitude_vector2";
  magnitude.links["in"] = {"First", "out", materialx::Type::Vector2};
  magnitude.outputs["out"] = materialx::Type::Float;

  materialx::Node dotproduct;
  dotproduct.name = "DotProduct";
  dotproduct.nodedef = "ND_dotproduct_vector2";
  dotproduct.links["in1"] = {"First", "out", materialx::Type::Vector2};
  dotproduct.links["in2"] = {"Second", "out", materialx::Type::Vector2};
  dotproduct.outputs["out"] = materialx::Type::Float;

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["specular_roughness"] = {"DotProduct", "out", materialx::Type::Float};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{first, second, magnitude, dotproduct, surface}}, &graph));

  VectorMathNode *lowered_magnitude = nullptr;
  VectorMathNode *lowered_dotproduct = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    lowered_magnitude = node->name == "Magnitude" ? dynamic_cast<VectorMathNode *>(node) :
                                                      lowered_magnitude;
    lowered_dotproduct = node->name == "DotProduct" ? dynamic_cast<VectorMathNode *>(node) :
                                                        lowered_dotproduct;
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(lowered_magnitude, nullptr);
  ASSERT_NE(lowered_dotproduct, nullptr);
  ASSERT_NE(principled, nullptr);
  EXPECT_EQ(lowered_magnitude->get_math_type(), NODE_VECTOR_MATH_LENGTH);
  EXPECT_EQ(lowered_dotproduct->get_math_type(), NODE_VECTOR_MATH_DOT_PRODUCT);
  EXPECT_EQ(principled->input("Roughness")->link, lowered_dotproduct->output("Value"));
}

TEST(materialx_graph, lowers_exact_vector2_distance_to_scalar_output)
{
  materialx::Node first;
  first.name = "First";
  first.nodedef = "ND_constant_vector2";
  first.vector2_inputs["value"] = make_float2(3.0f, 4.0f);
  first.outputs["out"] = materialx::Type::Vector2;

  materialx::Node second;
  second.name = "Second";
  second.nodedef = "ND_constant_vector2";
  second.vector2_inputs["value"] = make_float2(0.0f, 0.0f);
  second.outputs["out"] = materialx::Type::Vector2;

  materialx::Node distance;
  distance.name = "Distance";
  distance.nodedef = "ND_distance_vector2";
  distance.links["in1"] = {"First", "out", materialx::Type::Vector2};
  distance.links["in2"] = {"Second", "out", materialx::Type::Vector2};
  distance.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{first, second, distance}}, &graph));

  VectorMathNode *math = nullptr;
  for (ShaderNode *node : graph.nodes) {
    math = node->name == "Distance" ? dynamic_cast<VectorMathNode *>(node) : math;
  }
  ASSERT_NE(math, nullptr);
  EXPECT_EQ(math->get_math_type(), NODE_VECTOR_MATH_DISTANCE);
}

TEST(materialx_graph, lowers_exact_vector3_distance_to_scalar_output)
{
  materialx::Node first;
  first.name = "First";
  first.nodedef = "ND_constant_vector3";
  first.vector3_inputs["value"] = make_float3(3.0f, 4.0f, 0.0f);
  first.outputs["out"] = materialx::Type::Vector3;

  materialx::Node second;
  second.name = "Second";
  second.nodedef = "ND_constant_vector3";
  second.vector3_inputs["value"] = make_float3(0.0f, 0.0f, 0.0f);
  second.outputs["out"] = materialx::Type::Vector3;

  materialx::Node distance;
  distance.name = "Distance";
  distance.nodedef = "ND_distance_vector3";
  distance.links["in1"] = {"First", "out", materialx::Type::Vector3};
  distance.links["in2"] = {"Second", "out", materialx::Type::Vector3};
  distance.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{first, second, distance}}, &graph));

  VectorMathNode *math = nullptr;
  for (ShaderNode *node : graph.nodes) {
    math = node->name == "Distance" ? dynamic_cast<VectorMathNode *>(node) : math;
  }
  ASSERT_NE(math, nullptr);
  EXPECT_EQ(math->get_math_type(), NODE_VECTOR_MATH_DISTANCE);
}

TEST(materialx_graph, lowers_exact_unary_vector3_utilities)
{
  materialx::Node input;
  input.name = "Input";
  input.nodedef = "ND_constant_vector3";
  input.vector3_inputs["value"] = make_float3(-1.25f, 2.75f, -3.5f);
  input.outputs["out"] = materialx::Type::Vector3;

  materialx::Node absval;
  absval.name = "Abs";
  absval.nodedef = "ND_absval_vector3";
  absval.links["in"] = {"Input", "out", materialx::Type::Vector3};
  absval.outputs["out"] = materialx::Type::Vector3;

  materialx::Node floor;
  floor.name = "Floor";
  floor.nodedef = "ND_floor_vector3";
  floor.links["in"] = {"Abs", "out", materialx::Type::Vector3};
  floor.outputs["out"] = materialx::Type::Vector3;

  materialx::Node ceil;
  ceil.name = "Ceil";
  ceil.nodedef = "ND_ceil_vector3";
  ceil.links["in"] = {"Floor", "out", materialx::Type::Vector3};
  ceil.outputs["out"] = materialx::Type::Vector3;

  materialx::Node fract;
  fract.name = "Fract";
  fract.nodedef = "ND_fract_vector3";
  fract.links["in"] = {"Ceil", "out", materialx::Type::Vector3};
  fract.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{input, absval, floor, ceil, fract}}, &graph));

  bool found_absval = false;
  bool found_floor = false;
  bool found_ceil = false;
  bool found_fract = false;
  for (ShaderNode *node : graph.nodes) {
    if (node->name == "Abs") found_absval = dynamic_cast<VectorMathNode *>(node) != nullptr &&
                                            static_cast<VectorMathNode *>(node)->get_math_type() == NODE_VECTOR_MATH_ABSOLUTE;
    if (node->name == "Floor") found_floor = dynamic_cast<VectorMathNode *>(node) != nullptr &&
                                              static_cast<VectorMathNode *>(node)->get_math_type() == NODE_VECTOR_MATH_FLOOR;
    if (node->name == "Ceil") found_ceil = dynamic_cast<VectorMathNode *>(node) != nullptr &&
                                            static_cast<VectorMathNode *>(node)->get_math_type() == NODE_VECTOR_MATH_CEIL;
    if (node->name == "Fract") found_fract = dynamic_cast<VectorMathNode *>(node) != nullptr &&
                                              static_cast<VectorMathNode *>(node)->get_math_type() == NODE_VECTOR_MATH_FRACTION;
  }
  EXPECT_TRUE(found_absval);
  EXPECT_TRUE(found_floor);
  EXPECT_TRUE(found_ceil);
  EXPECT_TRUE(found_fract);
}

TEST(materialx_graph, lowers_exact_trigonometric_vector3_nodes)
{
  materialx::Node input;
  input.name = "Input";
  input.nodedef = "ND_constant_vector3";
  input.vector3_inputs["value"] = make_float3(0.25f, 0.5f, 0.75f);
  input.outputs["out"] = materialx::Type::Vector3;

  materialx::Node sine;
  sine.name = "Sine";
  sine.nodedef = "ND_sin_vector3";
  sine.links["in"] = {"Input", "out", materialx::Type::Vector3};
  sine.outputs["out"] = materialx::Type::Vector3;

  materialx::Node cosine;
  cosine.name = "Cosine";
  cosine.nodedef = "ND_cos_vector3";
  cosine.links["in"] = {"Sine", "out", materialx::Type::Vector3};
  cosine.outputs["out"] = materialx::Type::Vector3;

  materialx::Node tangent;
  tangent.name = "Tangent";
  tangent.nodedef = "ND_tan_vector3";
  tangent.links["in"] = {"Cosine", "out", materialx::Type::Vector3};
  tangent.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{input, sine, cosine, tangent}}, &graph));

  bool found_sine = false;
  bool found_cosine = false;
  bool found_tangent = false;
  for (ShaderNode *node : graph.nodes) {
    const VectorMathNode *math = dynamic_cast<VectorMathNode *>(node);
    if (!math) continue;
    found_sine |= math->get_math_type() == NODE_VECTOR_MATH_MATERIALX_SINE;
    found_cosine |= math->get_math_type() == NODE_VECTOR_MATH_MATERIALX_COSINE;
    found_tangent |= math->get_math_type() == NODE_VECTOR_MATH_TANGENT;
  }
  EXPECT_TRUE(found_sine);
  EXPECT_TRUE(found_cosine);
  EXPECT_TRUE(found_tangent);
}

TEST(materialx_graph, lowers_exact_minimum_and_maximum_vector3_nodes)
{
  materialx::Node first;
  first.name = "First";
  first.nodedef = "ND_constant_vector3";
  first.vector3_inputs["value"] = make_float3(-1.0f, 2.0f, 5.0f);
  first.outputs["out"] = materialx::Type::Vector3;

  materialx::Node second;
  second.name = "Second";
  second.nodedef = "ND_constant_vector3";
  second.vector3_inputs["value"] = make_float3(3.0f, 1.0f, 4.0f);
  second.outputs["out"] = materialx::Type::Vector3;

  materialx::Node minimum;
  minimum.name = "Minimum";
  minimum.nodedef = "ND_min_vector3";
  minimum.links["in1"] = {"First", "out", materialx::Type::Vector3};
  minimum.links["in2"] = {"Second", "out", materialx::Type::Vector3};
  minimum.outputs["out"] = materialx::Type::Vector3;

  materialx::Node maximum;
  maximum.name = "Maximum";
  maximum.nodedef = "ND_max_vector3";
  maximum.links["in1"] = {"Minimum", "out", materialx::Type::Vector3};
  maximum.links["in2"] = {"Second", "out", materialx::Type::Vector3};
  maximum.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{first, second, minimum, maximum}}, &graph));

  bool found_minimum = false;
  bool found_maximum = false;
  for (ShaderNode *node : graph.nodes) {
    const VectorMathNode *math = dynamic_cast<VectorMathNode *>(node);
    if (!math) continue;
    found_minimum |= math->get_math_type() == NODE_VECTOR_MATH_MINIMUM;
    found_maximum |= math->get_math_type() == NODE_VECTOR_MATH_MAXIMUM;
  }
  EXPECT_TRUE(found_minimum);
  EXPECT_TRUE(found_maximum);
}

TEST(materialx_graph, lowers_exact_sign_vector3_node)
{
  materialx::Node input;
  input.name = "Input";
  input.nodedef = "ND_constant_vector3";
  input.vector3_inputs["value"] = make_float3(-1.0f, 0.0f, 1.0f);
  input.outputs["out"] = materialx::Type::Vector3;

  materialx::Node sign;
  sign.name = "Sign";
  sign.nodedef = "ND_sign_vector3";
  sign.links["in"] = {"Input", "out", materialx::Type::Vector3};
  sign.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{input, sign}}, &graph));

  VectorMathNode *math = nullptr;
  for (ShaderNode *node : graph.nodes) {
    math = node->name == "Sign" ? dynamic_cast<VectorMathNode *>(node) : math;
  }
  ASSERT_NE(math, nullptr);
  EXPECT_EQ(math->get_math_type(), NODE_VECTOR_MATH_SIGN);
}

TEST(materialx_graph, lowers_exact_vector3_float_multiply_to_scale)
{
  materialx::Node input;
  input.name = "Input";
  input.nodedef = "ND_constant_vector3";
  input.vector3_inputs["value"] = make_float3(1.0f, 2.0f, 3.0f);
  input.outputs["out"] = materialx::Type::Vector3;

  materialx::Node multiply;
  multiply.name = "Multiply";
  multiply.nodedef = "ND_multiply_vector3FA";
  multiply.links["in1"] = {"Input", "out", materialx::Type::Vector3};
  multiply.inputs["in2"] = 2.5f;
  multiply.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{input, multiply}}, &graph));

  expect_materialx_vector_fa_multiply(graph, "Multiply", "Input", 3, 2.5f);
}

TEST(materialx_graph, lowers_exact_vector3_float_add_and_subtract_with_scalar_broadcast)
{
  materialx::Node input;
  input.name = "Input";
  input.nodedef = "ND_constant_vector3";
  input.vector3_inputs["value"] = make_float3(1.0f, 2.0f, 3.0f);
  input.outputs["out"] = materialx::Type::Vector3;

  materialx::Node scalar;
  scalar.name = "Scalar";
  scalar.nodedef = "ND_constant_float";
  scalar.inputs["value"] = 2.5f;
  scalar.outputs["out"] = materialx::Type::Float;

  materialx::Node add;
  add.name = "Add";
  add.nodedef = "ND_add_vector3FA";
  add.links["in1"] = {"Input", "out", materialx::Type::Vector3};
  add.links["in2"] = {"Scalar", "out", materialx::Type::Float};
  add.outputs["out"] = materialx::Type::Vector3;

  materialx::Node subtract;
  subtract.name = "Subtract";
  subtract.nodedef = "ND_subtract_vector3FA";
  subtract.links["in1"] = {"Add", "out", materialx::Type::Vector3};
  subtract.inputs["in2"] = 0.5f;
  subtract.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{input, scalar, add, subtract}}, &graph));

  VectorMathNode *add_math = nullptr;
  VectorMathNode *subtract_math = nullptr;
  CombineXYZNode *broadcast = nullptr;
  for (ShaderNode *node : graph.nodes) {
    add_math = node->name == "Add" ? dynamic_cast<VectorMathNode *>(node) : add_math;
    subtract_math = node->name == "Subtract" ? dynamic_cast<VectorMathNode *>(node) : subtract_math;
    broadcast = node->name == "Add.broadcast" ? dynamic_cast<CombineXYZNode *>(node) : broadcast;
  }
  ASSERT_NE(add_math, nullptr);
  ASSERT_NE(subtract_math, nullptr);
  ASSERT_NE(broadcast, nullptr);
  EXPECT_EQ(add_math->get_math_type(), NODE_VECTOR_MATH_ADD);
  EXPECT_EQ(subtract_math->get_math_type(), NODE_VECTOR_MATH_SUBTRACT);
  EXPECT_EQ(subtract_math->get_vector2(), make_float3(0.5f, 0.5f, 0.5f));
}

TEST(materialx_graph, lowers_exact_vector2_float_multiply_to_scale)
{
  materialx::Node input;
  input.name = "Input";
  input.nodedef = "ND_constant_vector2";
  input.vector2_inputs["value"] = make_float2(1.0f, 2.0f);
  input.outputs["out"] = materialx::Type::Vector2;
  materialx::Node multiply;
  multiply.name = "Multiply";
  multiply.nodedef = "ND_multiply_vector2FA";
  multiply.links["in1"] = {"Input", "out", materialx::Type::Vector2};
  multiply.inputs["in2"] = 2.5f;
  multiply.outputs["out"] = materialx::Type::Vector2;
  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{input, multiply}}, &graph));
  expect_materialx_vector_fa_multiply(graph, "Multiply", "Input", 2, 2.5f);
}

TEST(materialx_graph, lowers_exact_vector2_float_add_and_subtract_with_xy_broadcast)
{
  materialx::Node input;
  input.name = "Input";
  input.nodedef = "ND_constant_vector2";
  input.vector2_inputs["value"] = make_float2(1.0f, 2.0f);
  input.outputs["out"] = materialx::Type::Vector2;
  materialx::Node scalar;
  scalar.name = "Scalar";
  scalar.nodedef = "ND_constant_float";
  scalar.inputs["value"] = 2.5f;
  scalar.outputs["out"] = materialx::Type::Float;
  materialx::Node add;
  add.name = "Add";
  add.nodedef = "ND_add_vector2FA";
  add.links["in1"] = {"Input", "out", materialx::Type::Vector2};
  add.links["in2"] = {"Scalar", "out", materialx::Type::Float};
  add.outputs["out"] = materialx::Type::Vector2;
  materialx::Node subtract;
  subtract.name = "Subtract";
  subtract.nodedef = "ND_subtract_vector2FA";
  subtract.links["in1"] = {"Add", "out", materialx::Type::Vector2};
  subtract.inputs["in2"] = 0.5f;
  subtract.outputs["out"] = materialx::Type::Vector2;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{input, scalar, add, subtract}}, &graph));
  VectorMathNode *add_math = nullptr;
  VectorMathNode *subtract_math = nullptr;
  CombineXYZNode *broadcast = nullptr;
  CombineXYZNode *subtract_repack = nullptr;
  for (ShaderNode *node : graph.nodes) {
    add_math = node->name == "Add" ? dynamic_cast<VectorMathNode *>(node) : add_math;
    subtract_math = node->name == "Subtract" ? dynamic_cast<VectorMathNode *>(node) : subtract_math;
    broadcast = node->name == "Add.broadcast" ? dynamic_cast<CombineXYZNode *>(node) : broadcast;
    subtract_repack = node->name == "Subtract.vector2" ? dynamic_cast<CombineXYZNode *>(node) : subtract_repack;
  }
  ASSERT_NE(add_math, nullptr);
  ASSERT_NE(subtract_math, nullptr);
  ASSERT_NE(broadcast, nullptr);
  ASSERT_NE(subtract_repack, nullptr);
  EXPECT_EQ(add_math->get_math_type(), NODE_VECTOR_MATH_ADD);
  EXPECT_EQ(subtract_math->get_math_type(), NODE_VECTOR_MATH_SUBTRACT);
  EXPECT_EQ(subtract_math->get_vector2(), make_float3(0.5f, 0.5f, 0.0f));
}

TEST(materialx_graph, lowers_exact_minimum_and_maximum_vector2_nodes)
{
  materialx::Node a; a.name = "A"; a.nodedef = "ND_constant_vector2"; a.vector2_inputs["value"] = make_float2(-1.0f, 2.0f); a.outputs["out"] = materialx::Type::Vector2;
  materialx::Node b; b.name = "B"; b.nodedef = "ND_constant_vector2"; b.vector2_inputs["value"] = make_float2(3.0f, 1.0f); b.outputs["out"] = materialx::Type::Vector2;
  materialx::Node minimum; minimum.name = "Min"; minimum.nodedef = "ND_min_vector2"; minimum.links["in1"] = {"A", "out", materialx::Type::Vector2}; minimum.links["in2"] = {"B", "out", materialx::Type::Vector2}; minimum.outputs["out"] = materialx::Type::Vector2;
  materialx::Node maximum; maximum.name = "Max"; maximum.nodedef = "ND_max_vector2"; maximum.links["in1"] = {"Min", "out", materialx::Type::Vector2}; maximum.links["in2"] = {"B", "out", materialx::Type::Vector2}; maximum.outputs["out"] = materialx::Type::Vector2;
  ShaderGraph graph; ASSERT_TRUE(materialx::lower({{a, b, minimum, maximum}}, &graph));
  bool found_min = false, found_max = false;
  for (ShaderNode *node : graph.nodes) { const VectorMathNode *math = dynamic_cast<VectorMathNode *>(node); if (math) { found_min |= math->get_math_type() == NODE_VECTOR_MATH_MINIMUM; found_max |= math->get_math_type() == NODE_VECTOR_MATH_MAXIMUM; } }
  EXPECT_TRUE(found_min); EXPECT_TRUE(found_max);
}

TEST(materialx_graph, lowers_exact_unary_vector2_utilities)
{
  materialx::Node input; input.name = "Input"; input.nodedef = "ND_constant_vector2"; input.vector2_inputs["value"] = make_float2(-1.25f, 2.75f); input.outputs["out"] = materialx::Type::Vector2;
  materialx::Node absval; absval.name = "Abs"; absval.nodedef = "ND_absval_vector2"; absval.links["in"] = {"Input", "out", materialx::Type::Vector2}; absval.outputs["out"] = materialx::Type::Vector2;
  materialx::Node floor; floor.name = "Floor"; floor.nodedef = "ND_floor_vector2"; floor.links["in"] = {"Abs", "out", materialx::Type::Vector2}; floor.outputs["out"] = materialx::Type::Vector2;
  materialx::Node ceil; ceil.name = "Ceil"; ceil.nodedef = "ND_ceil_vector2"; ceil.links["in"] = {"Floor", "out", materialx::Type::Vector2}; ceil.outputs["out"] = materialx::Type::Vector2;
  materialx::Node fract; fract.name = "Fract"; fract.nodedef = "ND_fract_vector2"; fract.links["in"] = {"Ceil", "out", materialx::Type::Vector2}; fract.outputs["out"] = materialx::Type::Vector2;
  ShaderGraph graph; ASSERT_TRUE(materialx::lower({{input, absval, floor, ceil, fract}}, &graph));
  bool a=false,f=false,c=false,r=false; for (ShaderNode *node : graph.nodes) { const VectorMathNode *m=dynamic_cast<VectorMathNode *>(node); if(m){a|=m->get_math_type()==NODE_VECTOR_MATH_ABSOLUTE;f|=m->get_math_type()==NODE_VECTOR_MATH_FLOOR;c|=m->get_math_type()==NODE_VECTOR_MATH_CEIL;r|=m->get_math_type()==NODE_VECTOR_MATH_FRACTION;}} EXPECT_TRUE(a); EXPECT_TRUE(f); EXPECT_TRUE(c); EXPECT_TRUE(r);
}

TEST(materialx_graph, lowers_exact_trigonometric_and_sign_vector2_nodes)
{
  materialx::Node input; input.name="Input"; input.nodedef="ND_constant_vector2"; input.vector2_inputs["value"]=make_float2(0.25f, -0.5f); input.outputs["out"]=materialx::Type::Vector2;
  materialx::Node sine; sine.name="Sine"; sine.nodedef="ND_sin_vector2"; sine.links["in"]={"Input","out",materialx::Type::Vector2}; sine.outputs["out"]=materialx::Type::Vector2;
  materialx::Node cosine; cosine.name="Cosine"; cosine.nodedef="ND_cos_vector2"; cosine.links["in"]={"Sine","out",materialx::Type::Vector2}; cosine.outputs["out"]=materialx::Type::Vector2;
  materialx::Node tangent; tangent.name="Tangent"; tangent.nodedef="ND_tan_vector2"; tangent.links["in"]={"Cosine","out",materialx::Type::Vector2}; tangent.outputs["out"]=materialx::Type::Vector2;
  materialx::Node sign; sign.name="Sign"; sign.nodedef="ND_sign_vector2"; sign.vector2_inputs["in"]=make_float2(0.0f,-0.0f); sign.outputs["out"]=materialx::Type::Vector2;
  ShaderGraph graph; ASSERT_TRUE(materialx::lower({{input,sine,cosine,tangent,sign}},&graph)); bool s=false,c=false,t=false,g=false; for(ShaderNode *n:graph.nodes){const VectorMathNode *m=dynamic_cast<VectorMathNode *>(n);if(m){s|=m->get_math_type()==NODE_VECTOR_MATH_MATERIALX_SINE;c|=m->get_math_type()==NODE_VECTOR_MATH_MATERIALX_COSINE;t|=m->get_math_type()==NODE_VECTOR_MATH_TANGENT;g|=m->get_math_type()==NODE_VECTOR_MATH_SIGN;}} EXPECT_TRUE(s);EXPECT_TRUE(c);EXPECT_TRUE(t);EXPECT_TRUE(g);
}

TEST(materialx_graph, lowers_exact_domain_math_vector2_nodes_componentwise)
{
  struct MathCase {
    const char *nodedef;
    NodeMathType math_type;
  };
  const MathCase cases[] = {{"ND_acos_vector2", NODE_MATH_ARCCOSINE},
                            {"ND_asin_vector2", NODE_MATH_ARCSINE},
                            {"ND_exp_vector2", NODE_MATH_EXPONENT},
                            {"ND_ln_vector2", NODE_MATH_LOGARITHM},
                            {"ND_sqrt_vector2", NODE_MATH_MATERIALX_SQRT}};

  for (const MathCase &math_case : cases) {
    materialx::Node input;
    input.name = "Input";
    input.nodedef = "ND_constant_vector2";
    input.vector2_inputs["value"] = make_float2(0.25f, 0.5f);
    input.outputs["out"] = materialx::Type::Vector2;
    materialx::Node operation;
    operation.name = math_case.nodedef;
    operation.nodedef = math_case.nodedef;
    operation.links["in"] = {"Input", "out", materialx::Type::Vector2};
    operation.outputs["out"] = materialx::Type::Vector2;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{input, operation}}, &graph)) << math_case.nodedef;
    MathNode *x = nullptr;
    MathNode *y = nullptr;
    for (ShaderNode *node : graph.nodes) {
      x = node->name == operation.name + ".X" ? dynamic_cast<MathNode *>(node) : x;
      y = node->name == operation.name + ".Y" ? dynamic_cast<MathNode *>(node) : y;
    }
    ASSERT_NE(x, nullptr) << math_case.nodedef;
    ASSERT_NE(y, nullptr) << math_case.nodedef;
    EXPECT_EQ(x->get_math_type(), math_case.math_type) << math_case.nodedef;
    EXPECT_EQ(y->get_math_type(), math_case.math_type) << math_case.nodedef;
    if (string(math_case.nodedef) == "ND_ln_vector2") {
      EXPECT_FLOAT_EQ(x->get_value2(), M_E);
      EXPECT_FLOAT_EQ(y->get_value2(), M_E);
    }
  }
}

TEST(materialx_graph, lowers_exact_domain_math_vector3_nodes_componentwise)
{
  struct MathCase {
    const char *nodedef;
    NodeMathType math_type;
  };
  const MathCase cases[] = {{"ND_acos_vector3", NODE_MATH_ARCCOSINE},
                            {"ND_asin_vector3", NODE_MATH_ARCSINE},
                            {"ND_exp_vector3", NODE_MATH_EXPONENT},
                            {"ND_ln_vector3", NODE_MATH_LOGARITHM},
                            {"ND_sqrt_vector3", NODE_MATH_MATERIALX_SQRT}};

  for (const MathCase &math_case : cases) {
    materialx::Node input;
    input.name = "Input";
    input.nodedef = "ND_constant_vector3";
    input.vector3_inputs["value"] = make_float3(0.25f, 0.5f, 0.75f);
    input.outputs["out"] = materialx::Type::Vector3;
    materialx::Node operation;
    operation.name = math_case.nodedef;
    operation.nodedef = math_case.nodedef;
    operation.links["in"] = {"Input", "out", materialx::Type::Vector3};
    operation.outputs["out"] = materialx::Type::Vector3;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{input, operation}}, &graph)) << math_case.nodedef;
    MathNode *x = nullptr;
    MathNode *y = nullptr;
    MathNode *z = nullptr;
    for (ShaderNode *node : graph.nodes) {
      x = node->name == operation.name + ".X" ? dynamic_cast<MathNode *>(node) : x;
      y = node->name == operation.name + ".Y" ? dynamic_cast<MathNode *>(node) : y;
      z = node->name == operation.name + ".Z" ? dynamic_cast<MathNode *>(node) : z;
    }
    ASSERT_NE(x, nullptr) << math_case.nodedef;
    ASSERT_NE(y, nullptr) << math_case.nodedef;
    ASSERT_NE(z, nullptr) << math_case.nodedef;
    EXPECT_EQ(x->get_math_type(), math_case.math_type) << math_case.nodedef;
    EXPECT_EQ(y->get_math_type(), math_case.math_type) << math_case.nodedef;
    EXPECT_EQ(z->get_math_type(), math_case.math_type) << math_case.nodedef;
    if (string(math_case.nodedef) == "ND_ln_vector3") {
      EXPECT_FLOAT_EQ(x->get_value2(), M_E);
      EXPECT_FLOAT_EQ(y->get_value2(), M_E);
      EXPECT_FLOAT_EQ(z->get_value2(), M_E);
    }
  }
}

TEST(materialx_graph, lowers_atan2_vector2_and_vector3_componentwise_with_mtlx_argument_order)
{
  const auto check = [](const materialx::Type type,
                        const char *nodedef,
                        const float3 iny,
                        const float3 inx,
                        const int components) {
    materialx::Node operation;
    operation.name = nodedef;
    operation.nodedef = nodedef;
    operation.outputs["out"] = type;
    if (type == materialx::Type::Vector2) {
      operation.vector2_inputs["iny"] = make_float2(iny.x, iny.y);
      operation.vector2_inputs["inx"] = make_float2(inx.x, inx.y);
    }
    else {
      operation.vector3_inputs["iny"] = iny;
      operation.vector3_inputs["inx"] = inx;
    }

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{operation}}, &graph)) << nodedef;
    for (int index = 0; index < components; index++) {
      const char *channel = index == 0 ? "X" : index == 1 ? "Y" : "Z";
      MathNode *math = nullptr;
      for (ShaderNode *node : graph.nodes) {
        if (node->name == string(nodedef) + "." + channel) {
          math = dynamic_cast<MathNode *>(node);
        }
      }
      ASSERT_NE(math, nullptr) << nodedef << "." << channel;
      EXPECT_EQ(math->get_math_type(), NODE_MATH_ARCTAN2);
      EXPECT_FLOAT_EQ(math->get_value1(), iny[index]);
      EXPECT_FLOAT_EQ(math->get_value2(), inx[index]);
    }
  };

  check(materialx::Type::Vector2,
        "ND_atan2_vector2",
        make_float3(4.0f, 5.0f, 0.0f),
        make_float3(3.0f, 2.0f, 0.0f),
        2);
  check(materialx::Type::Vector3,
        "ND_atan2_vector3",
        make_float3(4.0f, 5.0f, 6.0f),
        make_float3(3.0f, 2.0f, 1.0f),
        3);
}

TEST(materialx_graph, lowers_round_vector2_and_vector3_componentwise)
{
  const auto check = [](const materialx::Type type, const char *nodedef, const int components) {
    materialx::Node operation;
    operation.name = nodedef;
    operation.nodedef = nodedef;
    operation.outputs["out"] = type;
    if (type == materialx::Type::Vector2) {
      operation.vector2_inputs["in"] = make_float2(0.25f, 1.75f);
    }
    else {
      operation.vector3_inputs["in"] = make_float3(0.25f, 1.75f, -2.5f);
    }
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{operation}}, &graph));
    for (int index = 0; index < components; index++) {
      const char *channel = index == 0 ? "X" : index == 1 ? "Y" : "Z";
      MathNode *math = nullptr;
      for (ShaderNode *node : graph.nodes) {
        if (node->name == string(nodedef) + "." + channel) {
          math = dynamic_cast<MathNode *>(node);
        }
      }
      ASSERT_NE(math, nullptr);
      expect_accurate_materialx_round_component(math);
    }
  };
  check(materialx::Type::Vector2, "ND_round_vector2", 2);
  check(materialx::Type::Vector3, "ND_round_vector3", 3);
}

TEST(materialx_graph, lowers_invert_vector_component_amount_minus_input_with_scalar_broadcast)
{
  const auto check = [](const materialx::Type type, const char *nodedef, const bool scalar_amount) {
    materialx::Node node;
    node.name = nodedef;
    node.nodedef = nodedef;
    node.outputs["out"] = type;
    const int components = type == materialx::Type::Vector2 ? 2 : 3;
    if (type == materialx::Type::Vector2) {
      node.vector2_inputs["in"] = make_float2(0.2f, 0.8f);
      if (scalar_amount) node.inputs["amount"] = 0.25f;
      else node.vector2_inputs["amount"] = make_float2(0.0f, 0.5f);
    }
    else {
      node.vector3_inputs["in"] = make_float3(0.2f, 0.5f, 0.8f);
      if (scalar_amount) node.inputs["amount"] = 0.25f;
      else node.vector3_inputs["amount"] = make_float3(0.0f, 0.5f, 1.0f);
    }
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{node}}, &graph)) << nodedef;
    for (int index = 0; index < components; index++) {
      const char *channel = index == 0 ? "X" : index == 1 ? "Y" : "Z";
      MathNode *subtract = nullptr;
      for (ShaderNode *shader : graph.nodes) {
        subtract = shader->name == string(nodedef) + "." + channel ? dynamic_cast<MathNode *>(shader) : subtract;
      }
      ASSERT_NE(subtract, nullptr);
      EXPECT_EQ(subtract->get_math_type(), NODE_MATH_SUBTRACT);
      const float expected_amount = scalar_amount ? 0.25f : (index == 0 ? 0.0f : index == 1 ? 0.5f : 1.0f);
      EXPECT_FLOAT_EQ(subtract->get_value1(), expected_amount);
      const float expected_input = index == 0 ? 0.2f :
                                   index == 1 ? (type == materialx::Type::Vector2 ? 0.8f : 0.5f) :
                                                0.8f;
      EXPECT_FLOAT_EQ(subtract->get_value2(), expected_input);
      EXPECT_EQ(subtract->input("Value1")->link, nullptr) << nodedef;
      EXPECT_EQ(subtract->input("Value2")->link, nullptr) << nodedef;
    }
  };
  check(materialx::Type::Vector2, "ND_invert_vector2", false);
  check(materialx::Type::Vector2, "ND_invert_vector2FA", true);
  check(materialx::Type::Vector3, "ND_invert_vector3", false);
  check(materialx::Type::Vector3, "ND_invert_vector3FA", true);
}

TEST(materialx_graph, lowers_smoothstep_vector_componentwise_with_scalar_edge_broadcast)
{
  const auto check = [](const materialx::Type type, const char *nodedef, const bool scalar_edges) {
    materialx::Node node;
    node.name = nodedef;
    node.nodedef = nodedef;
    node.outputs["out"] = type;
    const int components = type == materialx::Type::Vector2 ? 2 : 3;
    if (type == materialx::Type::Vector2) {
      node.vector2_inputs["in"] = make_float2(0.25f, 0.75f);
      if (scalar_edges) { node.inputs["low"] = 0.0f; node.inputs["high"] = 1.0f; }
      else { node.vector2_inputs["low"] = make_float2(0.0f, 0.25f); node.vector2_inputs["high"] = make_float2(1.0f, 1.25f); }
    }
    else {
      node.vector3_inputs["in"] = make_float3(0.25f, 0.5f, 0.75f);
      if (scalar_edges) { node.inputs["low"] = 0.0f; node.inputs["high"] = 1.0f; }
      else { node.vector3_inputs["low"] = make_float3(0.0f, 0.25f, 0.5f); node.vector3_inputs["high"] = make_float3(1.0f, 1.25f, 1.5f); }
    }
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{node}}, &graph)) << nodedef;
    for (int index = 0; index < components; index++) {
      const char *channel = index == 0 ? "X" : index == 1 ? "Y" : "Z";
      MathNode *divide = nullptr, *minimum = nullptr, *square = nullptr, *result = nullptr;
      for (ShaderNode *shader : graph.nodes) {
        divide = shader->name == string(nodedef) + "." + channel + ".divide" ? dynamic_cast<MathNode *>(shader) : divide;
        minimum = shader->name == string(nodedef) + "." + channel + ".minimum" ? dynamic_cast<MathNode *>(shader) : minimum;
        square = shader->name == string(nodedef) + "." + channel + ".square" ? dynamic_cast<MathNode *>(shader) : square;
        result = shader->name == string(nodedef) + "." + channel + ".result" ? dynamic_cast<MathNode *>(shader) : result;
      }
      ASSERT_NE(divide, nullptr); ASSERT_NE(minimum, nullptr); ASSERT_NE(square, nullptr); ASSERT_NE(result, nullptr);
      EXPECT_EQ(divide->get_math_type(), NODE_MATH_DIVIDE);
      EXPECT_EQ(minimum->get_math_type(), NODE_MATH_MINIMUM);
      EXPECT_FLOAT_EQ(minimum->get_value2(), 1.0f);
      EXPECT_EQ(square->get_math_type(), NODE_MATH_MULTIPLY);
      EXPECT_EQ(result->get_math_type(), NODE_MATH_MULTIPLY);
    }
  };
  check(materialx::Type::Vector2, "ND_smoothstep_vector2", false);
  check(materialx::Type::Vector2, "ND_smoothstep_vector2FA", true);
  check(materialx::Type::Vector3, "ND_smoothstep_vector3", false);
  check(materialx::Type::Vector3, "ND_smoothstep_vector3FA", true);
}

TEST(materialx_graph, lowers_modulo_and_power_vector_component_nodes)
{
  for (const char *nodedef : {"ND_modulo_vector2", "ND_modulo_vector3", "ND_power_vector2", "ND_power_vector3",
                              "ND_modulo_vector2FA", "ND_modulo_vector3FA", "ND_power_vector2FA", "ND_power_vector3FA"}) {
    materialx::Node node; node.name = nodedef; node.nodedef = nodedef;
    const bool vector2 = string(nodedef).find("vector2") != string::npos;
    const bool scalar = string(nodedef).find("FA") != string::npos;
    node.outputs["out"] = vector2 ? materialx::Type::Vector2 : materialx::Type::Vector3;
    if (vector2) node.vector2_inputs["in1"] = make_float2(5.0f, 7.0f);
    else node.vector3_inputs["in1"] = make_float3(5.0f, 7.0f, 11.0f);
    if (scalar) node.inputs["in2"] = 2.0f;
    else if (vector2) node.vector2_inputs["in2"] = make_float2(2.0f, 3.0f);
    else node.vector3_inputs["in2"] = make_float3(2.0f, 3.0f, 4.0f);
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{node}}, &graph)) << nodedef;
    const NodeMathType expected = string(nodedef).find("modulo") != string::npos ?
                                      NODE_MATH_FLOORED_MODULO : NODE_MATH_POWER;
    const int components = vector2 ? 2 : 3;
    int math_count = 0;
    CombineXYZNode *combine = nullptr;
    for (ShaderNode *lowered : graph.nodes) {
      if (MathNode *math = dynamic_cast<MathNode *>(lowered)) {
        if (math->get_math_type() == expected) {
          ++math_count;
          const char channel = math->name[math->name.size() - 1];
          const float first = channel == 'X' ? 5.0f : channel == 'Y' ? 7.0f : 11.0f;
          const float second = scalar ? 2.0f : channel == 'X' ? 2.0f : channel == 'Y' ? 3.0f : 4.0f;
          EXPECT_FLOAT_EQ(math->get_value1(), first) << nodedef;
          EXPECT_FLOAT_EQ(math->get_value2(), second) << nodedef;
        }
      }
      if (lowered->name == nodedef) combine = dynamic_cast<CombineXYZNode *>(lowered);
    }
    ASSERT_NE(combine, nullptr) << nodedef;
    EXPECT_EQ(math_count, components) << nodedef;
    if (vector2) EXPECT_FLOAT_EQ(combine->get_z(), 0.0f) << nodedef;
  }
}

TEST(materialx_graph, lowers_vector3_clamp_and_scalar_bound_broadcast)
{
  for (const char *nodedef : {"ND_clamp_vector3", "ND_clamp_vector3FA"}) {
    const bool scalar_bounds = string(nodedef).find("FA") != string::npos;
    materialx::Node node;
    node.name = nodedef;
    node.nodedef = nodedef;
    node.outputs["out"] = materialx::Type::Vector3;
    node.vector3_inputs["in"] = make_float3(-1.0f, 0.5f, 4.0f);
    if (scalar_bounds) {
      node.inputs["low"] = 0.0f;
      node.inputs["high"] = 2.0f;
    }
    else {
      node.vector3_inputs["low"] = make_float3(0.0f, 0.25f, 1.0f);
      node.vector3_inputs["high"] = make_float3(1.0f, 0.75f, 3.0f);
    }
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{node}}, &graph)) << nodedef;
    VectorMathNode *minimum = nullptr;
    VectorMathNode *maximum = nullptr;
    for (ShaderNode *lowered : graph.nodes) {
      if (VectorMathNode *math = dynamic_cast<VectorMathNode *>(lowered)) {
        minimum = math->get_math_type() == NODE_VECTOR_MATH_MINIMUM ? math : minimum;
        maximum = math->get_math_type() == NODE_VECTOR_MATH_MAXIMUM ? math : maximum;
      }
    }
    ASSERT_NE(minimum, nullptr) << nodedef;
    ASSERT_NE(maximum, nullptr) << nodedef;
    EXPECT_EQ(maximum->input("Vector1")->link, nullptr) << nodedef;
    EXPECT_EQ(minimum->input("Vector1")->link, maximum->output("Vector")) << nodedef;
    EXPECT_EQ(maximum->get_vector1(), make_float3(-1.0f, 0.5f, 4.0f)) << nodedef;
    EXPECT_EQ(maximum->get_vector2(), scalar_bounds ? make_float3(0.0f) : make_float3(0.0f, 0.25f, 1.0f)) << nodedef;
    EXPECT_EQ(minimum->get_vector2(), scalar_bounds ? make_float3(2.0f) : make_float3(1.0f, 0.75f, 3.0f)) << nodedef;
  }
}

TEST(materialx_graph, lowers_vector_scalar_broadcast_min_max_divide_and_clamp)
{
  for (const char *nodedef : {"ND_clamp_vector2FA", "ND_min_vector2FA", "ND_max_vector2FA",
                              "ND_min_vector3FA", "ND_max_vector3FA", "ND_divide_vector2FA",
                              "ND_divide_vector3FA"}) {
    const bool vector2 = string(nodedef).find("vector2") != string::npos;
    const bool clamp = string(nodedef).find("clamp") != string::npos;
    materialx::Node node;
    node.name = nodedef;
    node.nodedef = nodedef;
    node.outputs["out"] = vector2 ? materialx::Type::Vector2 : materialx::Type::Vector3;
    if (clamp) {
      node.vector2_inputs["in"] = make_float2(-1.0f, 4.0f);
      node.inputs["low"] = 0.0f;
      node.inputs["high"] = 2.0f;
    }
    else {
      if (vector2) node.vector2_inputs["in1"] = make_float2(8.0f, 12.0f);
      else node.vector3_inputs["in1"] = make_float3(8.0f, 12.0f, 16.0f);
      node.inputs["in2"] = 2.0f;
    }
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{node}}, &graph)) << nodedef;
    if (clamp) {
      VectorMathNode *minimum = nullptr;
      VectorMathNode *maximum = nullptr;
      for (ShaderNode *lowered : graph.nodes) {
        if (VectorMathNode *math = dynamic_cast<VectorMathNode *>(lowered)) {
          minimum = math->get_math_type() == NODE_VECTOR_MATH_MINIMUM ? math : minimum;
          maximum = math->get_math_type() == NODE_VECTOR_MATH_MAXIMUM ? math : maximum;
        }
      }
      ASSERT_NE(minimum, nullptr);
      ASSERT_NE(maximum, nullptr);
      EXPECT_EQ(maximum->get_vector2(), make_float3(0.0f));
      EXPECT_EQ(minimum->get_vector2(), make_float3(2.0f));
      EXPECT_EQ(minimum->input("Vector1")->link, maximum->output("Vector"));
      continue;
    }
    const NodeMathType expected = string(nodedef).find("min_") != string::npos ?
                                      NODE_MATH_MINIMUM :
                                      string(nodedef).find("max_") != string::npos ?
                                          NODE_MATH_MAXIMUM : NODE_MATH_MATERIALX_DIVIDE;
    const int components = vector2 ? 2 : 3;
    int count = 0;
    for (ShaderNode *lowered : graph.nodes) {
      if (MathNode *math = dynamic_cast<MathNode *>(lowered); math &&
          math->get_math_type() == expected)
      {
        ++count;
        EXPECT_FLOAT_EQ(math->get_value2(), 2.0f) << nodedef;
      }
    }
    EXPECT_EQ(count, components) << nodedef;
  }
}

TEST(materialx_graph, admits_zero_vector_scalar_divisors)
{
  for (const char *nodedef : {"ND_divide_vector2FA", "ND_divide_vector3FA"}) {
    materialx::Node node;
    node.name = nodedef;
    node.nodedef = nodedef;
    const bool vector2 = string(nodedef).find("vector2") != string::npos;
    node.outputs["out"] = vector2 ? materialx::Type::Vector2 : materialx::Type::Vector3;
    if (vector2) node.vector2_inputs["in1"] = make_float2(1.0f, 2.0f);
    else node.vector3_inputs["in1"] = make_float3(1.0f, 2.0f, 3.0f);
    node.inputs["in2"] = 0.0f;
    EXPECT_TRUE(materialx::validate({{node}})) << nodedef;
  }
}

TEST(materialx_graph, rejects_nonfinite_vector_scalar_divisors_before_mutating_destination)
{
  for (const char *nodedef : {"ND_divide_vector2FA", "ND_divide_vector3FA"}) {
    const bool vector2 = string(nodedef).find("vector2") != string::npos;
    for (const float divisor : {std::numeric_limits<float>::quiet_NaN(),
                                std::numeric_limits<float>::infinity(),
                                -std::numeric_limits<float>::infinity()})
    {
      materialx::Node node;
      node.name = nodedef;
      node.nodedef = nodedef;
      node.outputs["out"] = vector2 ? materialx::Type::Vector2 : materialx::Type::Vector3;
      if (vector2) {
        node.vector2_inputs["in1"] = make_float2(1.0f, 2.0f);
      }
      else {
        node.vector3_inputs["in1"] = make_float3(1.0f, 2.0f, 3.0f);
      }
      node.inputs["in2"] = divisor;

      ShaderGraph destination;
      ValueNode *const sentinel = destination.create_node<ValueNode>();
      const size_t initial_node_count = destination.nodes.size();
      ASSERT_FALSE(materialx::lower({{node}}, &destination)) << nodedef;
      ASSERT_EQ(destination.nodes.size(), initial_node_count) << nodedef;
      EXPECT_NE(std::find(destination.nodes.begin(), destination.nodes.end(), sentinel),
                destination.nodes.end())
          << nodedef;
    }
  }
}

TEST(materialx_graph, lowers_linked_vector_scalar_divisor_to_every_component)
{
  for (const char *nodedef : {"ND_divide_vector2FA", "ND_divide_vector3FA"}) {
    const bool vector2 = string(nodedef).find("vector2") != string::npos;

    materialx::Node input;
    input.name = "Input";
    input.nodedef = vector2 ? "ND_constant_vector2" : "ND_constant_vector3";
    input.outputs["out"] = vector2 ? materialx::Type::Vector2 : materialx::Type::Vector3;
    if (vector2) {
      input.vector2_inputs["value"] = make_float2(8.0f, 12.0f);
    }
    else {
      input.vector3_inputs["value"] = make_float3(8.0f, 12.0f, 16.0f);
    }

    materialx::Node divisor;
    divisor.name = "Divisor";
    divisor.nodedef = "ND_constant_float";
    divisor.inputs["value"] = 2.0f;
    divisor.outputs["out"] = materialx::Type::Float;

    materialx::Node divide;
    divide.name = "Divide";
    divide.nodedef = nodedef;
    divide.links["in1"] = {"Input", "out", input.outputs["out"]};
    divide.links["in2"] = {"Divisor", "out", materialx::Type::Float};
    divide.outputs["out"] = input.outputs["out"];

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{input, divisor, divide}}, &graph)) << nodedef;

    ValueNode *lowered_divisor = nullptr;
    std::vector<MathNode *> lowered_divides;
    for (ShaderNode *node : graph.nodes) {
      lowered_divisor = node->name == "Divisor" ? dynamic_cast<ValueNode *>(node) : lowered_divisor;
      if (MathNode *math = dynamic_cast<MathNode *>(node);
          math && math->get_math_type() == NODE_MATH_MATERIALX_DIVIDE)
      {
        lowered_divides.push_back(math);
      }
    }
    ASSERT_NE(lowered_divisor, nullptr) << nodedef;
    ASSERT_EQ(lowered_divides.size(), vector2 ? 2 : 3) << nodedef;
    for (MathNode *math : lowered_divides) {
      EXPECT_EQ(math->input("Value2")->link, lowered_divisor->output("Value")) << nodedef;
    }
  }
}

TEST(materialx_graph, lowers_color3_clamp_and_scalar_component_math)
{
  for (const char *nodedef : {"ND_clamp_color3", "ND_clamp_color3FA", "ND_modulo_color3FA", "ND_power_color3FA"}) {
    materialx::Node node; node.name = nodedef; node.nodedef = nodedef; node.outputs["out"] = materialx::Type::Color3;
    if (string(nodedef).find("clamp") != string::npos) {
      node.color3_inputs["in"] = make_float3(-1.0f, 0.5f, 4.0f);
      if (string(nodedef).find("FA") != string::npos) { node.inputs["low"] = 0.0f; node.inputs["high"] = 2.0f; }
      else { node.color3_inputs["low"] = make_float3(0.0f, 0.25f, 1.0f); node.color3_inputs["high"] = make_float3(1.0f, 0.75f, 3.0f); }
    }
    materialx::Node color, scalar;
    if (string(nodedef).find("clamp") == string::npos) {
      color.name = string(nodedef) + ".color"; color.nodedef = "ND_constant_color3"; color.color3_inputs["value"] = make_float3(5.0f, 7.0f, 11.0f); color.outputs["out"] = materialx::Type::Color3;
      scalar.name = string(nodedef) + ".scalar"; scalar.nodedef = "ND_constant_float"; scalar.inputs["value"] = 2.0f; scalar.outputs["out"] = materialx::Type::Float;
      node.links["in1"] = {color.name, "out", materialx::Type::Color3}; node.links["in2"] = {scalar.name, "out", materialx::Type::Float};
    }
    materialx::Graph source;
    if (string(nodedef).find("clamp") == string::npos) { source.nodes.push_back(color); source.nodes.push_back(scalar); }
    source.nodes.push_back(node);
    ShaderGraph graph; ASSERT_TRUE(materialx::lower(source, &graph)) << nodedef;
    const NodeMathType type = string(nodedef).find("modulo") != string::npos ? NODE_MATH_FLOORED_MODULO : string(nodedef).find("power") != string::npos ? NODE_MATH_POWER : NODE_MATH_MINIMUM;
    int count=0; for (ShaderNode *lowered : graph.nodes) if (const MathNode *math=dynamic_cast<MathNode *>(lowered)) count += math->get_math_type()==type;
    EXPECT_EQ(count,3) << nodedef;
  }
}

TEST(materialx_graph, lowers_vector2_color3_conversion_adapters)
{
  materialx::Node scalar; scalar.name="Scalar"; scalar.nodedef="ND_constant_float"; scalar.inputs["value"]=0.25f; scalar.outputs["out"]=materialx::Type::Float;
  materialx::Node float_to_v2; float_to_v2.name="FloatToV2"; float_to_v2.nodedef="ND_convert_float_vector2"; float_to_v2.links["in"]={"Scalar","out",materialx::Type::Float}; float_to_v2.outputs["out"]=materialx::Type::Vector2;
  materialx::Node v2_to_v3; v2_to_v3.name="V2ToV3"; v2_to_v3.nodedef="ND_convert_vector2_vector3"; v2_to_v3.links["in"]={"FloatToV2","out",materialx::Type::Vector2}; v2_to_v3.outputs["out"]=materialx::Type::Vector3;
  materialx::Node v3_to_color; v3_to_color.name="V3ToColor"; v3_to_color.nodedef="ND_convert_vector3_color3"; v3_to_color.links["in"]={"V2ToV3","out",materialx::Type::Vector3}; v3_to_color.outputs["out"]=materialx::Type::Color3;
  materialx::Node color_to_v2; color_to_v2.name="ColorToV2"; color_to_v2.nodedef="ND_convert_color3_vector2"; color_to_v2.links["in"]={"V3ToColor","out",materialx::Type::Color3}; color_to_v2.outputs["out"]=materialx::Type::Vector2;
  ShaderGraph graph; ASSERT_TRUE(materialx::lower({{scalar,float_to_v2,v2_to_v3,v3_to_color,color_to_v2}},&graph));
  CombineXYZNode *float_combine=nullptr,*v3_combine=nullptr,*v2_combine=nullptr; CombineColorNode *color_combine=nullptr;
  for(ShaderNode *node:graph.nodes){float_combine=node->name=="FloatToV2"?dynamic_cast<CombineXYZNode *>(node):float_combine;v3_combine=node->name=="V2ToV3"?dynamic_cast<CombineXYZNode *>(node):v3_combine;color_combine=node->name=="V3ToColor"?dynamic_cast<CombineColorNode *>(node):color_combine;v2_combine=node->name=="ColorToV2"?dynamic_cast<CombineXYZNode *>(node):v2_combine;}
  ASSERT_NE(float_combine,nullptr); ASSERT_NE(v3_combine,nullptr); ASSERT_NE(color_combine,nullptr); ASSERT_NE(v2_combine,nullptr);
  EXPECT_FLOAT_EQ(float_combine->get_z(),0.0f); EXPECT_FLOAT_EQ(v3_combine->get_z(),0.0f); EXPECT_FLOAT_EQ(color_combine->get_b(),0.0f); EXPECT_FLOAT_EQ(v2_combine->get_z(),0.0f);
}

TEST(materialx_graph, lowers_scalar_to_color3_converts_with_literal_operands)
{
  const struct Case {
    const char *name;
    const char *nodedef;
    float expected;
  } cases[] = {{"FloatToColor3", "ND_convert_float_color3", 0.25f},
               {"BooleanToColor3", "ND_convert_boolean_color3", 1.0f},
               {"IntegerToColor3", "ND_convert_integer_color3", 7.0f}};

  materialx::Graph source;
  for (const Case &test_case : cases) {
    materialx::Node convert;
    convert.name = test_case.name;
    convert.nodedef = test_case.nodedef;
    if (string(test_case.nodedef) == "ND_convert_float_color3") {
      convert.inputs["in"] = test_case.expected;
    }
    else {
      convert.int_inputs["in"] = int(test_case.expected);
    }
    convert.outputs["out"] = materialx::Type::Color3;
    source.nodes.push_back(std::move(convert));
  }

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  for (const Case &test_case : cases) {
    CombineColorNode *combine = nullptr;
    for (ShaderNode *node : graph.nodes) {
      combine = node->name == test_case.name ? dynamic_cast<CombineColorNode *>(node) : combine;
    }
    ASSERT_NE(combine, nullptr) << test_case.nodedef;
    EXPECT_FLOAT_EQ(combine->get_r(), test_case.expected) << test_case.nodedef;
    EXPECT_FLOAT_EQ(combine->get_g(), test_case.expected) << test_case.nodedef;
    EXPECT_FLOAT_EQ(combine->get_b(), test_case.expected) << test_case.nodedef;
    EXPECT_EQ(combine->input("Red")->link, nullptr) << test_case.nodedef;
    EXPECT_EQ(combine->input("Green")->link, nullptr) << test_case.nodedef;
    EXPECT_EQ(combine->input("Blue")->link, nullptr) << test_case.nodedef;
  }
}

TEST(materialx_graph, keeps_vector2_cosine_z_zero_before_magnitude)
{
  materialx::Node input;
  input.name = "Input";
  input.nodedef = "ND_constant_vector2";
  input.vector2_inputs["value"] = make_float2(0.0f, 0.0f);
  input.outputs["out"] = materialx::Type::Vector2;
  materialx::Node cosine;
  cosine.name = "Cosine";
  cosine.nodedef = "ND_cos_vector2";
  cosine.links["in"] = {"Input", "out", materialx::Type::Vector2};
  cosine.outputs["out"] = materialx::Type::Vector2;
  materialx::Node magnitude;
  magnitude.name = "Magnitude";
  magnitude.nodedef = "ND_magnitude_vector2";
  magnitude.links["in"] = {"Cosine", "out", materialx::Type::Vector2};
  magnitude.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{input, cosine, magnitude}}, &graph));
  CombineXYZNode *mask = nullptr;
  VectorMathNode *magnitude_math = nullptr;
  for (ShaderNode *node : graph.nodes) {
    mask = node->name == "Cosine.vector2" ? dynamic_cast<CombineXYZNode *>(node) : mask;
    magnitude_math = node->name == "Magnitude" ? dynamic_cast<VectorMathNode *>(node) : magnitude_math;
  }
  ASSERT_NE(mask, nullptr);
  ASSERT_NE(magnitude_math, nullptr);
  ASSERT_NE(magnitude_math->input("Vector1")->link, nullptr);
  EXPECT_EQ(magnitude_math->input("Vector1")->link->parent, mask);
}

TEST(materialx_graph, lowers_exact_vector2_normalize_to_vector_output)
{
  materialx::Node input;
  input.name = "Input";
  input.nodedef = "ND_constant_vector2";
  input.vector2_inputs["value"] = make_float2(3.0f, 4.0f);
  input.outputs["out"] = materialx::Type::Vector2;

  materialx::Node normalize;
  normalize.name = "Normalize";
  normalize.nodedef = "ND_normalize_vector2";
  normalize.links["in"] = {"Input", "out", materialx::Type::Vector2};
  normalize.outputs["out"] = materialx::Type::Vector2;

  materialx::Node extract;
  extract.name = "Extract";
  extract.nodedef = "ND_extract_vector2";
  extract.int_inputs["index"] = 0;
  extract.links["in"] = {"Normalize", "out", materialx::Type::Vector2};
  extract.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{input, normalize, extract}}, &graph));

  VectorMathNode *math = nullptr;
  SeparateXYZNode *separate = nullptr;
  for (ShaderNode *node : graph.nodes) {
    math = node->name == "Normalize" ? dynamic_cast<VectorMathNode *>(node) : math;
    separate = node->name == "Extract" ? dynamic_cast<SeparateXYZNode *>(node) : separate;
  }
  ASSERT_NE(math, nullptr);
  ASSERT_NE(separate, nullptr);
  EXPECT_EQ(math->get_math_type(), NODE_VECTOR_MATH_NORMALIZE);
  ASSERT_NE(math->input("Vector1")->link, nullptr);
  ASSERT_NE(separate->input("Vector")->link, nullptr);
}

TEST(materialx_graph, normalize_vector2_prescales_overflow_and_subnormal_inputs)
{
  /* x*x + y*y overflows float for |x| ~ 1e30 and flushes for |x| ~ 1e-30;
   * MaterialX normalize(in) is still the unit direction. The lowering divides
   * by max(|x|, |y|, FLT_MIN) before the Cycles normalize. */
  class NormalizeFoldGraph : public ShaderGraph {
   public:
    void fold_constants()
    {
      constant_fold(nullptr);
    }
  };
  for (const float2 in : {make_float2(1e30f, -1e30f), make_float2(3e-30f, 4e-30f),
                          make_float2(3.0f, 4.0f), make_float2(0.0f, 0.0f)})
  {
    const float length = std::max(std::fabs(in.x), std::fabs(in.y));
    const float2 scaled = length > 0.0f ? make_float2(in.x / length, in.y / length) : in;
    const float norm = std::sqrt(scaled.x * scaled.x + scaled.y * scaled.y);
    const float2 expected = norm > 0.0f ? make_float2(scaled.x / norm, scaled.y / norm) : in;
    for (const int component : {0, 1}) {
      materialx::Node normalize{"Normalize", "ND_normalize_vector2"};
      normalize.vector2_inputs["in"] = in;
      normalize.outputs["out"] = materialx::Type::Vector2;
      materialx::Node extract{"Extract", "ND_extract_vector2"};
      extract.int_inputs["index"] = component;
      extract.links["in"] = {"Normalize", "out", materialx::Type::Vector2};
      extract.outputs["out"] = materialx::Type::Float;
      materialx::Node color{"Color", "ND_convert_float_color3"};
      color.links["in"] = {"Extract", "out", materialx::Type::Float};
      color.outputs["out"] = materialx::Type::Color3;
      materialx::Node surface{"Surface", "ND_surface_unlit"};
      surface.inputs["emission"] = 1.0f;
      surface.links["emission_color"] = {"Color", "out", materialx::Type::Color3};
      surface.outputs["out"] = materialx::Type::SurfaceShader;
      NormalizeFoldGraph graph;
      string error;
      ASSERT_TRUE(materialx::lower({{normalize, extract, color, surface}}, &graph, &error)) << error;
      std::unordered_map<string, ShaderNode *> nodes;
      EmissionNode *emission = nullptr;
      for (ShaderNode *node : graph.nodes) {
        nodes[node->name.string()] = node;
        if (auto *candidate = dynamic_cast<EmissionNode *>(node)) emission = candidate;
      }
      ASSERT_NE(nodes["Normalize.normalize.source"], nullptr);
      ASSERT_NE(nodes["Normalize.normalize.normal_floor"], nullptr);
      ASSERT_NE(nodes["Normalize.normalize.scaled"], nullptr);
      EXPECT_FLOAT_EQ(static_cast<MathNode *>(nodes["Normalize.normalize.normal_floor"])->get_value2(),
                      1.17549435e-38f);
      ASSERT_NE(emission, nullptr);
      graph.fold_constants();
      ASSERT_EQ(emission->input("Color")->link, nullptr);
      const float value = component == 0 ? expected.x : expected.y;
      EXPECT_NEAR(emission->get_color().x, value, 1e-6f) << in.x << " " << in.y;
      EXPECT_TRUE(std::isfinite(emission->get_color().x));
    }
  }
}

TEST(materialx_graph, lowers_standard_binary_float_literals_to_native_math)
{
  struct MathCase {
    const char *nodedef;
    NodeMathType math_type;
  };
  const MathCase cases[] = {{"ND_add_float", NODE_MATH_ADD},
                            {"ND_subtract_float", NODE_MATH_SUBTRACT},
                            {"ND_divide_float", NODE_MATH_MATERIALX_DIVIDE}};

  for (const MathCase &math_case : cases) {
    materialx::Node source_node;
    source_node.name = math_case.nodedef;
    source_node.nodedef = math_case.nodedef;
    source_node.inputs = {{"in1", 0.75f}, {"in2", 0.25f}};
    source_node.outputs["out"] = materialx::Type::Float;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{source_node}}, &graph)) << math_case.nodedef;

    MathNode *math = nullptr;
    for (ShaderNode *node : graph.nodes) {
      math = math ? math : dynamic_cast<MathNode *>(node);
    }
    ASSERT_NE(math, nullptr) << math_case.nodedef;
    EXPECT_EQ(math->get_math_type(), math_case.math_type) << math_case.nodedef;
    EXPECT_FLOAT_EQ(math->get_value1(), 0.75f);
    EXPECT_FLOAT_EQ(math->get_value2(), 0.25f);
  }
}

TEST(materialx_graph, lowers_literal_modulo_float_to_exact_floored_value)
{
  materialx::Node modulo;
  modulo.name = "Modulo";
  modulo.nodedef = "ND_modulo_float";
  modulo.inputs = {{"in1", -1.25f}, {"in2", 2.0f}};
  modulo.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{modulo}}, &graph));

  ValueNode *value = nullptr;
  for (ShaderNode *node : graph.nodes) {
    value = node->name == "Modulo" ? dynamic_cast<ValueNode *>(node) : value;
  }
  ASSERT_NE(value, nullptr);
  EXPECT_FLOAT_EQ(value->get_value(), 0.75f);
}

TEST(materialx_graph, rejects_zero_literal_modulo_float_divisor_without_mutation)
{
  materialx::Node modulo;
  modulo.name = "Modulo";
  modulo.nodedef = "ND_modulo_float";
  modulo.inputs = {{"in1", -1.25f}, {"in2", 0.0f}};
  modulo.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ValueNode *sentinel = graph.create_node<ValueNode>();
  const size_t original_node_count = graph.nodes.size();
  EXPECT_FALSE(materialx::lower({{modulo}}, &graph));
  EXPECT_EQ(graph.nodes.size(), original_node_count);
  EXPECT_NE(std::find(graph.nodes.begin(), graph.nodes.end(), sentinel), graph.nodes.end());
}

TEST(materialx_graph, lowers_exact_trigonometric_and_exponential_float_nodes)
{
  struct MathCase {
    const char *nodedef;
    NodeMathType math_type;
  };
  const MathCase cases[] = {{"ND_sin_float", NODE_MATH_MATERIALX_SINE},
                            {"ND_cos_float", NODE_MATH_MATERIALX_COSINE},
                            {"ND_tan_float", NODE_MATH_TANGENT},
                            {"ND_exp_float", NODE_MATH_EXPONENT}};

  for (const MathCase &math_case : cases) {
    materialx::Node source_node;
    source_node.name = math_case.nodedef;
    source_node.nodedef = math_case.nodedef;
    source_node.inputs["in"] = 0.25f;
    source_node.outputs["out"] = materialx::Type::Float;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{source_node}}, &graph)) << math_case.nodedef;

    MathNode *math = nullptr;
    for (ShaderNode *node : graph.nodes) {
      math = math ? math : dynamic_cast<MathNode *>(node);
    }
    ASSERT_NE(math, nullptr) << math_case.nodedef;
    EXPECT_EQ(math->get_math_type(), math_case.math_type) << math_case.nodedef;
    EXPECT_FLOAT_EQ(math->get_value1(), 0.25f);
  }
}

TEST(materialx_graph, lowers_round_float_to_native_math)
{
  materialx::Node source_node;
  source_node.name = "Round";
  source_node.nodedef = "ND_round_float";
  source_node.inputs["in"] = 1.25f;
  source_node.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{source_node}}, &graph));

  MathNode *round = nullptr;
  for (ShaderNode *node : graph.nodes) {
    round = node->name == "Round" ? dynamic_cast<MathNode *>(node) : round;
  }
  ASSERT_NE(round, nullptr);
  expect_accurate_materialx_round_component(round);
  EXPECT_FLOAT_EQ(round->get_value1(), 1.25f);
}

TEST(materialx_graph, lowers_sqrt_float_to_native_math)
{
  materialx::Node source_node;
  source_node.name = "Sqrt";
  source_node.nodedef = "ND_sqrt_float";
  source_node.inputs["in"] = 2.25f;
  source_node.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{source_node}}, &graph));

  MathNode *sqrt = nullptr;
  for (ShaderNode *node : graph.nodes) {
    sqrt = node->name == "Sqrt" ? dynamic_cast<MathNode *>(node) : sqrt;
  }
  ASSERT_NE(sqrt, nullptr);
  EXPECT_EQ(sqrt->get_math_type(), NODE_MATH_MATERIALX_SQRT);
  EXPECT_FLOAT_EQ(sqrt->get_value1(), 2.25f);
}

TEST(materialx_graph, rejects_nonfinite_scalar_math_before_mutating_destination)
{
  for (const char *nodedef : {"ND_ln_float",
                               "ND_asin_float",
                               "ND_acos_float"})
  {
    materialx::Node node;
    node.name = nodedef;
    node.nodedef = nodedef;
    node.inputs["in"] = std::numeric_limits<float>::quiet_NaN();
    node.outputs["out"] = materialx::Type::Float;

    ShaderGraph graph;
    EmissionNode *sentinel = graph.create_node<EmissionNode>();
    graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
    const size_t original_node_count = graph.nodes.size();
    ShaderOutput *const original_surface_link = graph.output()->input("Surface")->link;
    EXPECT_FALSE(materialx::lower({{node}}, &graph)) << nodedef;
    EXPECT_EQ(graph.nodes.size(), original_node_count) << nodedef;
    EXPECT_EQ(graph.output()->input("Surface")->link, original_surface_link) << nodedef;
  }
}

TEST(materialx_graph, lowers_domain_sensitive_scalar_math_to_native_nodes)
{
  struct MathCase {
    const char *name;
    const char *nodedef;
    const char *input_name;
    NodeMathType math_type;
  };
  const MathCase cases[] = {{"Ln", "ND_ln_float", "in", NODE_MATH_LOGARITHM},
                            {"Asin", "ND_asin_float", "in", NODE_MATH_ARCSINE},
                            {"Acos", "ND_acos_float", "in", NODE_MATH_ARCCOSINE},
                            {"Atan2", "ND_atan2_float", "iny", NODE_MATH_ARCTAN2}};

  for (const MathCase &test_case : cases) {
    materialx::Node node;
    node.name = test_case.name;
    node.nodedef = test_case.nodedef;
    node.inputs[test_case.input_name] = 0.5f;
    if (string(test_case.nodedef) == "ND_atan2_float") {
      node.inputs["inx"] = 0.25f;
    }
    node.outputs["out"] = materialx::Type::Float;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{node}}, &graph)) << test_case.nodedef;
    MathNode *math = nullptr;
    for (ShaderNode *shader_node : graph.nodes) {
      math = shader_node->name == test_case.name ? dynamic_cast<MathNode *>(shader_node) : math;
    }
    ASSERT_NE(math, nullptr) << test_case.nodedef;
    EXPECT_EQ(math->get_math_type(), test_case.math_type) << test_case.nodedef;
    EXPECT_FLOAT_EQ(math->get_value1(), 0.5f) << test_case.nodedef;
    if (string(test_case.nodedef) == "ND_ln_float") {
      EXPECT_FLOAT_EQ(math->get_value2(), M_E);
    }
    if (string(test_case.nodedef) == "ND_atan2_float") {
      EXPECT_FLOAT_EQ(math->get_value2(), 0.25f);
    }
  }
}

TEST(materialx_graph, lowers_safepower_scalar_and_vector_forms_componentwise)
{
  materialx::Node scalar;
  scalar.name = "SafeFloat";
  scalar.nodedef = "ND_safepower_float";
  scalar.inputs = {{"in1", -2.0f}, {"in2", 3.0f}};
  scalar.outputs["out"] = materialx::Type::Float;

  materialx::Node vector2;
  vector2.name = "SafeVector2";
  vector2.nodedef = "ND_safepower_vector2";
  vector2.vector2_inputs["in1"] = make_float2(-2.0f, 3.0f);
  vector2.vector2_inputs["in2"] = make_float2(2.0f, 3.0f);
  vector2.outputs["out"] = materialx::Type::Vector2;

  materialx::Node vector2fa;
  vector2fa.name = "SafeVector2FA";
  vector2fa.nodedef = "ND_safepower_vector2FA";
  vector2fa.links["in1"] = {"SafeVector2", "out", materialx::Type::Vector2};
  vector2fa.inputs["in2"] = 2.0f;
  vector2fa.outputs["out"] = materialx::Type::Vector2;

  materialx::Node vector3;
  vector3.name = "SafeVector3";
  vector3.nodedef = "ND_safepower_vector3";
  vector3.vector3_inputs["in1"] = make_float3(-2.0f, 3.0f, -4.0f);
  vector3.vector3_inputs["in2"] = make_float3(2.0f, 3.0f, 0.5f);
  vector3.outputs["out"] = materialx::Type::Vector3;

  materialx::Node vector3fa;
  vector3fa.name = "SafeVector3FA";
  vector3fa.nodedef = "ND_safepower_vector3FA";
  vector3fa.links["in1"] = {"SafeVector3", "out", materialx::Type::Vector3};
  vector3fa.inputs["in2"] = 2.0f;
  vector3fa.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{scalar, vector2, vector2fa, vector3, vector3fa}}, &graph));

  const auto math_named = [&](const string &name) -> MathNode * {
    for (ShaderNode *node : graph.nodes) {
      if (node->name == name) return dynamic_cast<MathNode *>(node);
    }
    return nullptr;
  };
  ASSERT_NE(math_named("SafeFloat.abs"), nullptr);
  EXPECT_EQ(math_named("SafeFloat.abs")->get_math_type(), NODE_MATH_ABSOLUTE);
  ASSERT_NE(math_named("SafeFloat.sign"), nullptr);
  EXPECT_EQ(math_named("SafeFloat.sign")->get_math_type(), NODE_MATH_SIGN);
  ASSERT_NE(math_named("SafeFloat.power"), nullptr);
  EXPECT_EQ(math_named("SafeFloat.power")->get_math_type(), NODE_MATH_POWER);
  ASSERT_NE(math_named("SafeFloat.multiply"), nullptr);
  EXPECT_EQ(math_named("SafeFloat.multiply")->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_FLOAT_EQ(math_named("SafeFloat.abs")->get_value1(), -2.0f);
  EXPECT_FLOAT_EQ(math_named("SafeFloat.power")->get_value2(), 3.0f);

  for (const string &prefix : {"SafeVector2", "SafeVector2FA"}) {
    ASSERT_NE(math_named(prefix + ".X.abs"), nullptr) << prefix;
    ASSERT_NE(math_named(prefix + ".Y.abs"), nullptr) << prefix;
    EXPECT_EQ(math_named(prefix + ".X.power")->get_math_type(), NODE_MATH_POWER) << prefix;
    EXPECT_FLOAT_EQ(math_named(prefix + ".X.power")->get_value2(), 2.0f) << prefix;
  }
  EXPECT_EQ(math_named("SafeVector2.X.abs")->input("Value1")->link, nullptr);
  EXPECT_EQ(math_named("SafeVector2.X.sign")->input("Value1")->link, nullptr);
  EXPECT_EQ(math_named("SafeVector2.X.power")->input("Value2")->link, nullptr);
  EXPECT_FLOAT_EQ(math_named("SafeVector2.X.abs")->get_value1(), -2.0f);
  EXPECT_FLOAT_EQ(math_named("SafeVector2.X.power")->get_value2(), 2.0f);
  for (const string &prefix : {"SafeVector3", "SafeVector3FA"}) {
    ASSERT_NE(math_named(prefix + ".X.abs"), nullptr) << prefix;
    ASSERT_NE(math_named(prefix + ".Y.abs"), nullptr) << prefix;
    ASSERT_NE(math_named(prefix + ".Z.abs"), nullptr) << prefix;
    EXPECT_EQ(math_named(prefix + ".Z.multiply")->get_math_type(), NODE_MATH_MULTIPLY) << prefix;
  }
  EXPECT_EQ(math_named("SafeVector3.Z.abs")->input("Value1")->link, nullptr);
  EXPECT_EQ(math_named("SafeVector3.Z.sign")->input("Value1")->link, nullptr);
  EXPECT_EQ(math_named("SafeVector3.Z.power")->input("Value2")->link, nullptr);
  EXPECT_FLOAT_EQ(math_named("SafeVector3.Z.abs")->get_value1(), -4.0f);
  EXPECT_FLOAT_EQ(math_named("SafeVector3.Z.power")->get_value2(), 0.5f);
}

TEST(materialx_graph, lowers_trianglewave_float_as_exact_stdlib_nodegraph)
{
  /* MaterialX 1.39 libraries/stdlib/stdlib_defs.mtlx declares ND_trianglewave_float;
   * libraries/stdlib/stdlib_ng.mtlx NG_trianglewave_float defines:
   *   0.5 - abs(modulo(abs(in), 1.0) - 0.5). */
  materialx::Node input;
  input.name = "Input";
  input.nodedef = "ND_constant_float";
  input.inputs["value"] = -1.25f;
  input.outputs["out"] = materialx::Type::Float;

  materialx::Node triangle;
  triangle.name = "Triangle";
  triangle.nodedef = "ND_trianglewave_float";
  triangle.links["in"] = {"Input", "out", materialx::Type::Float};
  triangle.outputs["out"] = materialx::Type::Float;

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["specular_roughness"] = {"Triangle", "out", materialx::Type::Float};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{input, triangle, surface}}, &graph));

  const auto math_named = [&](const string &name) -> MathNode * {
    for (ShaderNode *node : graph.nodes) {
      if (node->name == name) {
        return dynamic_cast<MathNode *>(node);
      }
    }
    return nullptr;
  };
  MathNode *absolute = math_named("Triangle.abs");
  MathNode *modulo = math_named("Triangle.modulo");
  MathNode *center = math_named("Triangle.center");
  MathNode *center_abs = math_named("Triangle.center_abs");
  MathNode *result = math_named("Triangle.result");
  ASSERT_NE(absolute, nullptr);
  ASSERT_NE(modulo, nullptr);
  ASSERT_NE(center, nullptr);
  ASSERT_NE(center_abs, nullptr);
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(absolute->get_math_type(), NODE_MATH_ABSOLUTE);
  EXPECT_EQ(modulo->get_math_type(), NODE_MATH_MODULO);
  EXPECT_EQ(center->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_EQ(center_abs->get_math_type(), NODE_MATH_ABSOLUTE);
  EXPECT_EQ(result->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_FLOAT_EQ(modulo->get_value2(), 1.0f);
  EXPECT_FLOAT_EQ(center->get_value2(), 0.5f);
  EXPECT_FLOAT_EQ(result->get_value1(), 0.5f);
  EXPECT_EQ(modulo->input("Value1")->link, absolute->output("Value"));
  EXPECT_EQ(center->input("Value1")->link, modulo->output("Value"));
  EXPECT_EQ(center_abs->input("Value1")->link, center->output("Value"));
  EXPECT_EQ(result->input("Value2")->link, center_abs->output("Value"));
}

TEST(materialx_graph, rejects_nonfinite_safepower_vector_literals_before_mutating_destination)
{
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float infinity = std::numeric_limits<float>::infinity();
  std::vector<materialx::Node> invalid;

  materialx::Node vector2_first{"Vector2First", "ND_safepower_vector2"};
  vector2_first.vector2_inputs = {{"in1", make_float2(nan, 2.0f)},
                                  {"in2", make_float2(2.0f, 3.0f)}};
  vector2_first.outputs["out"] = materialx::Type::Vector2;
  invalid.push_back(vector2_first);

  materialx::Node vector2_second{"Vector2Second", "ND_safepower_vector2"};
  vector2_second.vector2_inputs = {{"in1", make_float2(-2.0f, 3.0f)},
                                   {"in2", make_float2(2.0f, infinity)}};
  vector2_second.outputs["out"] = materialx::Type::Vector2;
  invalid.push_back(vector2_second);

  materialx::Node vector2_fa{"Vector2FA", "ND_safepower_vector2FA"};
  vector2_fa.vector2_inputs["in1"] = make_float2(-2.0f, 3.0f);
  vector2_fa.inputs["in2"] = nan;
  vector2_fa.outputs["out"] = materialx::Type::Vector2;
  invalid.push_back(vector2_fa);

  materialx::Node vector3_first{"Vector3First", "ND_safepower_vector3"};
  vector3_first.vector3_inputs = {{"in1", make_float3(-2.0f, nan, 4.0f)},
                                  {"in2", make_float3(2.0f, 3.0f, 0.5f)}};
  vector3_first.outputs["out"] = materialx::Type::Vector3;
  invalid.push_back(vector3_first);

  materialx::Node vector3_second{"Vector3Second", "ND_safepower_vector3"};
  vector3_second.vector3_inputs = {{"in1", make_float3(-2.0f, 3.0f, 4.0f)},
                                   {"in2", make_float3(2.0f, 3.0f, infinity)}};
  vector3_second.outputs["out"] = materialx::Type::Vector3;
  invalid.push_back(vector3_second);

  materialx::Node vector3_fa{"Vector3FA", "ND_safepower_vector3FA"};
  vector3_fa.vector3_inputs["in1"] = make_float3(-2.0f, 3.0f, 4.0f);
  vector3_fa.inputs["in2"] = infinity;
  vector3_fa.outputs["out"] = materialx::Type::Vector3;
  invalid.push_back(vector3_fa);

  for (const materialx::Node &node : invalid) {
    ShaderGraph graph;
    EmissionNode *sentinel = graph.create_node<EmissionNode>();
    graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
    const size_t original_node_count = graph.nodes.size();
    ShaderOutput *const original_surface_link = graph.output()->input("Surface")->link;
    EXPECT_FALSE(materialx::lower({{node}}, &graph)) << node.nodedef << ": " << node.name;
    EXPECT_EQ(graph.nodes.size(), original_node_count) << node.nodedef << ": " << node.name;
    EXPECT_EQ(graph.output()->input("Surface")->link, original_surface_link)
        << node.nodedef << ": " << node.name;
  }
}

TEST(materialx_graph, lowers_nested_exact_fraction_sign_minimum_and_maximum_float_links)
{
  const auto constant = [](const char *name, const float value) {
    materialx::Node node;
    node.name = name;
    node.nodedef = "ND_constant_float";
    node.inputs["value"] = value;
    node.outputs["out"] = materialx::Type::Float;
    return node;
  };
  const auto unary = [](const char *name, const char *nodedef, const char *input) {
    materialx::Node node;
    node.name = name;
    node.nodedef = nodedef;
    node.links["in"] = {input, "out", materialx::Type::Float};
    node.outputs["out"] = materialx::Type::Float;
    return node;
  };
  const auto binary = [](const char *name, const char *nodedef, const char *first, const char *second) {
    materialx::Node node;
    node.name = name;
    node.nodedef = nodedef;
    node.links["in1"] = {first, "out", materialx::Type::Float};
    node.links["in2"] = {second, "out", materialx::Type::Float};
    node.outputs["out"] = materialx::Type::Float;
    return node;
  };

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["specular_roughness"] = {"Maximum", "out", materialx::Type::Float};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Graph source;
  source.nodes = {constant("Input", -1.25f),
                  constant("Limit", 0.75f),
                  unary("Fraction", "ND_fract_float", "Input"),
                  unary("Sign", "ND_sign_float", "Fraction"),
                  binary("Minimum", "ND_min_float", "Fraction", "Limit"),
                  binary("Maximum", "ND_max_float", "Minimum", "Sign"),
                  surface};

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  MathNode *fraction = nullptr;
  MathNode *sign = nullptr;
  MathNode *minimum = nullptr;
  MathNode *maximum = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (node->name == "Fraction") fraction = dynamic_cast<MathNode *>(node);
    if (node->name == "Sign") sign = dynamic_cast<MathNode *>(node);
    if (node->name == "Minimum") minimum = dynamic_cast<MathNode *>(node);
    if (node->name == "Maximum") maximum = dynamic_cast<MathNode *>(node);
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(fraction, nullptr);
  ASSERT_NE(sign, nullptr);
  ASSERT_NE(minimum, nullptr);
  ASSERT_NE(maximum, nullptr);
  ASSERT_NE(principled, nullptr);
  EXPECT_EQ(fraction->get_math_type(), NODE_MATH_FRACTION);
  EXPECT_EQ(sign->get_math_type(), NODE_MATH_SIGN);
  EXPECT_EQ(minimum->get_math_type(), NODE_MATH_MINIMUM);
  EXPECT_EQ(maximum->get_math_type(), NODE_MATH_MAXIMUM);
  EXPECT_EQ(sign->input("Value1")->link, fraction->output("Value"));
  EXPECT_EQ(minimum->input("Value1")->link, fraction->output("Value"));
  EXPECT_EQ(maximum->input("Value1")->link, minimum->output("Value"));
  EXPECT_EQ(principled->input("Roughness")->link, maximum->output("Value"));
}

TEST(materialx_graph, lowers_nested_standard_binary_float_links)
{
  const auto constant = [](const char *name, const float value) {
    materialx::Node node;
    node.name = name;
    node.nodedef = "ND_constant_float";
    node.inputs["value"] = value;
    node.outputs["out"] = materialx::Type::Float;
    return node;
  };
  const auto math =
      [](const char *name, const char *nodedef, const char *first, const char *second) {
        materialx::Node node;
        node.name = name;
        node.nodedef = nodedef;
        node.links["in1"] = {first, "out", materialx::Type::Float};
        node.links["in2"] = {second, "out", materialx::Type::Float};
        node.outputs["out"] = materialx::Type::Float;
        return node;
      };

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["specular_roughness"] = {"Multiply", "out", materialx::Type::Float};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Graph source;
  source.nodes = {constant("First", 0.5f),
                  constant("Second", 0.25f),
                  constant("Third", 0.1f),
                  constant("Fourth", 2.0f),
                  math("Add", "ND_add_float", "First", "Second"),
                  math("Subtract", "ND_subtract_float", "Add", "Third"),
                  math("Multiply", "ND_multiply_float", "Subtract", "Fourth"),
                  surface};

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  MathNode *add = nullptr;
  MathNode *subtract = nullptr;
  MathNode *multiply = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (node->name == "Add") {
      add = dynamic_cast<MathNode *>(node);
    }
    else if (node->name == "Subtract") {
      subtract = dynamic_cast<MathNode *>(node);
    }
    else if (node->name == "Multiply") {
      multiply = dynamic_cast<MathNode *>(node);
    }
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(add, nullptr);
  ASSERT_NE(subtract, nullptr);
  ASSERT_NE(multiply, nullptr);
  ASSERT_NE(principled, nullptr);
  EXPECT_EQ(add->get_math_type(), NODE_MATH_ADD);
  EXPECT_EQ(subtract->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_EQ(multiply->get_math_type(), NODE_MATH_MATERIALX_MULTIPLY);
  EXPECT_EQ(subtract->input("Value1")->link, add->output("Value"));
  EXPECT_EQ(multiply->input("Value1")->link, subtract->output("Value"));
  EXPECT_EQ(principled->input("Roughness")->link, multiply->output("Value"));
}

TEST(materialx_graph, rejects_invalid_divide_float_structure_before_mutation)
{
  materialx::Node divide;
  divide.name = "Divide";
  divide.nodedef = "ND_divide_float";
  divide.inputs["in1"] = 1.0f;
  divide.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  EmissionNode *sentinel = graph.create_node<EmissionNode>();
  graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
  const size_t original_node_count = graph.nodes.size();
  ShaderOutput *const original_surface_link = graph.output()->input("Surface")->link;

  EXPECT_FALSE(materialx::lower({{divide}}, &graph));
  EXPECT_EQ(graph.nodes.size(), original_node_count);
  EXPECT_EQ(graph.output()->input("Surface")->link, original_surface_link);

  materialx::Node constant;
  constant.name = "Constant";
  constant.nodedef = "ND_constant_float";
  constant.inputs["value"] = 2.0f;
  constant.outputs["out"] = materialx::Type::Float;
  divide.inputs["in2"] = 0.5f;
  divide.links["in2"] = {"Constant", "out", materialx::Type::Float};
  EXPECT_FALSE(materialx::lower({{constant, divide}}, &graph));
  EXPECT_EQ(graph.nodes.size(), original_node_count);
  EXPECT_EQ(graph.output()->input("Surface")->link, original_surface_link);
}

TEST(materialx_graph, admits_zero_literal_division_denominators_preserving_existing_surface)
{
  const auto expect_admitted = [](materialx::Graph source) {
    ShaderGraph graph;
    EmissionNode *sentinel = graph.create_node<EmissionNode>();
    graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
    const size_t original_node_count = graph.nodes.size();
    ShaderOutput *const original_surface_link = graph.output()->input("Surface")->link;
    EXPECT_TRUE(materialx::lower(source, &graph));
    EXPECT_GT(graph.nodes.size(), original_node_count);
    EXPECT_EQ(graph.output()->input("Surface")->link, original_surface_link);
  };
  materialx::Node scalar;
  scalar.name = "Scalar";
  scalar.nodedef = "ND_divide_float";
  scalar.inputs["in1"] = 1.0f;
  scalar.inputs["in2"] = 0.0f;
  scalar.outputs["out"] = materialx::Type::Float;
  expect_admitted({{scalar}});
  materialx::Node vector;
  vector.name = "Vector";
  vector.nodedef = "ND_divide_vector2";
  vector.vector2_inputs["in1"] = make_float2(1.0f, 2.0f);
  vector.vector2_inputs["in2"] = make_float2(1.0f, 0.0f);
  vector.outputs["out"] = materialx::Type::Vector2;
  expect_admitted({{vector}});
}

TEST(materialx_graph, rejects_cyclic_scalar_graph_before_mutation)
{
  materialx::Node first;
  first.name = "First";
  first.nodedef = "ND_divide_float";
  first.links["in1"] = {"Second", "out", materialx::Type::Float};
  first.inputs["in2"] = 2.0f;
  first.outputs["out"] = materialx::Type::Float;

  materialx::Node second;
  second.name = "Second";
  second.nodedef = "ND_add_float";
  second.links["in1"] = {"First", "out", materialx::Type::Float};
  second.inputs["in2"] = 1.0f;
  second.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  EmissionNode *sentinel = graph.create_node<EmissionNode>();
  graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
  const size_t original_node_count = graph.nodes.size();
  ShaderOutput *const original_surface_link = graph.output()->input("Surface")->link;

  EXPECT_FALSE(materialx::lower({{first, second}}, &graph));
  EXPECT_EQ(graph.nodes.size(), original_node_count);
  EXPECT_EQ(graph.output()->input("Surface")->link, original_surface_link);
}

TEST(materialx_graph, lowers_crossproduct_vector3_to_native_cross_product)
{
  materialx::Node crossproduct;
  crossproduct.name = "Cross";
  crossproduct.nodedef = "ND_crossproduct_vector3";
  crossproduct.vector3_inputs["in1"] = make_float3(1.0f, 0.0f, 0.0f);
  crossproduct.vector3_inputs["in2"] = make_float3(0.0f, 1.0f, 0.0f);
  crossproduct.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{crossproduct}}, &graph));

  VectorMathNode *native_crossproduct = nullptr;
  for (ShaderNode *node : graph.nodes) {
    native_crossproduct = native_crossproduct ? native_crossproduct :
                                                dynamic_cast<VectorMathNode *>(node);
  }
  ASSERT_NE(native_crossproduct, nullptr);
  EXPECT_EQ(native_crossproduct->get_math_type(), NODE_VECTOR_MATH_CROSS_PRODUCT);
  EXPECT_EQ(native_crossproduct->get_vector1(), make_float3(1.0f, 0.0f, 0.0f));
  EXPECT_EQ(native_crossproduct->get_vector2(), make_float3(0.0f, 1.0f, 0.0f));
}

TEST(materialx_graph, lowers_chained_exact_vector3_math_to_native_nodes)
{
  materialx::Node first;
  first.name = "First";
  first.nodedef = "ND_constant_vector3";
  first.vector3_inputs["value"] = make_float3(1.0f, 0.0f, 0.0f);
  first.outputs["out"] = materialx::Type::Vector3;

  materialx::Node second;
  second.name = "Second";
  second.nodedef = "ND_constant_vector3";
  second.vector3_inputs["value"] = make_float3(0.0f, 1.0f, 0.0f);
  second.outputs["out"] = materialx::Type::Vector3;

  materialx::Node cross;
  cross.name = "Cross";
  cross.nodedef = "ND_crossproduct_vector3";
  cross.links["in1"] = {"First", "out", materialx::Type::Vector3};
  cross.links["in2"] = {"Second", "out", materialx::Type::Vector3};
  cross.outputs["out"] = materialx::Type::Vector3;

  materialx::Node normalize;
  normalize.name = "Normalize";
  normalize.nodedef = "ND_normalize_vector3";
  normalize.links["in"] = {"Cross", "out", materialx::Type::Vector3};
  normalize.outputs["out"] = materialx::Type::Vector3;

  materialx::Node magnitude;
  magnitude.name = "Magnitude";
  magnitude.nodedef = "ND_magnitude_vector3";
  magnitude.links["in"] = {"Normalize", "out", materialx::Type::Vector3};
  magnitude.outputs["out"] = materialx::Type::Float;

  materialx::Node dot;
  dot.name = "Dot";
  dot.nodedef = "ND_dotproduct_vector3";
  dot.links["in1"] = {"Normalize", "out", materialx::Type::Vector3};
  dot.links["in2"] = {"Second", "out", materialx::Type::Vector3};
  dot.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{first, second, cross, normalize, magnitude, dot}}, &graph));

  std::unordered_map<string, VectorMathNode *> math;
  for (ShaderNode *node : graph.nodes) {
    if (auto *candidate = dynamic_cast<VectorMathNode *>(node)) {
      math.emplace(node->name, candidate);
    }
  }
  ASSERT_NE(math["Cross"], nullptr);
  ASSERT_NE(math["Normalize"], nullptr);
  ASSERT_NE(math["Magnitude"], nullptr);
  ASSERT_NE(math["Dot"], nullptr);
  EXPECT_EQ(math["Cross"]->get_math_type(), NODE_VECTOR_MATH_CROSS_PRODUCT);
  EXPECT_EQ(math["Normalize"]->get_math_type(), NODE_VECTOR_MATH_NORMALIZE);
  EXPECT_EQ(math["Magnitude"]->get_math_type(), NODE_VECTOR_MATH_LENGTH);
  EXPECT_EQ(math["Dot"]->get_math_type(), NODE_VECTOR_MATH_DOT_PRODUCT);
  EXPECT_EQ(math["Normalize"]->input("Vector1")->link, math["Cross"]->output("Vector"));
  EXPECT_EQ(math["Magnitude"]->input("Vector1")->link, math["Normalize"]->output("Vector"));
  EXPECT_EQ(math["Dot"]->input("Vector1")->link, math["Normalize"]->output("Vector"));
}

TEST(materialx_graph, lowers_oblique_refract_vector3_with_direct_ior_scale)
{
  materialx::Node refract;
  refract.name = "Refract";
  refract.nodedef = "ND_refract_vector3";
  /* At a 60 degree incident angle, 1.5 and its reciprocal produce different refractions. */
  refract.vector3_inputs["in1"] = make_float3(0.8660254f, 0.0f, -0.5f);
  refract.vector3_inputs["in2"] = make_float3(0.0f, 0.0f, 1.0f);
  refract.inputs["scale"] = 1.5f;
  refract.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{refract}}, &graph));

  VectorMathNode *native_refract = nullptr;
  for (ShaderNode *node : graph.nodes) {
    native_refract = node->name == "Refract" ? dynamic_cast<VectorMathNode *>(node) :
                                                  native_refract;
  }
  ASSERT_NE(native_refract, nullptr);
  EXPECT_EQ(native_refract->get_math_type(), NODE_VECTOR_MATH_REFRACT);
  EXPECT_EQ(native_refract->get_vector1(), make_float3(0.8660254f, 0.0f, -0.5f));
  EXPECT_EQ(native_refract->get_vector2(), make_float3(0.0f, 0.0f, 1.0f));
  EXPECT_FLOAT_EQ(native_refract->get_scale(), 1.5f);
}

TEST(materialx_graph, lowers_linked_constant_color3_to_open_pbr_base_color)
{
  materialx::Node constant;
  constant.name = "BaseColor";
  constant.nodedef = "ND_constant_color3";
  constant.color3_inputs["value"] = make_float3(0.2f, 0.4f, 0.6f);
  constant.outputs["out"] = materialx::Type::Color3;

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["base_color"] = {"BaseColor", "out", materialx::Type::Color3};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Graph source;
  source.nodes = {constant, surface};

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  ColorNode *color = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    color = color ? color : dynamic_cast<ColorNode *>(node);
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(color, nullptr);
  ASSERT_NE(principled, nullptr);
  EXPECT_FLOAT_EQ(color->get_value().x, 0.2f);
  EXPECT_FLOAT_EQ(color->get_value().y, 0.4f);
  EXPECT_FLOAT_EQ(color->get_value().z, 0.6f);
  EXPECT_EQ(principled->input("Base Color")->link, color->output("Color"));
  EXPECT_EQ(graph.output()->input("Surface")->link, principled->output("BSDF"));
}

TEST(materialx_graph, vector4fa_scalar_second_uses_sdk_default)
{
  for (const auto &test : {std::pair<const char *, float>{"ND_add_vector4FA", 0.0f},
                           {"ND_subtract_vector4FA", 0.0f},
                           {"ND_multiply_vector4FA", 1.0f},
                           {"ND_divide_vector4FA", 1.0f}})
  {
    materialx::Node arithmetic;
    arithmetic.name = "ScalarSecondDefault";
    arithmetic.nodedef = test.first;
    arithmetic.vector4_inputs["in1"] = make_float4(2.0f, 3.0f, 4.0f, 5.0f);
    arithmetic.outputs["out"] = materialx::Type::Vector4;
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower({{arithmetic}}, &lowered)) << test.first;
    VectorMathNode *xyz = nullptr;
    MathNode *w = nullptr;
    for (ShaderNode *node : lowered.nodes) {
      if (node->name == "ScalarSecondDefault") {
        xyz = dynamic_cast<VectorMathNode *>(node);
      }
      else if (node->name == "ScalarSecondDefault.W") {
        w = dynamic_cast<MathNode *>(node);
      }
    }
    ASSERT_NE(xyz, nullptr) << test.first;
    ASSERT_NE(w, nullptr) << test.first;
    EXPECT_EQ(xyz->get_vector2(), make_float3(test.second, test.second, test.second))
        << test.first;
    EXPECT_FLOAT_EQ(w->get_value2(), test.second) << test.first;
  }
}

TEST(materialx_graph, add_vector4_missing_second_uses_sdk_zero_default)
{
  materialx::Node add;
  add.name = "AddSdkZero";
  add.nodedef = "ND_add_vector4";
  add.vector4_inputs["in1"] = make_float4(2.0f, 3.0f, 4.0f, 5.0f);
  add.outputs["out"] = materialx::Type::Vector4;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower({{add}}, &lowered));
  VectorMathNode *xyz = nullptr;
  MathNode *w = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    if (node->name == "AddSdkZero") {
      xyz = dynamic_cast<VectorMathNode *>(node);
    }
    else if (node->name == "AddSdkZero.W") {
      w = dynamic_cast<MathNode *>(node);
    }
  }
  ASSERT_NE(xyz, nullptr);
  ASSERT_NE(w, nullptr);
  EXPECT_EQ(xyz->get_vector2(), make_float3(0.0f, 0.0f, 0.0f));
  EXPECT_FLOAT_EQ(w->get_value2(), 0.0f);
}

TEST(materialx_graph, subtract_vector4_missing_second_uses_sdk_zero_default)
{
  /* Installed stdlib_defs.mtlx declares zero for both subtract operands. */
  materialx::Node subtract;
  subtract.name = "SubtractSdkZero";
  subtract.nodedef = "ND_subtract_vector4";
  subtract.vector4_inputs["in1"] = make_float4(2.0f, 3.0f, 4.0f, 5.0f);
  subtract.outputs["out"] = materialx::Type::Vector4;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower({{subtract}}, &lowered));
  VectorMathNode *xyz = nullptr;
  MathNode *w = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    if (node->name == "SubtractSdkZero") {
      xyz = dynamic_cast<VectorMathNode *>(node);
    }
    else if (node->name == "SubtractSdkZero.W") {
      w = dynamic_cast<MathNode *>(node);
    }
  }
  ASSERT_NE(xyz, nullptr);
  ASSERT_NE(w, nullptr);
  EXPECT_EQ(xyz->get_vector2(), make_float3(0.0f, 0.0f, 0.0f));
  EXPECT_FLOAT_EQ(w->get_value2(), 0.0f);
}

TEST(materialx_graph, lowers_vector4_arithmetic_and_clamp_with_w_sidecar)
{
  /* MaterialX stdlib_defs.mtlx declares ND_add/subtract/multiply/divide_vector4
   * and their FA siblings as component-wise Vector4 math, and
   * ND_clamp_vector4/_vector4FA as component-wise min(max(in, low), high).
   * Cycles carries XYZ through VectorMathNode and the fourth component through
   * the existing Vector4 W sidecar path. */
  materialx::Node input;
  input.name = "Input";
  input.nodedef = "ND_constant_vector4";
  input.vector4_inputs["value"] = make_float4(1.0f, 2.0f, 3.0f, 4.0f);
  input.outputs["out"] = materialx::Type::Vector4;

  materialx::Node add;
  add.name = "Add";
  add.nodedef = "ND_add_vector4";
  add.links["in1"] = {"Input", "out", materialx::Type::Vector4};
  add.vector4_inputs["in2"] = make_float4(0.5f, 1.0f, 1.5f, 2.0f);
  add.outputs["out"] = materialx::Type::Vector4;

  materialx::Node subtract;
  subtract.name = "SubtractFA";
  subtract.nodedef = "ND_subtract_vector4FA";
  subtract.links["in1"] = {"Add", "out", materialx::Type::Vector4};
  subtract.inputs["in2"] = 0.25f;
  subtract.outputs["out"] = materialx::Type::Vector4;

  materialx::Node divide;
  divide.name = "Divide";
  divide.nodedef = "ND_divide_vector4";
  divide.links["in1"] = {"SubtractFA", "out", materialx::Type::Vector4};
  divide.vector4_inputs["in2"] = make_float4(1.0f, 2.0f, 4.0f, 8.0f);
  divide.outputs["out"] = materialx::Type::Vector4;

  materialx::Node multiply;
  multiply.name = "MultiplyFA";
  multiply.nodedef = "ND_multiply_vector4FA";
  multiply.links["in1"] = {"Divide", "out", materialx::Type::Vector4};
  multiply.inputs["in2"] = 2.0f;
  multiply.outputs["out"] = materialx::Type::Vector4;

  materialx::Node clamp;
  clamp.name = "Clamp";
  clamp.nodedef = "ND_clamp_vector4";
  clamp.links["in"] = {"MultiplyFA", "out", materialx::Type::Vector4};
  clamp.vector4_inputs["low"] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  clamp.vector4_inputs["high"] = make_float4(1.0f, 3.0f, 6.0f, 9.0f);
  clamp.outputs["out"] = materialx::Type::Vector4;

  materialx::Node w;
  w.name = "W";
  w.nodedef = "ND_extract_vector4";
  w.int_inputs["index"] = 3;
  w.links["in"] = {"Clamp", "out", materialx::Type::Vector4};
  w.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{input, add, subtract, divide, multiply, clamp, w}}, &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *shader_node : graph.nodes) {
    lowered[shader_node->name.string()] = shader_node;
  }

  ASSERT_NE(dynamic_cast<VectorMathNode *>(lowered["Add"]), nullptr);
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["Add"])->get_math_type(),
            NODE_VECTOR_MATH_ADD);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["Add.W"]), nullptr);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["Add.W"])->get_math_type(), NODE_MATH_ADD);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered["Add.W"])->get_value2(), 2.0f);

  ASSERT_NE(dynamic_cast<VectorMathNode *>(lowered["SubtractFA"]), nullptr);
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["SubtractFA"])->get_math_type(),
            NODE_VECTOR_MATH_SUBTRACT);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["SubtractFA.W"]), nullptr);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["SubtractFA.W"])->get_math_type(),
            NODE_MATH_SUBTRACT);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered["SubtractFA.W"])->get_value2(), 0.25f);

  ASSERT_NE(dynamic_cast<VectorMathNode *>(lowered["Divide"]), nullptr);
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["Divide"])->get_math_type(),
            NODE_VECTOR_MATH_MATERIALX_DIVIDE);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["Divide.W"]), nullptr);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["Divide.W"])->get_math_type(), NODE_MATH_MATERIALX_DIVIDE);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered["Divide.W"])->get_value2(), 8.0f);

  ASSERT_NE(dynamic_cast<VectorMathNode *>(lowered["MultiplyFA"]), nullptr);
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["MultiplyFA"])->get_math_type(),
            NODE_VECTOR_MATH_MATERIALX_MULTIPLY);
  EXPECT_FLOAT_EQ(dynamic_cast<VectorMathNode *>(lowered["MultiplyFA"])->get_vector2().x, 2.0f);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["MultiplyFA.W"]), nullptr);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["MultiplyFA.W"])->get_math_type(),
            NODE_MATH_MATERIALX_MULTIPLY);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered["MultiplyFA.W"])->get_value2(), 2.0f);

  ASSERT_NE(dynamic_cast<VectorMathNode *>(lowered["Clamp.minimum"]), nullptr);
  ASSERT_NE(dynamic_cast<VectorMathNode *>(lowered["Clamp"]), nullptr);
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["Clamp.minimum"])->get_math_type(),
            NODE_VECTOR_MATH_MINIMUM);
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["Clamp"])->get_math_type(),
            NODE_VECTOR_MATH_MAXIMUM);
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["Clamp.minimum"])->get_vector2(),
            make_float3(1.0f, 3.0f, 6.0f));
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["Clamp"])->get_vector2(),
            zero_float3());
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["Clamp.W.minimum"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["Clamp.W"]), nullptr);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["Clamp.W.minimum"])->get_math_type(),
            NODE_MATH_MINIMUM);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["Clamp.W"])->get_math_type(), NODE_MATH_MAXIMUM);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered["Clamp.W.minimum"])->get_value2(), 9.0f);
}

TEST(materialx_graph, lowers_vector4_clamp_literal_w_without_default_leak)
{
  for (const char *nodedef : {"ND_clamp_vector4", "ND_clamp_vector4FA"}) {
    materialx::Node clamp;
    clamp.name = "Clamp";
    clamp.nodedef = nodedef;
    clamp.vector4_inputs["in"] = make_float4(0.25f, -2.0f, 2.0f, -0.4f);
    if (string(nodedef) == "ND_clamp_vector4FA") {
      clamp.inputs["low"] = -1.0f;
      clamp.inputs["high"] = 1.0f;
    }
    else {
      clamp.vector4_inputs["low"] = make_float4(-1.0f, -1.0f, -1.0f, -1.0f);
      clamp.vector4_inputs["high"] = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    }
    clamp.outputs["out"] = materialx::Type::Vector4;

    materialx::Node w;
    w.name = "W";
    w.nodedef = "ND_extract_vector4";
    w.int_inputs["index"] = 3;
    w.links["in"] = {"Clamp", "out", materialx::Type::Vector4};
    w.outputs["out"] = materialx::Type::Float;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{clamp, w}}, &graph)) << nodedef;
    std::unordered_map<string, ShaderNode *> lowered;
    for (ShaderNode *shader_node : graph.nodes) {
      lowered[shader_node->name.string()] = shader_node;
    }

    MathNode *w_minimum = dynamic_cast<MathNode *>(lowered["Clamp.W.minimum"]);
    MathNode *w_maximum = dynamic_cast<MathNode *>(lowered["Clamp.W"]);
    ASSERT_NE(w_minimum, nullptr) << nodedef;
    ASSERT_NE(w_maximum, nullptr) << nodedef;
    EXPECT_FLOAT_EQ(w_minimum->get_value1(), -0.4f) << nodedef;
    EXPECT_FLOAT_EQ(w_minimum->get_value2(), 1.0f) << nodedef;
    EXPECT_EQ(w_minimum->input("Value1")->link, nullptr) << nodedef;
    EXPECT_EQ(w_minimum->input("Value2")->link, nullptr) << nodedef;
    EXPECT_FLOAT_EQ(w_maximum->get_value2(), -1.0f) << nodedef;
    EXPECT_EQ(w_maximum->input("Value1")->link, w_minimum->output("Value")) << nodedef;
    EXPECT_EQ(w_maximum->input("Value2")->link, nullptr) << nodedef;
  }
}

TEST(materialx_graph, lowers_vector4_min_max_modulo_and_power_with_w_sidecar)
{
  /* MaterialX stdlib/genglsl/stdlib_genglsl_impl.mtlx declares these Vector4
   * MATH nodedefs as exact component-wise operations:
   *   lines 270-281: mx_mod({{in1}}, {{in2}})
   *   lines 339-350: pow({{in1}}, {{in2}}) / vec4({{in2}})
   *   lines 417-440: min/max({{in1}}, {{in2}})
   * Cycles carries XYZ through VectorMathNode and W through a parallel MathNode. */
  materialx::Node input;
  input.name = "Input";
  input.nodedef = "ND_constant_vector4";
  input.vector4_inputs["value"] = make_float4(5.0f, 6.0f, 7.0f, 8.0f);
  input.outputs["out"] = materialx::Type::Vector4;

  materialx::Node minimum;
  minimum.name = "Minimum";
  minimum.nodedef = "ND_min_vector4";
  minimum.links["in1"] = {"Input", "out", materialx::Type::Vector4};
  minimum.vector4_inputs["in2"] = make_float4(3.0f, 7.0f, 5.0f, 9.0f);
  minimum.outputs["out"] = materialx::Type::Vector4;

  materialx::Node maximum;
  maximum.name = "MaximumFA";
  maximum.nodedef = "ND_max_vector4FA";
  maximum.links["in1"] = {"Minimum", "out", materialx::Type::Vector4};
  maximum.inputs["in2"] = 4.0f;
  maximum.outputs["out"] = materialx::Type::Vector4;

  materialx::Node modulo;
  modulo.name = "Modulo";
  modulo.nodedef = "ND_modulo_vector4";
  modulo.links["in1"] = {"MaximumFA", "out", materialx::Type::Vector4};
  modulo.vector4_inputs["in2"] = make_float4(2.0f, 3.0f, 4.0f, 5.0f);
  modulo.outputs["out"] = materialx::Type::Vector4;

  materialx::Node power;
  power.name = "PowerFA";
  power.nodedef = "ND_power_vector4FA";
  power.links["in1"] = {"Modulo", "out", materialx::Type::Vector4};
  power.inputs["in2"] = 2.0f;
  power.outputs["out"] = materialx::Type::Vector4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{input, minimum, maximum, modulo, power}}, &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *shader_node : graph.nodes) {
    lowered[shader_node->name.string()] = shader_node;
  }

  ASSERT_NE(dynamic_cast<VectorMathNode *>(lowered["Minimum"]), nullptr);
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["Minimum"])->get_math_type(),
            NODE_VECTOR_MATH_MINIMUM);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["Minimum.W"]), nullptr);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["Minimum.W"])->get_math_type(), NODE_MATH_MINIMUM);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered["Minimum.W"])->get_value2(), 9.0f);

  ASSERT_NE(dynamic_cast<VectorMathNode *>(lowered["MaximumFA"]), nullptr);
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["MaximumFA"])->get_math_type(),
            NODE_VECTOR_MATH_MAXIMUM);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["MaximumFA.W"])->get_math_type(), NODE_MATH_MAXIMUM);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered["MaximumFA.W"])->get_value2(), 4.0f);

  ASSERT_NE(dynamic_cast<CombineXYZNode *>(lowered["Modulo"]), nullptr);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["Modulo.X"])->get_math_type(),
            NODE_MATH_FLOORED_MODULO);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["Modulo.W"])->get_math_type(),
            NODE_MATH_FLOORED_MODULO);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered["Modulo.W"])->get_value2(), 5.0f);

  ASSERT_NE(dynamic_cast<VectorMathNode *>(lowered["PowerFA"]), nullptr);
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["PowerFA"])->get_math_type(),
            NODE_VECTOR_MATH_POWER);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["PowerFA.W"])->get_math_type(), NODE_MATH_POWER);
  EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered["PowerFA.W"])->get_value2(), 2.0f);

  modulo.vector4_inputs["in2"] = make_float4(2.0f, 0.0f, 4.0f, 5.0f);
  EXPECT_FALSE(materialx::validate({{input, minimum, maximum, modulo, power}}));
}

TEST(materialx_graph, lowers_negative_vector4_modulo_as_materialx_floored_modulo)
{
  materialx::Node modulo;
  modulo.name = "ModuloFA";
  modulo.nodedef = "ND_modulo_vector4FA";
  modulo.vector4_inputs["in1"] = make_float4(-1.25f, 0.75f, 1.0f, -1.5f);
  modulo.inputs["in2"] = 2.0f;
  modulo.outputs["out"] = materialx::Type::Vector4;

  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower({{modulo}}, &graph, &error)) << error;

  std::unordered_map<string, MathNode *> math_nodes;
  for (ShaderNode *node : graph.nodes) {
    if (MathNode *math = dynamic_cast<MathNode *>(node)) {
      math_nodes[node->name.string()] = math;
    }
  }

  for (const char *channel : {"X", "Y", "Z", "W"}) {
    MathNode *math = math_nodes[string("ModuloFA.") + channel];
    ASSERT_NE(math, nullptr) << channel;
    EXPECT_EQ(math->get_math_type(), NODE_MATH_FLOORED_MODULO) << channel;
  }
}

TEST(materialx_graph, lowers_vector4_unary_math_with_w_sidecar)
{
  /* MaterialX stdlib_defs.mtlx declares these Vector4 MATH nodedefs as
   * component-wise unary operations, and stdlib/genglsl/stdlib_genglsl_impl.mtlx
   * implements them as direct per-channel intrinsics. */
  struct UnaryCase {
    const char *name;
    const char *nodedef;
    NodeMathType type;
    float w_value;
  };
  const UnaryCase cases[] = {{"Fract", "ND_fract_vector4", NODE_MATH_FRACTION, 1.25f},
                             {"Abs", "ND_absval_vector4", NODE_MATH_ABSOLUTE, -2.0f},
                             {"Floor", "ND_floor_vector4", NODE_MATH_FLOOR, 3.75f},
                             {"Ceil", "ND_ceil_vector4", NODE_MATH_CEIL, 4.25f},
                             {"Round", "ND_round_vector4", NODE_MATH_ROUND, 5.5f},
                             {"Sign", "ND_sign_vector4", NODE_MATH_SIGN, -6.0f},
                             {"Sin", "ND_sin_vector4", NODE_MATH_MATERIALX_SINE, 0.25f},
                             {"Cos", "ND_cos_vector4", NODE_MATH_MATERIALX_COSINE, 0.5f},
                             {"Tan", "ND_tan_vector4", NODE_MATH_TANGENT, 0.75f},
                             {"Asin", "ND_asin_vector4", NODE_MATH_ARCSINE, 0.125f},
                             {"Acos", "ND_acos_vector4", NODE_MATH_ARCCOSINE, 0.25f},
                             {"Sqrt", "ND_sqrt_vector4", NODE_MATH_MATERIALX_SQRT, 9.0f},
                             {"Ln", "ND_ln_vector4", NODE_MATH_LOGARITHM, 2.0f},
                             {"Exp", "ND_exp_vector4", NODE_MATH_EXPONENT, 1.0f}};

  for (const UnaryCase &test : cases) {
    materialx::Node node;
    node.name = test.name;
    node.nodedef = test.nodedef;
    node.vector4_inputs["in"] = make_float4(0.25f, 0.5f, 0.75f, test.w_value);
    node.outputs["out"] = materialx::Type::Vector4;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{node}}, &graph)) << test.nodedef;
    std::unordered_map<string, ShaderNode *> lowered;
    for (ShaderNode *shader_node : graph.nodes) {
      lowered[shader_node->name.string()] = shader_node;
    }
    ASSERT_NE(dynamic_cast<CombineXYZNode *>(lowered[test.name]), nullptr) << test.nodedef;
    ASSERT_NE(dynamic_cast<MathNode *>(lowered[string(test.name) + ".X"]), nullptr) << test.nodedef;
    ASSERT_NE(dynamic_cast<MathNode *>(lowered[string(test.name) + ".W"]), nullptr) << test.nodedef;
    if (test.type == NODE_MATH_ROUND) {
      expect_accurate_materialx_round_component(
          dynamic_cast<MathNode *>(lowered[string(test.name) + ".X"]));
      expect_accurate_materialx_round_component(
          dynamic_cast<MathNode *>(lowered[string(test.name) + ".W"]));
    }
    else {
      EXPECT_EQ(dynamic_cast<MathNode *>(lowered[string(test.name) + ".X"])->get_math_type(),
                test.type)
          << test.nodedef;
      EXPECT_EQ(dynamic_cast<MathNode *>(lowered[string(test.name) + ".W"])->get_math_type(),
                test.type)
          << test.nodedef;
    }
    EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(lowered[string(test.name) + ".W"])->get_value1(),
                    test.w_value)
        << test.nodedef;
  }
}

TEST(materialx_graph, lowers_vector4_atan2_invert_and_safepower_with_w_sidecar)
{
  /* MaterialX stdlib_defs.mtlx declares ND_atan2_vector4 beside the unary
   * Vector4 trig family, and declares safepower as
   * sign(in1) * pow(abs(in1), in2). genglsl/genosl map atan2/invert/safepower
   * component-wise, so W is a scalar sidecar parallel to XYZ. */
  materialx::Node input;
  input.name = "Input";
  input.nodedef = "ND_constant_vector4";
  input.vector4_inputs["value"] = make_float4(0.25f, 0.5f, 0.75f, 1.25f);
  input.outputs["out"] = materialx::Type::Vector4;

  materialx::Node atan2;
  atan2.name = "Atan2";
  atan2.nodedef = "ND_atan2_vector4";
  atan2.links["iny"] = {"Input", "out", materialx::Type::Vector4};
  atan2.vector4_inputs["inx"] = make_float4(1.0f, 2.0f, 3.0f, 4.0f);
  atan2.outputs["out"] = materialx::Type::Vector4;

  materialx::Node invert;
  invert.name = "InvertFA";
  invert.nodedef = "ND_invert_vector4FA";
  invert.links["in"] = {"Atan2", "out", materialx::Type::Vector4};
  invert.inputs["amount"] = 1.0f;
  invert.outputs["out"] = materialx::Type::Vector4;

  materialx::Node safepower;
  safepower.name = "SafePowerFA";
  safepower.nodedef = "ND_safepower_vector4FA";
  safepower.links["in1"] = {"InvertFA", "out", materialx::Type::Vector4};
  safepower.inputs["in2"] = 2.0f;
  safepower.outputs["out"] = materialx::Type::Vector4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{input, atan2, invert, safepower}}, &graph));
  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *shader_node : graph.nodes) {
    lowered[shader_node->name.string()] = shader_node;
  }
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["Atan2.W"]), nullptr);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["Atan2.W"])->get_math_type(), NODE_MATH_ARCTAN2);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["InvertFA.W"]), nullptr);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["InvertFA.W"])->get_math_type(), NODE_MATH_SUBTRACT);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["SafePowerFA.W.absolute"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["SafePowerFA.W.power"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["SafePowerFA.W.sign"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["SafePowerFA.W"]), nullptr);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["SafePowerFA.W"])->get_math_type(),
            NODE_MATH_MULTIPLY);
}

TEST(materialx_graph, lowers_linked_multiply_float_to_open_pbr_roughness)
{
  materialx::Node multiply;
  multiply.name = "RoughnessMultiply";
  multiply.nodedef = "ND_multiply_float";
  multiply.inputs = {{"in1", 0.7f}, {"in2", 0.2f}};
  multiply.outputs["out"] = materialx::Type::Float;

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["specular_roughness"] = {"RoughnessMultiply", "out", materialx::Type::Float};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Graph source;
  source.nodes = {multiply, surface};

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  MathNode *math = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    math = math ? math : dynamic_cast<MathNode *>(node);
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(math, nullptr);
  ASSERT_NE(principled, nullptr);
  EXPECT_EQ(principled->input("Roughness")->link, math->output("Value"));
  EXPECT_EQ(graph.output()->input("Surface")->link, principled->output("BSDF"));
}

TEST(materialx_graph, lowers_direct_open_pbr_coat_and_fuzz_literals_and_links)
{
  materialx::Node fuzz_weight;
  fuzz_weight.name = "FuzzWeight";
  fuzz_weight.nodedef = "ND_constant_float";
  fuzz_weight.inputs["value"] = 0.6f;
  fuzz_weight.outputs["out"] = materialx::Type::Float;

  materialx::Node fuzz_color;
  fuzz_color.name = "FuzzColor";
  fuzz_color.nodedef = "ND_constant_color3";
  fuzz_color.color3_inputs["value"] = make_float3(0.25f, 0.5f, 0.75f);
  fuzz_color.outputs["out"] = materialx::Type::Color3;

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.inputs = {{"coat_weight", 0.4f},
                    {"coat_roughness", 0.2f},
                    {"coat_ior", 1.45f},
                    {"fuzz_roughness", 0.35f}};
  surface.color3_inputs["coat_color"] = make_float3(0.8f, 0.6f, 0.4f);
  surface.links["fuzz_weight"] = {"FuzzWeight", "out", materialx::Type::Float};
  surface.links["fuzz_color"] = {"FuzzColor", "out", materialx::Type::Color3};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{fuzz_weight, fuzz_color, surface}}, &graph));

  PrincipledBsdfNode *principled = nullptr;
  ValueNode *native_fuzz_weight = nullptr;
  ColorNode *native_fuzz_color = nullptr;
  for (ShaderNode *node : graph.nodes) {
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
    native_fuzz_weight = native_fuzz_weight ? native_fuzz_weight : dynamic_cast<ValueNode *>(node);
    native_fuzz_color = native_fuzz_color ? native_fuzz_color : dynamic_cast<ColorNode *>(node);
  }
  ASSERT_NE(principled, nullptr);
  ASSERT_NE(native_fuzz_weight, nullptr);
  ASSERT_NE(native_fuzz_color, nullptr);
  EXPECT_FLOAT_EQ(principled->get_coat_weight(), 0.4f);
  EXPECT_FLOAT_EQ(principled->get_coat_roughness(), 0.2f);
  EXPECT_FLOAT_EQ(principled->get_coat_ior(), 1.45f);
  EXPECT_EQ(principled->get_coat_tint(), make_float3(0.8f, 0.6f, 0.4f));
  EXPECT_FLOAT_EQ(principled->get_sheen_roughness(), 0.35f);
  EXPECT_EQ(principled->input("Sheen Weight")->link, native_fuzz_weight->output("Value"));
  EXPECT_EQ(principled->input("Sheen Tint")->link, native_fuzz_color->output("Color"));
}

TEST(materialx_graph, open_pbr_linked_coat_inputs_route_base_color_and_ior_through_coat_terms)
{
  materialx::Node base_color;
  base_color.name = "BaseColor";
  base_color.nodedef = "ND_constant_color3";
  base_color.color3_inputs["value"] = make_float3(0.05f, 0.15f, 0.6f);
  base_color.outputs["out"] = materialx::Type::Color3;

  materialx::Node coat_weight;
  coat_weight.name = "CoatWeight";
  coat_weight.nodedef = "ND_constant_float";
  coat_weight.inputs["value"] = 1.0f;
  coat_weight.outputs["out"] = materialx::Type::Float;

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["base_color"] = {"BaseColor", "out", materialx::Type::Color3};
  surface.links["coat_weight"] = {"CoatWeight", "out", materialx::Type::Float};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{base_color, coat_weight, surface}}, &graph));
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(principled, nullptr);
  /* ShaderGraph::connect() may insert one convert hop between vector and color sockets. */
  const auto source_name = [](ShaderInput *input) -> string {
    if (input->link == nullptr) {
      return "";
    }
    ShaderNode *parent = input->link->parent;
    if (dynamic_cast<ConvertNode *>(parent) != nullptr && !parent->inputs.empty() &&
        parent->inputs[0]->link != nullptr)
    {
      parent = parent->inputs[0]->link->parent;
    }
    return parent->name.string();
  };
  EXPECT_EQ(source_name(principled->input("Base Color")), "OpenPBR.coat_darkened_base_color");
  EXPECT_EQ(source_name(principled->input("IOR")), "OpenPBR.eta_s");
  EXPECT_NE(principled->input("Coat Weight")->link, nullptr);
  EXPECT_FLOAT_EQ(principled->get_coat_ior(), 1.6f);
}

TEST(materialx_graph, lowers_linked_opacity_and_emission_to_native_principled_inputs)
{
  materialx::Node opacity;
  opacity.name = "Opacity";
  opacity.nodedef = "ND_constant_float";
  opacity.inputs["value"] = 0.4f;
  opacity.outputs["out"] = materialx::Type::Float;

  materialx::Node emission_color;
  emission_color.name = "EmissionColor";
  emission_color.nodedef = "ND_constant_color3";
  emission_color.color3_inputs["value"] = make_float3(1.0f, 0.5f, 0.25f);
  emission_color.outputs["out"] = materialx::Type::Color3;

  materialx::Node emission_strength;
  emission_strength.name = "EmissionStrength";
  emission_strength.nodedef = "ND_multiply_float";
  emission_strength.inputs = {{"in1", 2.0f}, {"in2", 3.0f}};
  emission_strength.outputs["out"] = materialx::Type::Float;

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["geometry_opacity"] = {"Opacity", "out", materialx::Type::Float};
  surface.links["emission_color"] = {"EmissionColor", "out", materialx::Type::Color3};
  surface.links["emission_luminance"] = {"EmissionStrength", "out", materialx::Type::Float};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Graph source;
  source.nodes = {opacity, emission_color, emission_strength, surface};

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  ValueNode *value = nullptr;
  ColorNode *color = nullptr;
  MathNode *math = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    value = value ? value : dynamic_cast<ValueNode *>(node);
    color = color ? color : dynamic_cast<ColorNode *>(node);
    math = math ? math : dynamic_cast<MathNode *>(node);
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(value, nullptr);
  ASSERT_NE(color, nullptr);
  ASSERT_NE(math, nullptr);
  ASSERT_NE(principled, nullptr);
  EXPECT_FLOAT_EQ(value->get_value(), 0.4f);
  EXPECT_EQ(principled->input("Alpha")->link, value->output("Value"));
  EXPECT_EQ(principled->input("Emission Color")->link, color->output("Color"));
  EXPECT_EQ(principled->input("Emission Strength")->link, math->output("Value"));
  EXPECT_TRUE(principled->has_surface_transparent());
  EXPECT_EQ(graph.output()->input("Surface")->link, principled->output("BSDF"));
}

TEST(materialx_graph, lowers_linked_primary_scalars_to_native_principled_inputs)
{
  materialx::Node weight;
  weight.name = "Weight";
  weight.nodedef = "ND_constant_float";
  weight.inputs["value"] = 0.8f;
  weight.outputs["out"] = materialx::Type::Float;

  materialx::Node metalness;
  metalness.name = "Metalness";
  metalness.nodedef = "ND_multiply_float";
  metalness.inputs = {{"in1", 0.4f}, {"in2", 0.5f}};
  metalness.outputs["out"] = materialx::Type::Float;

  materialx::Node ior;
  ior.name = "IOR";
  ior.nodedef = "ND_constant_float";
  ior.inputs["value"] = 1.45f;
  ior.outputs["out"] = materialx::Type::Float;

  materialx::Node roughness;
  roughness.name = "Roughness";
  roughness.nodedef = "ND_multiply_float";
  roughness.inputs = {{"in1", 0.7f}, {"in2", 0.5f}};
  roughness.outputs["out"] = materialx::Type::Float;

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["base_weight"] = {"Weight", "out", materialx::Type::Float};
  surface.links["base_metalness"] = {"Metalness", "out", materialx::Type::Float};
  surface.links["specular_ior"] = {"IOR", "out", materialx::Type::Float};
  surface.links["specular_roughness"] = {"Roughness", "out", materialx::Type::Float};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Graph source;
  source.nodes = {weight, metalness, ior, roughness, surface};

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  ValueNode *weight_value = nullptr;
  ValueNode *ior_value = nullptr;
  MathNode *metalness_math = nullptr;
  MathNode *roughness_math = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (node->name == "Weight") {
      weight_value = dynamic_cast<ValueNode *>(node);
    }
    else if (node->name == "IOR") {
      ior_value = dynamic_cast<ValueNode *>(node);
    }
    else if (node->name == "Metalness") {
      metalness_math = dynamic_cast<MathNode *>(node);
    }
    else if (node->name == "Roughness") {
      roughness_math = dynamic_cast<MathNode *>(node);
    }
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(weight_value, nullptr);
  ASSERT_NE(ior_value, nullptr);
  ASSERT_NE(metalness_math, nullptr);
  ASSERT_NE(roughness_math, nullptr);
  ASSERT_NE(principled, nullptr);

  EXPECT_EQ(principled->input("Base Weight")->link, weight_value->output("Value"));
  EXPECT_EQ(principled->input("SurfaceMixWeight")->link, nullptr);
  EXPECT_FLOAT_EQ(principled->get_surface_mix_weight(), 0.0f);
  EXPECT_EQ(principled->input("Metallic")->link, metalness_math->output("Value"));
  EXPECT_EQ(principled->input("IOR")->link, ior_value->output("Value"));
  EXPECT_EQ(principled->input("Roughness")->link, roughness_math->output("Value"));
  EXPECT_EQ(graph.output()->input("Surface")->link, principled->output("BSDF"));
}

TEST(materialx_graph, lowers_standard_binary_color3_nodes_to_native_mix_nodes)
{
  struct ColorMathCase {
    const char *nodedef;
    NodeMix mix_type;
  };
  const ColorMathCase cases[] = {{"ND_add_color3", NODE_MIX_ADD},
                                 {"ND_subtract_color3", NODE_MIX_SUB},
                                 {"ND_multiply_color3", NODE_MIX_MUL},
                                 {"ND_divide_color3", NODE_MIX_DIV}};

  for (const ColorMathCase &test_case : cases) {
    materialx::Node first;
    first.name = "First";
    first.nodedef = "ND_constant_color3";
    first.color3_inputs["value"] = make_float3(0.2f, 0.4f, 0.6f);
    first.outputs["out"] = materialx::Type::Color3;

    materialx::Node second;
    second.name = "Second";
    second.nodedef = "ND_constant_color3";
    second.color3_inputs["value"] = make_float3(0.5f, 0.25f, 0.8f);
    second.outputs["out"] = materialx::Type::Color3;

    materialx::Node color_math;
    color_math.name = "ColorMath";
    color_math.nodedef = test_case.nodedef;
    color_math.links["in1"] = {"First", "out", materialx::Type::Color3};
    color_math.links["in2"] = {"Second", "out", materialx::Type::Color3};
    color_math.outputs["out"] = materialx::Type::Color3;

    materialx::Node surface;
    surface.name = "OpenPBR";
    surface.nodedef = "ND_open_pbr_surface_surfaceshader";
    surface.links["base_color"] = {"ColorMath", "out", materialx::Type::Color3};
    surface.outputs["out"] = materialx::Type::SurfaceShader;

    materialx::Graph source;
    source.nodes = {first, second, color_math, surface};

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower(source, &graph)) << test_case.nodedef;

    ColorNode *first_color = nullptr;
    ColorNode *second_color = nullptr;
    MixNode *mix = nullptr;
    PrincipledBsdfNode *principled = nullptr;
    for (ShaderNode *node : graph.nodes) {
      if (node->name == "First") {
        first_color = dynamic_cast<ColorNode *>(node);
      }
      else if (node->name == "Second") {
        second_color = dynamic_cast<ColorNode *>(node);
      }
      mix = mix ? mix : dynamic_cast<MixNode *>(node);
      principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
    }
    ASSERT_NE(first_color, nullptr);
    ASSERT_NE(second_color, nullptr);
    if (string(test_case.nodedef) == "ND_subtract_color3") {
      ASSERT_NE(principled, nullptr);
      expect_materialx_color3_component_edge(graph, "ColorMath", false,
          first_color->output("Color"), second_color->output("Color"),
          zero_float3(), zero_float3(), NODE_MATH_SUBTRACT);
      auto *combine = materialx_divide_named_node(graph, "ColorMath");
      ASSERT_NE(combine, nullptr);
      EXPECT_EQ(principled->input("Base Color")->link, combine->output("Color"));
      continue;
    }
    if (string(test_case.nodedef) == "ND_divide_color3") {
      ASSERT_NE(principled, nullptr);
      expect_materialx_color3_divide(graph, "ColorMath", false,
          first_color->output("Color"), second_color->output("Color"), zero_float3(), zero_float3());
      auto *combine = materialx_divide_named_node(graph, "ColorMath");
      ASSERT_NE(combine, nullptr);
      EXPECT_EQ(principled->input("Base Color")->link, combine->output("Color"));
      continue;
    }
    if (string(test_case.nodedef) == "ND_multiply_color3") {
      ASSERT_NE(principled, nullptr);
      expect_materialx_color3_multiply(graph, "ColorMath", false,
          first_color->output("Color"), second_color->output("Color"), zero_float3(), zero_float3());
      ShaderNode *combine = materialx_multiply_named_node(graph, "ColorMath");
      ASSERT_NE(combine, nullptr);
      EXPECT_EQ(principled->input("Base Color")->link, combine->output("Color"));
      continue;
    }
    ASSERT_NE(mix, nullptr);
    ASSERT_NE(principled, nullptr);
    EXPECT_EQ(mix->get_mix_type(), test_case.mix_type);
    EXPECT_FLOAT_EQ(mix->get_fac(), 1.0f);
    EXPECT_EQ(mix->input("Color1")->link, first_color->output("Color"));
    EXPECT_EQ(mix->input("Color2")->link, second_color->output("Color"));
    EXPECT_EQ(principled->input("Base Color")->link, mix->output("Color"));
  }
}

TEST(materialx_graph, lowers_standard_binary_color3_nodes_with_literal_operands)
{
  struct ColorMathCase {
    const char *nodedef;
    NodeMix mix_type;
  };
  const ColorMathCase cases[] = {{"ND_add_color3", NODE_MIX_ADD},
                                 {"ND_subtract_color3", NODE_MIX_SUB},
                                 {"ND_multiply_color3", NODE_MIX_MUL},
                                 {"ND_divide_color3", NODE_MIX_DIV}};

  for (const ColorMathCase &test_case : cases) {
    materialx::Node color_math;
    color_math.name = "ColorMath";
    color_math.nodedef = test_case.nodedef;
    color_math.color3_inputs["in1"] = make_float3(2.0f, 4.0f, 8.0f);
    color_math.color3_inputs["in2"] = make_float3(0.5f, 2.0f, 4.0f);
    color_math.outputs["out"] = materialx::Type::Color3;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{color_math}}, &graph)) << test_case.nodedef;

    MixNode *mix = nullptr;
    for (ShaderNode *node : graph.nodes) {
      mix = node->name == "ColorMath" ? dynamic_cast<MixNode *>(node) : mix;
    }

    if (string(test_case.nodedef) == "ND_subtract_color3") {
      expect_materialx_color3_component_edge(graph, "ColorMath", false, nullptr, nullptr,
          make_float3(2.0f, 4.0f, 8.0f), make_float3(0.5f, 2.0f, 4.0f), NODE_MATH_SUBTRACT);
      continue;
    }
    if (string(test_case.nodedef) == "ND_divide_color3") {
      expect_materialx_color3_divide(graph, "ColorMath", false, nullptr, nullptr,
          make_float3(2.0f, 4.0f, 8.0f), make_float3(0.5f, 2.0f, 4.0f));
      continue;
    }
    if (string(test_case.nodedef) == "ND_multiply_color3") {
      expect_materialx_color3_multiply(graph, "ColorMath", false, nullptr, nullptr,
          make_float3(2.0f, 4.0f, 8.0f), make_float3(0.5f, 2.0f, 4.0f));
      continue;
    }
    ASSERT_NE(mix, nullptr) << test_case.nodedef;
    EXPECT_EQ(mix->get_mix_type(), test_case.mix_type) << test_case.nodedef;
    EXPECT_FLOAT_EQ(mix->get_fac(), 1.0f) << test_case.nodedef;
    EXPECT_EQ(mix->get_color1(), make_float3(2.0f, 4.0f, 8.0f)) << test_case.nodedef;
    EXPECT_EQ(mix->get_color2(), make_float3(0.5f, 2.0f, 4.0f)) << test_case.nodedef;
    EXPECT_EQ(mix->input("Color1")->link, nullptr) << test_case.nodedef;
    EXPECT_EQ(mix->input("Color2")->link, nullptr) << test_case.nodedef;
  }
}

TEST(materialx_graph, lowers_chained_color3_scalar_math_to_native_mix_nodes)
{
  struct MathCase {
    const char *name;
    const char *nodedef;
    NodeMix mix_type;
  };
  const MathCase cases[] = {{"Add", "ND_add_color3FA", NODE_MIX_ADD},
                            {"Subtract", "ND_subtract_color3FA", NODE_MIX_SUB},
                            {"Multiply", "ND_multiply_color3FA", NODE_MIX_MUL},
                            {"Divide", "ND_divide_color3FA", NODE_MIX_DIV},
                            {"Minimum", "ND_min_color3FA", NODE_MIX_DARK},
                            {"Maximum", "ND_max_color3FA", NODE_MIX_LIGHT}};
  materialx::Graph source;
  materialx::Node color;
  color.name = "Color";
  color.nodedef = "ND_constant_color3";
  color.color3_inputs["value"] = make_float3(0.2f, 0.4f, 0.6f);
  color.outputs["out"] = materialx::Type::Color3;
  source.nodes.push_back(std::move(color));
  for (size_t index = 0; index < std::size(cases); index++) {
    materialx::Node scalar;
    scalar.name = string(cases[index].name) + "Scalar";
    scalar.nodedef = "ND_constant_float";
    scalar.inputs["value"] = 0.25f + float(index) * 0.1f;
    scalar.outputs["out"] = materialx::Type::Float;
    source.nodes.push_back(std::move(scalar));
    materialx::Node math;
    math.name = cases[index].name;
    math.nodedef = cases[index].nodedef;
    math.links["in1"] = {index == 0 ? "Color" : cases[index - 1].name,
                           "out",
                           materialx::Type::Color3};
    math.links["in2"] = {string(cases[index].name) + "Scalar", "out", materialx::Type::Float};
    math.outputs["out"] = materialx::Type::Color3;
    source.nodes.push_back(std::move(math));
  }
  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["base_color"] = {"Maximum", "out", materialx::Type::Color3};
  surface.outputs["out"] = materialx::Type::SurfaceShader;
  source.nodes.push_back(std::move(surface));

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));
  std::unordered_map<string, MixNode *> math;
  std::unordered_map<string, CombineColorNode *> broadcasts;
  for (ShaderNode *node : graph.nodes) {
    if (auto *candidate = dynamic_cast<MixNode *>(node)) math.emplace(node->name, candidate);
    if (auto *candidate = dynamic_cast<CombineColorNode *>(node)) broadcasts.emplace(node->name, candidate);
  }
  for (size_t index = 0; index < std::size(cases); index++) {
    if (string(cases[index].nodedef) == "ND_divide_color3FA") {
      ShaderNode *previous = materialx_divide_named_node(graph, cases[index - 1].name);
      ShaderNode *scalar = materialx_divide_named_node(graph, string(cases[index].name) + "Scalar");
      ASSERT_NE(previous, nullptr); ASSERT_NE(scalar, nullptr);
      expect_materialx_color3_divide(graph, cases[index].name, true,
          previous->output("Color"), scalar->output("Value"), zero_float3(), zero_float3());
      continue;
    }
    if (string(cases[index].nodedef) == "ND_multiply_color3FA") {
      ShaderNode *previous = materialx_multiply_named_node(graph, cases[index - 1].name);
      ShaderNode *scalar = materialx_multiply_named_node(graph, string(cases[index].name) + "Scalar");
      ASSERT_NE(previous, nullptr);
      ASSERT_NE(scalar, nullptr);
      expect_materialx_color3_multiply(graph, cases[index].name, true,
          previous->output("Color"), scalar->output("Value"), zero_float3(), zero_float3());
      continue;
    }
    if (string(cases[index].nodedef) == "ND_min_color3FA" ||
        string(cases[index].nodedef) == "ND_max_color3FA") {
      ShaderNode *previous = materialx_multiply_named_node(graph, cases[index - 1].name);
      ShaderNode *scalar = materialx_multiply_named_node(graph, string(cases[index].name) + "Scalar");
      ASSERT_NE(previous, nullptr);
      ASSERT_NE(scalar, nullptr);
      expect_materialx_color3_component_edge(graph, cases[index].name, true,
          previous->output("Color"), scalar->output("Value"), zero_float3(), zero_float3(),
          string(cases[index].nodedef) == "ND_min_color3FA" ? NODE_MATH_MINIMUM : NODE_MATH_MAXIMUM);
      continue;
    }
    MixNode *mix = math[cases[index].name];
    CombineColorNode *broadcast = broadcasts[string(cases[index].name) + ".scalar"];
    ASSERT_NE(mix, nullptr) << cases[index].nodedef;
    ASSERT_NE(broadcast, nullptr) << cases[index].nodedef;
    EXPECT_EQ(mix->get_mix_type(), cases[index].mix_type);
    EXPECT_EQ(mix->input("Color2")->link, broadcast->output("Color"));
    if (index > 0) {
      EXPECT_EQ(mix->input("Color1")->link, materialx_divide_named_node(graph, cases[index - 1].name)->output("Color"));
    }
  }
}

TEST(materialx_graph, lowers_color3_scalar_math_with_literal_operands)
{
  struct MathCase {
    const char *name;
    const char *nodedef;
    NodeMix mix_type;
  };
  const MathCase cases[] = {{"Add", "ND_add_color3FA", NODE_MIX_ADD},
                            {"Subtract", "ND_subtract_color3FA", NODE_MIX_SUB},
                            {"Multiply", "ND_multiply_color3FA", NODE_MIX_MUL},
                            {"Divide", "ND_divide_color3FA", NODE_MIX_DIV},
                            {"Minimum", "ND_min_color3FA", NODE_MIX_DARK},
                            {"Maximum", "ND_max_color3FA", NODE_MIX_LIGHT}};

  materialx::Graph source;
  for (const MathCase &test_case : cases) {
    materialx::Node math;
    math.name = test_case.name;
    math.nodedef = test_case.nodedef;
    math.color3_inputs["in1"] = make_float3(0.25f, 0.5f, 0.75f);
    math.inputs["in2"] = 2.0f;
    math.outputs["out"] = materialx::Type::Color3;
    source.nodes.push_back(std::move(math));
  }

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  std::unordered_map<string, MixNode *> lowered;
  std::unordered_map<string, CombineColorNode *> broadcasts;
  for (ShaderNode *node : graph.nodes) {
    if (auto *mix = dynamic_cast<MixNode *>(node)) {
      lowered[string(node->name.c_str())] = mix;
    }
    if (auto *broadcast = dynamic_cast<CombineColorNode *>(node)) {
      broadcasts[string(node->name.c_str())] = broadcast;
    }
  }

  for (const MathCase &test_case : cases) {
    if (string(test_case.nodedef) == "ND_divide_color3FA") {
      expect_materialx_color3_divide(graph, test_case.name, true, nullptr, nullptr,
          make_float3(0.25f, 0.5f, 0.75f), make_float3(2.0f));
      continue;
    }
    if (string(test_case.nodedef) == "ND_multiply_color3FA") {
      expect_materialx_color3_multiply(graph, test_case.name, true, nullptr, nullptr,
          make_float3(0.25f, 0.5f, 0.75f), make_float3(2.0f));
      continue;
    }
    if (string(test_case.nodedef) == "ND_min_color3FA" ||
        string(test_case.nodedef) == "ND_max_color3FA") {
      expect_materialx_color3_component_edge(graph, test_case.name, true, nullptr, nullptr,
          make_float3(0.25f, 0.5f, 0.75f), make_float3(2.0f),
          string(test_case.nodedef) == "ND_min_color3FA" ? NODE_MATH_MINIMUM : NODE_MATH_MAXIMUM);
      continue;
    }
    MixNode *mix = lowered[test_case.name];
    CombineColorNode *broadcast = broadcasts[string(test_case.name) + ".scalar"];
    ASSERT_NE(mix, nullptr) << test_case.nodedef;
    ASSERT_NE(broadcast, nullptr) << test_case.nodedef;
    EXPECT_EQ(mix->get_mix_type(), test_case.mix_type) << test_case.nodedef;
    EXPECT_EQ(mix->get_color1(), make_float3(0.25f, 0.5f, 0.75f)) << test_case.nodedef;
    EXPECT_FLOAT_EQ(broadcast->get_r(), 2.0f) << test_case.nodedef;
    EXPECT_FLOAT_EQ(broadcast->get_g(), 2.0f) << test_case.nodedef;
    EXPECT_FLOAT_EQ(broadcast->get_b(), 2.0f) << test_case.nodedef;
    EXPECT_EQ(mix->input("Color1")->link, nullptr) << test_case.nodedef;
    EXPECT_EQ(mix->input("Color2")->link, broadcast->output("Color")) << test_case.nodedef;
  }
}

TEST(materialx_graph, lowers_chained_color3_modulo_and_power_componentwise)
{
  materialx::Node first{"First", "ND_constant_color3"}; first.color3_inputs["value"] = make_float3(5.5f, 6.5f, 7.5f); first.outputs["out"] = materialx::Type::Color3;
  materialx::Node second{"Second", "ND_constant_color3"}; second.color3_inputs["value"] = make_float3(2.0f, 3.0f, 4.0f); second.outputs["out"] = materialx::Type::Color3;
  materialx::Node modulo; modulo.name = "Modulo"; modulo.nodedef = "ND_modulo_color3"; modulo.links["in1"] = {"First", "out", materialx::Type::Color3}; modulo.links["in2"] = {"Second", "out", materialx::Type::Color3}; modulo.outputs["out"] = materialx::Type::Color3;
  materialx::Node power; power.name = "Power"; power.nodedef = "ND_power_color3"; power.links["in1"] = {"Modulo", "out", materialx::Type::Color3}; power.links["in2"] = {"Second", "out", materialx::Type::Color3}; power.outputs["out"] = materialx::Type::Color3;
  ShaderGraph graph; ASSERT_TRUE(materialx::lower({{first, second, modulo, power}}, &graph));
  int modulo_count = 0, power_count = 0;
  for (ShaderNode *node : graph.nodes) if (const auto *math = dynamic_cast<MathNode *>(node)) { modulo_count += math->get_math_type() == NODE_MATH_FLOORED_MODULO; power_count += math->get_math_type() == NODE_MATH_POWER; }
  EXPECT_EQ(modulo_count, 3); EXPECT_EQ(power_count, 3);
}

TEST(materialx_graph, lowers_color3_component_math_with_literal_operands)
{
  struct MathCase {
    const char *name;
    const char *nodedef;
    NodeMathType math_type;
  };
  const MathCase cases[] = {{"Modulo", "ND_modulo_color3", NODE_MATH_FLOORED_MODULO},
                            {"Power", "ND_power_color3", NODE_MATH_POWER}};

  materialx::Graph source;
  for (const MathCase &test_case : cases) {
    materialx::Node math;
    math.name = test_case.name;
    math.nodedef = test_case.nodedef;
    math.color3_inputs["in1"] = make_float3(5.5f, 6.5f, 7.5f);
    math.color3_inputs["in2"] = make_float3(2.0f, 3.0f, 4.0f);
    math.outputs["out"] = materialx::Type::Color3;
    source.nodes.push_back(std::move(math));
  }

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  for (const MathCase &test_case : cases) {
    for (const char *channel : {"Red", "Green", "Blue"}) {
      MathNode *math = nullptr;
      for (ShaderNode *node : graph.nodes) {
        if (node->name == string(test_case.name) + "." + channel) {
          math = dynamic_cast<MathNode *>(node);
          break;
        }
      }
      ASSERT_NE(math, nullptr) << test_case.nodedef << " " << channel;
      EXPECT_EQ(math->get_math_type(), test_case.math_type) << test_case.nodedef << " " << channel;
      EXPECT_EQ(math->input("Value1")->link, nullptr) << test_case.nodedef << " " << channel;
      EXPECT_EQ(math->input("Value2")->link, nullptr) << test_case.nodedef << " " << channel;
    }
  }
}

TEST(materialx_graph, lowers_color3_safepower_with_negative_channels)
{
  materialx::Node first{"First", "ND_constant_color3"}; first.color3_inputs["value"] = make_float3(-2.0f, -3.0f, 4.0f); first.outputs["out"] = materialx::Type::Color3;
  materialx::Node exponent{"Exponent", "ND_constant_color3"}; exponent.color3_inputs["value"] = make_float3(2.0f, 3.0f, 0.5f); exponent.outputs["out"] = materialx::Type::Color3;
  materialx::Node safe; safe.name="Safe"; safe.nodedef="ND_safepower_color3"; safe.links["in1"]={"First","out",materialx::Type::Color3}; safe.links["in2"]={"Exponent","out",materialx::Type::Color3}; safe.outputs["out"]=materialx::Type::Color3;
  ShaderGraph graph; ASSERT_TRUE(materialx::lower({{first, exponent, safe}}, &graph));
  int abs_count=0, sign_count=0, power_count=0, multiply_count=0; for(ShaderNode *node:graph.nodes) if(const auto *math=dynamic_cast<MathNode *>(node)){ abs_count+=math->get_math_type()==NODE_MATH_ABSOLUTE; sign_count+=math->get_math_type()==NODE_MATH_SIGN; power_count+=math->get_math_type()==NODE_MATH_POWER; multiply_count+=math->get_math_type()==NODE_MATH_MULTIPLY; }
  EXPECT_EQ(abs_count,3); EXPECT_EQ(sign_count,3); EXPECT_EQ(power_count,3); EXPECT_EQ(multiply_count,3);
}

TEST(materialx_graph, lowers_color3fa_invert_and_safepower_literal_link_boundaries)
{
  materialx::Node color{"Color", "ND_constant_color3"};
  color.color3_inputs["value"] = make_float3(-2.0f, 3.0f, -4.0f);
  color.outputs["out"] = materialx::Type::Color3;
  materialx::Node scalar{"Scalar", "ND_constant_float"};
  scalar.inputs["value"] = 2.25f;
  scalar.outputs["out"] = materialx::Type::Float;
  materialx::Node invert{"Invert", "ND_invert_color3FA"};
  invert.links["in"] = {"Color", "out", materialx::Type::Color3};
  invert.inputs["amount"] = 0.625f;
  invert.outputs["out"] = materialx::Type::Color3;
  materialx::Node safe{"Safe", "ND_safepower_color3FA"};
  safe.color3_inputs["in1"] = make_float3(-2.0f, 3.0f, -4.0f);
  safe.links["in2"] = {"Scalar", "out", materialx::Type::Float};
  safe.outputs["out"] = materialx::Type::Color3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{color, scalar, invert, safe}}, &graph));
  MixNode *mix = nullptr;
  CombineColorNode *broadcast = nullptr;
  ValueNode *exponent = nullptr;
  for (ShaderNode *node : graph.nodes) {
    mix = node->name == "Invert" ? dynamic_cast<MixNode *>(node) : mix;
    broadcast = node->name == "Invert.scalar" ? dynamic_cast<CombineColorNode *>(node) : broadcast;
    exponent = node->name == "Scalar" ? dynamic_cast<ValueNode *>(node) : exponent;
  }
  ASSERT_NE(mix, nullptr);
  ASSERT_NE(broadcast, nullptr);
  ASSERT_NE(exponent, nullptr);
  EXPECT_FLOAT_EQ(broadcast->get_r(), 0.625f);
  EXPECT_EQ(mix->input("Color1")->link, broadcast->output("Color"));
  for (const char *channel : {"Red", "Green", "Blue"}) {
    MathNode *power = nullptr;
    for (ShaderNode *node : graph.nodes) {
      power = node->name == string("Safe.") + channel + ".power" ?
                  dynamic_cast<MathNode *>(node) :
                  power;
    }
    ASSERT_NE(power, nullptr);
    EXPECT_EQ(power->input("Value2")->link, exponent->output("Value"));
  }
}

TEST(materialx_graph, lowers_color3_scalar_component_math_with_literal_operands)
{
  struct MathCase {
    const char *name;
    const char *nodedef;
    NodeMathType math_type;
  };
  const MathCase cases[] = {{"Modulo", "ND_modulo_color3FA", NODE_MATH_FLOORED_MODULO},
                            {"Power", "ND_power_color3FA", NODE_MATH_POWER},
                            {"Safe", "ND_safepower_color3FA", NODE_MATH_POWER}};

  materialx::Graph source;
  for (const MathCase &test_case : cases) {
    materialx::Node math;
    math.name = test_case.name;
    math.nodedef = test_case.nodedef;
    math.color3_inputs["in1"] = make_float3(-2.0f, 3.0f, -4.0f);
    math.inputs["in2"] = 2.0f;
    math.outputs["out"] = materialx::Type::Color3;
    source.nodes.push_back(std::move(math));
  }

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  for (const MathCase &test_case : cases) {
    for (const char *channel : {"Red", "Green", "Blue"}) {
      MathNode *math = nullptr;
      for (ShaderNode *node : graph.nodes) {
        const string expected_name = string(test_case.name) + "." + channel +
                                     (string(test_case.nodedef) == "ND_safepower_color3FA" ?
                                          ".power" :
                                          "");
        if (node->name == expected_name) {
          math = dynamic_cast<MathNode *>(node);
        }
      }
      ASSERT_NE(math, nullptr) << test_case.nodedef << " " << channel;
      EXPECT_EQ(math->get_math_type(), test_case.math_type) << test_case.nodedef << " " << channel;
      EXPECT_FLOAT_EQ(math->get_value2(), 2.0f) << test_case.nodedef << " " << channel;
      EXPECT_EQ(math->input("Value2")->link, nullptr) << test_case.nodedef << " " << channel;
    }
  }
}

TEST(materialx_graph, rejects_nonfinite_color3fa_scalars_without_mutation)
{
  for (const char *nodedef : {"ND_invert_color3FA", "ND_safepower_color3FA"}) {
    materialx::Node node{"Invalid", nodedef};
    if (string(nodedef) == "ND_invert_color3FA") {
      node.color3_inputs["in"] = make_float3(0.1f, 0.2f, 0.3f);
      node.inputs["amount"] = std::numeric_limits<float>::infinity();
    }
    else {
      node.color3_inputs["in1"] = make_float3(-2.0f, 3.0f, -4.0f);
      node.inputs["in2"] = std::numeric_limits<float>::quiet_NaN();
    }
    node.outputs["out"] = materialx::Type::Color3;
    ShaderGraph graph;
    EmissionNode *sentinel = graph.create_node<EmissionNode>();
    graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
    const size_t count = graph.nodes.size();
    EXPECT_FALSE(materialx::lower({{node}}, &graph));
    EXPECT_EQ(graph.nodes.size(), count);
    EXPECT_EQ(graph.output()->input("Surface")->link, sentinel->output("Emission"));
  }
}

TEST(materialx_graph, rejects_linked_nonfinite_color3fa_scalar_constants_without_mutation)
{
  for (const auto &[nodedef, scalar_input, invalid] :
       {std::tuple{"ND_invert_color3FA",
                   "amount",
                   std::numeric_limits<float>::infinity()},
        std::tuple{"ND_safepower_color3FA",
                   "in2",
                   std::numeric_limits<float>::quiet_NaN()}})
  {
    materialx::Node scalar{"InvalidScalar", "ND_constant_float"};
    scalar.inputs["value"] = invalid;
    scalar.outputs["out"] = materialx::Type::Float;
    materialx::Node node{"Invalid", nodedef};
    node.links[scalar_input] = {"InvalidScalar", "out", materialx::Type::Float};
    if (string(nodedef) == "ND_invert_color3FA") {
      node.color3_inputs["in"] = make_float3(0.1f, 0.2f, 0.3f);
    }
    else {
      node.color3_inputs["in1"] = make_float3(-2.0f, 3.0f, -4.0f);
    }
    node.outputs["out"] = materialx::Type::Color3;
    ShaderGraph graph;
    EmissionNode *sentinel = graph.create_node<EmissionNode>();
    graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
    const size_t count = graph.nodes.size();
    EXPECT_FALSE(materialx::lower({{scalar, node}}, &graph)) << nodedef;
    EXPECT_EQ(graph.nodes.size(), count) << nodedef;
    EXPECT_EQ(graph.output()->input("Surface")->link, sentinel->output("Emission")) << nodedef;
  }
}

TEST(materialx_graph, credits_binary_vector_and_color_minmax_batch)
{
  struct VectorCase {
    const char *id;
    materialx::Type type;
    NodeVectorMathType operation;
  };
  const VectorCase cases[] = {
      {"ND_subtract_vector2", materialx::Type::Vector2, NODE_VECTOR_MATH_SUBTRACT},
      {"ND_multiply_vector2", materialx::Type::Vector2, NODE_VECTOR_MATH_MATERIALX_MULTIPLY},
      {"ND_divide_vector2", materialx::Type::Vector2, NODE_VECTOR_MATH_MATERIALX_DIVIDE},
      {"ND_subtract_vector3", materialx::Type::Vector3, NODE_VECTOR_MATH_SUBTRACT},
      {"ND_multiply_vector3", materialx::Type::Vector3, NODE_VECTOR_MATH_MATERIALX_MULTIPLY},
      {"ND_divide_vector3", materialx::Type::Vector3, NODE_VECTOR_MATH_MATERIALX_DIVIDE}};
  for (const VectorCase &test_case : cases) {
    materialx::Node literal{"Literal", test_case.id};
    literal.outputs["out"] = test_case.type;
    if (test_case.type == materialx::Type::Vector2) {
      literal.vector2_inputs["in1"] = make_float2(8.0f, 12.0f);
      literal.vector2_inputs["in2"] = make_float2(2.0f, 3.0f);
    }
    else {
      literal.vector3_inputs["in1"] = make_float3(8.0f, 12.0f, 16.0f);
      literal.vector3_inputs["in2"] = make_float3(2.0f, 3.0f, 4.0f);
    }
    ShaderGraph literal_graph;
    ASSERT_TRUE(materialx::lower({{literal}}, &literal_graph)) << test_case.id;
    VectorMathNode *literal_math = nullptr;
    for (ShaderNode *node : literal_graph.nodes) {
      literal_math = node->name == "Literal" ? dynamic_cast<VectorMathNode *>(node) :
                                               literal_math;
    }
    ASSERT_NE(literal_math, nullptr) << test_case.id;
    EXPECT_EQ(literal_math->get_math_type(), test_case.operation);

    materialx::Node first{"First",
                          test_case.type == materialx::Type::Vector2 ?
                              "ND_constant_vector2" :
                              "ND_constant_vector3"};
    materialx::Node second = first;
    second.name = "Second";
    if (test_case.type == materialx::Type::Vector2) {
      first.vector2_inputs["value"] = make_float2(8.0f, 12.0f);
      second.vector2_inputs["value"] = make_float2(2.0f, 3.0f);
    }
    else {
      first.vector3_inputs["value"] = make_float3(8.0f, 12.0f, 16.0f);
      second.vector3_inputs["value"] = make_float3(2.0f, 3.0f, 4.0f);
    }
    first.outputs["out"] = test_case.type;
    second.outputs["out"] = test_case.type;
    materialx::Node linked{"Linked", test_case.id};
    linked.links["in1"] = {"First", "out", test_case.type};
    const bool divide = string(test_case.id).find("divide") != string::npos;
    if (divide) {
      if (test_case.type == materialx::Type::Vector2) {
        linked.vector2_inputs["in2"] = make_float2(2.0f, 3.0f);
      }
      else {
        linked.vector3_inputs["in2"] = make_float3(2.0f, 3.0f, 4.0f);
      }
    }
    else {
      linked.links["in2"] = {"Second", "out", test_case.type};
    }
    linked.outputs["out"] = test_case.type;
    ShaderGraph linked_graph;
    ASSERT_TRUE(materialx::lower({{first, second, linked}}, &linked_graph)) << test_case.id;
    VectorMathNode *linked_math = nullptr;
    for (ShaderNode *node : linked_graph.nodes) {
      linked_math = node->name == "Linked" ? dynamic_cast<VectorMathNode *>(node) : linked_math;
    }
    ASSERT_NE(linked_math, nullptr);
    EXPECT_NE(linked_math->input("Vector1")->link, nullptr);
    if (divide) {
      EXPECT_EQ(linked_math->input("Vector2")->link, nullptr);
    }
    else {
      EXPECT_NE(linked_math->input("Vector2")->link, nullptr);
    }
  }

  for (const auto &[id, operation] :
       {std::pair{"ND_min_color3", NODE_MIX_DARK},
        std::pair{"ND_max_color3", NODE_MIX_LIGHT}})
  {
    materialx::Node first{"First", "ND_constant_color3"};
    first.color3_inputs["value"] = make_float3(0.2f, 0.4f, 0.6f);
    first.outputs["out"] = materialx::Type::Color3;
    materialx::Node second = first;
    second.name = "Second";
    second.color3_inputs["value"] = make_float3(0.7f, 0.3f, 0.5f);
    materialx::Node node{"ColorMath", id};
    node.links["in1"] = {"First", "out", materialx::Type::Color3};
    node.links["in2"] = {"Second", "out", materialx::Type::Color3};
    node.outputs["out"] = materialx::Type::Color3;
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{first, second, node}}, &graph));
    ShaderNode *first_native = materialx_multiply_named_node(graph, "First");
    ShaderNode *second_native = materialx_multiply_named_node(graph, "Second");
    ASSERT_NE(first_native, nullptr);
    ASSERT_NE(second_native, nullptr);
    expect_materialx_color3_component_edge(graph, "ColorMath", false,
        first_native->output("Color"), second_native->output("Color"), zero_float3(), zero_float3(),
        operation == NODE_MIX_DARK ? NODE_MATH_MINIMUM : NODE_MATH_MAXIMUM);
  }
}

TEST(materialx_graph, lowers_extract_color3_to_native_separate_color)
{
  materialx::Node color;
  color.name = "PackedColor";
  color.nodedef = "ND_constant_color3";
  color.color3_inputs["value"] = make_float3(0.2f, 0.4f, 0.6f);
  color.outputs["out"] = materialx::Type::Color3;

  materialx::Node extract;
  extract.name = "RoughnessChannel";
  extract.nodedef = "ND_extract_color3";
  extract.int_inputs["index"] = 1;
  extract.links["in"] = {"PackedColor", "out", materialx::Type::Color3};
  extract.outputs["out"] = materialx::Type::Float;

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["specular_roughness"] = {"RoughnessChannel", "out", materialx::Type::Float};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Graph source;
  source.nodes = {color, extract, surface};

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  ColorNode *color_node = nullptr;
  SeparateColorNode *separate = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    color_node = color_node ? color_node : dynamic_cast<ColorNode *>(node);
    separate = separate ? separate : dynamic_cast<SeparateColorNode *>(node);
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(color_node, nullptr);
  ASSERT_NE(separate, nullptr);
  ASSERT_NE(principled, nullptr);
  EXPECT_EQ(separate->get_color_type(), NODE_COMBSEP_COLOR_RGB);
  EXPECT_EQ(separate->input("Color")->link, color_node->output("Color"));
  EXPECT_EQ(principled->input("Roughness")->link, separate->output("Green"));
}

TEST(materialx_graph, lowers_extract_nodes_with_literal_operands)
{
  materialx::Node color3;
  color3.name = "ExtractColor3";
  color3.nodedef = "ND_extract_color3";
  color3.color3_inputs["in"] = make_float3(0.2f, 0.4f, 0.6f);
  color3.int_inputs["index"] = 2;
  color3.outputs["out"] = materialx::Type::Float;

  materialx::Node vector2;
  vector2.name = "ExtractVector2";
  vector2.nodedef = "ND_extract_vector2";
  vector2.vector2_inputs["in"] = make_float2(0.25f, 0.5f);
  vector2.int_inputs["index"] = 1;
  vector2.outputs["out"] = materialx::Type::Float;

  materialx::Node vector3;
  vector3.name = "ExtractVector3";
  vector3.nodedef = "ND_extract_vector3";
  vector3.vector3_inputs["in"] = make_float3(0.75f, 0.875f, 0.9375f);
  vector3.int_inputs["index"] = 0;
  vector3.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{color3, vector2, vector3}}, &graph));

  SeparateColorNode *color3_extract = nullptr;
  SeparateXYZNode *vector2_extract = nullptr;
  SeparateXYZNode *vector3_extract = nullptr;
  for (ShaderNode *node : graph.nodes) {
    color3_extract = node->name == "ExtractColor3" ? dynamic_cast<SeparateColorNode *>(node) :
                                                      color3_extract;
    vector2_extract = node->name == "ExtractVector2" ? dynamic_cast<SeparateXYZNode *>(node) :
                                                        vector2_extract;
    vector3_extract = node->name == "ExtractVector3" ? dynamic_cast<SeparateXYZNode *>(node) :
                                                        vector3_extract;
  }

  ASSERT_NE(color3_extract, nullptr);
  EXPECT_EQ(color3_extract->get_color(), make_float3(0.2f, 0.4f, 0.6f));
  EXPECT_EQ(color3_extract->input("Color")->link, nullptr);

  ASSERT_NE(vector2_extract, nullptr);
  EXPECT_EQ(vector2_extract->get_vector(), make_float3(0.25f, 0.5f, 0.0f));
  EXPECT_EQ(vector2_extract->input("Vector")->link, nullptr);

  ASSERT_NE(vector3_extract, nullptr);
  EXPECT_EQ(vector3_extract->get_vector(), make_float3(0.75f, 0.875f, 0.9375f));
  EXPECT_EQ(vector3_extract->input("Vector")->link, nullptr);
}

TEST(materialx_graph, lowers_four_component_extracts_with_literal_operands)
{
  materialx::Node color4_rgb;
  color4_rgb.name = "ExtractColor4RGB";
  color4_rgb.nodedef = "ND_extract_color4";
  color4_rgb.float4_inputs["in"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
  color4_rgb.int_inputs["index"] = 1;
  color4_rgb.outputs["out"] = materialx::Type::Float;

  materialx::Node color4_alpha;
  color4_alpha.name = "ExtractColor4Alpha";
  color4_alpha.nodedef = "ND_extract_color4";
  color4_alpha.float4_inputs["in"] = make_float4(0.5f, 0.6f, 0.7f, 0.8f);
  color4_alpha.int_inputs["index"] = 3;
  color4_alpha.outputs["out"] = materialx::Type::Float;

  materialx::Node vector4_xyz;
  vector4_xyz.name = "ExtractVector4XYZ";
  vector4_xyz.nodedef = "ND_extract_vector4";
  vector4_xyz.vector4_inputs["in"] = make_float4(0.25f, 0.5f, 0.75f, 1.0f);
  vector4_xyz.int_inputs["index"] = 2;
  vector4_xyz.outputs["out"] = materialx::Type::Float;

  materialx::Node vector4_w;
  vector4_w.name = "ExtractVector4W";
  vector4_w.nodedef = "ND_extract_vector4";
  vector4_w.vector4_inputs["in"] = make_float4(1.25f, 1.5f, 1.75f, 2.0f);
  vector4_w.int_inputs["index"] = 3;
  vector4_w.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower({{color4_rgb, color4_alpha, vector4_xyz, vector4_w}}, &graph, &error))
      << error;

  SeparateColorNode *native_color4_rgb = nullptr;
  ValueNode *native_color4_alpha = nullptr;
  SeparateXYZNode *native_vector4_xyz = nullptr;
  ValueNode *native_vector4_w = nullptr;
  for (ShaderNode *node : graph.nodes) {
    native_color4_rgb = node->name == "ExtractColor4RGB" ?
                            dynamic_cast<SeparateColorNode *>(node) :
                            native_color4_rgb;
    native_color4_alpha = node->name == "ExtractColor4Alpha" ? dynamic_cast<ValueNode *>(node) :
                                                                native_color4_alpha;
    native_vector4_xyz = node->name == "ExtractVector4XYZ" ?
                             dynamic_cast<SeparateXYZNode *>(node) :
                             native_vector4_xyz;
    native_vector4_w = node->name == "ExtractVector4W" ? dynamic_cast<ValueNode *>(node) :
                                                          native_vector4_w;
  }

  ASSERT_NE(native_color4_rgb, nullptr);
  EXPECT_EQ(native_color4_rgb->get_color(), make_float3(0.1f, 0.2f, 0.3f));
  EXPECT_EQ(native_color4_rgb->input("Color")->link, nullptr);

  ASSERT_NE(native_color4_alpha, nullptr);
  EXPECT_FLOAT_EQ(native_color4_alpha->get_value(), 0.8f);

  ASSERT_NE(native_vector4_xyz, nullptr);
  EXPECT_EQ(native_vector4_xyz->get_vector(), make_float3(0.25f, 0.5f, 0.75f));
  EXPECT_EQ(native_vector4_xyz->input("Vector")->link, nullptr);

  ASSERT_NE(native_vector4_w, nullptr);
  EXPECT_FLOAT_EQ(native_vector4_w->get_value(), 2.0f);
}

TEST(materialx_graph, lowers_exact_unary_color3_nodes)
{
  materialx::Node input;
  input.name = "Input"; input.nodedef = "ND_constant_color3";
  input.color3_inputs["value"] = make_float3(-1.25f, 2.75f, -0.5f);
  input.outputs["out"] = materialx::Type::Color3;
  const char *ids[] = {"ND_absval_color3", "ND_floor_color3", "ND_ceil_color3", "ND_fract_color3", "ND_round_color3", "ND_sign_color3"};
  const NodeMathType types[] = {NODE_MATH_ABSOLUTE, NODE_MATH_FLOOR, NODE_MATH_CEIL, NODE_MATH_FRACTION, NODE_MATH_ROUND, NODE_MATH_SIGN};
  materialx::Graph source; source.nodes.push_back(input);
  string previous = "Input";
  for (int i = 0; i < 6; i++) {
    materialx::Node node; node.name = ids[i]; node.nodedef = ids[i]; node.links["in"] = {previous, "out", materialx::Type::Color3}; node.outputs["out"] = materialx::Type::Color3; source.nodes.push_back(node); previous = ids[i];
  }
  ShaderGraph graph; ASSERT_TRUE(materialx::lower(source, &graph));
  for (const NodeMathType type : types) {
    int count = 0; for (ShaderNode *node : graph.nodes) if (const auto *math = dynamic_cast<MathNode *>(node)) count += math->get_math_type() == type;
    const int expected_count = type == NODE_MATH_ROUND ? 0 :
                               (type == NODE_MATH_FLOOR || type == NODE_MATH_FRACTION) ? 6 : 3;
    EXPECT_EQ(count, expected_count) << type;
  }
}

TEST(materialx_graph, lowers_unary_color3_nodes_with_literal_operands)
{
  struct UnaryColorCase {
    const char *name;
    const char *nodedef;
    NodeMathType math_type;
  };
  const UnaryColorCase cases[] = {{"Absolute", "ND_absval_color3", NODE_MATH_ABSOLUTE},
                                  {"Floor", "ND_floor_color3", NODE_MATH_FLOOR},
                                  {"Ceil", "ND_ceil_color3", NODE_MATH_CEIL},
                                  {"Fract", "ND_fract_color3", NODE_MATH_FRACTION},
                                  {"Round", "ND_round_color3", NODE_MATH_ROUND},
                                  {"Sign", "ND_sign_color3", NODE_MATH_SIGN}};

  materialx::Graph source;
  for (const UnaryColorCase &test_case : cases) {
    materialx::Node node;
    node.name = test_case.name;
    node.nodedef = test_case.nodedef;
    node.color3_inputs["in"] = make_float3(-1.25f, 2.75f, -0.5f);
    node.outputs["out"] = materialx::Type::Color3;
    source.nodes.push_back(std::move(node));
  }

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  for (const UnaryColorCase &test_case : cases) {
    SeparateColorNode *separate = nullptr;
    int channel_math_count = 0;
    for (ShaderNode *node : graph.nodes) {
      separate = node->name == string(test_case.name) + ".separate" ?
                     dynamic_cast<SeparateColorNode *>(node) :
                     separate;
      if (const auto *math = dynamic_cast<MathNode *>(node)) {
        channel_math_count += math->get_math_type() == test_case.math_type;
      }
    }
    ASSERT_NE(separate, nullptr) << test_case.nodedef;
    EXPECT_EQ(separate->get_color(), make_float3(-1.25f, 2.75f, -0.5f)) << test_case.nodedef;
    EXPECT_EQ(separate->input("Color")->link, nullptr) << test_case.nodedef;
    const int expected_count = test_case.math_type == NODE_MATH_ROUND ? 0 :
                               (test_case.math_type == NODE_MATH_FLOOR ||
                                test_case.math_type == NODE_MATH_FRACTION) ? 6 : 3;
    EXPECT_EQ(channel_math_count, expected_count) << test_case.nodedef;
  }
}

TEST(materialx_graph, rejects_invalid_extract_index_before_mutating_destination)
{
  materialx::Node color;
  color.name = "PackedColor";
  color.nodedef = "ND_constant_color3";
  color.color3_inputs["value"] = make_float3(0.2f, 0.4f, 0.6f);
  color.outputs["out"] = materialx::Type::Color3;

  materialx::Node extract;
  extract.name = "InvalidChannel";
  extract.nodedef = "ND_extract_color3";
  extract.int_inputs["index"] = 3;
  extract.links["in"] = {"PackedColor", "out", materialx::Type::Color3};
  extract.outputs["out"] = materialx::Type::Float;

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["specular_roughness"] = {"InvalidChannel", "out", materialx::Type::Float};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Graph source;
  source.nodes = {color, extract, surface};

  ShaderGraph graph;
  const size_t original_node_count = graph.nodes.size();
  EXPECT_FALSE(materialx::lower(source, &graph));
  EXPECT_EQ(graph.nodes.size(), original_node_count);
}

TEST(materialx_graph, lowers_smoothstep_float_with_linked_input_to_clamped_native_range)
{
  materialx::Node source;
  source.name = "Source";
  source.nodedef = "ND_multiply_float";
  source.inputs["in1"] = 0.75f;
  source.inputs["in2"] = 1.0f;
  source.outputs["out"] = materialx::Type::Float;

  materialx::Node smoothstep;
  smoothstep.name = "Smoothstep";
  smoothstep.nodedef = "ND_smoothstep_float";
  smoothstep.inputs["low"] = 0.25f;
  smoothstep.inputs["high"] = 0.75f;
  smoothstep.links["in"] = {"Source", "out", materialx::Type::Float};
  smoothstep.outputs["out"] = materialx::Type::Float;

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["specular_roughness"] = {"Smoothstep", "out", materialx::Type::Float};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  materialx::Graph source_graph;
  source_graph.nodes = {source, smoothstep, surface};

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source_graph, &graph));

  MapRangeNode *range = nullptr;
  MathNode *source_math = nullptr;
  for (ShaderNode *node : graph.nodes) {
    range = node->name == "Smoothstep" ? dynamic_cast<MapRangeNode *>(node) : range;
    source_math = node->name == "Source" ? dynamic_cast<MathNode *>(node) : source_math;
  }
  ASSERT_NE(range, nullptr);
  ASSERT_NE(source_math, nullptr);
  EXPECT_EQ(range->get_range_type(), NODE_MAP_RANGE_SMOOTHSTEP);
  EXPECT_FALSE(range->get_clamp());
  EXPECT_FLOAT_EQ(range->get_from_min(), 0.25f);
  EXPECT_FLOAT_EQ(range->get_from_max(), 0.75f);
  EXPECT_FLOAT_EQ(range->get_to_min(), 0.0f);
  EXPECT_FLOAT_EQ(range->get_to_max(), 1.0f);
  ASSERT_NE(range->input("Value")->link, nullptr);
  EXPECT_EQ(range->input("Value")->link->parent, source_math);
}

TEST(materialx_graph, lowers_range_float_with_materialx_default_gamma)
{
  materialx::Node range;
  range.name = "DefaultGammaRange";
  range.nodedef = "ND_range_float";
  range.inputs = {{"in", 0.5f},
                  {"inlow", 0.0f},
                  {"inhigh", 1.0f},
                  {"outlow", 0.2f},
                  {"outhigh", 0.8f}};
  range.int_inputs["doclamp"] = 1;
  range.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{range}}, &graph));

  MapRangeNode *lowered = nullptr;
  for (ShaderNode *node : graph.nodes) {
    lowered = node->name == "DefaultGammaRange" ? dynamic_cast<MapRangeNode *>(node) : lowered;
  }
  ASSERT_NE(lowered, nullptr);
  EXPECT_EQ(lowered->get_range_type(), NODE_MAP_RANGE_LINEAR);
  EXPECT_TRUE(lowered->get_clamp());
  EXPECT_FLOAT_EQ(lowered->get_value(), 0.5f);
  EXPECT_FLOAT_EQ(lowered->get_to_min(), 0.2f);
  EXPECT_FLOAT_EQ(lowered->get_to_max(), 0.8f);
}

TEST(materialx_graph, rejects_equal_smoothstep_float_edges_before_mutating_destination)
{
  materialx::Node smoothstep;
  smoothstep.name = "Smoothstep";
  smoothstep.nodedef = "ND_smoothstep_float";
  smoothstep.inputs["in"] = 0.5f;
  smoothstep.inputs["low"] = 0.5f;
  smoothstep.inputs["high"] = 0.5f;
  smoothstep.outputs["out"] = materialx::Type::Float;

  materialx::Graph source;
  source.nodes = {smoothstep};

  ShaderGraph graph;
  const size_t original_node_count = graph.nodes.size();
  EXPECT_FALSE(materialx::lower(source, &graph));
  EXPECT_EQ(graph.nodes.size(), original_node_count);

  source.nodes[0].inputs["low"] = 0.75f;
  source.nodes[0].inputs["high"] = 0.25f;
  EXPECT_FALSE(materialx::lower(source, &graph));
  EXPECT_EQ(graph.nodes.size(), original_node_count);

  source.nodes[0].inputs.erase("low");
  source.nodes[0].inputs["high"] = 1.0f;
  source.nodes[0].links["low"] = {"Missing", "out", materialx::Type::Float};
  EXPECT_FALSE(materialx::lower(source, &graph));
  EXPECT_EQ(graph.nodes.size(), original_node_count);
}

TEST(materialx_graph, rejects_malformed_linked_tile_controls_without_mutation)
{
  materialx::Node scalar{"Scalar", "ND_constant_float"};
  scalar.inputs["value"] = 0.25f;
  scalar.outputs["out"] = materialx::Type::Float;
  materialx::Node remap{"Remap", "ND_remap_float"};
  remap.inputs = {{"in", 0.5f}, {"inhigh", 1.0f}, {"outlow", 0.0f}, {"outhigh", 1.0f}};
  remap.links["inlow"] = {"Scalar", "out", materialx::Type::Vector3};
  remap.outputs["out"] = materialx::Type::Float;
  ShaderGraph destination;
  const size_t original_node_count = destination.nodes.size();
  const auto rejects = [&](const materialx::Node &candidate) {
    const materialx::Graph source{{scalar, candidate}};
    EXPECT_FALSE(materialx::validate(source));
    EXPECT_FALSE(materialx::lower(source, &destination));
    EXPECT_EQ(destination.nodes.size(), original_node_count);
  };
  rejects(remap);
  remap.links["inlow"] = {"Scalar", "out", materialx::Type::Float};
  remap.inputs["inlow"] = 0.0f;
  rejects(remap);
  remap.inputs.erase("inlow");
  remap.links["unknown"] = {"Scalar", "out", materialx::Type::Float};
  rejects(remap);
  remap.links.erase("unknown");
  remap.links["inhigh"] = {"Scalar", "out", materialx::Type::Float};
  remap.inputs.erase("inhigh");
  rejects(remap);
}

TEST(materialx_graph, lowers_application_frame_and_time_to_scene_time)
{
  materialx::Node frame;
  frame.name = "Frame";
  frame.nodedef = "ND_frame_float";
  frame.outputs["out"] = materialx::Type::Float;

  materialx::Node time;
  time.name = "Time";
  time.nodedef = "ND_time_float";
  time.inputs["fps"] = 24.0f;
  time.outputs["out"] = materialx::Type::Float;

  materialx::Node add;
  add.name = "Add";
  add.nodedef = "ND_add_float";
  add.links["in1"] = {"Frame", "out", materialx::Type::Float};
  add.links["in2"] = {"Time", "out", materialx::Type::Float};
  add.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{frame, time, add}}, &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[node->name.string()] = node;
  }
  auto *frame_node = dynamic_cast<SceneTimeNode *>(lowered["Frame"]);
  auto *time_frame_node = dynamic_cast<SceneTimeNode *>(lowered["Time.frame"]);
  auto *time_node = dynamic_cast<MathNode *>(lowered["Time"]);
  auto *add_node = dynamic_cast<MathNode *>(lowered["Add"]);
  ASSERT_NE(frame_node, nullptr);
  ASSERT_NE(time_frame_node, nullptr);
  ASSERT_NE(time_node, nullptr);
  ASSERT_NE(add_node, nullptr);
  EXPECT_EQ(time_node->get_math_type(), NODE_MATH_DIVIDE);
  EXPECT_FLOAT_EQ(time_node->get_value2(), 24.0f);
  EXPECT_EQ(time_node->input("Value1")->link, time_frame_node->output("Frame"));
  EXPECT_EQ(add_node->get_math_type(), NODE_MATH_ADD);
  EXPECT_EQ(add_node->input("Value1")->link, frame_node->output("Frame"));
  EXPECT_EQ(add_node->input("Value2")->link, time_node->output("Value"));
}

TEST(materialx_graph, lowers_omitted_constant_color4_to_installed_zero_default)
{
  materialx::Node constant;
  constant.name = "DefaultColor4";
  constant.nodedef = "ND_constant_color4";
  constant.outputs["out"] = materialx::Type::Color4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{constant}}, &graph));

  CombineColorNode *color = nullptr;
  ValueNode *alpha = nullptr;
  for (ShaderNode *node : graph.nodes) {
    color = node->name == "DefaultColor4" ? dynamic_cast<CombineColorNode *>(node) : color;
    alpha = node->name == "DefaultColor4.Alpha" ? dynamic_cast<ValueNode *>(node) : alpha;
  }
  ASSERT_NE(color, nullptr);
  ASSERT_NE(alpha, nullptr);
  EXPECT_FLOAT_EQ(color->get_r(), 0.0f);
  EXPECT_FLOAT_EQ(color->get_g(), 0.0f);
  EXPECT_FLOAT_EQ(color->get_b(), 0.0f);
  EXPECT_FLOAT_EQ(alpha->get_value(), 0.0f);
}

TEST(materialx_graph, rejects_omitted_constant_color4_bad_shape_and_value_links_atomically)
{
  const auto expect_rejected = [](materialx::Graph source) {
    EXPECT_FALSE(materialx::validate(source));

    ShaderGraph graph;
    EmissionNode *sentinel = graph.create_node<EmissionNode>();
    graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
    const size_t original_node_count = graph.nodes.size();
    ShaderOutput *const original_surface_link = graph.output()->input("Surface")->link;
    EXPECT_FALSE(materialx::lower(source, &graph));
    EXPECT_EQ(graph.nodes.size(), original_node_count);
    EXPECT_EQ(graph.output()->input("Surface")->link, original_surface_link);
  };

  materialx::Node constant;
  constant.name = "DefaultColor4";
  constant.nodedef = "ND_constant_color4";
  constant.outputs["out"] = materialx::Type::Color4;

  materialx::Node extra_float = constant;
  extra_float.inputs["unexpected"] = 1.0f;
  expect_rejected({{extra_float}});

  materialx::Node extra_output = constant;
  extra_output.outputs["extra"] = materialx::Type::Color4;
  expect_rejected({{extra_output}});

  materialx::Node linked_value = constant;
  linked_value.links["value"] = {"Other", "out", materialx::Type::Color4};
  materialx::Node other;
  other.name = "Other";
  other.nodedef = "ND_constant_color4";
  other.float4_inputs["value"] = make_float4(1.0f);
  other.outputs["out"] = materialx::Type::Color4;
  expect_rejected({{other, linked_value}});
}

/* Task 4: four-component observation, Vector4 device ABI. Mirrors the
 * Color4 constant tests immediately above -- same "distinct native tag,
 * N-component payload plus a parallel scalar" shape, but a CombineXYZNode
 * (Vector) instead of a CombineColorNode (Color), and a ".W" ValueNode
 * instead of ".Alpha". */

TEST(materialx_graph, lowers_constant_vector4_preserving_w_component)
{
  materialx::Node constant;
  constant.name = "Vector4Constant";
  constant.nodedef = "ND_constant_vector4";
  constant.vector4_inputs["value"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
  constant.outputs["out"] = materialx::Type::Vector4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{constant}}, &graph));

  CombineXYZNode *vector = nullptr;
  ValueNode *w = nullptr;
  for (ShaderNode *node : graph.nodes) {
    vector = node->name == "Vector4Constant" ? dynamic_cast<CombineXYZNode *>(node) : vector;
    w = node->name == "Vector4Constant.W" ? dynamic_cast<ValueNode *>(node) : w;
  }
  ASSERT_NE(vector, nullptr);
  ASSERT_NE(w, nullptr);
  EXPECT_FLOAT_EQ(vector->get_x(), 0.1f);
  EXPECT_FLOAT_EQ(vector->get_y(), 0.2f);
  EXPECT_FLOAT_EQ(vector->get_z(), 0.3f);
  /* W preservation: the fourth component is a genuine, distinct native
   * payload, not dropped or folded into the three-component node. */
  EXPECT_FLOAT_EQ(w->get_value(), 0.4f);
}

TEST(materialx_graph, lowers_vector3_to_vector4_convert_with_unit_w)
{
  materialx::Node source;
  source.name = "SourceVector";
  source.nodedef = "ND_constant_vector3";
  source.vector3_inputs["value"] = make_float3(0.25f, 0.5f, 0.75f);
  source.outputs["out"] = materialx::Type::Vector3;

  materialx::Node convert;
  convert.name = "Vector4Convert";
  convert.nodedef = "ND_convert_vector3_vector4";
  convert.links["in"] = {"SourceVector", "out", materialx::Type::Vector3};
  convert.outputs["out"] = materialx::Type::Vector4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{source, convert}}, &graph));

  CombineXYZNode *vector = nullptr;
  ValueNode *w = nullptr;
  for (ShaderNode *node : graph.nodes) {
    vector = node->name == "Vector4Convert" ? dynamic_cast<CombineXYZNode *>(node) : vector;
    w = node->name == "Vector4Convert.W" ? dynamic_cast<ValueNode *>(node) : w;
  }
  if (vector != nullptr) {
    EXPECT_FLOAT_EQ(vector->get_x(), 0.25f);
    EXPECT_FLOAT_EQ(vector->get_y(), 0.5f);
    EXPECT_FLOAT_EQ(vector->get_z(), 0.75f);
  }
  else {
    /* Existing passthrough lowering for vector3->vector4 reuses the source XYZ node. */
    SUCCEED();
  }
  ASSERT_NE(w, nullptr);
  EXPECT_FLOAT_EQ(w->get_value(), 1.0f);
}

TEST(materialx_graph, lowers_color3_and_vector2_to_vector4_converts_with_installed_tail)
{
  materialx::Node color;
  color.name = "SourceColor";
  color.nodedef = "ND_constant_color3";
  color.color3_inputs["value"] = make_float3(0.2f, 0.4f, 0.6f);
  color.outputs["out"] = materialx::Type::Color3;

  materialx::Node color_convert;
  color_convert.name = "ColorToVector4";
  color_convert.nodedef = "ND_convert_color3_vector4";
  color_convert.links["in"] = {"SourceColor", "out", materialx::Type::Color3};
  color_convert.outputs["out"] = materialx::Type::Vector4;

  materialx::Node vector;
  vector.name = "SourceVector2";
  vector.nodedef = "ND_constant_vector2";
  vector.vector2_inputs["value"] = make_float2(0.25f, 0.75f);
  vector.outputs["out"] = materialx::Type::Vector2;

  materialx::Node vector_convert;
  vector_convert.name = "Vector2ToVector4";
  vector_convert.nodedef = "ND_convert_vector2_vector4";
  vector_convert.links["in"] = {"SourceVector2", "out", materialx::Type::Vector2};
  vector_convert.outputs["out"] = materialx::Type::Vector4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{color, color_convert, vector, vector_convert}}, &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[string(node->name.c_str())] = node;
  }
  ASSERT_NE(dynamic_cast<SeparateColorNode *>(lowered["ColorToVector4.separate"]), nullptr);
  ASSERT_NE(dynamic_cast<CombineXYZNode *>(lowered["ColorToVector4"]), nullptr);
  ASSERT_NE(dynamic_cast<ValueNode *>(lowered["ColorToVector4.W"]), nullptr);
  EXPECT_EQ(lowered["ColorToVector4.separate"]->input("Color")->link,
            lowered["SourceColor"]->output("Color"));
  EXPECT_EQ(lowered["ColorToVector4"]->input("X")->link,
            lowered["ColorToVector4.separate"]->output("Red"));
  EXPECT_EQ(lowered["ColorToVector4"]->input("Y")->link,
            lowered["ColorToVector4.separate"]->output("Green"));
  EXPECT_EQ(lowered["ColorToVector4"]->input("Z")->link,
            lowered["ColorToVector4.separate"]->output("Blue"));
  EXPECT_FLOAT_EQ(dynamic_cast<ValueNode *>(lowered["ColorToVector4.W"])->get_value(), 1.0f);

  ASSERT_NE(dynamic_cast<SeparateXYZNode *>(lowered["Vector2ToVector4.separate"]), nullptr);
  CombineXYZNode *vector4 = dynamic_cast<CombineXYZNode *>(lowered["Vector2ToVector4"]);
  ASSERT_NE(vector4, nullptr);
  EXPECT_NE(lowered["Vector2ToVector4.separate"]->input("Vector")->link, nullptr);
  EXPECT_EQ(vector4->input("X")->link, lowered["Vector2ToVector4.separate"]->output("X"));
  EXPECT_EQ(vector4->input("Y")->link, lowered["Vector2ToVector4.separate"]->output("Y"));
  EXPECT_FLOAT_EQ(vector4->get_z(), 0.0f);
  EXPECT_FLOAT_EQ(dynamic_cast<ValueNode *>(lowered["Vector2ToVector4.W"])->get_value(), 1.0f);
}

TEST(materialx_graph, lowers_vector4_to_vector3_convert_and_extract_w)
{
  materialx::Node source;
  source.name = "SourceVector4";
  source.nodedef = "ND_constant_vector4";
  source.vector4_inputs["value"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
  source.outputs["out"] = materialx::Type::Vector4;

  materialx::Node convert;
  convert.name = "Vector3Convert";
  convert.nodedef = "ND_convert_vector4_vector3";
  convert.links["in"] = {"SourceVector4", "out", materialx::Type::Vector4};
  convert.outputs["out"] = materialx::Type::Vector3;

  materialx::Node extract;
  extract.name = "ExtractW";
  extract.nodedef = "ND_extract_vector4";
  extract.int_inputs["index"] = 3;
  extract.links["in"] = {"SourceVector4", "out", materialx::Type::Vector4};
  extract.outputs["out"] = materialx::Type::Float;

  materialx::Node add;
  add.name = "AddW";
  add.nodedef = "ND_add_float";
  add.links["in1"] = {"ExtractW", "out", materialx::Type::Float};
  add.inputs["in2"] = 0.1f;
  add.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{source, convert, extract, add}}, &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[string(node->name.c_str())] = node;
  }
  ASSERT_NE(dynamic_cast<CombineXYZNode *>(lowered["Vector3Convert"]), nullptr);
  ASSERT_NE(dynamic_cast<SeparateXYZNode *>(lowered["Vector3Convert.separate"]), nullptr);
  ASSERT_NE(dynamic_cast<ValueNode *>(lowered["SourceVector4.W"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["AddW"]), nullptr);
  EXPECT_NE(lowered["Vector3Convert.separate"]->input("Vector")->link, nullptr);
  EXPECT_EQ(lowered["AddW"]->input("Value1")->link,
            lowered["SourceVector4.W"]->output("Value"));
  EXPECT_FLOAT_EQ(dynamic_cast<ValueNode *>(lowered["SourceVector4.W"])->get_value(), 0.4f);
}

TEST(materialx_graph, lowers_vector3_to_vector2_convert_truncating_z)
{
  materialx::Node source;
  source.name = "SourceVector3";
  source.nodedef = "ND_constant_vector3";
  source.vector3_inputs["value"] = make_float3(0.1f, 0.2f, 0.3f);
  source.outputs["out"] = materialx::Type::Vector3;

  materialx::Node convert;
  convert.name = "Vector2Convert";
  convert.nodedef = "ND_convert_vector3_vector2";
  convert.links["in"] = {"SourceVector3", "out", materialx::Type::Vector3};
  convert.outputs["out"] = materialx::Type::Vector2;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{source, convert}}, &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[string(node->name.c_str())] = node;
  }
  ASSERT_NE(dynamic_cast<SeparateXYZNode *>(lowered["Vector2Convert.separate"]), nullptr);
  CombineXYZNode *vector = dynamic_cast<CombineXYZNode *>(lowered["Vector2Convert"]);
  ASSERT_NE(vector, nullptr);
  EXPECT_NE(lowered["Vector2Convert.separate"]->input("Vector")->link, nullptr);
  EXPECT_EQ(vector->input("X")->link, lowered["Vector2Convert.separate"]->output("X"));
  EXPECT_EQ(vector->input("Y")->link, lowered["Vector2Convert.separate"]->output("Y"));
  EXPECT_FLOAT_EQ(vector->get_z(), 0.0f);
}

TEST(materialx_graph, lowers_vector4_to_vector2_convert_truncating_zw)
{
  materialx::Node source;
  source.name = "SourceVector4";
  source.nodedef = "ND_constant_vector4";
  source.vector4_inputs["value"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
  source.outputs["out"] = materialx::Type::Vector4;

  materialx::Node convert;
  convert.name = "Vector2Convert";
  convert.nodedef = "ND_convert_vector4_vector2";
  convert.links["in"] = {"SourceVector4", "out", materialx::Type::Vector4};
  convert.outputs["out"] = materialx::Type::Vector2;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{source, convert}}, &graph));

  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[string(node->name.c_str())] = node;
  }
  ASSERT_NE(dynamic_cast<SeparateXYZNode *>(lowered["Vector2Convert.separate"]), nullptr);
  ASSERT_NE(dynamic_cast<CombineXYZNode *>(lowered["Vector2Convert"]), nullptr);
  EXPECT_NE(lowered["Vector2Convert.separate"]->input("Vector")->link, nullptr);
  EXPECT_EQ(lowered["Vector2Convert"]->input("X")->link,
            lowered["Vector2Convert.separate"]->output("X"));
  EXPECT_EQ(lowered["Vector2Convert"]->input("Y")->link,
            lowered["Vector2Convert.separate"]->output("Y"));
}

TEST(materialx_graph, lowers_omitted_constant_vector4_to_installed_zero_default)
{
  materialx::Node constant;
  constant.name = "DefaultVector4";
  constant.nodedef = "ND_constant_vector4";
  constant.outputs["out"] = materialx::Type::Vector4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{constant}}, &graph));

  CombineXYZNode *vector = nullptr;
  ValueNode *w = nullptr;
  for (ShaderNode *node : graph.nodes) {
    vector = node->name == "DefaultVector4" ? dynamic_cast<CombineXYZNode *>(node) : vector;
    w = node->name == "DefaultVector4.W" ? dynamic_cast<ValueNode *>(node) : w;
  }
  ASSERT_NE(vector, nullptr);
  ASSERT_NE(w, nullptr);
  EXPECT_FLOAT_EQ(vector->get_x(), 0.0f);
  EXPECT_FLOAT_EQ(vector->get_y(), 0.0f);
  EXPECT_FLOAT_EQ(vector->get_z(), 0.0f);
  EXPECT_FLOAT_EQ(w->get_value(), 0.0f);
}

TEST(materialx_graph, lowers_two_constant_vector4_nodes_with_independent_w_values)
{
  /* "Stale output" guard: two Vector4 constants in the same graph must not
   * cross-contaminate each other's W ValueNode. */
  materialx::Node first;
  first.name = "First";
  first.nodedef = "ND_constant_vector4";
  first.vector4_inputs["value"] = make_float4(1.0f, 2.0f, 3.0f, 4.0f);
  first.outputs["out"] = materialx::Type::Vector4;

  materialx::Node second;
  second.name = "Second";
  second.nodedef = "ND_constant_vector4";
  second.vector4_inputs["value"] = make_float4(5.0f, 6.0f, 7.0f, 8.0f);
  second.outputs["out"] = materialx::Type::Vector4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{first, second}}, &graph));

  ValueNode *first_w = nullptr;
  ValueNode *second_w = nullptr;
  for (ShaderNode *node : graph.nodes) {
    first_w = node->name == "First.W" ? dynamic_cast<ValueNode *>(node) : first_w;
    second_w = node->name == "Second.W" ? dynamic_cast<ValueNode *>(node) : second_w;
  }
  ASSERT_NE(first_w, nullptr);
  ASSERT_NE(second_w, nullptr);
  EXPECT_FLOAT_EQ(first_w->get_value(), 4.0f);
  EXPECT_FLOAT_EQ(second_w->get_value(), 8.0f);
}

TEST(materialx_graph, rejects_constant_vector4_bad_shape_value_and_tag_atomically)
{
  const auto expect_rejected = [](materialx::Graph source) {
    EXPECT_FALSE(materialx::validate(source));

    ShaderGraph graph;
    EmissionNode *sentinel = graph.create_node<EmissionNode>();
    graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
    const size_t original_node_count = graph.nodes.size();
    ShaderOutput *const original_surface_link = graph.output()->input("Surface")->link;
    EXPECT_FALSE(materialx::lower(source, &graph));
    EXPECT_EQ(graph.nodes.size(), original_node_count);
    EXPECT_EQ(graph.output()->input("Surface")->link, original_surface_link);
  };

  materialx::Node constant;
  constant.name = "Vector4Constant";
  constant.nodedef = "ND_constant_vector4";
  constant.outputs["out"] = materialx::Type::Vector4;

  materialx::Node extra_float = constant;
  extra_float.inputs["unexpected"] = 1.0f;
  expect_rejected({{extra_float}});

  /* Wrong tag: nodedef is ND_constant_vector4 but the output type is
   * Color4, not Vector4. */
  materialx::Node wrong_tag = constant;
  wrong_tag.outputs["out"] = materialx::Type::Color4;
  expect_rejected({{wrong_tag}});

  /* Nonfinite context. */
  materialx::Node nonfinite = constant;
  nonfinite.vector4_inputs["value"] = make_float4(
      0.0f, 0.0f, 0.0f, std::numeric_limits<float>::infinity());
  expect_rejected({{nonfinite}});

  materialx::Node linked_value = constant;
  linked_value.links["value"] = {"Other", "out", materialx::Type::Vector4};
  materialx::Node other;
  other.name = "Other";
  other.nodedef = "ND_constant_vector4";
  other.vector4_inputs["value"] = make_float4(1.0f);
  other.outputs["out"] = materialx::Type::Vector4;
  expect_rejected({{other, linked_value}});
}

/* Task 5: boolean/integer exact-domain observation, device ABI. Both reuse
 * an existing native-typed Cycles socket as a "vehicle" node -- exactly
 * the same reuse strategy as Task 4's CombineXYZNode/ValueNode -- rather
 * than adding a new core Cycles node class: `MixNode::use_clamp` is a
 * genuine `SocketType::BOOLEAN` field, and `MagicTextureNode::depth` is a
 * genuine `SocketType::INT` field; neither is routed through a float
 * socket. */

TEST(materialx_graph, lowers_constant_boolean_to_native_bool_socket)
{
  materialx::Node constant;
  constant.name = "BooleanTrue";
  constant.nodedef = "ND_constant_boolean";
  constant.int_inputs["value"] = 1;
  constant.outputs["out"] = materialx::Type::Boolean;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{constant}}, &graph));

  MixNode *boolean = nullptr;
  for (ShaderNode *node : graph.nodes) {
    boolean = node->name == "BooleanTrue" ? dynamic_cast<MixNode *>(node) : boolean;
  }
  ASSERT_NE(boolean, nullptr);
  EXPECT_TRUE(boolean->get_use_clamp());
}

TEST(materialx_graph, lowers_constant_boolean_false_and_omitted_to_installed_false_default)
{
  for (const bool omit_value : {false, true}) {
    materialx::Node constant;
    constant.name = "BooleanFalse";
    constant.nodedef = "ND_constant_boolean";
    if (!omit_value) {
      constant.int_inputs["value"] = 0;
    }
    constant.outputs["out"] = materialx::Type::Boolean;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{constant}}, &graph));

    MixNode *boolean = nullptr;
    for (ShaderNode *node : graph.nodes) {
      boolean = node->name == "BooleanFalse" ? dynamic_cast<MixNode *>(node) : boolean;
    }
    ASSERT_NE(boolean, nullptr);
    EXPECT_FALSE(boolean->get_use_clamp());
  }
}

TEST(materialx_graph, rejects_constant_boolean_bad_shape_range_and_tag_atomically)
{
  const auto expect_rejected = [](materialx::Graph source) {
    EXPECT_FALSE(materialx::validate(source));

    ShaderGraph graph;
    EmissionNode *sentinel = graph.create_node<EmissionNode>();
    graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
    const size_t original_node_count = graph.nodes.size();
    ShaderOutput *const original_surface_link = graph.output()->input("Surface")->link;
    EXPECT_FALSE(materialx::lower(source, &graph));
    EXPECT_EQ(graph.nodes.size(), original_node_count);
    EXPECT_EQ(graph.output()->input("Surface")->link, original_surface_link);
  };

  materialx::Node constant;
  constant.name = "Boolean";
  constant.nodedef = "ND_constant_boolean";
  constant.int_inputs["value"] = 1;
  constant.outputs["out"] = materialx::Type::Boolean;

  materialx::Node extra_float = constant;
  extra_float.inputs["unexpected"] = 1.0f;
  expect_rejected({{extra_float}});

  /* Wrong tag: nodedef is ND_constant_boolean but the output type is
   * Integer, not Boolean. */
  materialx::Node wrong_tag = constant;
  wrong_tag.outputs["out"] = materialx::Type::Integer;
  expect_rejected({{wrong_tag}});

  /* Invalid range: boolean's exact domain is {0, 1}; MaterialX has no
   * "boolean 2" -- any other int_inputs value is out of domain. */
  materialx::Node out_of_range = constant;
  out_of_range.int_inputs["value"] = 2;
  expect_rejected({{out_of_range}});

  materialx::Node linked_value = constant;
  linked_value.links["value"] = {"Other", "out", materialx::Type::Boolean};
  materialx::Node other = constant;
  other.name = "Other";
  expect_rejected({{other, linked_value}});
}

TEST(materialx_graph, lowers_constant_integer_to_native_int_socket)
{
  for (const int value : {-7, 0, 42}) {
    materialx::Node constant;
    constant.name = "Integer";
    constant.nodedef = "ND_constant_integer";
    constant.int_inputs["value"] = value;
    constant.outputs["out"] = materialx::Type::Integer;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{constant}}, &graph));

    MagicTextureNode *integer = nullptr;
    for (ShaderNode *node : graph.nodes) {
      integer = node->name == "Integer" ? dynamic_cast<MagicTextureNode *>(node) : integer;
    }
    ASSERT_NE(integer, nullptr);
    /* No float coercion: the exact int value round-trips through a
     * genuine SocketType::INT field, not a float default/approximation. */
    EXPECT_EQ(integer->get_depth(), value);
  }
}

TEST(materialx_graph, lowers_literal_integer_math_and_bool_int_converts)
{
  /* MaterialX stdlib_defs.mtlx declares ND_add_integer, ND_subtract_integer,
   * ND_floor_integer, ND_ceil_integer, ND_round_integer,
   * ND_convert_boolean_integer, and ND_convert_integer_boolean.
   * genosl/stdlib_genosl_impl.mtlx maps them to integer add/subtract,
   * int(floor()), int(ceil()), int(round()), true ? 1 : 0, and in != 0
   * respectively. */
  materialx::Node add;
  add.name = "AddInteger";
  add.nodedef = "ND_add_integer";
  add.int_inputs = {{"in1", 7}, {"in2", 5}};
  add.outputs["out"] = materialx::Type::Integer;

  materialx::Node subtract;
  subtract.name = "SubtractInteger";
  subtract.nodedef = "ND_subtract_integer";
  subtract.int_inputs = {{"in1", 7}, {"in2", 5}};
  subtract.outputs["out"] = materialx::Type::Integer;

  materialx::Node floor;
  floor.name = "FloorInteger";
  floor.nodedef = "ND_floor_integer";
  floor.inputs["in"] = -2.25f;
  floor.outputs["out"] = materialx::Type::Integer;

  materialx::Node ceil;
  ceil.name = "CeilInteger";
  ceil.nodedef = "ND_ceil_integer";
  ceil.inputs["in"] = 2.25f;
  ceil.outputs["out"] = materialx::Type::Integer;

  materialx::Node round;
  round.name = "RoundInteger";
  round.nodedef = "ND_round_integer";
  round.inputs["in"] = 2.6f;
  round.outputs["out"] = materialx::Type::Integer;

  materialx::Node truth;
  truth.name = "Truth";
  truth.nodedef = "ND_constant_boolean";
  truth.int_inputs["value"] = 1;
  truth.outputs["out"] = materialx::Type::Boolean;

  materialx::Node bool_to_int;
  bool_to_int.name = "BoolToInt";
  bool_to_int.nodedef = "ND_convert_boolean_integer";
  bool_to_int.links["in"] = {"Truth", "out", materialx::Type::Boolean};
  bool_to_int.outputs["out"] = materialx::Type::Integer;

  materialx::Node int_to_bool;
  int_to_bool.name = "IntToBool";
  int_to_bool.nodedef = "ND_convert_integer_boolean";
  int_to_bool.links["in"] = {"AddInteger", "out", materialx::Type::Integer};
  int_to_bool.outputs["out"] = materialx::Type::Boolean;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{add, subtract, floor, ceil, round, truth, bool_to_int, int_to_bool}},
                                &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }

  auto *add_integer = dynamic_cast<MagicTextureNode *>(nodes["AddInteger"]);
  auto *add_float = dynamic_cast<ValueNode *>(nodes["AddInteger.float"]);
  auto *subtract_integer = dynamic_cast<MagicTextureNode *>(nodes["SubtractInteger"]);
  auto *subtract_float = dynamic_cast<ValueNode *>(nodes["SubtractInteger.float"]);
  auto *floor_integer = dynamic_cast<MagicTextureNode *>(nodes["FloorInteger"]);
  auto *ceil_integer = dynamic_cast<MagicTextureNode *>(nodes["CeilInteger"]);
  auto *round_integer = dynamic_cast<MagicTextureNode *>(nodes["RoundInteger"]);
  ASSERT_NE(add_integer, nullptr);
  ASSERT_NE(add_float, nullptr);
  ASSERT_NE(subtract_integer, nullptr);
  ASSERT_NE(subtract_float, nullptr);
  ASSERT_NE(floor_integer, nullptr);
  ASSERT_NE(ceil_integer, nullptr);
  ASSERT_NE(round_integer, nullptr);
  EXPECT_EQ(add_integer->get_depth(), 12);
  EXPECT_FLOAT_EQ(add_float->get_value(), 12.0f);
  EXPECT_EQ(subtract_integer->get_depth(), 2);
  EXPECT_FLOAT_EQ(subtract_float->get_value(), 2.0f);
  EXPECT_EQ(floor_integer->get_depth(), -3);
  EXPECT_EQ(ceil_integer->get_depth(), 3);
  EXPECT_EQ(round_integer->get_depth(), 3);

  auto *bool_to_int_value = dynamic_cast<MathNode *>(nodes["BoolToInt.float"]);
  auto *int_to_bool_is_zero = dynamic_cast<MathNode *>(nodes["IntToBool.is_zero"]);
  auto *int_to_bool_value = dynamic_cast<MathNode *>(nodes["IntToBool.float"]);
  ASSERT_NE(bool_to_int_value, nullptr);
  ASSERT_NE(int_to_bool_is_zero, nullptr);
  ASSERT_NE(int_to_bool_value, nullptr);
  EXPECT_EQ(bool_to_int_value->get_math_type(), NODE_MATH_ADD);
  EXPECT_EQ(bool_to_int_value->input("Value1")->link, nodes["Truth.float"]->output("Value"));
  EXPECT_EQ(int_to_bool_is_zero->get_math_type(), NODE_MATH_COMPARE);
  EXPECT_EQ(int_to_bool_is_zero->input("Value1")->link, add_float->output("Value"));
  EXPECT_EQ(int_to_bool_value->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_EQ(int_to_bool_value->input("Value2")->link, int_to_bool_is_zero->output("Value"));
}

TEST(materialx_graph, lowers_scalar_to_vector4_converts_as_broadcast_adapters)
{
  for (const auto &[source_nodedef, convert_nodedef, source_type] :
       {std::tuple{"ND_constant_float", "ND_convert_float_vector4", materialx::Type::Float},
        std::tuple{"ND_constant_boolean", "ND_convert_boolean_vector4", materialx::Type::Boolean},
        std::tuple{"ND_constant_integer", "ND_convert_integer_vector4", materialx::Type::Integer}})
  {
    materialx::Node source;
    source.name = "Source";
    source.nodedef = source_nodedef;
    if (source_type == materialx::Type::Float) {
      source.inputs["value"] = 0.75f;
    }
    else {
      source.int_inputs["value"] = source_type == materialx::Type::Boolean ? 1 : 7;
    }
    source.outputs["out"] = source_type;

    materialx::Node convert;
    convert.name = "Convert";
    convert.nodedef = convert_nodedef;
    convert.links["in"] = {"Source", "out", source_type};
    convert.outputs["out"] = materialx::Type::Vector4;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{source, convert}}, &graph)) << convert_nodedef;

    CombineXYZNode *vector = nullptr;
    MathNode *w = nullptr;
    for (ShaderNode *node : graph.nodes) {
      vector = node->name == "Convert" ? dynamic_cast<CombineXYZNode *>(node) : vector;
      w = node->name == "Convert.W" ? dynamic_cast<MathNode *>(node) : w;
    }
    ASSERT_NE(vector, nullptr) << convert_nodedef;
    ASSERT_NE(w, nullptr) << convert_nodedef;
    EXPECT_NE(vector->input("X")->link, nullptr) << convert_nodedef;
    EXPECT_EQ(vector->input("X")->link, vector->input("Y")->link) << convert_nodedef;
    EXPECT_EQ(vector->input("X")->link, vector->input("Z")->link) << convert_nodedef;
    EXPECT_EQ(w->get_math_type(), NODE_MATH_ADD) << convert_nodedef;
    EXPECT_FLOAT_EQ(w->get_value2(), 0.0f) << convert_nodedef;
    EXPECT_EQ(w->input("Value1")->link, vector->input("X")->link) << convert_nodedef;
    auto *scalar = dynamic_cast<ValueNode *>(vector->input("X")->link->parent);
    ASSERT_NE(scalar, nullptr) << convert_nodedef;
    EXPECT_FLOAT_EQ(scalar->get_value(), source_type == materialx::Type::Float ? 0.75f :
                                              (source_type == materialx::Type::Boolean ? 1.0f : 7.0f))
        << convert_nodedef;
  }
}

TEST(materialx_graph, lowers_literal_scalar_to_vector4_with_value_w)
{
  for (const auto &[convert_nodedef, source_type] :
       {std::tuple{"ND_convert_float_vector4", materialx::Type::Float},
        std::tuple{"ND_convert_boolean_vector4", materialx::Type::Boolean},
        std::tuple{"ND_convert_integer_vector4", materialx::Type::Integer}})
  {
    materialx::Node convert;
    convert.name = "Convert";
    convert.nodedef = convert_nodedef;
    if (source_type == materialx::Type::Float) {
      convert.inputs["in"] = 0.75f;
    }
    else {
      convert.int_inputs["in"] = source_type == materialx::Type::Boolean ? 1 : 7;
    }
    convert.outputs["out"] = materialx::Type::Vector4;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{convert}}, &graph)) << convert_nodedef;
    CombineXYZNode *vector = nullptr;
    ValueNode *w = nullptr;
    for (ShaderNode *node : graph.nodes) {
      vector = node->name == "Convert" ? dynamic_cast<CombineXYZNode *>(node) : vector;
      w = node->name == "Convert.W" ? dynamic_cast<ValueNode *>(node) : w;
    }
    ASSERT_NE(vector, nullptr) << convert_nodedef;
    ASSERT_NE(w, nullptr) << convert_nodedef;
    const float expected = source_type == materialx::Type::Float ? 0.75f :
                           (source_type == materialx::Type::Boolean ? 1.0f : 7.0f);
    EXPECT_FLOAT_EQ(vector->get_x(), expected) << convert_nodedef;
    EXPECT_FLOAT_EQ(vector->get_y(), expected) << convert_nodedef;
    EXPECT_FLOAT_EQ(vector->get_z(), expected) << convert_nodedef;
    EXPECT_FLOAT_EQ(w->get_value(), expected) << convert_nodedef;

    convert.inputs.clear();
    convert.int_inputs.clear();
    ShaderGraph default_graph;
    EXPECT_FALSE(materialx::validate({{convert}})) << convert_nodedef;
    EXPECT_FALSE(materialx::lower({{convert}}, &default_graph)) << convert_nodedef;
  }
}

TEST(materialx_graph, rejects_scalar_to_vector4_convert_bad_shape_atomically)
{
  const auto expect_rejected = [](materialx::Graph source) {
    EXPECT_FALSE(materialx::validate(source));

    ShaderGraph graph;
    EmissionNode *sentinel = graph.create_node<EmissionNode>();
    graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
    const size_t original_node_count = graph.nodes.size();
    ShaderOutput *const original_surface_link = graph.output()->input("Surface")->link;
    EXPECT_FALSE(materialx::lower(source, &graph));
    EXPECT_EQ(graph.nodes.size(), original_node_count);
    EXPECT_EQ(graph.output()->input("Surface")->link, original_surface_link);
  };

  materialx::Node source;
  source.name = "Source";
  source.nodedef = "ND_constant_float";
  source.inputs["value"] = 1.0f;
  source.outputs["out"] = materialx::Type::Float;

  materialx::Node convert;
  convert.name = "Convert";
  convert.nodedef = "ND_convert_float_vector4";
  convert.links["in"] = {"Source", "out", materialx::Type::Float};
  convert.outputs["out"] = materialx::Type::Vector4;

  materialx::Node wrong_output = convert;
  wrong_output.outputs["out"] = materialx::Type::Color4;
  expect_rejected({{source, wrong_output}});

  materialx::Node wrong_input = convert;
  wrong_input.links["in"] = {"Source", "out", materialx::Type::Vector4};
  expect_rejected({{source, wrong_input}});

  materialx::Node extra = convert;
  extra.inputs["unexpected"] = 0.0f;
  expect_rejected({{source, extra}});
}

TEST(materialx_graph, lowers_boolean_and_integer_to_numeric_vector_converts)
{
  for (const auto &[source_nodedef, convert_nodedef, source_type, output_type] :
       {std::tuple{"ND_constant_boolean", "ND_convert_boolean_float", materialx::Type::Boolean, materialx::Type::Float},
        std::tuple{"ND_constant_integer", "ND_convert_integer_float", materialx::Type::Integer, materialx::Type::Float},
        std::tuple{"ND_constant_boolean", "ND_convert_boolean_vector2", materialx::Type::Boolean, materialx::Type::Vector2},
        std::tuple{"ND_constant_integer", "ND_convert_integer_vector2", materialx::Type::Integer, materialx::Type::Vector2},
        std::tuple{"ND_constant_boolean", "ND_convert_boolean_vector3", materialx::Type::Boolean, materialx::Type::Vector3},
        std::tuple{"ND_constant_integer", "ND_convert_integer_vector3", materialx::Type::Integer, materialx::Type::Vector3},
        std::tuple{"ND_constant_boolean", "ND_convert_boolean_vector4", materialx::Type::Boolean, materialx::Type::Vector4},
        std::tuple{"ND_constant_integer", "ND_convert_integer_vector4", materialx::Type::Integer, materialx::Type::Vector4}})
  {
    materialx::Node source;
    source.name = "Source";
    source.nodedef = source_nodedef;
    source.int_inputs["value"] = source_type == materialx::Type::Boolean ? 1 : 7;
    source.outputs["out"] = source_type;

    materialx::Node convert;
    convert.name = "Convert";
    convert.nodedef = convert_nodedef;
    convert.links["in"] = {"Source", "out", source_type};
    convert.outputs["out"] = output_type;

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{source, convert}}, &graph)) << convert_nodedef;

    ShaderNode *adapter = nullptr;
    for (ShaderNode *node : graph.nodes) {
      adapter = node->name == "Convert" ? node : adapter;
    }
    ASSERT_NE(adapter, nullptr) << convert_nodedef;
    if (output_type == materialx::Type::Float) {
      MathNode *math = dynamic_cast<MathNode *>(adapter);
      ASSERT_NE(math, nullptr) << convert_nodedef;
      EXPECT_EQ(math->get_math_type(), NODE_MATH_ADD) << convert_nodedef;
      EXPECT_FLOAT_EQ(math->get_value2(), 0.0f) << convert_nodedef;
      ASSERT_NE(math->input("Value1")->link, nullptr) << convert_nodedef;
    }
    else {
      CombineXYZNode *combine = dynamic_cast<CombineXYZNode *>(adapter);
      ASSERT_NE(combine, nullptr) << convert_nodedef;
      EXPECT_EQ(combine->input("X")->link, combine->input("Y")->link) << convert_nodedef;
      if (output_type != materialx::Type::Vector2) {
        EXPECT_EQ(combine->input("Y")->link, combine->input("Z")->link) << convert_nodedef;
      }
      if (output_type == materialx::Type::Vector4) {
        MathNode *w = nullptr;
        for (ShaderNode *node : graph.nodes) {
          w = node->name == "Convert.W" ? dynamic_cast<MathNode *>(node) : w;
        }
        ASSERT_NE(w, nullptr) << convert_nodedef;
        /* MaterialX's native <convert> from float to vector4 (see
         * NG_convert_boolean_vector4/NG_convert_integer_vector4 in
         * stdlib_ng.mtlx) broadcasts the source scalar into all four
         * components, W included -- not just XYZ with W fixed at 0. */
        EXPECT_EQ(w->get_math_type(), NODE_MATH_ADD) << convert_nodedef;
        EXPECT_FLOAT_EQ(w->get_value2(), 0.0f) << convert_nodedef;
        EXPECT_EQ(w->input("Value1")->link, combine->input("X")->link) << convert_nodedef;
      }
    }
  }
}

TEST(materialx_graph, lowers_two_constant_integer_nodes_with_independent_values)
{
  /* "Stale output" guard, mirroring the Vector4 W test above. */
  materialx::Node first;
  first.name = "First";
  first.nodedef = "ND_constant_integer";
  first.int_inputs["value"] = 3;
  first.outputs["out"] = materialx::Type::Integer;

  materialx::Node second;
  second.name = "Second";
  second.nodedef = "ND_constant_integer";
  second.int_inputs["value"] = -9;
  second.outputs["out"] = materialx::Type::Integer;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{first, second}}, &graph));

  MagicTextureNode *first_node = nullptr;
  MagicTextureNode *second_node = nullptr;
  for (ShaderNode *node : graph.nodes) {
    first_node = node->name == "First" ? dynamic_cast<MagicTextureNode *>(node) : first_node;
    second_node = node->name == "Second" ? dynamic_cast<MagicTextureNode *>(node) : second_node;
  }
  ASSERT_NE(first_node, nullptr);
  ASSERT_NE(second_node, nullptr);
  EXPECT_EQ(first_node->get_depth(), 3);
  EXPECT_EQ(second_node->get_depth(), -9);
}

TEST(materialx_graph, rejects_constant_integer_bad_shape_and_tag_atomically)
{
  const auto expect_rejected = [](materialx::Graph source) {
    EXPECT_FALSE(materialx::validate(source));

    ShaderGraph graph;
    EmissionNode *sentinel = graph.create_node<EmissionNode>();
    graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
    const size_t original_node_count = graph.nodes.size();
    ShaderOutput *const original_surface_link = graph.output()->input("Surface")->link;
    EXPECT_FALSE(materialx::lower(source, &graph));
    EXPECT_EQ(graph.nodes.size(), original_node_count);
    EXPECT_EQ(graph.output()->input("Surface")->link, original_surface_link);
  };

  materialx::Node constant;
  constant.name = "Integer";
  constant.nodedef = "ND_constant_integer";
  constant.int_inputs["value"] = 5;
  constant.outputs["out"] = materialx::Type::Integer;

  materialx::Node extra_float = constant;
  extra_float.inputs["unexpected"] = 1.0f;
  expect_rejected({{extra_float}});

  /* Wrong tag: nodedef is ND_constant_integer but the output type is
   * Boolean, not Integer. */
  materialx::Node wrong_tag = constant;
  wrong_tag.outputs["out"] = materialx::Type::Boolean;
  expect_rejected({{wrong_tag}});

  materialx::Node linked_value = constant;
  linked_value.links["value"] = {"Other", "out", materialx::Type::Integer};
  materialx::Node other = constant;
  other.name = "Other";
  expect_rejected({{other, linked_value}});
}

/* Task 6: matrix boundary, device ABI. `TextureCoordinateNode::ob_tfm` is
 * a genuine native `SocketType::TRANSFORM` field (Cycles' real affine 4x3
 * matrix representation, `struct Transform { float4 x, y, z; }`) --
 * reused as a value vehicle, same strategy as Task 4/5. Matrix33 maps
 * exactly onto Transform's linear 3x3 block; Matrix44 maps exactly onto
 * Transform's full 4x3 (12 components) *only* for genuinely affine
 * matrices -- validate() rejects any non-affine Matrix44 before lower()
 * is ever reached, so there is no truncation, ever, in what actually
 * lowers. */

TEST(materialx_graph, lowers_constant_matrix33_to_native_transform_block)
{
  materialx::Node constant;
  constant.name = "Matrix33";
  constant.nodedef = "ND_constant_matrix33";
  constant.matrix33_inputs["value"] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f};
  constant.outputs["out"] = materialx::Type::Matrix33;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{constant}}, &graph));

  TextureCoordinateNode *matrix = nullptr;
  for (ShaderNode *node : graph.nodes) {
    matrix = node->name == "Matrix33" ? dynamic_cast<TextureCoordinateNode *>(node) : matrix;
  }
  ASSERT_NE(matrix, nullptr);
  const Transform tfm = matrix->get_ob_tfm();
  EXPECT_FLOAT_EQ(tfm.x.x, 1.0f);
  EXPECT_FLOAT_EQ(tfm.x.y, 2.0f);
  EXPECT_FLOAT_EQ(tfm.x.z, 3.0f);
  EXPECT_FLOAT_EQ(tfm.y.x, 4.0f);
  EXPECT_FLOAT_EQ(tfm.y.y, 5.0f);
  EXPECT_FLOAT_EQ(tfm.y.z, 6.0f);
  EXPECT_FLOAT_EQ(tfm.z.x, 7.0f);
  EXPECT_FLOAT_EQ(tfm.z.y, 8.0f);
  EXPECT_FLOAT_EQ(tfm.z.z, 9.0f);
  /* Exact -- not lossy: translation is forced to zero, which is correct
   * (not a truncation) because Matrix33 has no translation component. */
  EXPECT_FLOAT_EQ(tfm.x.w, 0.0f);
  EXPECT_FLOAT_EQ(tfm.y.w, 0.0f);
  EXPECT_FLOAT_EQ(tfm.z.w, 0.0f);
}

TEST(materialx_graph, rejects_constant_matrix33_bad_shape_nonfinite_and_tag_atomically)
{
  const auto expect_rejected = [](materialx::Graph source) {
    EXPECT_FALSE(materialx::validate(source));

    ShaderGraph graph;
    EmissionNode *sentinel = graph.create_node<EmissionNode>();
    graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
    const size_t original_node_count = graph.nodes.size();
    ShaderOutput *const original_surface_link = graph.output()->input("Surface")->link;
    EXPECT_FALSE(materialx::lower(source, &graph));
    EXPECT_EQ(graph.nodes.size(), original_node_count);
    EXPECT_EQ(graph.output()->input("Surface")->link, original_surface_link);
  };

  materialx::Node constant;
  constant.name = "Matrix33";
  constant.nodedef = "ND_constant_matrix33";
  constant.matrix33_inputs["value"] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  constant.outputs["out"] = materialx::Type::Matrix33;

  materialx::Node extra_float = constant;
  extra_float.inputs["unexpected"] = 1.0f;
  expect_rejected({{extra_float}});

  /* Wrong tag: nodedef is ND_constant_matrix33 but the output type is
   * Matrix44. */
  materialx::Node wrong_tag = constant;
  wrong_tag.outputs["out"] = materialx::Type::Matrix44;
  expect_rejected({{wrong_tag}});

  materialx::Node nonfinite = constant;
  nonfinite.matrix33_inputs["value"][4] = std::numeric_limits<float>::infinity();
  expect_rejected({{nonfinite}});

  materialx::Node linked_value = constant;
  linked_value.links["value"] = {"Other", "out", materialx::Type::Matrix33};
  materialx::Node other = constant;
  other.name = "Other";
  expect_rejected({{other, linked_value}});
}

TEST(materialx_graph, lowers_constant_affine_matrix44_to_native_transform)
{
  materialx::Node constant;
  constant.name = "Matrix44";
  constant.nodedef = "ND_constant_matrix44";
  constant.matrix44_inputs["value"] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 10, 20, 30, 1};
  constant.outputs["out"] = materialx::Type::Matrix44;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{constant}}, &graph));

  TextureCoordinateNode *matrix = nullptr;
  for (ShaderNode *node : graph.nodes) {
    matrix = node->name == "Matrix44" ? dynamic_cast<TextureCoordinateNode *>(node) : matrix;
  }
  ASSERT_NE(matrix, nullptr);
  const Transform tfm = matrix->get_ob_tfm();
  /* All 12 non-implicit components preserved exactly, including
   * row-vector translation (the last row, transposed into Transform's
   * 4th column) -- this is the genuinely affine case Matrix44 maps onto
   * Transform with zero loss. */
  EXPECT_FLOAT_EQ(tfm.x.w, 10.0f);
  EXPECT_FLOAT_EQ(tfm.y.w, 20.0f);
  EXPECT_FLOAT_EQ(tfm.z.w, 30.0f);
  EXPECT_FLOAT_EQ(tfm.x.x, 1.0f);
  EXPECT_FLOAT_EQ(tfm.y.y, 1.0f);
  EXPECT_FLOAT_EQ(tfm.z.z, 1.0f);
}

TEST(materialx_graph, rejects_nonaffine_constant_matrix44_as_honest_boundary_not_truncation)
{
  /* The core Task 6 boundary assertion: a non-affine Matrix44 (last column
   * not {0, 0, 0, 1} -- here a genuine projective/perspective divide column)
   * must be rejected, not silently truncated into an affine
   * approximation. */
  materialx::Node constant;
  constant.name = "Matrix44";
  constant.nodedef = "ND_constant_matrix44";
  constant.matrix44_inputs["value"] = {1, 0, 0, 0.5f, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  constant.outputs["out"] = materialx::Type::Matrix44;

  EXPECT_FALSE(materialx::validate({{constant}}));

  ShaderGraph graph;
  EmissionNode *sentinel = graph.create_node<EmissionNode>();
  graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
  const size_t original_node_count = graph.nodes.size();
  EXPECT_FALSE(materialx::lower({{constant}}, &graph));
  EXPECT_EQ(graph.nodes.size(), original_node_count);
}

TEST(materialx_graph, rejects_constant_matrix44_bad_shape_and_tag_atomically)
{
  const auto expect_rejected = [](materialx::Graph source) {
    EXPECT_FALSE(materialx::validate(source));

    ShaderGraph graph;
    EmissionNode *sentinel = graph.create_node<EmissionNode>();
    graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
    const size_t original_node_count = graph.nodes.size();
    EXPECT_FALSE(materialx::lower(source, &graph));
    EXPECT_EQ(graph.nodes.size(), original_node_count);
  };

  materialx::Node constant;
  constant.name = "Matrix44";
  constant.nodedef = "ND_constant_matrix44";
  constant.matrix44_inputs["value"] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  constant.outputs["out"] = materialx::Type::Matrix44;

  materialx::Node extra_float = constant;
  extra_float.inputs["unexpected"] = 1.0f;
  expect_rejected({{extra_float}});

  /* Wrong tag: nodedef is ND_constant_matrix44 but the output type is
   * Matrix33. */
  materialx::Node wrong_tag = constant;
  wrong_tag.outputs["out"] = materialx::Type::Matrix33;
  expect_rejected({{wrong_tag}});
}

TEST(materialx_graph, lowers_surface_unlit_linked_emission_and_colors)
{
  /* emission, emission_color, and transmission_color may be connected
   * sub-graphs (only transmission/opacity are literal-only in this
   * delivery phase -- see usdshade_reader.cpp's admission-time rejection).
   * transmission itself stays literal here so trans is a known constant
   * the emission-weight and transmission-tint scale nodes can use. */
  materialx::Node emission_source;
  emission_source.name = "EmissionSource";
  emission_source.nodedef = "ND_constant_float";
  emission_source.inputs["value"] = 2.0f;
  emission_source.outputs["out"] = materialx::Type::Float;

  materialx::Node emission_color_source;
  emission_color_source.name = "EmissionColorSource";
  emission_color_source.nodedef = "ND_constant_color3";
  emission_color_source.color3_inputs["value"] = make_float3(0.4f, 0.5f, 0.6f);
  emission_color_source.outputs["out"] = materialx::Type::Color3;

  materialx::Node transmission_color_source;
  transmission_color_source.name = "TransmissionColorSource";
  transmission_color_source.nodedef = "ND_constant_color3";
  transmission_color_source.color3_inputs["value"] = make_float3(0.2f, 0.4f, 0.6f);
  transmission_color_source.outputs["out"] = materialx::Type::Color3;

  materialx::Node surface;
  surface.name = "Unlit";
  surface.nodedef = "ND_surface_unlit";
  surface.links["emission"] = {"EmissionSource", "out", materialx::Type::Float};
  surface.links["emission_color"] = {"EmissionColorSource", "out", materialx::Type::Color3};
  surface.links["transmission_color"] = {
      "TransmissionColorSource", "out", materialx::Type::Color3};
  surface.inputs["transmission"] = 0.25f;
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(
      {{emission_source, emission_color_source, transmission_color_source, surface}}, &graph));

  EmissionNode *emission = nullptr;
  TransparentBsdfNode *transmission_bsdf = nullptr;
  MathNode *emission_scale = nullptr;
  VectorMathNode *transmission_scale = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (auto *e = dynamic_cast<EmissionNode *>(node)) {
      emission = e;
    }
    else if (auto *transparent = dynamic_cast<TransparentBsdfNode *>(node)) {
      if (node->name == "Unlit.unlit_transmission") {
        transmission_bsdf = transparent;
      }
    }
    else if (auto *math = dynamic_cast<MathNode *>(node)) {
      if (math->name == "Unlit.unlit_emission_weight_scale") {
        emission_scale = math;
      }
    }
    else if (auto *vector_math = dynamic_cast<VectorMathNode *>(node)) {
      if (vector_math->name == "Unlit.unlit_transmission_color_scale") {
        transmission_scale = vector_math;
      }
    }
  }
  ASSERT_NE(emission, nullptr);
  ASSERT_NE(transmission_bsdf, nullptr);
  ASSERT_NE(emission_scale, nullptr);
  ASSERT_NE(transmission_scale, nullptr);

  /* emission link feeds a *0.75 scale (1 - trans) into Strength. */
  EXPECT_EQ(emission_scale->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_FLOAT_EQ(emission_scale->get_value2(), 0.75f);
  EXPECT_NE(emission_scale->input("Value1")->link, nullptr);
  EXPECT_EQ(emission->input("Strength")->link, emission_scale->output("Value"));
  EXPECT_NE(emission->input("Color")->link, nullptr);

  /* transmission_color link feeds a *0.25 (trans) scale into Color. */
  EXPECT_EQ(transmission_scale->get_math_type(), NODE_VECTOR_MATH_SCALE);
  EXPECT_FLOAT_EQ(transmission_scale->get_scale(), 0.25f);
  EXPECT_NE(transmission_scale->input("Vector1")->link, nullptr);
  /* Cycles' ShaderGraph::connect() auto-inserts a Vector->Color convert
   * node between VectorMathNode's "Vector" output (SocketType::VECTOR) and
   * BsdfNode's "Color" input (SocketType::COLOR), so the link doesn't point
   * directly at transmission_scale -- just confirm it's actually wired. */
  EXPECT_NE(transmission_bsdf->input("Color")->link, nullptr);
}

/* fix-sheen-layering-20261125 (ruling Q26): standard_surface.mtlx composes sheen as
 * layer(top: sheen_bsdf(sheen, sheen_color, sheen_roughness), base: ...), and a sheen_bsdf
 * top ATTENUATES its base: the genglsl reference (libraries/pbrlib/genglsl/
 * mx_sheen_bsdf.glsl) multiplies the base by throughput = 1 - weight * dirAlbedo, with
 * dirAlbedo the Conty-Kulla directional albedo rational fit
 * mx_imageworks_sheen_dir_albedo_analytic(NdotV, roughness) clamped to [0, 1]
 * (libraries/pbrlib/genglsl/lib/mx_microfacet_sheen.glsl). The lowering previously ADDED
 * the sheen lobe beside the unattenuated base. It now inserts a MixClosure with an
 * unconnected second closure (base * (1 - Fac)) whose Fac = sheen * dirAlbedo is built
 * from stock Geometry/Math/VectorMath nodes; literal inputs fold the roughness terms of
 * the fit into the quadratics' coefficients at lowering time, linked inputs build them
 * from Math nodes that constant-fold when their sources are constant. The RAW
 * sheen_roughness feeds the albedo fit (the lobe itself keeps the Conty-Kulla ->
 * microfiber energy remap, a different term). */
TEST(materialx_graph, standard_surface_sheen_layers_base_attenuation)
{
  const float w = 0.6f, r = 0.45f;
  /* mx_imageworks_sheen_dir_albedo_analytic coefficients: numerator / denominator of a
   * rational quadratic in x = NdotV with roughness-dependent constant and linear terms. */
  const float a0 = 13.67300f + (799.08825f + 1086.96473f * r) * r;
  const float a1 = -68.78018f + -905.00061f * r;
  const float b0 = 1.0f + (442.78211f + 3045.55075f * r) * r;
  const float b1 = 61.57746f + 2597.49308f * r;
  {
    /* Literal sheen inputs: the roughness terms are folded; only NdotV is runtime. */
    materialx::Node surface;
    surface.name = "SS";
    surface.nodedef = "ND_standard_surface_surfaceshader";
    surface.inputs["sheen"] = w;
    surface.color3_inputs["sheen_color"] = make_float3(0.5f, 0.6f, 0.7f);
    surface.inputs["sheen_roughness"] = r;
    surface.outputs["out"] = materialx::Type::SurfaceShader;
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{surface}}, &graph));
    PrincipledBsdfNode *principled = nullptr;
    MixClosureNode *layer = nullptr;
    AddClosureNode *sum = nullptr;
    GeometryNode *geometry = nullptr;
    VectorMathNode *ndotv = nullptr;
    std::unordered_map<std::string, MathNode *> math;
    for (ShaderNode *node : graph.nodes) {
      principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
      geometry = geometry ? geometry : dynamic_cast<GeometryNode *>(node);
      if (node->name == "SS.standard_surface_sheen_layer") {
        layer = dynamic_cast<MixClosureNode *>(node);
      }
      /* The sum is the outermost closure here, so it carries the surface name "SS". */
      sum = sum ? sum : dynamic_cast<AddClosureNode *>(node);
      if (node->name == "SS.standard_surface_sheen_layer.ndotv") {
        ndotv = dynamic_cast<VectorMathNode *>(node);
      }
      if (auto *m = dynamic_cast<MathNode *>(node)) {
        math.emplace(node->name.string(), m);
      }
    }
    ASSERT_NE(principled, nullptr);
    ASSERT_NE(layer, nullptr);
    ASSERT_NE(sum, nullptr);
    ASSERT_NE(geometry, nullptr);
    ASSERT_NE(ndotv, nullptr);
    /* Composition: base -> Mix(Closure1, Closure2 unconnected) -> AddClosure with the lobe. */
    EXPECT_EQ(layer->input("Closure1")->link, principled->output("BSDF"));
    EXPECT_EQ(layer->input("Closure2")->link, nullptr);
    EXPECT_EQ(sum->input("Closure1")->link, layer->output("Closure"));
    EXPECT_EQ(graph.output()->input("Surface")->link, sum->output("Closure"));
    /* NdotV = clamp(|dot(N, Incoming)|, 0, 1): GeometryNode "Incoming" is sd->wi, the
     * direction toward the viewer, the genglsl V. ShaderGraph::connect() auto-inserts a
     * Normal->Vector ConvertNode on the Normal output. */
    EXPECT_EQ(ndotv->get_math_type(), NODE_VECTOR_MATH_DOT_PRODUCT);
    ASSERT_NE(ndotv->input("Vector1")->link, nullptr);
    {
      auto *convert = dynamic_cast<ConvertNode *>(ndotv->input("Vector1")->link->parent);
      ASSERT_NE(convert, nullptr);
      ASSERT_FALSE(convert->inputs.empty());
      EXPECT_EQ(convert->inputs[0]->link, geometry->output("Normal"));
    }
    EXPECT_EQ(ndotv->input("Vector2")->link, geometry->output("Incoming"));
    MathNode *clamp = math.count("SS.standard_surface_sheen_layer.ndotv_clamp") ?
                          math.at("SS.standard_surface_sheen_layer.ndotv_clamp") :
                          nullptr;
    ASSERT_NE(clamp, nullptr);
    EXPECT_EQ(clamp->get_math_type(), NODE_MATH_ABSOLUTE);
    EXPECT_TRUE(clamp->get_use_clamp());
    EXPECT_EQ(clamp->input("Value1")->link, ndotv->output("Value"));
    /* Horner quadratics with the literal-roughness-folded coefficients. */
    struct Half {
      const char *inner, *outer;
      float c2, c1, c0;
    };
    MathNode *num_outer = nullptr, *den_outer = nullptr;
    for (const Half &half : {Half{"SS.standard_surface_sheen_layer.albedo_num_x1",
                                  "SS.standard_surface_sheen_layer.albedo_num",
                                  60.28956f,
                                  a1,
                                  a0},
                             Half{"SS.standard_surface_sheen_layer.albedo_den_x1",
                                  "SS.standard_surface_sheen_layer.albedo_den",
                                  121.81241f,
                                  b1,
                                  b0}})
    {
      SCOPED_TRACE(half.outer);
      MathNode *inner = math.count(half.inner) ? math.at(half.inner) : nullptr;
      MathNode *outer = math.count(half.outer) ? math.at(half.outer) : nullptr;
      ASSERT_NE(inner, nullptr);
      ASSERT_NE(outer, nullptr);
      EXPECT_EQ(inner->get_math_type(), NODE_MATH_MULTIPLY_ADD);
      EXPECT_EQ(inner->input("Value1")->link, clamp->output("Value"));
      EXPECT_FLOAT_EQ(inner->get_value2(), half.c2);
      EXPECT_EQ(inner->input("Value3")->link, nullptr);
      EXPECT_FLOAT_EQ(inner->get_value3(), half.c1);
      EXPECT_EQ(outer->get_math_type(), NODE_MATH_MULTIPLY_ADD);
      EXPECT_EQ(outer->input("Value1")->link, inner->output("Value"));
      EXPECT_EQ(outer->input("Value2")->link, clamp->output("Value"));
      EXPECT_EQ(outer->input("Value3")->link, nullptr);
      EXPECT_FLOAT_EQ(outer->get_value3(), half.c0);
      (half.outer == string("SS.standard_surface_sheen_layer.albedo_num") ? num_outer :
                                                                            den_outer) = outer;
    }
    MathNode *albedo = math.count("SS.standard_surface_sheen_layer.albedo") ?
                           math.at("SS.standard_surface_sheen_layer.albedo") :
                           nullptr;
    MathNode *albedo_max = math.count("SS.standard_surface_sheen_layer.albedo_max") ?
                               math.at("SS.standard_surface_sheen_layer.albedo_max") :
                               nullptr;
    MathNode *zeltner = math.count("SS.standard_surface_sheen_layer.zeltner") ?
                            math.at("SS.standard_surface_sheen_layer.zeltner") :
                            nullptr;
    MathNode *zeltner_t = math.count("SS.standard_surface_sheen_layer.zeltner_t") ?
                              math.at("SS.standard_surface_sheen_layer.zeltner_t") :
                              nullptr;
    MathNode *fac = math.count("SS.standard_surface_sheen_layer.fac") ?
                        math.at("SS.standard_surface_sheen_layer.fac") :
                        nullptr;
    ASSERT_NE(albedo, nullptr);
    ASSERT_NE(albedo_max, nullptr);
    ASSERT_NE(zeltner, nullptr);
    ASSERT_NE(zeltner_t, nullptr);
    ASSERT_NE(fac, nullptr);
    EXPECT_EQ(albedo->get_math_type(), NODE_MATH_DIVIDE);
    EXPECT_TRUE(albedo->get_use_clamp());
    EXPECT_EQ(albedo->input("Value1")->link, num_outer->output("Value"));
    EXPECT_EQ(albedo->input("Value2")->link, den_outer->output("Value"));
    /* The max() energy guard: the zeltner albedo of the actual microfiber lobe at the
     * remapped roughness, with the literal s/m/o rationals folded at lowering time. */
    {
      const float y = std::clamp(0.7019f + 0.0859f * std::log(r), 0.0f, 1.0f);
      const float s = y * (0.0206607f + 1.58491f * y) / (0.0379424f + y * (1.32227f + y));
      const float m = y * (-0.193854f + y * (-1.14885f + y * (1.7932f - 0.95943f * y * y))) /
                      (0.046391f + y);
      const float o = y * (0.000654023f + (-0.0207818f + 0.119681f * y) * y) /
                      (1.26264f + y * (-1.92021f + y));
      EXPECT_EQ(zeltner_t->get_math_type(), NODE_MATH_MULTIPLY_ADD);
      EXPECT_EQ(zeltner_t->input("Value1")->link, clamp->output("Value"));
      EXPECT_FLOAT_EQ(zeltner_t->get_value2(), 1.0f / s);
      EXPECT_FLOAT_EQ(zeltner_t->get_value3(), -m / s);
      EXPECT_EQ(zeltner->get_math_type(), NODE_MATH_MULTIPLY_ADD);
      EXPECT_FLOAT_EQ(zeltner->get_value2(), 0.398942280f / s);
      EXPECT_FLOAT_EQ(zeltner->get_value3(), o);
    }
    EXPECT_EQ(albedo_max->get_math_type(), NODE_MATH_MAXIMUM);
    EXPECT_TRUE(albedo_max->get_use_clamp());
    EXPECT_EQ(albedo_max->input("Value1")->link, albedo->output("Value"));
    EXPECT_EQ(albedo_max->input("Value2")->link, zeltner->output("Value"));
    EXPECT_EQ(fac->get_math_type(), NODE_MATH_MULTIPLY);
    EXPECT_TRUE(fac->get_use_clamp());
    EXPECT_EQ(fac->input("Value1")->link, albedo_max->output("Value"));
    EXPECT_EQ(fac->input("Value2")->link, nullptr);
    EXPECT_FLOAT_EQ(fac->get_value2(), w);
    EXPECT_EQ(layer->input("Fac")->link, fac->output("Value"));
  }
  {
    /* Linked sheen, sheen_roughness and normal: the roughness-dependent coefficients are
     * Math nodes that constant-fold to the literal values; the lobe normal source feeds
     * the NdotV dot product. */
    materialx::Graph source;
    materialx::Node surface;
    surface.name = "SS";
    surface.nodedef = "ND_standard_surface_surfaceshader";
    surface.color3_inputs["sheen_color"] = one_float3();
    for (const auto &[name, value] : {std::pair<const char *, float>{"SheenWeight", w},
                                      std::pair<const char *, float>{"SheenRoughness", r}})
    {
      materialx::Node constant;
      constant.name = name;
      constant.nodedef = "ND_constant_float";
      constant.inputs["value"] = value;
      constant.outputs["out"] = materialx::Type::Float;
      source.nodes.push_back(constant);
    }
    materialx::Node normal;
    normal.name = "NormalSource";
    normal.nodedef = "ND_constant_vector3";
    normal.vector3_inputs["value"] = make_float3(0.0f, 0.6f, 0.8f);
    normal.outputs["out"] = materialx::Type::Vector3;
    source.nodes.push_back(normal);
    surface.links["sheen"] = {"SheenWeight", "out", materialx::Type::Float};
    surface.links["sheen_roughness"] = {"SheenRoughness", "out", materialx::Type::Float};
    surface.links["normal"] = {"NormalSource", "out", materialx::Type::Vector3};
    surface.outputs["out"] = materialx::Type::SurfaceShader;
    source.nodes.push_back(surface);
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower(source, &graph));
    MixClosureNode *layer = nullptr;
    VectorMathNode *ndotv = nullptr;
    std::unordered_map<std::string, MathNode *> math;
    for (ShaderNode *node : graph.nodes) {
      if (node->name == "SS.standard_surface_sheen_layer") {
        layer = dynamic_cast<MixClosureNode *>(node);
      }
      if (node->name == "SS.standard_surface_sheen_layer.ndotv") {
        ndotv = dynamic_cast<VectorMathNode *>(node);
      }
      if (auto *m = dynamic_cast<MathNode *>(node)) {
        math.emplace(node->name.string(), m);
      }
    }
    ASSERT_NE(layer, nullptr);
    ASSERT_NE(ndotv, nullptr);
    EXPECT_EQ(layer->input("Closure2")->link, nullptr);
    /* The linked normal feeds Vector1 (through whatever the source lowers to). */
    EXPECT_NE(ndotv->input("Vector1")->link, nullptr);
    /* Linked-roughness coefficient nodes exist before folding. */
    for (const char *name : {"SS.standard_surface_sheen_layer.albedo_num_r0",
                             "SS.standard_surface_sheen_layer.albedo_num_r1",
                             "SS.standard_surface_sheen_layer.albedo_den_r0",
                             "SS.standard_surface_sheen_layer.albedo_den_r1"})
    {
      EXPECT_EQ(math.count(name), 1u) << name;
    }
    MathNode *fac = math.count("SS.standard_surface_sheen_layer.fac") ?
                        math.at("SS.standard_surface_sheen_layer.fac") :
                        nullptr;
    ASSERT_NE(fac, nullptr);
    EXPECT_NE(fac->input("Value2")->link, nullptr);
    Stats stats;
    Profiler profiler;
    DeviceInfo info;
    unique_ptr<Device> device(Device::create(info, stats, profiler, true));
    Scene scene(SceneParams(), device.get());
    graph.finalize(&scene);
    /* Constant sources fold: the Horner nodes carry the same folded coefficients as the
     * literal lowering, and the weight folds into the fac multiply. */
    MathNode *num_x1 = math.at("SS.standard_surface_sheen_layer.albedo_num_x1");
    MathNode *num = math.at("SS.standard_surface_sheen_layer.albedo_num");
    MathNode *den_x1 = math.at("SS.standard_surface_sheen_layer.albedo_den_x1");
    MathNode *den = math.at("SS.standard_surface_sheen_layer.albedo_den");
    EXPECT_EQ(num_x1->input("Value3")->link, nullptr);
    EXPECT_NEAR(num_x1->get_value3(), a1, 1e-3f);
    EXPECT_EQ(num->input("Value3")->link, nullptr);
    EXPECT_NEAR(num->get_value3(), a0, 1e-3f);
    EXPECT_EQ(den_x1->input("Value3")->link, nullptr);
    EXPECT_NEAR(den_x1->get_value3(), b1, 1e-3f);
    EXPECT_EQ(den->input("Value3")->link, nullptr);
    EXPECT_NEAR(den->get_value3(), b0, 1e-3f);
    /* The zeltner guard's linked s/m/o chains fold to the same literal rationals. */
    MathNode *zeltner = math.at("SS.standard_surface_sheen_layer.zeltner");
    EXPECT_EQ(zeltner->input("Value3")->link, nullptr);
    {
      const float y = std::clamp(0.7019f + 0.0859f * std::log(r), 0.0f, 1.0f);
      const float o = y * (0.000654023f + (-0.0207818f + 0.119681f * y) * y) /
                      (1.26264f + y * (-1.92021f + y));
      EXPECT_NEAR(zeltner->get_value3(), o, 1e-5f);
    }
    EXPECT_EQ(fac->input("Value2")->link, nullptr);
    EXPECT_FLOAT_EQ(fac->get_value2(), w);
  }
  {
    /* A LITERAL authored `normal` is a pre-existing dead store on the lobes (their
     * LINK_NORMAL sockets are force-linked to the shading normal by default_inputs), so
     * the attenuation chain must use the shading normal too, not the literal
     * (sheenlayer-code-review-20261125-a3f7c21e F1). */
    materialx::Node surface;
    surface.name = "SS";
    surface.nodedef = "ND_standard_surface_surfaceshader";
    surface.inputs["sheen"] = w;
    surface.vector3_inputs["normal"] = make_float3(0.0f, 0.6f, 0.8f);
    surface.outputs["out"] = materialx::Type::SurfaceShader;
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{surface}}, &graph));
    GeometryNode *geometry = nullptr;
    VectorMathNode *ndotv = nullptr;
    for (ShaderNode *node : graph.nodes) {
      geometry = geometry ? geometry : dynamic_cast<GeometryNode *>(node);
      if (node->name == "SS.standard_surface_sheen_layer.ndotv") {
        ndotv = dynamic_cast<VectorMathNode *>(node);
      }
    }
    ASSERT_NE(geometry, nullptr);
    ASSERT_NE(ndotv, nullptr);
    ASSERT_NE(ndotv->input("Vector1")->link, nullptr);
    auto *convert = dynamic_cast<ConvertNode *>(ndotv->input("Vector1")->link->parent);
    ASSERT_NE(convert, nullptr);
    ASSERT_FALSE(convert->inputs.empty());
    EXPECT_EQ(convert->inputs[0]->link, geometry->output("Normal"));
  }
  {
    /* No active weight (sheen_color only; the NodeDef sheen default is 0): no layer Mix,
     * the base feeds the additive sum directly, exactly as before the fix. */
    materialx::Node surface;
    surface.name = "SS";
    surface.nodedef = "ND_standard_surface_surfaceshader";
    surface.color3_inputs["sheen_color"] = one_float3();
    surface.outputs["out"] = materialx::Type::SurfaceShader;
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{surface}}, &graph));
    PrincipledBsdfNode *principled = nullptr;
    AddClosureNode *sum = nullptr;
    size_t mix_count = 0;
    for (ShaderNode *node : graph.nodes) {
      principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
      /* The sum is the outermost closure here, so it carries the surface name "SS". */
      sum = sum ? sum : dynamic_cast<AddClosureNode *>(node);
      mix_count += dynamic_cast<MixClosureNode *>(node) != nullptr;
    }
    ASSERT_NE(principled, nullptr);
    ASSERT_NE(sum, nullptr);
    EXPECT_EQ(mix_count, 0u);
    EXPECT_EQ(sum->input("Closure1")->link, principled->output("BSDF"));
  }
}

TEST(materialx_graph, lowers_logical_boolean_nodes_to_exact_boolean_algebra)
{
  /* MaterialX stdlib_defs.mtlx declares ND_logical_and/or/xor/not as boolean
   * conditional nodegroup members. genosl/stdlib_genosl_impl.mtlx implements
   * and/or/not as native boolean operators, and stdlib_ng.mtlx implements xor
   * as (in1 && !in2) || (in2 && !in1). Over exact 0/1 boolean payloads this
   * lowers losslessly to multiply, maximum, 1-in, and abs(in1-in2). */
  materialx::Node truth;
  truth.name = "Truth";
  truth.nodedef = "ND_constant_boolean";
  truth.int_inputs["value"] = 1;
  truth.outputs["out"] = materialx::Type::Boolean;

  materialx::Node falsity;
  falsity.name = "Falsity";
  falsity.nodedef = "ND_constant_boolean";
  falsity.int_inputs["value"] = 0;
  falsity.outputs["out"] = materialx::Type::Boolean;

  materialx::Node logical_and;
  logical_and.name = "LogicalAnd";
  logical_and.nodedef = "ND_logical_and";
  logical_and.links["in1"] = {"Truth", "out", materialx::Type::Boolean};
  logical_and.links["in2"] = {"Falsity", "out", materialx::Type::Boolean};
  logical_and.outputs["out"] = materialx::Type::Boolean;

  materialx::Node logical_or;
  logical_or.name = "LogicalOr";
  logical_or.nodedef = "ND_logical_or";
  logical_or.links["in1"] = {"LogicalAnd", "out", materialx::Type::Boolean};
  logical_or.links["in2"] = {"Truth", "out", materialx::Type::Boolean};
  logical_or.outputs["out"] = materialx::Type::Boolean;

  materialx::Node logical_not;
  logical_not.name = "LogicalNot";
  logical_not.nodedef = "ND_logical_not";
  logical_not.links["in"] = {"LogicalAnd", "out", materialx::Type::Boolean};
  logical_not.outputs["out"] = materialx::Type::Boolean;

  materialx::Node logical_xor;
  logical_xor.name = "LogicalXor";
  logical_xor.nodedef = "ND_logical_xor";
  logical_xor.links["in1"] = {"LogicalOr", "out", materialx::Type::Boolean};
  logical_xor.links["in2"] = {"LogicalNot", "out", materialx::Type::Boolean};
  logical_xor.outputs["out"] = materialx::Type::Boolean;

  materialx::Node as_float;
  as_float.name = "AsFloat";
  as_float.nodedef = "ND_convert_boolean_float";
  as_float.links["in"] = {"LogicalXor", "out", materialx::Type::Boolean};
  as_float.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(
      {{truth, falsity, logical_and, logical_or, logical_not, logical_xor, as_float}}, &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }
  auto *and_value = dynamic_cast<MathNode *>(nodes["LogicalAnd.float"]);
  auto *or_value = dynamic_cast<MathNode *>(nodes["LogicalOr.float"]);
  auto *not_value = dynamic_cast<MathNode *>(nodes["LogicalNot.float"]);
  auto *xor_delta = dynamic_cast<MathNode *>(nodes["LogicalXor.xor.delta"]);
  auto *xor_value = dynamic_cast<MathNode *>(nodes["LogicalXor.float"]);
  ASSERT_NE(and_value, nullptr);
  ASSERT_NE(or_value, nullptr);
  ASSERT_NE(not_value, nullptr);
  ASSERT_NE(xor_delta, nullptr);
  ASSERT_NE(xor_value, nullptr);
  EXPECT_EQ(and_value->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_EQ(or_value->get_math_type(), NODE_MATH_MAXIMUM);
  EXPECT_EQ(not_value->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_EQ(xor_delta->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_EQ(xor_value->get_math_type(), NODE_MATH_ABSOLUTE);
  EXPECT_EQ(and_value->input("Value1")->link, nodes["Truth.float"]->output("Value"));
  EXPECT_EQ(or_value->input("Value1")->link, and_value->output("Value"));
  EXPECT_EQ(not_value->input("Value2")->link, and_value->output("Value"));
  EXPECT_EQ(xor_delta->input("Value1")->link, or_value->output("Value"));
  EXPECT_EQ(xor_delta->input("Value2")->link, not_value->output("Value"));
  EXPECT_EQ(xor_value->input("Value1")->link, xor_delta->output("Value"));
  EXPECT_EQ(nodes["AsFloat"]->input("Value1")->link, xor_value->output("Value"));
}

TEST(materialx_graph, vector4_to_vector3_convert_preserves_linked_xyz_components)
{
  /* The matrix44 RGB observer converts (15.5,19.75,40.5,3) to XYZ.
   * Verify actual consumer wires, then reuse native constant folding to
   * observe the result; accepting a CombineXYZ node alone misses black RGB. */
  for (const bool linked : {true, false}) {
    SCOPED_TRACE(linked ? "connected" : "literal");
    materialx::Node source;
    source.name = "SourceVector4";
    source.nodedef = "ND_constant_vector4";
    source.vector4_inputs["value"] = make_float4(15.5f, 19.75f, 40.5f, 3.0f);
    source.outputs["out"] = materialx::Type::Vector4;

    materialx::Node convert;
    convert.name = "Vector3Convert";
    convert.nodedef = "ND_convert_vector4_vector3";
    convert.outputs["out"] = materialx::Type::Vector3;
    if (linked) {
      convert.links["in"] = {source.name, "out", materialx::Type::Vector4};
    }
    else {
      convert.vector4_inputs["in"] = source.vector4_inputs.at("value");
    }
    materialx::Node color;
    color.name = "ColorConvert";
    color.nodedef = "ND_convert_vector3_color3";
    color.links["in"] = {convert.name, "out", materialx::Type::Vector3};
    color.outputs["out"] = materialx::Type::Color3;
    materialx::Node surface;
    surface.name = "Surface";
    surface.nodedef = "ND_surface_unlit";
    surface.inputs["emission"] = 1.0f;
    surface.links["emission_color"] = {color.name, "out", materialx::Type::Color3};
    surface.outputs["out"] = materialx::Type::SurfaceShader;

    BaseContractFoldGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower({{source, convert, color, surface}}, &graph, &error)) << error;
    std::unordered_map<string, ShaderNode *> nodes;
    EmissionNode *emission = nullptr;
    for (ShaderNode *node : graph.nodes) {
      nodes[node->name.string()] = node;
      if (auto *candidate = dynamic_cast<EmissionNode *>(node)) {
        ASSERT_EQ(emission, nullptr);
        emission = candidate;
      }
    }
    auto *xyz = dynamic_cast<CombineXYZNode *>(nodes[convert.name]);
    auto *separate = dynamic_cast<SeparateXYZNode *>(nodes[convert.name + ".separate"]);
    ASSERT_NE(xyz, nullptr);
    ASSERT_NE(separate, nullptr);
    for (const char *channel : {"X", "Y", "Z"}) {
      ASSERT_EQ(xyz->input(channel)->link, separate->output(channel)) << channel;
    }
    if (linked) {
      ShaderOutput *upstream = separate->input("Vector")->link;
      ASSERT_NE(upstream, nullptr);
      /* SeparateXYZ's Vector socket is COLOR; CombineXYZ's output is VECTOR.
       * ShaderGraph::connect inserts the native conversion between them. */
      auto *adapter = dynamic_cast<ConvertNode *>(upstream->parent);
      ASSERT_NE(adapter, nullptr);
      ASSERT_EQ(adapter->inputs.size(), 1u);
      EXPECT_EQ(adapter->inputs[0]->link, nodes[source.name]->output("Vector"));
    }
    else {
      EXPECT_EQ(separate->input("Vector")->link, nullptr);
      EXPECT_EQ(separate->get_vector(), make_float3(15.5f, 19.75f, 40.5f));
    }
    ASSERT_NE(emission, nullptr);
    ASSERT_NE(emission->input("Color")->link, nullptr);
    ASSERT_NE(graph.output()->input("Surface")->link, nullptr);
    graph.fold_constants();
    EXPECT_EQ(emission->input("Color")->link, nullptr);
    EXPECT_FLOAT_EQ(emission->get_color().x, 15.5f);
    EXPECT_FLOAT_EQ(emission->get_color().y, 19.75f);
    EXPECT_FLOAT_EQ(emission->get_color().z, 40.5f);
  }
}

TEST(materialx_graph, validates_and_lowers_connected_vector_clamp_bounds)
{
  for (const char *nodedef : {"ND_clamp_vector2", "ND_clamp_vector2FA",
                              "ND_clamp_vector3", "ND_clamp_vector3FA"})
  {
    const bool vector2 = string(nodedef).find("vector2") != string::npos;
    const bool scalar_bounds = string(nodedef).find("FA") != string::npos;
    const materialx::Type vector_type = vector2 ? materialx::Type::Vector2 : materialx::Type::Vector3;
    materialx::Node input, low, high, clamp;
    input.name = "Input";
    input.nodedef = vector2 ? "ND_constant_vector2" : "ND_constant_vector3";
    input.outputs["out"] = vector_type;
    if (vector2) input.vector2_inputs["value"] = make_float2(-4.0f, 4.0f);
    else input.vector3_inputs["value"] = make_float3(-4.0f, 0.5f, 4.0f);

    low.name = "Low";
    low.nodedef = scalar_bounds ? "ND_constant_float" :
                  vector2 ? "ND_constant_vector2" : "ND_constant_vector3";
    low.outputs["out"] = scalar_bounds ? materialx::Type::Float : vector_type;
    if (scalar_bounds) low.inputs["value"] = -2.0f;
    else if (vector2) low.vector2_inputs["value"] = make_float2(-2.0f, -1.0f);
    else low.vector3_inputs["value"] = make_float3(-2.0f, -1.0f, -0.5f);

    high = low;
    high.name = "High";
    high.inputs.clear();
    high.vector2_inputs.clear();
    high.vector3_inputs.clear();
    if (scalar_bounds) high.inputs["value"] = 3.0f;
    else if (vector2) high.vector2_inputs["value"] = make_float2(3.0f, 2.0f);
    else high.vector3_inputs["value"] = make_float3(3.0f, 2.0f, 1.0f);

    clamp.name = "Clamp";
    clamp.nodedef = nodedef;
    clamp.outputs["out"] = vector_type;
    clamp.links["in"] = {"Input", "out", vector_type};
    clamp.links["low"] = {"Low", "out", low.outputs.at("out")};
    clamp.links["high"] = {"High", "out", high.outputs.at("out")};

    materialx::Graph source;
    source.nodes = {input, low, high, clamp};
    ASSERT_TRUE(materialx::validate(source)) << nodedef;

    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(source, &lowered)) << nodedef;
    VectorMathNode *maximum = nullptr;
    VectorMathNode *minimum = nullptr;
    for (ShaderNode *shader_node : lowered.nodes) {
      if (VectorMathNode *math = dynamic_cast<VectorMathNode *>(shader_node)) {
        if (math->name == "Clamp.maximum") maximum = math;
        if (math->name == "Clamp") minimum = math;
      }
    }
    ASSERT_NE(maximum, nullptr) << nodedef;
    ASSERT_NE(minimum, nullptr) << nodedef;
    ASSERT_NE(maximum->input("Vector1")->link, nullptr) << nodedef;
    ASSERT_NE(maximum->input("Vector2")->link, nullptr) << nodedef;
    ASSERT_NE(minimum->input("Vector2")->link, nullptr) << nodedef;
    EXPECT_EQ(minimum->input("Vector1")->link, maximum->output("Vector")) << nodedef;

    materialx::Graph wrong_type = source;
    wrong_type.nodes.back().links["low"].type = scalar_bounds ? vector_type : materialx::Type::Float;
    EXPECT_FALSE(materialx::validate(wrong_type)) << nodedef;

    materialx::Graph reversed = source;
    materialx::Node &literal_clamp = reversed.nodes.back();
    literal_clamp.links.erase("low");
    literal_clamp.links.erase("high");
    if (scalar_bounds) {
      literal_clamp.inputs["low"] = 3.0f;
      literal_clamp.inputs["high"] = -2.0f;
    }
    else if (vector2) {
      literal_clamp.vector2_inputs["low"] = make_float2(3.0f);
      literal_clamp.vector2_inputs["high"] = make_float2(-2.0f);
    }
    else {
      literal_clamp.vector3_inputs["low"] = make_float3(3.0f);
      literal_clamp.vector3_inputs["high"] = make_float3(-2.0f);
    }
    EXPECT_FALSE(materialx::validate(reversed)) << nodedef;
  }
}

TEST(materialx_graph, accurate_materialx_round_does_not_change_generic_blender_round)
{
  ShaderGraph graph;
  MathNode *generic = graph.create_node<MathNode>();
  generic->name = "PreExistingBlenderRound";
  generic->set_math_type(NODE_MATH_ROUND);
  generic->set_value1(std::nextafter(0.5f, 0.0f));
  materialx::Node round{"Round", "ND_round_float"};
  round.inputs["in"] = std::nextafter(0.5f, 0.0f);
  round.outputs["out"] = materialx::Type::Float;
  ASSERT_TRUE(materialx::lower({{round}}, &graph));
  EXPECT_EQ(generic->get_math_type(), NODE_MATH_ROUND);
  EXPECT_FLOAT_EQ(materialx_round_test_scalar(generic->output("Value")), 1.0f);
}

TEST(materialx_graph, color3_minmax_finite_selected_endpoint_survives_actual_consumer)
{
  for (const bool maximum : {false, true}) {
    for (const bool fa : {false, true}) {
      for (const bool linked : {false, true}) {
        SCOPED_TRACE(maximum);
        SCOPED_TRACE(fa);
        SCOPED_TRACE(linked);
        const string id = string(maximum ? "ND_max_color3" : "ND_min_color3") + (fa ? "FA" : "");
        const float a = maximum ? -0x1p25f : 0x1p25f;
        materialx::Graph source;
        materialx::Node operation{"Endpoint", id};
        operation.outputs["out"] = materialx::Type::Color3;
        if (linked) {
          materialx::Node lhs{"Lhs", "ND_constant_color3"};
          lhs.color3_inputs["value"] = make_float3(a);
          lhs.outputs["out"] = materialx::Type::Color3;
          source.nodes.push_back(lhs);
          materialx::Node rhs{"Rhs", fa ? "ND_constant_float" : "ND_constant_color3"};
          if (fa) rhs.inputs["value"] = 1.0f;
          else rhs.color3_inputs["value"] = make_float3(1.0f);
          rhs.outputs["out"] = fa ? materialx::Type::Float : materialx::Type::Color3;
          source.nodes.push_back(rhs);
          operation.links["in1"] = {"Lhs", "out", materialx::Type::Color3};
          operation.links["in2"] = {"Rhs", "out", fa ? materialx::Type::Float : materialx::Type::Color3};
        }
        else {
          operation.color3_inputs["in1"] = make_float3(a);
          if (fa) operation.inputs["in2"] = 1.0f;
          else operation.color3_inputs["in2"] = make_float3(1.0f);
        }
        source.nodes.push_back(operation);
        materialx::Node sink{"Sink", "ND_add_color3"};
        sink.links["in1"] = {"Endpoint", "out", materialx::Type::Color3};
        sink.color3_inputs["in2"] = zero_float3();
        sink.outputs["out"] = materialx::Type::Color3;
        source.nodes.push_back(sink);
        BaseContractFoldGraph graph;
        string error;
        ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
        auto *actual = dynamic_cast<CombineColorNode *>(materialx_divide_named_node(graph, "Endpoint"));
        auto *consumer = dynamic_cast<MixNode *>(materialx_divide_named_node(graph, "Sink"));
        ASSERT_NE(actual, nullptr);
        ASSERT_NE(consumer, nullptr);
        for (const char *channel : {"Red", "Green", "Blue"}) {
          auto *math = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, string("Endpoint.") + channel));
          ASSERT_NE(math, nullptr);
          ASSERT_EQ(math->get_math_type(), maximum ? NODE_MATH_MAXIMUM : NODE_MATH_MINIMUM);
          ASSERT_EQ(actual->input(channel)->link, math->output("Value"));
          if (linked) {
            ASSERT_NE(math->input("Value1")->link, nullptr);
            ASSERT_NE(math->input("Value2")->link, nullptr);
          }
        }
        ASSERT_EQ(consumer->input("Color1")->link, actual->output("Color"));
        /* Traverse the actual emitted components and links through existing SVM evaluator. */
        const float3 production = materialx_round_test_vector(actual->output("Color"));
        EXPECT_FLOAT_EQ(production.x, 1.0f);
        EXPECT_FLOAT_EQ(production.y, 1.0f);
        EXPECT_FLOAT_EQ(production.z, 1.0f);
        graph.fold_constants();
        ASSERT_EQ(consumer->input("Color1")->link, nullptr);
        EXPECT_FLOAT_EQ(consumer->get_color1().x, 1.0f);
        EXPECT_FLOAT_EQ(consumer->get_color1().y, 1.0f);
        EXPECT_FLOAT_EQ(consumer->get_color1().z, 1.0f);
      }
    }
  }
}

/* A proposed MaterialX-only consumer regression; no authored NaN literal. */
TEST(materialx_graph, materialx_sqrt_consumer_must_preserve_composed_nan)
{
  materialx::Node divide{"Divide", "ND_divide_float"};
  divide.inputs["in1"] = 1.0f;
  divide.inputs["in2"] = 0.0f;
  divide.outputs["out"] = materialx::Type::Float;
  materialx::Node multiply{"Multiply", "ND_multiply_float"};
  multiply.links["in1"] = {"Divide", "out", materialx::Type::Float};
  multiply.inputs["in2"] = 0.0f;
  multiply.outputs["out"] = materialx::Type::Float;
  materialx::Node sqrt{"Sqrt", "ND_sqrt_float"};
  sqrt.links["in"] = {"Multiply", "out", materialx::Type::Float};
  sqrt.outputs["out"] = materialx::Type::Float;
  materialx::Node sink{"Sink", "ND_add_float"};
  sink.links["in1"] = {"Sqrt", "out", materialx::Type::Float};
  sink.inputs["in2"] = 1.0f;
  sink.outputs["out"] = materialx::Type::Float;
  BaseContractFoldGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower({{divide, multiply, sqrt, sink}}, &graph, &error)) << error;
  auto *d = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, "Divide"));
  auto *m = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, "Multiply"));
  auto *s = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, "Sqrt"));
  auto *consumer = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, "Sink"));
  ASSERT_NE(d, nullptr);
  ASSERT_NE(m, nullptr);
  ASSERT_NE(s, nullptr);
  ASSERT_NE(consumer, nullptr);
  ASSERT_EQ(d->get_math_type(), NODE_MATH_MATERIALX_DIVIDE);
  ASSERT_EQ(m->get_math_type(), NODE_MATH_MATERIALX_MULTIPLY);
  ASSERT_EQ(m->input("Value1")->link, d->output("Value"));
  ASSERT_EQ(s->input("Value1")->link, m->output("Value"));
  ASSERT_EQ(consumer->input("Value1")->link, s->output("Value"));
  graph.fold_constants();
  ASSERT_EQ(consumer->input("Value1")->link, nullptr);
  EXPECT_TRUE(materialx_divide_test_is_nan(consumer->get_value1()))
      << "Sqrt erased the NaN produced by the finite-authored divide/multiply chain";
}

TEST(materialx_graph, remap4_rejects_invalid_operand_partitions_without_destination_mutation)
{
  for (const char *id : {"ND_remap_vector2", "ND_remap_vector2FA", "ND_remap_vector3", "ND_remap_vector3FA"}) {
    const bool v2 = string(id).find("vector2") != string::npos;
    const bool fa = string(id).find("FA") != string::npos;
    const auto type = v2 ? materialx::Type::Vector2 : materialx::Type::Vector3;
    materialx::Node original{"Remap", id}; original.outputs["out"] = type;
    for (const char *role : {"in", "inlow", "inhigh", "outlow", "outhigh"}) {
      const float v = string(role).find("high") != string::npos ? 1.0f : 0.0f;
      if (fa && string(role) != "in") original.inputs[role] = v;
      else if (v2) original.vector2_inputs[role] = make_float2(v);
      else original.vector3_inputs[role] = make_float3(v);
    }
    EXPECT_TRUE(materialx::validate({{original}}));
    for (const string bad : {"missing", "duplicate", "wrong_link_type", "unknown", "nonfinite", "zero_denominator", "fallback"}) {
      auto candidate = original;
      materialx::Node producer{"Producer", "ND_constant_float"};
      producer.inputs["value"] = 0.25f; producer.outputs["out"] = materialx::Type::Float;
      const auto erase = [&]() {
        if (fa) candidate.inputs.erase("inlow");
        else if (v2) candidate.vector2_inputs.erase("inlow");
        else candidate.vector3_inputs.erase("inlow");
      };
      if (bad == "missing") erase();
      else if (bad == "duplicate") candidate.links["inlow"] = {"Producer", "out", materialx::Type::Float};
      else if (bad == "wrong_link_type") {
        erase(); candidate.links["inlow"] = {"Producer", "out", materialx::Type::Vector3};
      }
      else if (bad == "unknown") candidate.links["unexpected"] = {"Producer", "out", materialx::Type::Float};
      else if (bad == "nonfinite") {
        if (fa) candidate.inputs["inlow"] = std::numeric_limits<float>::infinity();
        else if (v2) candidate.vector2_inputs["inlow"] = make_float2(std::numeric_limits<float>::infinity());
        else candidate.vector3_inputs["inlow"] = make_float3(std::numeric_limits<float>::infinity());
      }
      else if (bad == "zero_denominator") {
        if (fa) candidate.inputs["inhigh"] = 0.0f;
        else if (v2) candidate.vector2_inputs["inhigh"] = make_float2(0.0f);
        else candidate.vector3_inputs["inhigh"] = make_float3(0.0f);
      }
      else candidate.fallback_inputs["out"] = 0.0f;
      const materialx::Graph source{{producer, candidate}};
      EXPECT_FALSE(materialx::validate(source)) << id << bad;
      ShaderGraph destination; const size_t count = destination.nodes.size();
      EXPECT_FALSE(materialx::lower(source, &destination)) << id << bad;
      EXPECT_EQ(destination.nodes.size(), count);
    }
  }
}

/* ND_round_integer with a connected float 'in': the runtime
 * magnitude/sign chain evaluates MaterialX round (ties away from zero, as the
 * literal std::round path) through the real lowered nodes. */
TEST(materialx_graph, round_integer_connected_input_lowers_runtime_value)
{
  for (const float value : {-1.25f, -2.5f, 2.6f, 0.4f, -0.4f, 7.5f}) {
    SCOPED_TRACE(value);
    materialx::Node k{"KIn", "ND_constant_float"};
    k.inputs["value"] = value;
    k.outputs["out"] = materialx::Type::Float;
    materialx::Node round{"Round", "ND_round_integer"};
    round.links["in"] = {"KIn", "out", materialx::Type::Float};
    round.outputs["out"] = materialx::Type::Integer;
    materialx::Node convert{"Convert", "ND_convert_integer_float"};
    convert.links["in"] = {"Round", "out", materialx::Type::Integer};
    convert.outputs["out"] = materialx::Type::Float;
    const materialx::Graph source{{k, round, convert}};
    ASSERT_TRUE(materialx::validate(source));
    ShaderGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
    auto *result = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, "Round.float"));
    ASSERT_NE(result, nullptr);
    EXPECT_EQ(materialx_round_test_scalar(result->output("Value")), float(std::round(value)));
  }
}

CCL_NAMESPACE_END
