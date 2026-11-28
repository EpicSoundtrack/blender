/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* SHADING-UTIL family lowering tests, moved verbatim from
 * materialx_graph_test.cpp (phase 3.1 step-16 test carve-out):
 * facingratio, gooch_shade, blackbody, artistic_ior, the
 * roughness/glossiness encoders and the hair helpers. The scalar
 * round-trip evaluator island is copied (the god TU keeps its
 * original; four earlier family test TUs carry their own copies)
 * inside an anonymous namespace. Suite names are unchanged so
 * printed test names stay stable. */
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




/* Helper island copied from materialx_graph_test.cpp (which keeps its
 * original); anonymous namespace keeps this copy internal-linkage. */
namespace {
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
}  // namespace

/* ND_blackbody is declared in MaterialX pbrlib/pbrlib_defs.mtlx as
 * blackbody(float temperature=5000.0) -> color3 and maps directly to Cycles'
 * native MaterialXBlackbodyNode rather than a proxy color constant. */
TEST(materialx_graph, lowers_blackbody_to_native_blackbody_node)
{
  materialx::Node literal;
  literal.name = "LiteralBlackbody";
  literal.nodedef = "ND_blackbody";
  literal.inputs["temperature"] = 6500.0f;
  literal.outputs["out"] = materialx::Type::Color3;

  materialx::Node temperature;
  temperature.name = "Temperature";
  temperature.nodedef = "ND_constant_float";
  temperature.inputs["value"] = 3200.0f;
  temperature.outputs["out"] = materialx::Type::Float;

  materialx::Node linked;
  linked.name = "LinkedBlackbody";
  linked.nodedef = "ND_blackbody";
  linked.links["temperature"] = {"Temperature", "out", materialx::Type::Float};
  linked.outputs["out"] = materialx::Type::Color3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{literal, temperature, linked}}, &graph));

  MaterialXBlackbodyNode *literal_blackbody = nullptr;
  MaterialXBlackbodyNode *linked_blackbody = nullptr;
  ValueNode *temperature_value = nullptr;
  for (ShaderNode *node : graph.nodes) {
    literal_blackbody = node->name == "LiteralBlackbody" ? dynamic_cast<MaterialXBlackbodyNode *>(node) :
                                                            literal_blackbody;
    linked_blackbody = node->name == "LinkedBlackbody" ? dynamic_cast<MaterialXBlackbodyNode *>(node) :
                                                          linked_blackbody;
    temperature_value = node->name == "Temperature" ? dynamic_cast<ValueNode *>(node) :
                                                       temperature_value;
  }
  ASSERT_NE(literal_blackbody, nullptr);
  EXPECT_FLOAT_EQ(literal_blackbody->get_temperature(), 6500.0f);
  EXPECT_EQ(literal_blackbody->input("Temperature")->link, nullptr);
  ASSERT_NE(linked_blackbody, nullptr);
  ASSERT_NE(temperature_value, nullptr);
  EXPECT_EQ(linked_blackbody->input("Temperature")->link, temperature_value->output("Value"));
}

TEST(materialx_graph, lowers_artistic_ior_to_exact_pbrlib_arithmetic_outputs)
{
  /* MaterialX pbrlib/pbrlib_defs.mtlx lines 419-423 declares
   * ND_artistic_ior(reflectivity:color3, edge_color:color3) with color3
   * outputs ior/extinction. pbrlib/genglsl/mx_artistic_ior.glsl implements
   * Gulbrandsen 2014's closed-form arithmetic, which is lowered here to real
   * per-channel Cycles MathNodes rather than constants. */
  materialx::Node reflectivity;
  reflectivity.name = "Reflectivity";
  reflectivity.nodedef = "ND_constant_color3";
  reflectivity.color3_inputs["value"] = make_float3(0.25f, 0.36f, 0.49f);
  reflectivity.outputs["out"] = materialx::Type::Color3;

  materialx::Node artistic;
  artistic.name = "ArtisticIOR";
  artistic.nodedef = "ND_artistic_ior";
  artistic.links["reflectivity"] = {"Reflectivity", "out", materialx::Type::Color3};
  artistic.color3_inputs["edge_color"] = make_float3(0.2f, 0.5f, 0.8f);
  artistic.outputs["ior"] = materialx::Type::Color3;
  artistic.outputs["extinction"] = materialx::Type::Color3;

  materialx::Node conductor;
  conductor.name = "Conductor";
  conductor.nodedef = "ND_conductor_bsdf";
  conductor.links["ior"] = {"ArtisticIOR", "ior", materialx::Type::Color3};
  conductor.links["extinction"] = {"ArtisticIOR", "extinction", materialx::Type::Color3};
  conductor.outputs["out"] = materialx::Type::BSDF;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{reflectivity, artistic, conductor}}, &graph));

  CombineColorNode *ior = nullptr;
  CombineColorNode *extinction = nullptr;
  MaterialXMetallicBsdfNode *metallic = nullptr;
  MathNode *green_ior_sum = nullptr;
  for (ShaderNode *node : graph.nodes) {
    ior = node->name == "ArtisticIOR.ior" ? dynamic_cast<CombineColorNode *>(node) : ior;
    extinction = node->name == "ArtisticIOR.extinction" ?
                     dynamic_cast<CombineColorNode *>(node) :
                     extinction;
    metallic = node->name == "Conductor" ? dynamic_cast<MaterialXMetallicBsdfNode *>(node) : metallic;
    green_ior_sum = node->name == "ArtisticIOR.Green.ior" ? dynamic_cast<MathNode *>(node) :
                                                            green_ior_sum;
  }
  ASSERT_NE(ior, nullptr);
  ASSERT_NE(extinction, nullptr);
  ASSERT_NE(metallic, nullptr);
  ASSERT_NE(green_ior_sum, nullptr);
  EXPECT_EQ(green_ior_sum->get_math_type(), NODE_MATH_ADD);
  ASSERT_NE(ior->input("Green")->link, nullptr);
  EXPECT_EQ(ior->input("Green")->link->parent, green_ior_sum);
  ASSERT_NE(extinction->input("Blue")->link, nullptr);
  ASSERT_NE(metallic->input("IOR")->link, nullptr);
  ASSERT_NE(metallic->input("Extinction")->link, nullptr);
}

TEST(materialx_graph, lowers_deon_hair_absorption_from_melanin_to_exact_arithmetic)
{
  /* MaterialX pbrlib/pbrlib_defs.mtlx lines 430-435 declares
   * ND_deon_hair_absorption_from_melanin(...)->vector3 absorption.
   * pbrlib/genglsl/mx_chiang_hair_bsdf.glsl implements:
   *   melanin = -log(max(1 - concentration, 0.0001));
   *   absorption = max(eumelanin * -log(eumelanin_color) +
   *                    pheomelanin * -log(pheomelanin_color), 0). */
  materialx::Node concentration;
  concentration.name = "Concentration";
  concentration.nodedef = "ND_constant_float";
  concentration.inputs["value"] = 0.25f;
  concentration.outputs["out"] = materialx::Type::Float;

  materialx::Node absorption;
  absorption.name = "MelaninAbsorption";
  absorption.nodedef = "ND_deon_hair_absorption_from_melanin";
  absorption.links["melanin_concentration"] = {"Concentration", "out", materialx::Type::Float};
  absorption.inputs["melanin_redness"] = 0.5f;
  absorption.color3_inputs["eumelanin_color"] = make_float3(0.657704f, 0.498077f, 0.254107f);
  absorption.color3_inputs["pheomelanin_color"] = make_float3(0.829444f, 0.67032f, 0.349938f);
  absorption.outputs["absorption"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{concentration, absorption}}, &graph));

  CombineXYZNode *combine = nullptr;
  MathNode *melanin_log = nullptr;
  MathNode *one_minus_melanin = nullptr;
  MathNode *blue_maximum = nullptr;
  ValueNode *concentration_value = nullptr;
  for (ShaderNode *node : graph.nodes) {
    combine = node->name == "MelaninAbsorption" ? dynamic_cast<CombineXYZNode *>(node) : combine;
    melanin_log = node->name == "MelaninAbsorption.melanin_log" ? dynamic_cast<MathNode *>(node) :
                                                                  melanin_log;
    one_minus_melanin = node->name == "MelaninAbsorption.one_minus_melanin" ?
                            dynamic_cast<MathNode *>(node) :
                            one_minus_melanin;
    blue_maximum = node->name == "MelaninAbsorption.Blue.maximum" ?
                       dynamic_cast<MathNode *>(node) :
                       blue_maximum;
    concentration_value = node->name == "Concentration" ? dynamic_cast<ValueNode *>(node) :
                                                          concentration_value;
  }
  ASSERT_NE(combine, nullptr);
  ASSERT_NE(melanin_log, nullptr);
  ASSERT_NE(one_minus_melanin, nullptr);
  ASSERT_NE(blue_maximum, nullptr);
  ASSERT_NE(concentration_value, nullptr);
  EXPECT_EQ(melanin_log->get_math_type(), NODE_MATH_LOGARITHM);
  EXPECT_FLOAT_EQ(melanin_log->get_value2(), float(M_E));
  EXPECT_EQ(blue_maximum->get_math_type(), NODE_MATH_MAXIMUM);
  ASSERT_NE(combine->input("Z")->link, nullptr);
  EXPECT_EQ(combine->input("Z")->link->parent, blue_maximum);
  EXPECT_EQ(one_minus_melanin->input("Value2")->link, concentration_value->output("Value"));
}

/* Real MaterialX pbrlib/pbrlib_defs.mtlx nodedefs ND_roughness_anisotropy /
 * ND_glossiness_anisotropy -- see graph.cpp's roughness_anisotropy_id
 * declaration comment for the full mx_roughness_anisotropy.osl citation and
 * why its "if (anisotropy > 0.0) ... else" branch collapses into one
 * unconditional formula via clamp(anisotropy, 0.0, 0.98). */
TEST(materialx_graph, lowers_roughness_anisotropy_with_literal_inputs_and_no_select_node)
{
  materialx::Node node;
  node.name = "ND_roughness_anisotropy";
  node.nodedef = "ND_roughness_anisotropy";
  node.outputs["out"] = materialx::Type::Vector2;
  node.inputs["roughness"] = 0.5f;
  node.inputs["anisotropy"] = 0.6f;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{node}}, &graph));

  const auto find = [&](const string &name) -> ShaderNode * {
    for (ShaderNode *shader : graph.nodes) {
      if (shader->name == name) return shader;
    }
    return nullptr;
  };

  MathNode *roughness_sqr_mul = dynamic_cast<MathNode *>(
      find(node.name + ".roughness_sqr.multiply"));
  ClampNode *roughness_sqr = dynamic_cast<ClampNode *>(find(node.name + ".roughness_sqr"));
  ClampNode *anisotropy_clamped = dynamic_cast<ClampNode *>(
      find(node.name + ".anisotropy_clamped"));
  MathNode *one_minus_anisotropy = dynamic_cast<MathNode *>(
      find(node.name + ".one_minus_anisotropy"));
  MathNode *aspect = dynamic_cast<MathNode *>(find(node.name + ".aspect"));
  MathNode *x_divide = dynamic_cast<MathNode *>(find(node.name + ".x.divide"));
  MathNode *x_min = dynamic_cast<MathNode *>(find(node.name + ".x"));
  MathNode *y_multiply = dynamic_cast<MathNode *>(find(node.name + ".y"));
  CombineXYZNode *combine = dynamic_cast<CombineXYZNode *>(find(node.name));

  ASSERT_NE(roughness_sqr_mul, nullptr);
  ASSERT_NE(roughness_sqr, nullptr);
  ASSERT_NE(anisotropy_clamped, nullptr);
  ASSERT_NE(one_minus_anisotropy, nullptr);
  ASSERT_NE(aspect, nullptr);
  ASSERT_NE(x_divide, nullptr);
  ASSERT_NE(x_min, nullptr);
  ASSERT_NE(y_multiply, nullptr);
  ASSERT_NE(combine, nullptr);

  /* No compare/select node anywhere -- confirms the branch was genuinely
   * collapsed, not routed through a runtime condition. */
  for (ShaderNode *shader : graph.nodes) {
    const MathNode *math = dynamic_cast<const MathNode *>(shader);
    if (math != nullptr) {
      EXPECT_NE(math->get_math_type(), NODE_MATH_LESS_THAN);
      EXPECT_NE(math->get_math_type(), NODE_MATH_GREATER_THAN);
      EXPECT_NE(math->get_math_type(), NODE_MATH_COMPARE);
    }
    EXPECT_EQ(dynamic_cast<const MixFloatNode *>(shader), nullptr);
  }

  EXPECT_EQ(roughness_sqr_mul->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_FLOAT_EQ(roughness_sqr_mul->get_value1(), 0.5f);
  EXPECT_FLOAT_EQ(roughness_sqr_mul->get_value2(), 0.5f);
  EXPECT_EQ(roughness_sqr->get_clamp_type(), NODE_CLAMP_MINMAX);
  EXPECT_FLOAT_EQ(roughness_sqr->get_min(), 1e-8f);
  EXPECT_FLOAT_EQ(roughness_sqr->get_max(), 1.0f);
  EXPECT_EQ(roughness_sqr->input("Value")->link->parent, roughness_sqr_mul);
  EXPECT_FLOAT_EQ(anisotropy_clamped->get_value(), 0.6f);
  EXPECT_FLOAT_EQ(anisotropy_clamped->get_min(), 0.0f);
  EXPECT_FLOAT_EQ(anisotropy_clamped->get_max(), 0.98f);
  EXPECT_EQ(one_minus_anisotropy->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_FLOAT_EQ(one_minus_anisotropy->get_value1(), 1.0f);
  EXPECT_EQ(one_minus_anisotropy->input("Value2")->link->parent, anisotropy_clamped);
  EXPECT_EQ(aspect->get_math_type(), NODE_MATH_SQRT);
  EXPECT_EQ(aspect->input("Value1")->link->parent, one_minus_anisotropy);
  EXPECT_EQ(x_divide->get_math_type(), NODE_MATH_DIVIDE);
  EXPECT_EQ(x_divide->input("Value1")->link->parent, roughness_sqr);
  EXPECT_EQ(x_divide->input("Value2")->link->parent, aspect);
  EXPECT_EQ(x_min->get_math_type(), NODE_MATH_MINIMUM);
  EXPECT_FLOAT_EQ(x_min->get_value2(), 1.0f);
  EXPECT_EQ(x_min->input("Value1")->link->parent, x_divide);
  EXPECT_EQ(y_multiply->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_EQ(y_multiply->input("Value1")->link->parent, roughness_sqr);
  EXPECT_EQ(y_multiply->input("Value2")->link->parent, aspect);
  EXPECT_FLOAT_EQ(combine->get_z(), 0.0f);
  EXPECT_EQ(combine->input("X")->link->parent, x_min);
  EXPECT_EQ(combine->input("Y")->link->parent, y_multiply);
}

TEST(materialx_graph, lowers_glossiness_anisotropy_by_composing_invert_and_roughness_anisotropy)
{
  materialx::Node node;
  node.name = "ND_glossiness_anisotropy";
  node.nodedef = "ND_glossiness_anisotropy";
  node.outputs["out"] = materialx::Type::Vector2;
  node.inputs["glossiness"] = 0.75f;
  node.inputs["anisotropy"] = 0.3f;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{node}}, &graph));

  const auto find = [&](const string &name) -> ShaderNode * {
    for (ShaderNode *shader : graph.nodes) {
      if (shader->name == name) return shader;
    }
    return nullptr;
  };

  MathNode *invert = dynamic_cast<MathNode *>(find(node.name + ".invert1"));
  MathNode *roughness_sqr_mul = dynamic_cast<MathNode *>(
      find(node.name + ".roughness_sqr.multiply"));
  CombineXYZNode *combine = dynamic_cast<CombineXYZNode *>(find(node.name));

  ASSERT_NE(invert, nullptr);
  ASSERT_NE(roughness_sqr_mul, nullptr);
  ASSERT_NE(combine, nullptr);

  /* pbrlib_ng.mtlx IMP_glossiness_anisotropy's <invert> feeds 'roughness' from
   * "amount - in" with amount defaulting to 1.0 (stdlib_defs.mtlx
   * ND_invert_float): roughness = 1.0 - glossiness. */
  EXPECT_EQ(invert->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_FLOAT_EQ(invert->get_value1(), 1.0f);
  EXPECT_FLOAT_EQ(invert->get_value2(), 0.75f);
  EXPECT_EQ(roughness_sqr_mul->input("Value1")->link->parent, invert);
  EXPECT_EQ(roughness_sqr_mul->input("Value2")->link->parent, invert);
  EXPECT_NE(combine, nullptr);
}

TEST(materialx_graph, rejects_roughness_and_glossiness_anisotropy_malformed_inputs)
{
  const auto check = [](const char *nodedef, const char *first_name) {
    materialx::Node base;
    base.name = nodedef;
    base.nodedef = nodedef;
    base.outputs["out"] = materialx::Type::Vector2;
    base.inputs[first_name] = 0.5f;
    base.inputs["anisotropy"] = 0.5f;
    EXPECT_TRUE(materialx::validate({{base}})) << nodedef;

    /* Both literal and link for the same input. */
    materialx::Node both_first = base;
    both_first.links[first_name] = {"missing", "out", materialx::Type::Float};
    EXPECT_FALSE(materialx::validate({{both_first}})) << nodedef;

    /* Non-finite literal. */
    materialx::Node nonfinite = base;
    nonfinite.inputs[first_name] = std::numeric_limits<float>::infinity();
    EXPECT_FALSE(materialx::validate({{nonfinite}})) << nodedef;

    /* Missing 'anisotropy' entirely. */
    materialx::Node missing = base;
    missing.inputs.erase("anisotropy");
    EXPECT_FALSE(materialx::validate({{missing}})) << nodedef;

    /* Extraneous vector2 input the real nodedef does not declare. */
    materialx::Node extra = base;
    extra.vector2_inputs["unexpected"] = make_float2(0.0f, 0.0f);
    EXPECT_FALSE(materialx::validate({{extra}})) << nodedef;

    /* Wrong output type. */
    materialx::Node wrong_output = base;
    wrong_output.outputs["out"] = materialx::Type::Float;
    EXPECT_FALSE(materialx::validate({{wrong_output}})) << nodedef;
  };
  check("ND_roughness_anisotropy", "roughness");
  check("ND_glossiness_anisotropy", "glossiness");
}

/* Real MaterialX 1.39 nodedef ND_roughness_dual (pbrlib/pbrlib_defs.mtlx,
 * ~line 391) -- see graph.cpp's roughness_dual_id declaration comment for
 * the full mx_roughness_dual.osl citation. Unlike roughness_anisotropy's
 * collapsible branch, "if (roughness.y < 0.0)" is a genuine runtime
 * sentinel select, so this must build a real LESS_THAN compare feeding the
 * same select-by-arithmetic form as ifgreater_float_id (sum = in2 +
 * factor*(in1-in2)). Both sub-tests below share one helper since the graph
 * shape is identical regardless of which side of the sentinel roughness.y
 * literal falls on -- only the fed-in literal values differ. */
TEST(materialx_graph, lowers_roughness_dual_with_real_runtime_select_for_sentinel_branch)
{
  const auto check = [](float roughness_x, float roughness_y) {
    materialx::Node node;
    node.name = "ND_roughness_dual";
    node.nodedef = "ND_roughness_dual";
    node.outputs["out"] = materialx::Type::Vector2;
    node.vector2_inputs["roughness"] = make_float2(roughness_x, roughness_y);

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{node}}, &graph));

    const auto find = [&](const string &name) -> ShaderNode * {
      for (ShaderNode *shader : graph.nodes) {
        if (shader->name == name) return shader;
      }
      return nullptr;
    };

    MathNode *x_sqr = dynamic_cast<MathNode *>(find(node.name + ".x.multiply"));
    ClampNode *x_clamp = dynamic_cast<ClampNode *>(find(node.name + ".x"));
    MathNode *y_sqr = dynamic_cast<MathNode *>(find(node.name + ".y.multiply"));
    ClampNode *y_clamp = dynamic_cast<ClampNode *>(find(node.name + ".y_clamp"));
    MathNode *condition = dynamic_cast<MathNode *>(find(node.name + ".condition"));
    MathNode *delta = dynamic_cast<MathNode *>(find(node.name + ".y.delta"));
    MathNode *product = dynamic_cast<MathNode *>(find(node.name + ".y.product"));
    MathNode *y_select = dynamic_cast<MathNode *>(find(node.name + ".y"));
    CombineXYZNode *combine = dynamic_cast<CombineXYZNode *>(find(node.name));

    ASSERT_NE(x_sqr, nullptr);
    ASSERT_NE(x_clamp, nullptr);
    ASSERT_NE(y_sqr, nullptr);
    ASSERT_NE(y_clamp, nullptr);
    ASSERT_NE(condition, nullptr);
    ASSERT_NE(delta, nullptr);
    ASSERT_NE(product, nullptr);
    ASSERT_NE(y_select, nullptr);
    ASSERT_NE(combine, nullptr);

    /* The sentinel is a real runtime compare -- confirms this branch was
     * NOT collapsed (unlike roughness_anisotropy's anisotropy branch). */
    EXPECT_EQ(condition->get_math_type(), NODE_MATH_LESS_THAN);
    EXPECT_FLOAT_EQ(condition->get_value1(), roughness_y);
    EXPECT_FLOAT_EQ(condition->get_value2(), 0.0f);

    EXPECT_EQ(x_sqr->get_math_type(), NODE_MATH_MULTIPLY);
    EXPECT_FLOAT_EQ(x_sqr->get_value1(), roughness_x);
    EXPECT_FLOAT_EQ(x_sqr->get_value2(), roughness_x);
    EXPECT_EQ(x_clamp->get_clamp_type(), NODE_CLAMP_MINMAX);
    EXPECT_FLOAT_EQ(x_clamp->get_min(), 1e-8f);
    EXPECT_FLOAT_EQ(x_clamp->get_max(), 1.0f);
    EXPECT_EQ(x_clamp->input("Value")->link->parent, x_sqr);

    EXPECT_EQ(y_sqr->get_math_type(), NODE_MATH_MULTIPLY);
    EXPECT_FLOAT_EQ(y_sqr->get_value1(), roughness_y);
    EXPECT_FLOAT_EQ(y_sqr->get_value2(), roughness_y);
    EXPECT_EQ(y_clamp->get_clamp_type(), NODE_CLAMP_MINMAX);
    EXPECT_FLOAT_EQ(y_clamp->get_min(), 1e-8f);
    EXPECT_FLOAT_EQ(y_clamp->get_max(), 1.0f);
    EXPECT_EQ(y_clamp->input("Value")->link->parent, y_sqr);

    /* select-by-arithmetic: delta = x_clamp - y_clamp; product =
     * condition * delta; result.y = y_clamp + product. When condition==1
     * (roughness.y < 0) this equals x_clamp (isotropic pick); when
     * condition==0 it equals y_clamp (explicit pick) -- bit-for-bit
     * matching the if/else in mx_roughness_dual.osl. */
    EXPECT_EQ(delta->get_math_type(), NODE_MATH_SUBTRACT);
    EXPECT_EQ(delta->input("Value1")->link->parent, x_clamp);
    EXPECT_EQ(delta->input("Value2")->link->parent, y_clamp);
    EXPECT_EQ(product->get_math_type(), NODE_MATH_MULTIPLY);
    EXPECT_EQ(product->input("Value1")->link->parent, condition);
    EXPECT_EQ(product->input("Value2")->link->parent, delta);
    EXPECT_EQ(y_select->get_math_type(), NODE_MATH_ADD);
    EXPECT_EQ(y_select->input("Value1")->link->parent, product);
    EXPECT_EQ(y_select->input("Value2")->link->parent, y_clamp);

    EXPECT_FLOAT_EQ(combine->get_z(), 0.0f);
    EXPECT_EQ(combine->input("X")->link->parent, x_clamp);
    EXPECT_EQ(combine->input("Y")->link->parent, y_select);
  };

  /* Sentinel branch: roughness.y < 0.0 (isotropic dual). */
  check(0.5f, -1.0f);
  /* Normal branch: roughness.y >= 0.0 (explicit second lobe). */
  check(0.4f, 0.3f);
}

TEST(materialx_graph, lowers_roughness_dual_with_connected_vector2_input)
{
  materialx::Node source;
  source.name = "Source";
  source.nodedef = "ND_combine2_vector2";
  source.outputs["out"] = materialx::Type::Vector2;
  source.inputs["in1"] = 0.6f;
  source.inputs["in2"] = -1.0f;

  materialx::Node node;
  node.name = "ND_roughness_dual";
  node.nodedef = "ND_roughness_dual";
  node.outputs["out"] = materialx::Type::Vector2;
  node.links["roughness"] = {"Source", "out", materialx::Type::Vector2};

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{source, node}}, &graph));

  const auto find = [&](const string &name) -> ShaderNode * {
    for (ShaderNode *shader : graph.nodes) {
      if (shader->name == name) return shader;
    }
    return nullptr;
  };

  SeparateXYZNode *separate = dynamic_cast<SeparateXYZNode *>(find(node.name + ".separate"));
  MathNode *x_sqr = dynamic_cast<MathNode *>(find(node.name + ".x.multiply"));
  MathNode *y_sqr = dynamic_cast<MathNode *>(find(node.name + ".y.multiply"));
  MathNode *condition = dynamic_cast<MathNode *>(find(node.name + ".condition"));

  ASSERT_NE(separate, nullptr);
  ASSERT_NE(x_sqr, nullptr);
  ASSERT_NE(y_sqr, nullptr);
  ASSERT_NE(condition, nullptr);

  EXPECT_EQ(x_sqr->input("Value1")->link->parent, separate);
  EXPECT_EQ(x_sqr->input("Value2")->link->parent, separate);
  EXPECT_EQ(y_sqr->input("Value1")->link->parent, separate);
  EXPECT_EQ(y_sqr->input("Value2")->link->parent, separate);
  EXPECT_EQ(condition->input("Value1")->link->parent, separate);
}

/* Real MaterialX 1.39 pbrlib/pbrlib_defs.mtlx nodedef
 * ND_chiang_hair_absorption_from_color, with reference arithmetic in
 * pbrlib/genglsl/mx_chiang_hair_bsdf.glsl and mdl/materialx/pbrlib_1_6.mdl:
 * beta polynomial -> b_fac, sigma = log(clamp(color, 0.001, 1.0)) / b_fac,
 * absorption = sigma * sigma. */
TEST(materialx_graph, lowers_chiang_hair_absorption_from_color_arithmetic)
{
  materialx::Node color;
  color.name = "Color";
  color.nodedef = "ND_constant_color3";
  color.color3_inputs["value"] = make_float3(0.7f, 0.4f, 0.2f);
  color.outputs["out"] = materialx::Type::Color3;

  materialx::Node roughness;
  roughness.name = "AzimuthalRoughness";
  roughness.nodedef = "ND_constant_float";
  roughness.inputs["value"] = 0.25f;
  roughness.outputs["out"] = materialx::Type::Float;

  materialx::Node absorption;
  absorption.name = "HairAbsorption";
  absorption.nodedef = "ND_chiang_hair_absorption_from_color";
  absorption.links["color"] = {"Color", "out", materialx::Type::Color3};
  absorption.links["azimuthal_roughness"] = {"AzimuthalRoughness", "out", materialx::Type::Float};
  absorption.outputs["absorption"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{color, roughness, absorption}}, &graph));

  const auto find = [&](const string &name) -> ShaderNode * {
    for (ShaderNode *shader : graph.nodes) {
      if (shader->name == name) return shader;
    }
    return nullptr;
  };

  MathNode *beta_sq = dynamic_cast<MathNode *>(find("HairAbsorption.beta_sq"));
  MathNode *term_cubic = dynamic_cast<MathNode *>(find("HairAbsorption.term_cubic"));
  MathNode *b_fac = dynamic_cast<MathNode *>(find("HairAbsorption.b_fac"));
  MathNode *red_log = dynamic_cast<MathNode *>(find("HairAbsorption.Red.log"));
  MathNode *red_divide = dynamic_cast<MathNode *>(find("HairAbsorption.Red.divide"));
  MathNode *red_square = dynamic_cast<MathNode *>(find("HairAbsorption.Red.square"));
  SeparateColorNode *separate_color = dynamic_cast<SeparateColorNode *>(find("HairAbsorption.color"));
  CombineXYZNode *combine = dynamic_cast<CombineXYZNode *>(find("HairAbsorption"));

  ASSERT_NE(beta_sq, nullptr);
  ASSERT_NE(term_cubic, nullptr);
  ASSERT_NE(b_fac, nullptr);
  ASSERT_NE(red_log, nullptr);
  ASSERT_NE(red_divide, nullptr);
  ASSERT_NE(red_square, nullptr);
  ASSERT_NE(separate_color, nullptr);
  ASSERT_NE(combine, nullptr);

  EXPECT_EQ(beta_sq->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_EQ(term_cubic->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_EQ(b_fac->get_math_type(), NODE_MATH_ADD);
  EXPECT_EQ(red_log->get_math_type(), NODE_MATH_LOGARITHM);
  /* MaterialX log() is natural: Cycles' LOGARITHM base must be e, not 0.5. */
  EXPECT_FLOAT_EQ(red_log->get_value2(), float(M_E));
  for (const char *channel : {"Green", "Blue"}) {
    MathNode *log = dynamic_cast<MathNode *>(find(string("HairAbsorption.") + channel + ".log"));
    ASSERT_NE(log, nullptr);
    EXPECT_FLOAT_EQ(log->get_value2(), float(M_E));
  }
  EXPECT_EQ(red_divide->get_math_type(), NODE_MATH_DIVIDE);
  EXPECT_EQ(red_square->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_EQ(beta_sq->input("Value1")->link->parent, find("AzimuthalRoughness"));
  EXPECT_EQ(red_divide->input("Value2")->link->parent, b_fac);
  EXPECT_EQ(combine->input("X")->link->parent, red_square);
}

TEST(materialx_graph, rejects_roughness_dual_malformed_inputs)
{
  materialx::Node base;
  base.name = "ND_roughness_dual";
  base.nodedef = "ND_roughness_dual";
  base.outputs["out"] = materialx::Type::Vector2;
  base.vector2_inputs["roughness"] = make_float2(0.5f, -1.0f);
  EXPECT_TRUE(materialx::validate({{base}}));

  /* Both literal and link for 'roughness'. */
  materialx::Node both = base;
  both.links["roughness"] = {"missing", "out", materialx::Type::Vector2};
  EXPECT_FALSE(materialx::validate({{both}}));

  /* Neither literal nor link. */
  materialx::Node neither = base;
  neither.vector2_inputs.erase("roughness");
  EXPECT_FALSE(materialx::validate({{neither}}));

  /* Non-finite literal. */
  materialx::Node nonfinite = base;
  nonfinite.vector2_inputs["roughness"] = make_float2(std::numeric_limits<float>::infinity(), 0.0f);
  EXPECT_FALSE(materialx::validate({{nonfinite}}));

  /* Extraneous scalar input the real nodedef does not declare. */
  materialx::Node extra = base;
  extra.inputs["unexpected"] = 0.0f;
  EXPECT_FALSE(materialx::validate({{extra}}));

  /* Wrong output type. */
  materialx::Node wrong_output = base;
  wrong_output.outputs["out"] = materialx::Type::Float;
  EXPECT_FALSE(materialx::validate({{wrong_output}}));
}

TEST(materialx_graph, lowers_npr_facingratio_float)
{
  materialx::Node facing;
  facing.name = "Facing";
  facing.nodedef = "ND_facingratio_float";
  facing.vector3_inputs["viewdirection"] = make_float3(0.0f, 0.0f, 1.0f);
  facing.vector3_inputs["normal"] = make_float3(0.0f, 0.0f, -1.0f);
  facing.int_inputs["faceforward"] = 1;
  facing.int_inputs["invert"] = 1;
  facing.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{facing}}, &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }

  auto *dot = dynamic_cast<VectorMathNode *>(nodes["Facing.dot"]);
  auto *faceforward = dynamic_cast<MathNode *>(nodes["Facing.faceforward"]);
  auto *invert = dynamic_cast<MathNode *>(nodes["Facing"]);
  ASSERT_NE(dot, nullptr);
  ASSERT_NE(faceforward, nullptr);
  ASSERT_NE(invert, nullptr);
  EXPECT_EQ(dot->get_math_type(), NODE_VECTOR_MATH_DOT_PRODUCT);
  EXPECT_EQ(dot->get_vector1(), make_float3(0.0f, 0.0f, 1.0f));
  EXPECT_EQ(dot->get_vector2(), make_float3(0.0f, 0.0f, -1.0f));
  EXPECT_EQ(faceforward->get_math_type(), NODE_MATH_ABSOLUTE);
  EXPECT_EQ(faceforward->input("Value1")->link, dot->output("Value"));
  EXPECT_EQ(invert->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_FLOAT_EQ(invert->get_value1(), 1.0f);
  EXPECT_EQ(invert->input("Value2")->link, faceforward->output("Value"));

  facing.int_inputs["faceforward"] = 0;
  facing.int_inputs["invert"] = 0;
  ShaderGraph signed_graph;
  ASSERT_TRUE(materialx::lower({{facing}}, &signed_graph));
  MathNode *signed_faceforward = nullptr;
  for (ShaderNode *node : signed_graph.nodes) {
    signed_faceforward = node->name == "Facing" ? dynamic_cast<MathNode *>(node) : signed_faceforward;
  }
  ASSERT_NE(signed_faceforward, nullptr);
  EXPECT_EQ(signed_faceforward->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_FLOAT_EQ(signed_faceforward->get_value2(), -1.0f);
}

/* NG_gooch_shade (nprlib_ng.mtlx 50-112) reads <viewdirection
 * space="world">, which points FROM the camera TO the shading point (the
 * ND_viewdirection_vector3 lowering negates Incoming). The earlier
 * check pinned gooch's direct, un-negated Incoming; a 2026-11-21 session
 * measured Cycles equal to the analytic value with V negated, so the view
 * vector is now -Incoming, normalized, feeding reflect(V, N). The only other
 * negation on the path is the light inversion of reflect(-L, N). */
TEST(materialx_graph, gooch_shade_view_vector_is_negated_incoming)
{
  materialx::Node gooch{"Gooch", "ND_gooch_shade"};
  gooch.color3_inputs["warm_color"] = make_float3(0.8f, 0.7f, 0.4f);
  gooch.color3_inputs["cool_color"] = make_float3(0.2f, 0.3f, 0.9f);
  gooch.inputs["specular_intensity"] = 0.5f;
  gooch.inputs["shininess"] = 32.0f;
  gooch.vector3_inputs["light_direction"] = make_float3(1.0f, -0.5f, -0.5f);
  gooch.outputs["out"] = materialx::Type::Color3;
  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower({{gooch}}, &graph, &error)) << error;
  VectorMathNode *view = nullptr;
  VectorMathNode *unit_view = nullptr;
  VectorMathNode *reflect = nullptr;
  int negations = 0;
  for (ShaderNode *node : graph.nodes) {
    view = node->name == "Gooch.viewdir" ? dynamic_cast<VectorMathNode *>(node) : view;
    unit_view = node->name == "Gooch.unit_viewdir" ? dynamic_cast<VectorMathNode *>(node) :
                                                     unit_view;
    reflect = node->name == "Gooch.view_reflect" ? dynamic_cast<VectorMathNode *>(node) : reflect;
    if (auto *math = dynamic_cast<VectorMathNode *>(node)) {
      if (math->get_math_type() == NODE_VECTOR_MATH_SCALE && math->get_scale() == -1.0f) {
        ++negations;
        EXPECT_TRUE(node->name == "Gooch.viewdir" || node->name == "Gooch.invert_lightdir")
            << node->name;
      }
    }
  }
  EXPECT_EQ(negations, 2);
  ASSERT_NE(view, nullptr);
  ASSERT_NE(unit_view, nullptr);
  ASSERT_NE(reflect, nullptr);
  EXPECT_EQ(view->get_math_type(), NODE_VECTOR_MATH_SCALE);
  EXPECT_FLOAT_EQ(view->get_scale(), -1.0f);
  ShaderOutput *view_source = view->input("Vector1")->link;
  ASSERT_NE(view_source, nullptr);
  ASSERT_NE(dynamic_cast<GeometryNode *>(view_source->parent), nullptr);
  EXPECT_EQ(view_source->name(), "Incoming");
  EXPECT_EQ(unit_view->get_math_type(), NODE_VECTOR_MATH_NORMALIZE);
  EXPECT_EQ(unit_view->input("Vector1")->link, view->output("Vector"));
  EXPECT_EQ(reflect->input("Vector1")->link, unit_view->output("Vector"));
  /* Incoming feeds nothing else in the gooch graph. */
  EXPECT_EQ(view_source->links.size(), 1u);
}

TEST(materialx_graph, lowers_npr_gooch_shade_with_literal_controls)
{
  materialx::Node gooch;
  gooch.name = "Gooch";
  gooch.nodedef = "ND_gooch_shade";
  gooch.color3_inputs["warm_color"] = make_float3(0.8f, 0.7f, 0.4f);
  gooch.color3_inputs["cool_color"] = make_float3(0.2f, 0.3f, 0.9f);
  gooch.inputs["specular_intensity"] = 0.5f;
  gooch.inputs["shininess"] = 32.0f;
  gooch.vector3_inputs["light_direction"] = make_float3(1.0f, -0.5f, -0.5f);
  gooch.outputs["out"] = materialx::Type::Color3;

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["base_color"] = {"Gooch", "out", materialx::Type::Color3};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{gooch, surface}}, &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }

  auto *normal = dynamic_cast<VectorMathNode *>(nodes["Gooch.unit_normal"]);
  auto *view = dynamic_cast<VectorMathNode *>(nodes["Gooch.unit_viewdir"]);
  auto *light = dynamic_cast<VectorMathNode *>(nodes["Gooch.unit_lightdir"]);
  auto *ndotl = dynamic_cast<VectorMathNode *>(nodes["Gooch.NdotL"]);
  auto *diffuse = dynamic_cast<MixNode *>(nodes["Gooch.diffuse"]);
  auto *reflect = dynamic_cast<VectorMathNode *>(nodes["Gooch.view_reflect"]);
  auto *specular_power = dynamic_cast<MathNode *>(nodes["Gooch.specular_highlight"]);
  auto *result = dynamic_cast<MixNode *>(nodes["Gooch"]);
  ASSERT_NE(normal, nullptr);
  ASSERT_NE(view, nullptr);
  ASSERT_NE(light, nullptr);
  ASSERT_NE(ndotl, nullptr);
  ASSERT_NE(diffuse, nullptr);
  ASSERT_NE(reflect, nullptr);
  ASSERT_NE(specular_power, nullptr);
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(normal->get_math_type(), NODE_VECTOR_MATH_NORMALIZE);
  EXPECT_EQ(view->get_math_type(), NODE_VECTOR_MATH_NORMALIZE);
  EXPECT_EQ(light->get_math_type(), NODE_VECTOR_MATH_NORMALIZE);
  EXPECT_EQ(light->get_vector1(), make_float3(1.0f, -0.5f, -0.5f));
  EXPECT_EQ(ndotl->get_math_type(), NODE_VECTOR_MATH_DOT_PRODUCT);
  EXPECT_EQ(diffuse->get_mix_type(), NODE_MIX_BLEND);
  EXPECT_EQ(diffuse->get_color1(), make_float3(0.8f, 0.7f, 0.4f));
  EXPECT_EQ(diffuse->get_color2(), make_float3(0.2f, 0.3f, 0.9f));
  EXPECT_EQ(reflect->get_math_type(), NODE_VECTOR_MATH_REFLECT);
  EXPECT_EQ(specular_power->get_math_type(), NODE_MATH_POWER);
  EXPECT_FLOAT_EQ(specular_power->get_value2(), 32.0f);
  EXPECT_EQ(result->get_mix_type(), NODE_MIX_ADD);
}

/* Real MaterialX pbrlib/pbrlib_defs.mtlx ND_chiang_hair_roughness (lines
 * 452-459) has three named vector2 outputs. pbrlib/genglsl/
 * mx_chiang_hair_bsdf.glsl lines 39-61 and mdl/materialx/pbrlib_1_6.mdl
 * lines 1066-1085 define the exact arithmetic lowered here. */
TEST(materialx_graph, lowers_chiang_hair_roughness_three_named_outputs)
{
  materialx::Node node;
  node.name = "HairRoughness";
  node.nodedef = "ND_chiang_hair_roughness";
  node.inputs["longitudinal"] = 0.25f;
  node.inputs["azimuthal"] = 0.35f;
  node.inputs["scale_TT"] = 0.5f;
  node.inputs["scale_TRT"] = 2.0f;
  node.outputs["roughness_R"] = materialx::Type::Vector2;
  node.outputs["roughness_TT"] = materialx::Type::Vector2;
  node.outputs["roughness_TRT"] = materialx::Type::Vector2;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{node}}, &graph));

  const auto find = [&](const string &name) -> ShaderNode * {
    for (ShaderNode *shader : graph.nodes) {
      if (shader->name == name) return shader;
    }
    return nullptr;
  };
  ASSERT_NE(dynamic_cast<ClampNode *>(find("HairRoughness.longitudinal")), nullptr);
  ASSERT_NE(dynamic_cast<ClampNode *>(find("HairRoughness.azimuthal")), nullptr);
  MathNode *lr_pow = dynamic_cast<MathNode *>(find("HairRoughness.lr_pow20"));
  MathNode *ar_pow = dynamic_cast<MathNode *>(find("HairRoughness.ar_pow22"));
  MathNode *tt_scale = dynamic_cast<MathNode *>(find("HairRoughness.roughness_TT.scale_sq"));
  MathNode *trt_x = dynamic_cast<MathNode *>(find("HairRoughness.roughness_TRT.x"));
  CombineXYZNode *roughness_r = dynamic_cast<CombineXYZNode *>(find("HairRoughness.roughness_R"));
  CombineXYZNode *roughness_tt = dynamic_cast<CombineXYZNode *>(find("HairRoughness.roughness_TT"));
  CombineXYZNode *roughness_trt = dynamic_cast<CombineXYZNode *>(find("HairRoughness.roughness_TRT"));
  ASSERT_NE(lr_pow, nullptr);
  ASSERT_NE(ar_pow, nullptr);
  ASSERT_NE(tt_scale, nullptr);
  ASSERT_NE(trt_x, nullptr);
  ASSERT_NE(roughness_r, nullptr);
  ASSERT_NE(roughness_tt, nullptr);
  ASSERT_NE(roughness_trt, nullptr);
  EXPECT_EQ(lr_pow->get_math_type(), NODE_MATH_POWER);
  EXPECT_FLOAT_EQ(lr_pow->get_value2(), 20.0f);
  EXPECT_EQ(ar_pow->get_math_type(), NODE_MATH_POWER);
  EXPECT_FLOAT_EQ(ar_pow->get_value2(), 22.0f);
  EXPECT_FLOAT_EQ(tt_scale->get_value1(), 0.5f);
  EXPECT_FLOAT_EQ(tt_scale->get_value2(), 0.5f);
  EXPECT_EQ(trt_x->input("Value1")->link->parent, find("HairRoughness.v"));
  EXPECT_EQ(roughness_r->input("Y")->link->parent, find("HairRoughness.s"));
  EXPECT_EQ(roughness_tt->input("Y")->link->parent, find("HairRoughness.s"));
  EXPECT_EQ(roughness_trt->input("Y")->link->parent, find("HairRoughness.s"));
}

TEST(materialx_graph, rejects_chiang_hair_roughness_malformed_signature)
{
  materialx::Node node;
  node.name = "HairRoughness";
  node.nodedef = "ND_chiang_hair_roughness";
  node.inputs["longitudinal"] = 0.25f;
  node.inputs["azimuthal"] = 0.35f;
  node.inputs["scale_TT"] = 0.5f;
  node.inputs["scale_TRT"] = 2.0f;
  node.outputs["roughness_R"] = materialx::Type::Vector2;
  node.outputs["roughness_TT"] = materialx::Type::Vector2;
  node.outputs["roughness_TRT"] = materialx::Type::Vector2;
  EXPECT_TRUE(materialx::validate({{node}}));

  materialx::Node missing_output = node;
  missing_output.outputs.erase("roughness_TRT");
  EXPECT_FALSE(materialx::validate({{missing_output}}));

  materialx::Node linked_scale = node;
  linked_scale.inputs.erase("scale_TT");
  linked_scale.links["scale_TT"] = {"Scale", "out", materialx::Type::Float};
  EXPECT_FALSE(materialx::validate({{linked_scale}}));

  materialx::Node nonfinite = node;
  nonfinite.inputs["azimuthal"] = std::numeric_limits<float>::infinity();
  EXPECT_FALSE(materialx::validate({{nonfinite}}));
}

/* Facingratio linked faceforward/invert select exactly what the
 * literal route computes, for both flag values (SVM-evaluated). */
TEST(materialx_graph, facingratio_boolean_links_match_literal_route)
{
  for (const int faceforward : {0, 1}) {
    for (const int invert : {0, 1}) {
      SCOPED_TRACE(std::to_string(faceforward) + std::to_string(invert));
      materialx::Node ff{"FF", "ND_constant_boolean"};
      ff.int_inputs["value"] = faceforward;
      ff.outputs["out"] = materialx::Type::Boolean;
      materialx::Node inv{"INV", "ND_constant_boolean"};
      inv.int_inputs["value"] = invert;
      inv.outputs["out"] = materialx::Type::Boolean;
      const auto facing = [&](const char *name, const bool linked) {
        materialx::Node node{name, "ND_facingratio_float"};
        node.vector3_inputs["viewdirection"] = make_float3(0.3f, -0.8f, 0.2f);
        node.vector3_inputs["normal"] = make_float3(0.6f, 0.7f, -0.1f);
        if (linked) {
          node.links["faceforward"] = {"FF", "out", materialx::Type::Boolean};
          node.links["invert"] = {"INV", "out", materialx::Type::Boolean};
        }
        else {
          node.int_inputs["faceforward"] = faceforward;
          node.int_inputs["invert"] = invert;
        }
        node.outputs["out"] = materialx::Type::Float;
        return node;
      };
      const materialx::Graph source{{ff, inv, facing("Literal", false), facing("Linked", true)}};
      ASSERT_TRUE(materialx::validate(source));
      ShaderGraph graph;
      string error;
      ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
      std::unordered_map<string, ShaderNode *> lowered;
      for (ShaderNode *node : graph.nodes) {
        lowered[node->name.string()] = node;
      }
      const float d = 0.3f * 0.6f + -0.8f * 0.7f + 0.2f * -0.1f;
      const float f = faceforward ? std::fabs(d) : -d;
      const float expected = invert ? 1.0f - f : f;
      const float literal = materialx_round_test_scalar(lowered.at("Literal")->output("Value"));
      const float linked = materialx_round_test_scalar(lowered.at("Linked")->output("Value"));
      EXPECT_NEAR(literal, expected, 1e-6f);
      EXPECT_EQ(literal, linked);
    }
  }
  materialx::Node both{"Both", "ND_facingratio_float"};
  both.vector3_inputs["viewdirection"] = make_float3(0.0f, 0.0f, 1.0f);
  both.vector3_inputs["normal"] = make_float3(0.0f, 0.0f, 1.0f);
  both.int_inputs["faceforward"] = 1;
  both.int_inputs["invert"] = 0;
  both.links["invert"] = {"INV", "out", materialx::Type::Boolean};
  both.outputs["out"] = materialx::Type::Float;
  materialx::Node inv{"INV", "ND_constant_boolean"};
  inv.int_inputs["value"] = 1;
  inv.outputs["out"] = materialx::Type::Boolean;
  EXPECT_FALSE(materialx::validate({{inv, both}}));
}

/* ND_blackbody evaluates MaterialX's mx_blackbody spline
 * (pbrlib genglsl), not Blender's model. Reference values from the same
 * formula in double precision. */
TEST(materialx_graph, blackbody_uses_materialx_mx_blackbody)
{
  const struct {
    float temperature;
    float3 rgb;
  } cases[] = {{1000.0f, make_float3(2.9642512f, 0.5212498f, 0.0f)},
               {3000.0f, make_float3(1.7667627f, 0.8455702f, 0.2726282f)},
               {5000.0f, make_float3(1.2123184f, 0.9608892f, 0.7628533f)},
               {6500.0f, make_float3(1.0426330f, 0.9838635f, 1.0349047f)},
               {30000.0f, make_float3(0.7272615f, 0.9875422f, 1.9270417f)}};
  for (const auto &test : cases) {
    SCOPED_TRACE(test.temperature);
    const float3 rgb = svm_math_materialx_blackbody_rec709(test.temperature);
    EXPECT_NEAR(rgb.x, test.rgb.x, 2e-6f * std::max(1.0f, std::fabs(test.rgb.x)));
    EXPECT_NEAR(rgb.y, test.rgb.y, 2e-6f * std::max(1.0f, std::fabs(test.rgb.y)));
    EXPECT_NEAR(rgb.z, test.rgb.z, 2e-6f * std::max(1.0f, std::fabs(test.rgb.z)));
  }
  materialx::Node node{"Blackbody", "ND_blackbody"};
  node.inputs["temperature"] = 5000.0f;
  node.outputs["out"] = materialx::Type::Color3;
  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{node}}, &graph));
  MaterialXBlackbodyNode *blackbody = nullptr;
  for (ShaderNode *n : graph.nodes) {
    blackbody = n->name == "Blackbody" ? dynamic_cast<MaterialXBlackbodyNode *>(n) : blackbody;
  }
  ASSERT_NE(blackbody, nullptr);
}

CCL_NAMESPACE_END
