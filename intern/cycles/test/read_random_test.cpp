/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* RANDOM family reader tests, moved verbatim from
 * materialx_usdshade_reader_test.cpp (phase 3.1 step-16 test
 * carve-out). The statistical-acceptance fixture island is copied
 * (the god TU keeps its original; read_noise_test.cpp carries its
 * own copy) inside an anonymous namespace. Suite names are
 * unchanged so printed test names stay stable. */
#include "testing/testing.h"
#include <bit>

#include <array>
#include <chrono>
#include <filesystem>
#include <functional>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

#include <pxr/base/gf/matrix3d.h>
#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec2f.h>
#include <pxr/base/tf/token.h>
#include <pxr/usd/sdf/assetPath.h>
#include <pxr/usd/sdf/copyUtils.h>
#include <pxr/usd/sdf/layer.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/sdf/types.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usd/primRange.h>
#include <pxr/usd/usdShade/material.h>
#include <pxr/usd/usdShade/nodeGraph.h>
#include <pxr/usd/usdShade/shader.h>

#include "materialx/authority_pipeline.h"
#include "materialx/graph.h"
#include "materialx/usdshade_reader.h"
#include "device/device.h"
#include "scene/scene.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "scene/shader_nodes_materialx.h"
#include "util/color.h"
#include "util/colorspace.h"
#include "util/half.h"
#include "util/image_metadata.h"
#include "util/profiling.h"
#include "util/stats.h"
#include "materialx/sha256.h"
#include "materialx_vector3_canonical_fixtures.h"
#include "materialx_standard_surface_scalar_fixtures.h"
#include <limits>

CCL_NAMESPACE_BEGIN

namespace {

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

void expect_materialx_vector_fa_literal_multiply(ShaderGraph &graph, const string &name,
                                                const float3 &value, const float factor)
{
  auto *combine = dynamic_cast<CombineXYZNode *>(materialx_multiply_named_node(graph, name));
  ASSERT_NE(combine, nullptr);
  for (int i = 0; i < 3; ++i) {
    const char *axis = i == 0 ? "X" : i == 1 ? "Y" : "Z";
    auto *math = dynamic_cast<MathNode *>(materialx_multiply_named_node(graph, name + "." + axis));
    ASSERT_NE(math, nullptr);
    EXPECT_EQ(math->get_math_type(), NODE_MATH_MATERIALX_MULTIPLY);
    EXPECT_EQ(math->input("Value1")->link, nullptr);
    EXPECT_EQ(math->input("Value2")->link, nullptr);
    EXPECT_FLOAT_EQ(math->get_value1(), i == 0 ? value.x : i == 1 ? value.y : value.z);
    EXPECT_FLOAT_EQ(math->get_value2(), factor);
    EXPECT_EQ(combine->input(axis)->link, math->output("Value"));
  }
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
      : path_(std::filesystem::temp_directory_path() / "cycles_materialx_reader_test.ppm")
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










/* Helper island copied from materialx_usdshade_reader_test.cpp (which keeps its
 * original); anonymous namespace keeps this copy internal-linkage. */
namespace {
/* Statistical procedural families (cellnoise, worleynoise, unifiednoise,
 * randomfloat, randomcolor): their math is judged statistically, so these
 * tests pin LOWERING ACCEPTANCE of the contract classes the noise sweep
 * refused: omitted (D) or typed-but-unvalued coordinates and controls,
 * constant-driven controls (K) and varying controls (V). */
namespace {

enum class ControlMode { Literal, Constant, Varying };

struct StatisticalControl {
  const char *name;
  pxr::SdfValueTypeName type;
  ControlMode mode;
  pxr::VtValue value;
};

struct StatisticalResult {
  bool read = false;
  bool lowered = false;
  string error;
  materialx::Graph graph;
  std::unordered_map<string, ShaderNode *> lowered_nodes;
  std::unique_ptr<ShaderGraph> shader_graph;
};

const char *terminal_for(const pxr::SdfValueTypeName &type)
{
  if (type == pxr::SdfValueTypeNames->Float) {
    return "ND_convert_float_surfaceshader";
  }
  if (type == pxr::SdfValueTypeNames->Float2) {
    return "ND_convert_vector2_surfaceshader";
  }
  if (type == pxr::SdfValueTypeNames->Color3f) {
    return "ND_convert_color3_surfaceshader";
  }
  return "ND_convert_vector3_surfaceshader";
}

StatisticalResult read_and_lower_statistical(const char *nodedef,
                                             const pxr::SdfValueTypeName &output_type,
                                             const std::vector<StatisticalControl> &controls,
                                             const char *unvalued_input = nullptr,
                                             const pxr::SdfValueTypeName &unvalued_type = {})
{
  StatisticalResult result;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  const pxr::SdfPath root("/Looks/Statistical");
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
  const auto shader = [&](const string &name, const char *id, const pxr::SdfValueTypeName &type) {
    auto node = pxr::UsdShadeShader::Define(stage, root.AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };
  pxr::UsdShadeShader node = shader("Procedural", nodedef, output_type);
  for (const StatisticalControl &control : controls) {
    const pxr::UsdShadeInput input = node.CreateInput(pxr::TfToken(control.name), control.type);
    if (control.mode == ControlMode::Literal) {
      input.Set(control.value);
      continue;
    }
    pxr::UsdShadeShader source;
    if (control.mode == ControlMode::Varying) {
      const char *id = control.type == pxr::SdfValueTypeNames->Float2 ?
                           "ND_geompropvalue_vector2" :
                       control.type == pxr::SdfValueTypeNames->Vector3f ||
                               control.type == pxr::SdfValueTypeNames->Float3 ?
                           "ND_geompropvalue_vector3" :
                           "ND_geompropvalue_float";
      source = shader(string("Primvar_") + control.name, id, control.type);
      source.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String)
          .Set(string("nzx_v"));
      if (string(id) == "ND_geompropvalue_vector3") {
        /* A vector3 primvar read needs an authored fallback. */
        source.CreateInput(pxr::TfToken("default"), control.type).Set(pxr::GfVec3f(0.0f));
      }
    }
    else {
      const char *id = control.type == pxr::SdfValueTypeNames->Int    ? "ND_constant_integer" :
                       control.type == pxr::SdfValueTypeNames->Bool   ? "ND_constant_boolean" :
                       control.type == pxr::SdfValueTypeNames->Float2 ? "ND_constant_vector2" :
                       control.type == pxr::SdfValueTypeNames->Float  ? "ND_constant_float" :
                                                                        "ND_constant_vector3";
      source = shader(string("K_") + control.name, id, control.type);
      source.CreateInput(pxr::TfToken("value"), control.type).Set(control.value);
    }
    input.ConnectToSource(source.ConnectableAPI(), pxr::TfToken("out"));
  }
  if (unvalued_input) {
    node.CreateInput(pxr::TfToken(unvalued_input), unvalued_type);
  }
  pxr::UsdShadeShader surface = shader("Surface", terminal_for(output_type),
                                       pxr::SdfValueTypeNames->Token);
  surface.CreateInput(pxr::TfToken("in"), output_type)
      .ConnectToSource(node.ConnectableAPI(), pxr::TfToken("out"));
  material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
      .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out"));
  result.read = materialx::read_usdshade_graph(material, &result.graph, &result.error);
  if (!result.read) {
    return result;
  }
  result.shader_graph = std::make_unique<ShaderGraph>();
  result.lowered = materialx::lower(result.graph, result.shader_graph.get(), &result.error);
  for (ShaderNode *lowered : result.shader_graph->nodes) {
    result.lowered_nodes[string(lowered->name.c_str())] = lowered;
  }
  return result;
}

const materialx::Node *find_ir_node(const materialx::Graph &graph, const char *name)
{
  for (const materialx::Node &node : graph.nodes) {
    if (node.name == name) {
      return &node;
    }
  }
  return nullptr;
}

}  // namespace
}  // namespace

TEST(materialx_usdshade_reader, reads_and_lowers_procedural_randomfloat_nodes)
{
  /* Real procedural-group NodeDefs from stdlib_defs.mtlx lines 1244-1257;
   * stdlib_ng.mtlx NG_randomfloat_float/_integer expands both through
   * cellnoise2d_float and a clamped range remap. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/RandomFloatProcedural"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader float_input = shader("FloatInput", "ND_constant_float", pxr::SdfValueTypeNames->Float);
  float_input.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  pxr::UsdShadeShader int_input = shader("IntegerInput", "ND_constant_integer", pxr::SdfValueTypeNames->Int);
  int_input.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Int).Set(7);

  pxr::UsdShadeShader random_float = shader(
      "RandomFloat", "ND_randomfloat_float", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(random_float.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(float_input.ConnectableAPI(), pxr::TfToken("out")));
  random_float.CreateInput(pxr::TfToken("min"), pxr::SdfValueTypeNames->Float).Set(0.2f);
  random_float.CreateInput(pxr::TfToken("max"), pxr::SdfValueTypeNames->Float).Set(0.8f);
  random_float.CreateInput(pxr::TfToken("seed"), pxr::SdfValueTypeNames->Int).Set(3);

  pxr::UsdShadeShader random_integer = shader(
      "RandomInteger", "ND_randomfloat_integer", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(random_integer.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Int)
                  .ConnectToSource(int_input.ConnectableAPI(), pxr::TfToken("out")));
  random_integer.CreateInput(pxr::TfToken("min"), pxr::SdfValueTypeNames->Float).Set(0.1f);
  random_integer.CreateInput(pxr::TfToken("max"), pxr::SdfValueTypeNames->Float).Set(0.9f);
  random_integer.CreateInput(pxr::TfToken("seed"), pxr::SdfValueTypeNames->Int).Set(5);

  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"),
                                  pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(random_float.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_metalness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(random_integer.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto find_node = [&](const char *name) -> const materialx::Node * {
    const auto it = std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const materialx::Node &node) {
      return node.name == name;
    });
    return it == graph.nodes.end() ? nullptr : &*it;
  };
  const materialx::Node *float_node = find_node("RandomFloat");
  ASSERT_NE(float_node, nullptr);
  ASSERT_EQ(float_node->nodedef, "ND_randomfloat_float");
  ASSERT_TRUE(float_node->inputs.contains("in"));
  EXPECT_FLOAT_EQ(float_node->inputs.at("in"), 0.25f);
  ASSERT_TRUE(float_node->inputs.contains("min"));
  ASSERT_TRUE(float_node->inputs.contains("max"));
  ASSERT_TRUE(float_node->int_inputs.contains("seed"));
  EXPECT_FLOAT_EQ(float_node->inputs.at("min"), 0.2f);
  EXPECT_FLOAT_EQ(float_node->inputs.at("max"), 0.8f);
  EXPECT_EQ(float_node->int_inputs.at("seed"), 3);
  const materialx::Node *integer_node = find_node("RandomInteger");
  ASSERT_NE(integer_node, nullptr);
  ASSERT_EQ(integer_node->nodedef, "ND_randomfloat_integer");
  ASSERT_TRUE(integer_node->links.contains("in"));
  EXPECT_EQ(integer_node->links.at("in").type, materialx::Type::Integer);
  ASSERT_TRUE(integer_node->inputs.contains("min"));
  ASSERT_TRUE(integer_node->inputs.contains("max"));
  ASSERT_TRUE(integer_node->int_inputs.contains("seed"));
  EXPECT_FLOAT_EQ(integer_node->inputs.at("min"), 0.1f);
  EXPECT_FLOAT_EQ(integer_node->inputs.at("max"), 0.9f);
  EXPECT_EQ(integer_node->int_inputs.at("seed"), 5);
}

TEST(materialx_usdshade_reader, reads_and_lowers_procedural_randomfloat_literal_inputs)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/RandomFloatLiteral"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };

  pxr::UsdShadeShader random_float = shader(
      "RandomFloat", "ND_randomfloat_float", pxr::SdfValueTypeNames->Float);
  random_float.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  random_float.CreateInput(pxr::TfToken("min"), pxr::SdfValueTypeNames->Float).Set(0.2f);
  random_float.CreateInput(pxr::TfToken("max"), pxr::SdfValueTypeNames->Float).Set(0.8f);
  random_float.CreateInput(pxr::TfToken("seed"), pxr::SdfValueTypeNames->Int).Set(3);

  pxr::UsdShadeShader random_integer = shader(
      "RandomInteger", "ND_randomfloat_integer", pxr::SdfValueTypeNames->Float);
  random_integer.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Int).Set(7);
  random_integer.CreateInput(pxr::TfToken("min"), pxr::SdfValueTypeNames->Float).Set(0.1f);
  random_integer.CreateInput(pxr::TfToken("max"), pxr::SdfValueTypeNames->Float).Set(0.9f);
  random_integer.CreateInput(pxr::TfToken("seed"), pxr::SdfValueTypeNames->Int).Set(5);

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"),
                                  pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(random_float.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_metalness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(random_integer.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto find_node = [&](const char *name) -> const materialx::Node * {
    const auto it = std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const materialx::Node &node) {
      return node.name == name;
    });
    return it == graph.nodes.end() ? nullptr : &*it;
  };
  const materialx::Node *float_node = find_node("RandomFloat");
  ASSERT_NE(float_node, nullptr);
  ASSERT_TRUE(float_node->inputs.contains("in"));
  EXPECT_FLOAT_EQ(float_node->inputs.at("in"), 0.25f);
  EXPECT_FALSE(float_node->links.contains("in"));
  const materialx::Node *integer_node = find_node("RandomInteger");
  ASSERT_NE(integer_node, nullptr);
  ASSERT_TRUE(integer_node->inputs.contains("in"));
  EXPECT_FLOAT_EQ(integer_node->inputs.at("in"), 7.0f);
  EXPECT_FALSE(integer_node->links.contains("in"));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, rejects_invalid_randomfloat_without_mutating_graph)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/BadRandomFloat"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, material.GetPath().AppendChild(pxr::TfToken("OpenPBR")));
  pxr::UsdShadeShader random = pxr::UsdShadeShader::Define(
      stage, material.GetPath().AppendChild(pxr::TfToken("Random")));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  random.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_randomfloat_float")));
  random.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  random.CreateInput(pxr::TfToken("min"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  random.CreateInput(pxr::TfToken("max"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  random.CreateInput(pxr::TfToken("seed"), pxr::SdfValueTypeNames->Int).Set(0);
  random.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"),
                                  pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(random.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  graph.nodes.push_back({"sentinel", "unsupported"});
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("min <= max"), string::npos) << error;
  ASSERT_EQ(graph.nodes.size(), 1);
  EXPECT_EQ(graph.nodes[0].name, "sentinel");
}

TEST(materialx_usdshade_reader, reads_and_lowers_procedural3d_randomcolor_variants)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/RandomColor"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/RandomColor").AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };

  pxr::UsdShadeShader float_input = shader(
      "FloatInput", "ND_constant_float", pxr::SdfValueTypeNames->Float);
  float_input.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.375f);
  pxr::UsdShadeShader integer_input = shader(
      "IntegerInput", "ND_constant_integer", pxr::SdfValueTypeNames->Int);
  integer_input.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Int).Set(7);

  pxr::UsdShadeShader random_float = shader(
      "RandomFloat", "ND_randomcolor_float", pxr::SdfValueTypeNames->Color3f);
  pxr::UsdShadeShader random_integer = shader(
      "RandomInteger", "ND_randomcolor_integer", pxr::SdfValueTypeNames->Color3f);
  for (pxr::UsdShadeShader random : {random_float, random_integer}) {
    random.CreateInput(pxr::TfToken("huelow"), pxr::SdfValueTypeNames->Float).Set(0.125f);
    random.CreateInput(pxr::TfToken("huehigh"), pxr::SdfValueTypeNames->Float).Set(0.875f);
    random.CreateInput(pxr::TfToken("saturationlow"), pxr::SdfValueTypeNames->Float).Set(0.25f);
    random.CreateInput(pxr::TfToken("saturationhigh"), pxr::SdfValueTypeNames->Float).Set(0.75f);
    random.CreateInput(pxr::TfToken("brightnesslow"), pxr::SdfValueTypeNames->Float).Set(0.5f);
    random.CreateInput(pxr::TfToken("brightnesshigh"), pxr::SdfValueTypeNames->Float).Set(1.0f);
    random.CreateInput(pxr::TfToken("seed"), pxr::SdfValueTypeNames->Int).Set(3);
  }
  ASSERT_TRUE(random_float.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(float_input.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(random_integer.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Int)
                  .ConnectToSource(integer_input.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader add = shader("Add", "ND_add_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(random_float.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(random_integer.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(add.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  const materialx::Node *read_float = nullptr;
  const materialx::Node *read_integer = nullptr;
  for (const materialx::Node &node : graph.nodes) {
    read_float = node.nodedef == "ND_randomcolor_float" ? &node : read_float;
    read_integer = node.nodedef == "ND_randomcolor_integer" ? &node : read_integer;
  }
  ASSERT_NE(read_float, nullptr);
  ASSERT_TRUE(read_float->inputs.contains("in"));
  EXPECT_FLOAT_EQ(read_float->inputs.at("in"), 0.375f);
  EXPECT_FLOAT_EQ(read_float->inputs.at("huelow"), 0.125f);
  EXPECT_EQ(read_float->int_inputs.at("seed"), 3);
  ASSERT_NE(read_integer, nullptr);
  EXPECT_EQ(read_integer->links.at("in").type, materialx::Type::Integer);
  EXPECT_FLOAT_EQ(read_integer->inputs.at("brightnesshigh"), 1.0f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  bool found_lowered_random = false;
  for (ShaderNode *node : lowered.nodes) {
    found_lowered_random = found_lowered_random || node->name == "RandomFloat";
  }
  EXPECT_TRUE(found_lowered_random);
}

TEST(materialx_usdshade_reader, reads_and_lowers_procedural3d_randomcolor_literal_inputs)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/RandomColorLiteral"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };

  pxr::UsdShadeShader random_float = shader(
      "RandomFloat", "ND_randomcolor_float", pxr::SdfValueTypeNames->Color3f);
  pxr::UsdShadeShader random_integer = shader(
      "RandomInteger", "ND_randomcolor_integer", pxr::SdfValueTypeNames->Color3f);
  random_float.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float).Set(0.375f);
  random_integer.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Int).Set(7);
  for (pxr::UsdShadeShader random : {random_float, random_integer}) {
    random.CreateInput(pxr::TfToken("huelow"), pxr::SdfValueTypeNames->Float).Set(0.125f);
    random.CreateInput(pxr::TfToken("huehigh"), pxr::SdfValueTypeNames->Float).Set(0.875f);
    random.CreateInput(pxr::TfToken("saturationlow"), pxr::SdfValueTypeNames->Float).Set(0.25f);
    random.CreateInput(pxr::TfToken("saturationhigh"), pxr::SdfValueTypeNames->Float).Set(0.75f);
    random.CreateInput(pxr::TfToken("brightnesslow"), pxr::SdfValueTypeNames->Float).Set(0.5f);
    random.CreateInput(pxr::TfToken("brightnesshigh"), pxr::SdfValueTypeNames->Float).Set(1.0f);
    random.CreateInput(pxr::TfToken("seed"), pxr::SdfValueTypeNames->Int).Set(3);
  }
  pxr::UsdShadeShader add = shader("Add", "ND_add_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(random_float.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(random_integer.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(add.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const materialx::Node *read_float = nullptr;
  const materialx::Node *read_integer = nullptr;
  for (const materialx::Node &node : graph.nodes) {
    read_float = node.nodedef == "ND_randomcolor_float" ? &node : read_float;
    read_integer = node.nodedef == "ND_randomcolor_integer" ? &node : read_integer;
  }
  ASSERT_NE(read_float, nullptr);
  EXPECT_FLOAT_EQ(read_float->inputs.at("in"), 0.375f);
  EXPECT_FALSE(read_float->links.contains("in"));
  ASSERT_NE(read_integer, nullptr);
  EXPECT_FLOAT_EQ(read_integer->inputs.at("in"), 7.0f);
  EXPECT_FALSE(read_integer->links.contains("in"));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, randomfloat_randomcolor_accept_default_constant_and_varying)
{
  for (const char *nodedef : {"ND_randomfloat_float", "ND_randomfloat_integer"}) {
    SCOPED_TRACE(nodedef);
    StatisticalResult defaulted = read_and_lower_statistical(
        nodedef, pxr::SdfValueTypeNames->Float, {});
    ASSERT_TRUE(defaulted.read) << defaulted.error;
    ASSERT_TRUE(defaulted.lowered) << defaulted.error;
    const materialx::Node *node = find_ir_node(defaulted.graph, "Procedural");
    EXPECT_EQ(node->inputs.at("in"), 0.0f);
    EXPECT_EQ(node->inputs.at("max"), 1.0f);
    EXPECT_EQ(node->int_inputs.at("seed"), 0);

    StatisticalResult result = read_and_lower_statistical(
        nodedef,
        pxr::SdfValueTypeNames->Float,
        {{"min", pxr::SdfValueTypeNames->Float, ControlMode::Varying, pxr::VtValue()},
         {"max", pxr::SdfValueTypeNames->Float, ControlMode::Constant, pxr::VtValue(0.75f)},
         {"seed", pxr::SdfValueTypeNames->Int, ControlMode::Constant, pxr::VtValue(7)}});
    ASSERT_TRUE(result.read) << result.error;
    ASSERT_TRUE(result.lowered) << result.error;
    node = find_ir_node(result.graph, "Procedural");
    EXPECT_EQ(node->int_inputs.at("seed"), 7);
    ShaderNode *range = result.lowered_nodes.at("Procedural");
    EXPECT_NE(range->input("To Min")->link, nullptr);
    EXPECT_NE(range->input("To Max")->link, nullptr);
  }
  for (const char *nodedef : {"ND_randomcolor_float", "ND_randomcolor_integer"}) {
    SCOPED_TRACE(nodedef);
    StatisticalResult defaulted = read_and_lower_statistical(
        nodedef, pxr::SdfValueTypeNames->Color3f, {});
    ASSERT_TRUE(defaulted.read) << defaulted.error;
    ASSERT_TRUE(defaulted.lowered) << defaulted.error;
    const materialx::Node *node = find_ir_node(defaulted.graph, "Procedural");
    EXPECT_FLOAT_EQ(node->inputs.at("saturationlow"), 0.825f);
    EXPECT_EQ(node->int_inputs.at("seed"), 0);

    StatisticalResult result = read_and_lower_statistical(
        nodedef,
        pxr::SdfValueTypeNames->Color3f,
        {{"huelow", pxr::SdfValueTypeNames->Float, ControlMode::Varying, pxr::VtValue()},
         {"brightnesshigh", pxr::SdfValueTypeNames->Float, ControlMode::Constant,
          pxr::VtValue(0.5f)},
         {"seed", pxr::SdfValueTypeNames->Int, ControlMode::Constant, pxr::VtValue(3)}});
    ASSERT_TRUE(result.read) << result.error;
    ASSERT_TRUE(result.lowered) << result.error;
    EXPECT_NE(result.lowered_nodes.at("Procedural.hue")->input("To Min")->link, nullptr);
    EXPECT_NE(result.lowered_nodes.at("Procedural.brightness")->input("To Max")->link, nullptr);
    EXPECT_EQ(result.lowered_nodes.at("Procedural.saturation")->input("To Min")->link, nullptr);
  }
}

/* ND_randomcolor_float: 'in' driven by a POINT float
 * primvar through a convert_color3_surfaceshader terminal. read_color_output
 * forwarded its optional (nullptr) emitted_float_shaders map into
 * read_float_output, an EXCEPTION_ACCESS_VIOLATION under
 * materialx_validate_authority. Must read and lower. */
TEST(materialx_usdshade_reader, randomcolor_float_primvar_in_under_convert_terminal_does_not_crash)
{
  const string usda =
      "#usda 1.0\n"
      "def Scope \"Looks\"\n{\n"
      "  def Material \"Material\"\n  {\n"
      "    token outputs:mtlx:surface.connect = </Looks/Material/Root.outputs:surface>\n"
      "    def NodeGraph \"Root\"\n    {\n"
      "      token outputs:surface.connect = </Looks/Material/Root/convert.outputs:out>\n"
      "      def Shader \"prim_in\"\n      {\n"
      "        uniform token info:id = \"ND_geompropvalue_float\"\n"
      "        uniform string inputs:geomprop = \"nzx_v\"\n"
      "        float outputs:out\n      }\n"
      "      def Shader \"under_test\"\n      {\n"
      "        uniform token info:id = \"ND_randomcolor_float\"\n"
      "        float inputs:in.connect = </Looks/Material/Root/prim_in.outputs:out>\n"
      "        float inputs:huelow = 0.2\n"
      "        float inputs:huehigh = 0.9\n"
      "        float inputs:saturationlow = 0.5\n"
      "        float inputs:saturationhigh = 0.9\n"
      "        float inputs:brightnesslow = 0.4\n"
      "        float inputs:brightnesshigh = 1.4\n"
      "        int inputs:seed = 13\n"
      "        color3f outputs:out\n      }\n"
      "      def Shader \"obs0\"\n      {\n"
      "        uniform token info:id = \"ND_extract_color3\"\n"
      "        color3f inputs:in.connect = </Looks/Material/Root/under_test.outputs:out>\n"
      "        uniform int inputs:index = 0\n"
      "        float outputs:out\n      }\n"
      "      def Shader \"mask\"\n      {\n"
      "        uniform token info:id = \"ND_combine3_color3\"\n"
      "        float inputs:in1.connect = </Looks/Material/Root/obs0.outputs:out>\n"
      "        float inputs:in2 = 0\n"
      "        float inputs:in3 = 0\n"
      "        color3f outputs:out\n      }\n"
      "      def Shader \"convert\"\n      {\n"
      "        uniform token info:id = \"ND_convert_color3_surfaceshader\"\n"
      "        color3f inputs:in.connect = </Looks/Material/Root/mask.outputs:out>\n"
      "        token outputs:out\n      }\n"
      "    }\n  }\n}\n";
  const auto stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage->GetRootLayer()->ImportFromString(usda));
  const auto material = pxr::UsdShadeMaterial(stage->GetPrimAtPath(pxr::SdfPath("/Looks/Material")));
  ASSERT_TRUE(material);
  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto random = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const auto &node) {
    return node.nodedef == "ND_randomcolor_float";
  });
  ASSERT_NE(random, graph.nodes.end());
  ASSERT_TRUE(random->links.contains("in"));
  EXPECT_EQ(random->links.at("in").type, materialx::Type::Float);
  ShaderGraph lowered;
  EXPECT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
}

CCL_NAMESPACE_END
