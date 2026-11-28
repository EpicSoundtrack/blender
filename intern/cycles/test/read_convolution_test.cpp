/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* CONVOLUTION family reader tests, moved verbatim from
 * materialx_usdshade_reader_test.cpp (phase 3.1 step-16 test
 * carve-out): blur and heighttonormal. The Vector3ContractFixture
 * struct is copied (the god TU keeps its original) inside an
 * anonymous namespace. Suite names are unchanged so printed test
 * names stay stable. */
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
struct Vector3ContractFixture {
  pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Material"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Material/Surface"));

  Vector3ContractFixture()
  {
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(0.8f);
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
        .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out"));
  }

  pxr::UsdShadeShader shader(const char *name, const char *id)
  {
    auto result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    return result;
  }

  pxr::UsdShadeShader constant(const pxr::SdfValueTypeName &type)
  {
    auto node = shader("Constant", "ND_constant_vector3");
    node.CreateInput(pxr::TfToken("value"), type).Set(pxr::GfVec3f(0.2f, 0.4f, 0.6f));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  }

  pxr::UsdShadeShader convert(const pxr::SdfValueTypeName &type)
  {
    auto node = shader("Convert", "ND_convert_vector3_color3");
    node.CreateInput(pxr::TfToken("in"), type);
    node.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
    surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
        .ConnectToSource(node.GetOutput(pxr::TfToken("out")));
    return node;
  }

  pxr::UsdShadeShader normalmap(const pxr::SdfValueTypeName &type)
  {
    auto node = shader("NormalMap", "ND_normalmap_float");
    node.CreateInput(pxr::TfToken("in"), type).Set(pxr::GfVec3f(0.5f, 0.5f, 1.0f));
    node.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float).Set(1.0f);
    node.CreateOutput(pxr::TfToken("out"), type);
    surface.CreateInput(pxr::TfToken("geometry_normal"), type)
        .ConnectToSource(node.GetOutput(pxr::TfToken("out")));
    return node;
  }
};
}  // namespace

TEST(materialx_usdshade_reader, reads_zero_size_blur_float_as_exact_identity_node)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  pxr::UsdShadeShader scalar = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Scalar"));
  pxr::UsdShadeShader blur = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Blur"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  scalar.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  scalar.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.75f);
  scalar.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  blur.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_blur_float")));
  ASSERT_TRUE(blur.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(scalar.ConnectableAPI(), pxr::TfToken("out")));
  blur.CreateInput(pxr::TfToken("size"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  blur.CreateInput(pxr::TfToken("filtertype"), pxr::SdfValueTypeNames->String).Set("gaussian");
  blur.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(blur.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  const materialx::Node *read_blur = nullptr;
  for (const materialx::Node &node : graph.nodes) {
    read_blur = node.nodedef == "ND_blur_float" ? &node : read_blur;
  }
  ASSERT_NE(read_blur, nullptr);
  EXPECT_FLOAT_EQ(read_blur->inputs.at("size"), 0.0f);
  EXPECT_EQ(read_blur->string_inputs.at("filtertype"), "box");
  EXPECT_EQ(read_blur->links.at("in").type, materialx::Type::Float);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_connected_zero_size_blur_vector3_with_usd_type_aliases)
{
  for (const pxr::SdfValueTypeName *type : {&pxr::SdfValueTypeNames->Vector3f,
                                           &pxr::SdfValueTypeNames->Float3}) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/BlurVector3"));
    const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &output_type) {
      pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
          stage, material.GetPath().AppendChild(pxr::TfToken(name)));
      node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      node.CreateOutput(pxr::TfToken("out"), output_type);
      return node;
    };
    pxr::UsdShadeShader constant = shader("Constant", "ND_constant_vector3", *type);
    constant.CreateInput(pxr::TfToken("value"), *type).Set(pxr::GfVec3f(0.25f, 0.5f, 0.75f));
    pxr::UsdShadeShader blur = shader("Blur", "ND_blur_vector3", *type);
    ASSERT_TRUE(blur.CreateInput(pxr::TfToken("in"), *type)
                    .ConnectToSource(constant.ConnectableAPI(), pxr::TfToken("out")));
    blur.CreateInput(pxr::TfToken("size"), pxr::SdfValueTypeNames->Float).Set(0.0f);
    blur.CreateInput(pxr::TfToken("filtertype"), pxr::SdfValueTypeNames->String).Set("box");
    pxr::UsdShadeShader surface = shader(
        "Surface", "ND_convert_vector3_surfaceshader", pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("in"), *type)
                    .ConnectToSource(blur.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
    const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
      return node.nodedef == "ND_blur_vector3";
    });
    ASSERT_NE(found, graph.nodes.end());
    ASSERT_TRUE(found->links.contains("in"));
    EXPECT_EQ(found->links.at("in").source_node, "Constant");
    EXPECT_EQ(found->links.at("in").type, materialx::Type::Vector3);
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;

    // The alias must not admit a color-typed blur output.
    blur.GetPrim().RemoveProperty(pxr::TfToken("outputs:out"));
    blur.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
    materialx::Graph rejected;
    error.clear();
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &rejected, &error));
  }
}

TEST(materialx_usdshade_reader, reads_literal_zero_size_blur_float_as_exact_identity_node)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  pxr::UsdShadeShader blur = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Blur"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  blur.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_blur_float")));
  blur.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float).Set(0.375f);
  blur.CreateInput(pxr::TfToken("size"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  blur.CreateInput(pxr::TfToken("filtertype"), pxr::SdfValueTypeNames->String).Set("box");
  blur.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(blur.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  const materialx::Node *read_blur = nullptr;
  for (const materialx::Node &node : graph.nodes) {
    read_blur = node.nodedef == "ND_blur_float" ? &node : read_blur;
  }
  ASSERT_NE(read_blur, nullptr);
  EXPECT_FLOAT_EQ(read_blur->inputs.at("in"), 0.375f);
  EXPECT_FLOAT_EQ(read_blur->inputs.at("size"), 0.0f);
  EXPECT_EQ(read_blur->string_inputs.at("filtertype"), "box");

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  ValueNode *native_blur = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    native_blur = node->name == "Blur" ? dynamic_cast<ValueNode *>(node) : native_blur;
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(native_blur, nullptr);
  EXPECT_FLOAT_EQ(native_blur->get_value(), 0.375f);
  ASSERT_NE(principled, nullptr);
  EXPECT_EQ(principled->input("Base Weight")->link, native_blur->output("Value"));
  EXPECT_EQ(principled->input("SurfaceMixWeight")->link, nullptr);
}

TEST(materialx_usdshade_reader, rejects_nonzero_blur_without_mutating_graph)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  pxr::UsdShadeShader scalar = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Scalar"));
  pxr::UsdShadeShader blur = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Blur"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  scalar.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  scalar.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.75f);
  scalar.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  blur.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_blur_float")));
  ASSERT_TRUE(blur.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(scalar.ConnectableAPI(), pxr::TfToken("out")));
  blur.CreateInput(pxr::TfToken("size"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  blur.CreateInput(pxr::TfToken("filtertype"), pxr::SdfValueTypeNames->String).Set("box");
  blur.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(blur.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  graph.nodes.push_back({"sentinel", "unsupported"});
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("size 0.0"), string::npos) << error;
  ASSERT_EQ(graph.nodes.size(), 1);
  EXPECT_EQ(graph.nodes[0].name, "sentinel");
}

TEST(materialx_usdshade_reader, reads_constant_heighttonormal_as_flat_normal)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/HeightToNormalFlat"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/HeightToNormalFlat/OpenPBR"));
  pxr::UsdShadeShader height = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/HeightToNormalFlat/HeightToNormal"));
  pxr::UsdShadeShader convert = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/HeightToNormalFlat/Convert"));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  height.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_heighttonormal_vector3")));
  height.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  height.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float).Set(2.0f);
  height.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.5f, 0.25f));
  height.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Vector3f);

  convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector3_color3")));
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Vector3f)
                  .ConnectToSource(height.ConnectableAPI(), pxr::TfToken("out")));
  convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));

  std::unordered_map<string, ShaderNode *> lowered_nodes;
  for (ShaderNode *node : lowered.nodes) {
    lowered_nodes[node->name.string()] = node;
  }
  ASSERT_NE(dynamic_cast<CombineXYZNode *>(lowered_nodes["HeightToNormal"]), nullptr);
  ASSERT_NE(dynamic_cast<PrincipledBsdfNode *>(lowered_nodes["OpenPBR"]), nullptr);
  ASSERT_NE(dynamic_cast<PrincipledBsdfNode *>(lowered_nodes["OpenPBR"])->input("Base Color")->link,
            nullptr);
  EXPECT_EQ(dynamic_cast<PrincipledBsdfNode *>(lowered_nodes["OpenPBR"])
                ->input("Base Color")
                ->link->parent,
            lowered_nodes["Convert"]);
}

/* A linked literal
 * ND_constant_float height (formerly refused) has zero derivatives and
 * lowers to the exact flat encoded normal (0.5, 0.5, 1). */
TEST(materialx_usdshade_reader, linked_constant_height_heighttonormal_lowers_to_flat_normal)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/HeightToNormalRejected"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/HeightToNormalRejected/OpenPBR"));
  pxr::UsdShadeShader height = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/HeightToNormalRejected/HeightToNormal"));
  pxr::UsdShadeShader displacement = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/HeightToNormalRejected/Displacement"));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  height.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_heighttonormal_vector3")));
  pxr::UsdShadeShader height_value = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/HeightToNormalRejected/HeightValue"));
  height_value.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  height_value.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  height_value.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(height.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(height_value.ConnectableAPI(), pxr::TfToken("out")));
  height.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  height.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.5f, 0.25f));
  height.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);

  displacement.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_displacement_vector3")));
  ASSERT_TRUE(displacement.CreateInput(pxr::TfToken("displacement"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(height.ConnectableAPI(), pxr::TfToken("out")));
  displacement.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateDisplacementOutput()
                  .ConnectToSource(displacement.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto read = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &n) {
    return n.nodedef == "ND_heighttonormal_vector3";
  });
  ASSERT_NE(read, graph.nodes.end());
  ASSERT_TRUE(read->links.contains("in"));
  ASSERT_TRUE(materialx::validate(graph));
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
  CombineXYZNode *flat = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    EXPECT_EQ(dynamic_cast<MaterialXHeightToNormalNode *>(node), nullptr) << node->name.string();
    flat = node->name == read->name ? dynamic_cast<CombineXYZNode *>(node) : flat;
  }
  ASSERT_NE(flat, nullptr);
  EXPECT_FLOAT_EQ(flat->get_x(), 0.5f);
  EXPECT_FLOAT_EQ(flat->get_y(), 0.5f);
  EXPECT_FLOAT_EQ(flat->get_z(), 1.0f);
}

TEST(materialx_usdshade_reader, reads_extract_vector4_w_from_zero_size_blur_opacity)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Vector4BlurOpacity"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader source = shader("Vector4");
  source.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector4")));
  source.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(0.25f, 0.5f, 0.75f, 0.875f));
  source.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);

  pxr::UsdShadeShader blur = shader("BlurVector4");
  blur.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_blur_vector4")));
  ASSERT_TRUE(blur.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(source.ConnectableAPI(), pxr::TfToken("out")));
  blur.CreateInput(pxr::TfToken("size"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  blur.CreateInput(pxr::TfToken("filtertype"), pxr::SdfValueTypeNames->String).Set("box");
  blur.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);

  pxr::UsdShadeShader extract = shader("Opacity");
  extract.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_vector4")));
  ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(blur.ConnectableAPI(), pxr::TfToken("out")));
  extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
  extract.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);

  pxr::UsdShadeShader surface = shader("OpenPBR");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("geometry_opacity"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto read_extract = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
    return node.nodedef == "ND_extract_vector4";
  });
  ASSERT_NE(read_extract, graph.nodes.end());
  EXPECT_EQ(read_extract->links.at("in").source_node, "BlurVector4");
  EXPECT_EQ(read_extract->int_inputs.at("index"), 3);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
}

TEST(materialx_usdshade_reader,
     heighttonormal_vector3_rejects_time_sampled_height_transactionally)
{
  Vector3ContractFixture fixture;
  auto normalmap = fixture.normalmap(pxr::SdfValueTypeNames->Float3);

  auto heighttonormal = fixture.shader("HeightToNormal", "ND_heighttonormal_vector3");
  const pxr::UsdShadeInput height = heighttonormal.CreateInput(
      pxr::TfToken("in"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(height.Set(0.25f));
  ASSERT_TRUE(height.Set(0.5f, pxr::UsdTimeCode(1.0)));
  heighttonormal.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  heighttonormal.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.75f));
  heighttonormal.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Vector3f);
  ASSERT_TRUE(normalmap.GetInput(pxr::TfToken("in"))
                  .ConnectToSource(heighttonormal.GetOutput(pxr::TfToken("out"))));

  string before;
  ASSERT_TRUE(fixture.stage->GetRootLayer()->ExportToString(&before));
  materialx::Graph graph;
  graph.nodes.push_back({"sentinel", "unsupported"});
  graph.has_displacement = true;
  graph.displacement.value = 0.42f;
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(fixture.material, &graph, &error));
  EXPECT_NE(error.find("input 'in' does not support time samples"), string::npos) << error;
  ASSERT_EQ(graph.nodes.size(), 1u);
  EXPECT_EQ(graph.nodes[0].name, "sentinel");
  EXPECT_EQ(graph.nodes[0].nodedef, "unsupported");
  EXPECT_TRUE(graph.has_displacement);
  EXPECT_FLOAT_EQ(graph.displacement.value, 0.42f);
  string after;
  ASSERT_TRUE(fixture.stage->GetRootLayer()->ExportToString(&after));
  EXPECT_EQ(before, after);
}

TEST(materialx_usdshade_reader, reads_fractal_heighttonormal_with_implicit_uv0)
{
  Vector3ContractFixture fixture;
  auto normalmap = fixture.normalmap(pxr::SdfValueTypeNames->Vector3f);
  auto position = fixture.shader("Position", "ND_position_vector3");
  position.CreateInput(pxr::TfToken("space"), pxr::SdfValueTypeNames->String)
      .Set(string("object"));
  position.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);

  auto position_scale = fixture.shader("PositionScale", "ND_multiply_vector3");
  ASSERT_TRUE(position_scale.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(position.GetOutput(pxr::TfToken("out"))));
  position_scale.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(18.0f));
  position_scale.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);

  auto fractal = fixture.shader("Height", "ND_fractal3d_float");
  ASSERT_TRUE(fractal.CreateInput(pxr::TfToken("position"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(position_scale.GetOutput(pxr::TfToken("out"))));
  fractal.CreateInput(pxr::TfToken("amplitude"), pxr::SdfValueTypeNames->Float).Set(0.0002f);
  fractal.CreateInput(pxr::TfToken("lacunarity"), pxr::SdfValueTypeNames->Float).Set(2.0f);
  fractal.CreateInput(pxr::TfToken("diminish"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  fractal.CreateInput(pxr::TfToken("octaves"), pxr::SdfValueTypeNames->Int).Set(7);
  fractal.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);

  auto height = fixture.shader("HeightToNormal", "ND_heighttonormal_vector3");
  ASSERT_TRUE(height.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(fractal.GetOutput(pxr::TfToken("out"))));
  height.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  height.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2);
  height.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Vector3f);
  ASSERT_TRUE(normalmap.GetInput(pxr::TfToken("in"))
                  .ConnectToSource(height.GetOutput(pxr::TfToken("out"))));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(fixture.material, &graph, &error)) << error;
  const auto find_node = [&](const string &name) {
    return std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const materialx::Node &node) {
      return node.name == name;
    });
  };
  const auto height_node = find_node("HeightToNormal");
  ASSERT_NE(height_node, graph.nodes.end());
  ASSERT_TRUE(height_node->links.contains("in"));
  EXPECT_EQ(height_node->links.at("in").source_node, "Height");
  ASSERT_TRUE(height_node->links.contains("texcoord"));
  EXPECT_EQ(height_node->links.at("texcoord").type, materialx::Type::Vector2);
  EXPECT_FALSE(height_node->vector2_inputs.contains("texcoord"));
  const auto normalmap_node = find_node("NormalMap");
  ASSERT_NE(normalmap_node, graph.nodes.end());
  EXPECT_EQ(normalmap_node->links.at("in").source_node, "HeightToNormal");

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
  MaterialXHeightToNormalNode *lowered_height = nullptr;
  for (ShaderNode *candidate : lowered.nodes) {
    lowered_height = candidate->name == "HeightToNormal" ?
                         dynamic_cast<MaterialXHeightToNormalNode *>(candidate) :
                         lowered_height;
  }
  ASSERT_NE(lowered_height, nullptr);
  EXPECT_FLOAT_EQ(lowered_height->get_scale(), 1.0f);
}

TEST(materialx_usdshade_reader, reads_and_lowers_heighttonormal_with_omitted_default_inputs)
{
  Vector3ContractFixture fixture;
  auto normalmap = fixture.normalmap(pxr::SdfValueTypeNames->Vector3f);

  auto height = fixture.shader("HeightToNormal", "ND_heighttonormal_vector3");
  height.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Vector3f);
  ASSERT_TRUE(normalmap.GetInput(pxr::TfToken("in"))
                  .ConnectToSource(height.GetOutput(pxr::TfToken("out"))));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(fixture.material, &graph, &error)) << error;
  const auto find_node = [&](const string &name) {
    return std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const materialx::Node &node) {
      return node.name == name;
    });
  };
  const auto height_node = find_node("HeightToNormal");
  ASSERT_NE(height_node, graph.nodes.end());
  EXPECT_FLOAT_EQ(height_node->inputs.at("in"), 0.0f);
  EXPECT_FLOAT_EQ(height_node->inputs.at("scale"), 1.0f);
  ASSERT_TRUE(height_node->links.contains("texcoord"));
  EXPECT_EQ(height_node->links.at("texcoord").type, materialx::Type::Vector2);
  const auto texcoord_node = find_node(height_node->links.at("texcoord").source_node);
  ASSERT_NE(texcoord_node, graph.nodes.end());
  EXPECT_EQ(texcoord_node->nodedef, "ND_geompropvalue_vector2");
  EXPECT_EQ(texcoord_node->string_inputs.at("geomprop"), "");

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
  ASSERT_NE(lowered.output()->input("Surface")->link, nullptr);
  CombineXYZNode *flat_normal = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    flat_normal = node->name == "HeightToNormal" ? dynamic_cast<CombineXYZNode *>(node) : flat_normal;
  }
  ASSERT_NE(flat_normal, nullptr);
  EXPECT_FLOAT_EQ(flat_normal->get_x(), 0.5f);
  EXPECT_FLOAT_EQ(flat_normal->get_y(), 0.5f);
  EXPECT_FLOAT_EQ(flat_normal->get_z(), 1.0f);
}

CCL_NAMESPACE_END
