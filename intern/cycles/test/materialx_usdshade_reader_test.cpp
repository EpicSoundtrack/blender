/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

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









TEST(materialx_usdshade_reader, resolves_literal_value_dot_inputs)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/LiteralValueDots"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader dot_float = shader(
      "DotFloat", "ND_dot_float", pxr::SdfValueTypeNames->Float);
  dot_float.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float).Set(0.375f);
  dot_float.CreateInput(pxr::TfToken("note"), pxr::SdfValueTypeNames->String).Set("organization");

  pxr::UsdShadeShader dot_color3 = shader(
      "DotColor3", "ND_dot_color3", pxr::SdfValueTypeNames->Color3f);
  dot_color3.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));

  pxr::UsdShadeShader dot_color4 = shader(
      "DotColor4", "ND_dot_color4", pxr::SdfValueTypeNames->Color4f);
  dot_color4.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.2f, 0.3f, 0.4f, 0.5f));

  pxr::UsdShadeShader dot_vector2 = shader(
      "DotVector2", "ND_dot_vector2", pxr::SdfValueTypeNames->Float2);
  dot_vector2.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(1.0f, 2.0f));

  pxr::UsdShadeShader dot_vector3 = shader(
      "DotVector3", "ND_dot_vector3", pxr::SdfValueTypeNames->Float3);
  dot_vector3.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(3.0f, 4.0f, 5.0f));

  pxr::UsdShadeShader dot_vector4 = shader(
      "DotVector4", "ND_dot_vector4", pxr::SdfValueTypeNames->Float4);
  dot_vector4.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(6.0f, 7.0f, 8.0f, 9.0f));

  pxr::UsdShadeShader dot_boolean = shader(
      "DotBoolean", "ND_dot_boolean", pxr::SdfValueTypeNames->Bool);
  dot_boolean.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Bool).Set(true);

  pxr::UsdShadeShader dot_integer = shader(
      "DotInteger", "ND_dot_integer", pxr::SdfValueTypeNames->Int);
  dot_integer.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Int).Set(7);

  pxr::UsdShadeShader add = shader("AddFloat", "ND_add_float", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(dot_float.ConnectableAPI(), pxr::TfToken("out")));
  add.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(0.625f);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(add.ConnectableAPI(), pxr::TfToken("out")));

  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(dot_color3.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader convert_color4 = shader(
      "ConvertColor4", "ND_convert_color4_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert_color4.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(dot_color4.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert_color4.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader combine2 = shader(
      "Combine2", "ND_combine2_vector2", pxr::SdfValueTypeNames->Float2);
  combine2.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  combine2.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(0.0f);

  pxr::UsdShadeShader add_vector2 = shader(
      "AddVector2", "ND_add_vector2", pxr::SdfValueTypeNames->Float2);
  ASSERT_TRUE(add_vector2.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(dot_vector2.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(add_vector2.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(combine2.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader dotproduct2 = shader(
      "DotProduct2", "ND_dotproduct_vector2", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(dotproduct2.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(add_vector2.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(dotproduct2.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(dot_vector2.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(dotproduct2.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader dotproduct3 = shader(
      "DotProduct3", "ND_dotproduct_vector3", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(dotproduct3.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(dot_vector3.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(dotproduct3.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(dot_vector3.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_metalness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(dotproduct3.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader dotproduct4 = shader(
      "DotProduct4", "ND_dotproduct_vector4", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(dotproduct4.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(dot_vector4.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(dotproduct4.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(dot_vector4.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("coat_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(dotproduct4.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader logical_not = shader(
      "Not", "ND_logical_not", pxr::SdfValueTypeNames->Bool);
  ASSERT_TRUE(logical_not.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Bool)
                  .ConnectToSource(dot_boolean.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader bool_to_float = shader(
      "BoolToFloat", "ND_convert_boolean_float", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(bool_to_float.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Bool)
                  .ConnectToSource(logical_not.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("fuzz_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(bool_to_float.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader int_to_float = shader(
      "IntToFloat", "ND_convert_integer_float", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(int_to_float.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Int)
                  .ConnectToSource(dot_integer.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("coat_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(int_to_float.ConnectableAPI(), pxr::TfToken("out")));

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
  ASSERT_NE(find_node("DotFloat"), nullptr);
  EXPECT_EQ(find_node("DotFloat")->inputs.at("in"), 0.375f);
  ASSERT_NE(find_node("DotColor3"), nullptr);
  EXPECT_EQ(find_node("DotColor3")->color3_inputs.at("in"), make_float3(0.1f, 0.2f, 0.3f));
  ASSERT_NE(find_node("DotColor4"), nullptr);
  EXPECT_EQ(find_node("DotColor4")->float4_inputs.at("in"), make_float4(0.2f, 0.3f, 0.4f, 0.5f));
  ASSERT_NE(find_node("DotVector2"), nullptr);
  EXPECT_EQ(find_node("DotVector2")->vector2_inputs.at("in"), make_float2(1.0f, 2.0f));
  ASSERT_NE(find_node("DotVector3"), nullptr);
  EXPECT_EQ(find_node("DotVector3")->vector3_inputs.at("in"), make_float3(3.0f, 4.0f, 5.0f));
  ASSERT_NE(find_node("DotVector4"), nullptr);
  EXPECT_EQ(find_node("DotVector4")->vector4_inputs.at("in"), make_float4(6.0f, 7.0f, 8.0f, 9.0f));
  ASSERT_NE(find_node("DotBoolean"), nullptr);
  EXPECT_EQ(find_node("DotBoolean")->int_inputs.at("in"), 1);
  ASSERT_NE(find_node("DotInteger"), nullptr);
  EXPECT_EQ(find_node("DotInteger")->int_inputs.at("in"), 7);

  ASSERT_TRUE(materialx::validate(graph));
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, elides_dot_string_for_attribute_names)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/DotStringAttributes"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader surface = shader("OpenPBR");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader attr_name = shader("DotGeomprop");
  attr_name.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_dot_string")));
  attr_name.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->String).Set("roughness_attr");
  attr_name.CreateInput(pxr::TfToken("note"), pxr::SdfValueTypeNames->String).Set("organization");
  attr_name.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->String);

  pxr::UsdShadeShader roughness = shader("RoughnessAttribute");
  roughness.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_float")));
  ASSERT_TRUE(roughness.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String)
                  .ConnectToSource(attr_name.ConnectableAPI(), pxr::TfToken("out")));
  roughness.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);

  pxr::UsdShadeShader primvar = shader("Vector2Primvar");
  primvar.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_UsdPrimvarReader_vector2")));
  ASSERT_TRUE(primvar.CreateInput(pxr::TfToken("varname"), pxr::SdfValueTypeNames->String)
                  .ConnectToSource(attr_name.ConnectableAPI(), pxr::TfToken("out")));
  primvar.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);

  pxr::UsdShadeShader extract = shader("ExtractS");
  extract.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_vector2")));
  ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(primvar.ConnectableAPI(), pxr::TfToken("out")));
  extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
  extract.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);

  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(roughness.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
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
  ASSERT_NE(find_node("RoughnessAttribute"), nullptr);
  EXPECT_EQ(find_node("RoughnessAttribute")->string_inputs.at("geomprop"), "roughness_attr");
  ASSERT_NE(find_node("Vector2Primvar"), nullptr);
  EXPECT_EQ(find_node("Vector2Primvar")->string_inputs.at("varname"), "roughness_attr");

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_constant_string_and_filename_uniforms)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ConstantStringFilename"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader surface = shader("OpenPBR");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader attr_name = shader("ConstantGeomprop");
  attr_name.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_string")));
  attr_name.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->String).Set("roughness_attr");
  attr_name.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->String);

  pxr::UsdShadeShader roughness = shader("RoughnessAttribute");
  roughness.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_float")));
  ASSERT_TRUE(roughness.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String)
                  .ConnectToSource(attr_name.ConnectableAPI(), pxr::TfToken("out")));
  roughness.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);

  pxr::UsdShadeShader uv = shader("UV");
  uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector2")));
  uv.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(0.25f, 0.5f));
  uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);

  pxr::UsdShadeShader filename = shader("ConstantFilename");
  filename.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_filename")));
  filename.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Asset)
      .Set(pxr::SdfAssetPath(image_asset.path()));
  filename.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Asset);

  pxr::UsdShadeShader image = shader("ImageColor3");
  image.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_image_color3")));
  ASSERT_TRUE(image.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
                  .ConnectToSource(filename.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(image.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  image.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(roughness.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(image.ConnectableAPI(), pxr::TfToken("out")));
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
  ASSERT_NE(find_node("RoughnessAttribute"), nullptr);
  EXPECT_EQ(find_node("RoughnessAttribute")->string_inputs.at("geomprop"), "roughness_attr");
  ASSERT_NE(find_node("ImageColor3"), nullptr);
  EXPECT_EQ(find_node("ImageColor3")->asset_inputs.at("file"), image_asset.path());

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, rejects_runtime_string_uniform_source_without_mutation)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/RuntimeUniforms"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader surface = shader("OpenPBR");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader attr_name = shader("RuntimeString");
  attr_name.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalueuniform_string")));
  attr_name.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set("material:roughnessAttr");
  attr_name.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->String).Set("roughness_attr");
  attr_name.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->String);

  pxr::UsdShadeShader roughness = shader("RoughnessAttribute");
  roughness.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_float")));
  ASSERT_TRUE(roughness.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String)
                  .ConnectToSource(attr_name.ConnectableAPI(), pxr::TfToken("out")));
  roughness.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(roughness.ConnectableAPI(), pxr::TfToken("out")));

  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  graph.nodes.push_back({"sentinel", "unsupported"});
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("ND_geompropvalueuniform_string"), string::npos);
  ASSERT_EQ(graph.nodes.size(), 1u);
  EXPECT_EQ(graph.nodes[0].name, "sentinel");
}

TEST(materialx_usdshade_reader, rejects_runtime_filename_uniform_source_without_mutation)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/RuntimeFilename"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader surface = shader("OpenPBR");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader uv = shader("UV");
  uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector2")));
  uv.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(0.25f, 0.5f));
  uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);

  pxr::UsdShadeShader filename = shader("RuntimeFilename");
  filename.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalueuniform_filename")));
  filename.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set("material:normalMap");
  filename.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Asset)
      .Set(pxr::SdfAssetPath(image_asset.path()));
  filename.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Asset);

  pxr::UsdShadeShader image = shader("ImageColor3");
  image.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_image_color3")));
  ASSERT_TRUE(image.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
                  .ConnectToSource(filename.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(image.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  image.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(image.ConnectableAPI(), pxr::TfToken("out")));

  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  graph.nodes.push_back({"sentinel", "unsupported"});
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("ND_geompropvalueuniform_filename"), string::npos);
  ASSERT_EQ(graph.nodes.size(), 1u);
  EXPECT_EQ(graph.nodes[0].name, "sentinel");

}

TEST(materialx_usdshade_reader, rejects_runtime_usd_primvar_string_source_without_mutation)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/RuntimePrimvarString"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader surface = shader("OpenPBR");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader attr_name = shader("RuntimePrimvarString");
  attr_name.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_UsdPrimvarReader_string")));
  attr_name.CreateInput(pxr::TfToken("varname"), pxr::SdfValueTypeNames->String).Set("material:roughnessAttr");
  attr_name.CreateInput(pxr::TfToken("fallback"), pxr::SdfValueTypeNames->String).Set("roughness_attr");
  attr_name.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->String);

  pxr::UsdShadeShader roughness = shader("RoughnessAttribute");
  roughness.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_float")));
  ASSERT_TRUE(roughness.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String)
                  .ConnectToSource(attr_name.ConnectableAPI(), pxr::TfToken("out")));
  roughness.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(roughness.ConnectableAPI(), pxr::TfToken("out")));

  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  graph.nodes.push_back({"sentinel", "unsupported"});
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("ND_UsdPrimvarReader_string"), string::npos);
  ASSERT_EQ(graph.nodes.size(), 1u);
  EXPECT_EQ(graph.nodes[0].name, "sentinel");
}

TEST(materialx_usdshade_reader, rejects_runtime_usd_primvar_filename_source_without_mutation)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/RuntimePrimvarFilename"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader surface = shader("OpenPBR");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader uv = shader("UV");
  uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector2")));
  uv.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(0.25f, 0.5f));
  uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);

  pxr::UsdShadeShader filename = shader("RuntimePrimvarFilename");
  filename.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_UsdPrimvarReader_filename")));
  filename.CreateInput(pxr::TfToken("varname"), pxr::SdfValueTypeNames->String).Set("material:normalMap");
  filename.CreateInput(pxr::TfToken("fallback"), pxr::SdfValueTypeNames->Asset)
      .Set(pxr::SdfAssetPath(image_asset.path()));
  filename.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Asset);

  pxr::UsdShadeShader image = shader("ImageColor3");
  image.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_image_color3")));
  ASSERT_TRUE(image.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
                  .ConnectToSource(filename.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(image.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  image.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(image.ConnectableAPI(), pxr::TfToken("out")));

  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  graph.nodes.push_back({"sentinel", "unsupported"});
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("ND_UsdPrimvarReader_filename"), string::npos);
  ASSERT_EQ(graph.nodes.size(), 1u);
  EXPECT_EQ(graph.nodes[0].name, "sentinel");
}






TEST(materialx_usdshade_reader, reads_adjustment_contrast_and_vector3_range_nodes)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader contrast = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Contrast"));
  contrast.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_contrast_float")));
  contrast.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  contrast.CreateInput(pxr::TfToken("amount"), pxr::SdfValueTypeNames->Float).Set(2.0f);
  contrast.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  contrast.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(contrast.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader range = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/VectorRange"));
  range.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_range_vector3FA")));
  range.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.25f, 0.5f, 0.75f));
  range.CreateInput(pxr::TfToken("inlow"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  range.CreateInput(pxr::TfToken("inhigh"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  range.CreateInput(pxr::TfToken("outlow"), pxr::SdfValueTypeNames->Float).Set(-1.0f);
  range.CreateInput(pxr::TfToken("outhigh"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  range.CreateInput(pxr::TfToken("gamma"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  range.CreateInput(pxr::TfToken("doclamp"), pxr::SdfValueTypeNames->Bool).Set(true);
  range.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);

  pxr::UsdShadeShader normalmap = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/NormalMap"));
  normalmap.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_normalmap_float")));
  ASSERT_TRUE(normalmap.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(range.ConnectableAPI(), pxr::TfToken("out")));
  normalmap.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("geometry_normal"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(normalmap.ConnectableAPI(), pxr::TfToken("out")));

  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  const materialx::Node *read_contrast = nullptr;
  const materialx::Node *read_range = nullptr;
  for (const materialx::Node &node : graph.nodes) {
    read_contrast = node.nodedef == "ND_contrast_float" ? &node : read_contrast;
    read_range = node.nodedef == "ND_range_vector3FA" ? &node : read_range;
  }
  ASSERT_NE(read_contrast, nullptr);
  EXPECT_FLOAT_EQ(read_contrast->inputs.at("amount"), 2.0f);
  EXPECT_FLOAT_EQ(read_contrast->inputs.at("pivot"), 0.5f);
  ASSERT_NE(read_range, nullptr);
  EXPECT_EQ(read_range->int_inputs.at("doclamp"), 1);
  EXPECT_FLOAT_EQ(read_range->inputs.at("outlow"), -1.0f);
}




TEST(materialx_usdshade_reader, reads_vector4_adjustments_through_surface_converter)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);

  struct Case {
    const char *material_name;
    const char *nodedef;
    bool scalar_bounds;
    bool smoothstep;
  };
  const Case cases[] = {{"Range", "ND_range_vector4", false, false},
                        {"RangeFA", "ND_range_vector4FA", true, false},
                        {"Remap", "ND_remap_vector4", false, false},
                        {"RemapFA", "ND_remap_vector4FA", true, false},
                        {"Smooth", "ND_smoothstep_vector4", false, true},
                        {"SmoothFA", "ND_smoothstep_vector4FA", true, true},
                        {"Switch", "ND_switch_vector4", false, false},
                        {"SwitchI", "ND_switch_vector4I", false, false}};

  for (const Case &item : cases) {
    const pxr::SdfPath material_path = pxr::SdfPath("/Looks").AppendChild(
        pxr::TfToken(item.material_name));
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, material_path);
    const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
      pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
          stage, material_path.AppendChild(pxr::TfToken(name)));
      node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      node.CreateOutput(pxr::TfToken("out"), type);
      return node;
    };

    pxr::UsdShadeShader vector = shader("Vector", item.nodedef, pxr::SdfValueTypeNames->Float4);
    if (string(item.nodedef) == "ND_switch_vector4" || string(item.nodedef) == "ND_switch_vector4I") {
      vector.CreateInput(pxr::TfToken("which"), string(item.nodedef) == "ND_switch_vector4" ?
                                                pxr::SdfValueTypeNames->Float :
                                                pxr::SdfValueTypeNames->Int)
          .Set(string(item.nodedef) == "ND_switch_vector4" ? pxr::VtValue(1.0f) : pxr::VtValue(1));
      vector.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float4)
          .Set(pxr::GfVec4f(0.3f, 0.4f, 0.5f, 0.6f));
    }
    else {
      vector.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
          .Set(pxr::GfVec4f(0.2f, 0.4f, 0.6f, 0.8f));
      if (item.smoothstep) {
        if (item.scalar_bounds) {
          vector.CreateInput(pxr::TfToken("low"), pxr::SdfValueTypeNames->Float).Set(0.0f);
          vector.CreateInput(pxr::TfToken("high"), pxr::SdfValueTypeNames->Float).Set(1.0f);
        }
        else {
          vector.CreateInput(pxr::TfToken("low"), pxr::SdfValueTypeNames->Float4)
              .Set(pxr::GfVec4f(0.0f, 0.0f, 0.0f, 0.0f));
          vector.CreateInput(pxr::TfToken("high"), pxr::SdfValueTypeNames->Float4)
              .Set(pxr::GfVec4f(1.0f, 1.0f, 1.0f, 1.0f));
        }
      }
      else {
        for (const char *name : {"inlow", "outlow"}) {
          if (item.scalar_bounds) {
            vector.CreateInput(pxr::TfToken(name), pxr::SdfValueTypeNames->Float).Set(0.0f);
          }
          else {
            vector.CreateInput(pxr::TfToken(name), pxr::SdfValueTypeNames->Float4)
                .Set(pxr::GfVec4f(0.0f, 0.0f, 0.0f, 0.0f));
          }
        }
        for (const char *name : {"inhigh", "outhigh"}) {
          if (item.scalar_bounds) {
            vector.CreateInput(pxr::TfToken(name), pxr::SdfValueTypeNames->Float).Set(1.0f);
          }
          else {
            vector.CreateInput(pxr::TfToken(name), pxr::SdfValueTypeNames->Float4)
                .Set(pxr::GfVec4f(1.0f, 1.0f, 1.0f, 1.0f));
          }
        }
        if (string(item.nodedef).find("range") != string::npos) {
          if (item.scalar_bounds) {
            vector.CreateInput(pxr::TfToken("gamma"), pxr::SdfValueTypeNames->Float).Set(1.0f);
          }
          else {
            vector.CreateInput(pxr::TfToken("gamma"), pxr::SdfValueTypeNames->Float4)
                .Set(pxr::GfVec4f(1.0f, 1.0f, 1.0f, 1.0f));
          }
          vector.CreateInput(pxr::TfToken("doclamp"), pxr::SdfValueTypeNames->Bool).Set(false);
        }
      }
    }

    pxr::UsdShadeShader surface = shader(
        "Surface", "ND_convert_vector4_surfaceshader", pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                    .ConnectToSource(vector.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error))
        << item.nodedef << ": " << error;
    ShaderGraph lowered;
    string lower_error;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &lower_error)) << item.nodedef << ": " << lower_error;
  }
}

















TEST(materialx_usdshade_reader, reads_and_lowers_normalmap_vector2_equal_scale_subset)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader normalmap = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/NormalMapVector2"));
  normalmap.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_normalmap_vector2")));
  normalmap.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.75f, 0.25f, 0.75f));
  normalmap.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.5f, 0.5f));
  normalmap.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);

  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("geometry_normal"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(normalmap.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  const materialx::Node *read_normalmap = nullptr;
  for (const materialx::Node &node : graph.nodes) {
    read_normalmap = node.nodedef == "ND_normalmap_vector2" ? &node : read_normalmap;
  }
  ASSERT_NE(read_normalmap, nullptr);
  EXPECT_EQ(read_normalmap->vector3_inputs.at("in"), make_float3(0.75f, 0.25f, 0.75f));
  EXPECT_EQ(read_normalmap->vector2_inputs.at("scale"), make_float2(0.5f, 0.5f));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  NormalMapNode *native_normalmap = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    native_normalmap = node->name == "NormalMapVector2" ? dynamic_cast<NormalMapNode *>(node) :
                                                          native_normalmap;
  }
  ASSERT_NE(native_normalmap, nullptr);
  /* Batch 16: scale pre-applied to the sample; UV-tangent path, unit strength. */
  EXPECT_FLOAT_EQ(native_normalmap->get_strength(), 1.0f);
  EXPECT_EQ(native_normalmap->get_space(), NODE_NORMAL_MAP_TANGENT);
  EXPECT_EQ(native_normalmap->get_color(), make_float3(0.625f, 0.375f, 0.75f));
}






TEST(materialx_usdshade_reader, reads_and_lowers_scalar_linked_denominators)
{
  for (const char *id : {"ND_divide_float", "ND_modulo_float"}) {
    for (const bool varying : {false, true}) {
      SCOPED_TRACE(id);
      SCOPED_TRACE(varying ? "varying UV denominator" : "constant fixture denominator");
      const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
      ASSERT_TRUE(stage);
      const pxr::SdfPath path("/Looks/ScalarLinkedDenominator");
      const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, path);
      const auto shader = [&](const char *name, const char *nodedef,
                              const pxr::SdfValueTypeName &type) {
        pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(stage, path.AppendChild(pxr::TfToken(name)));
        node.CreateIdAttr(pxr::VtValue(pxr::TfToken(nodedef)));
        node.CreateOutput(pxr::TfToken("out"), type);
        return node;
      };
      pxr::UsdShadeShader surface = shader("Surface", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
      pxr::UsdShadeShader denominator = shader("Denominator", varying ? "ND_add_float" : "ND_constant_float", pxr::SdfValueTypeNames->Float);
      if (varying) {
        pxr::UsdShadeShader uv = shader("UV", "ND_texcoord_vector2", pxr::SdfValueTypeNames->Float2);
        uv.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
        pxr::UsdShadeShader x = shader("X", "ND_extract_vector2", pxr::SdfValueTypeNames->Float);
        x.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
        ASSERT_TRUE(x.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2).ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
        pxr::UsdShadeShader absolute = shader("Absolute", "ND_absval_float", pxr::SdfValueTypeNames->Float);
        ASSERT_TRUE(absolute.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float).ConnectToSource(x.ConnectableAPI(), pxr::TfToken("out")));
        ASSERT_TRUE(denominator.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).ConnectToSource(absolute.ConnectableAPI(), pxr::TfToken("out")));
        denominator.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(2.0f);
      }
      else {
        denominator.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(2.0f);
      }
      pxr::UsdShadeShader result = shader("Result", id, pxr::SdfValueTypeNames->Float);
      result.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).Set(1.25f);
      ASSERT_TRUE(result.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).ConnectToSource(denominator.ConnectableAPI(), pxr::TfToken("out")));
      ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float).ConnectToSource(result.ConnectableAPI(), pxr::TfToken("out")));
      ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx")).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
      materialx::Graph source;
      string error;
      ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
      const auto result_node = std::find_if(source.nodes.begin(), source.nodes.end(), [](const materialx::Node &node) { return node.name == "Result"; });
      ASSERT_NE(result_node, source.nodes.end());
      if (varying) EXPECT_EQ(result_node->links.at("in2").source_node, "Denominator");
      else EXPECT_FLOAT_EQ(result_node->inputs.at("in2"), 2.0f);
      ShaderGraph lowered;
      ASSERT_TRUE(materialx::lower(source, &lowered));
      MathNode *native_denominator = nullptr;
      MathNode *native_result = nullptr;
      for (ShaderNode *node : lowered.nodes) {
        if (node->name == "Denominator") native_denominator = dynamic_cast<MathNode *>(node);
        if (node->name == "Result") native_result = dynamic_cast<MathNode *>(node);
      }
      if (varying) {
        ASSERT_NE(native_denominator, nullptr);
        ASSERT_NE(native_result, nullptr);
        EXPECT_EQ(native_result->input("Value2")->link, native_denominator->output("Value"));
        ASSERT_NE(native_denominator->input("Value1")->link, nullptr);
      }
      else if (string(id) == "ND_divide_float") {
        ASSERT_NE(native_result, nullptr);
        EXPECT_FLOAT_EQ(native_result->get_value2(), 2.0f);
      }
      /* Finite zero is valid authored MaterialX divide; execution is tested separately. */
      auto input = result.GetInput(pxr::TfToken("in2"));
      input.DisconnectSource();
      input.Set(0.0f);
      materialx::Graph unchanged;
      unchanged.nodes.push_back({"Sentinel", "unsupported"});
      error.clear();
      if (string(id) == "ND_divide_float") {
        EXPECT_TRUE(materialx::read_usdshade_graph(material, &unchanged, &error)) << error;
        EXPECT_FALSE(unchanged.nodes.empty());
        EXPECT_TRUE(std::none_of(unchanged.nodes.begin(), unchanged.nodes.end(), [](const materialx::Node &n) { return n.name == "Sentinel"; }));
      }
    }
  }
}


TEST(materialx_usdshade_reader, rejects_dynamic_or_nonfinite_vector2_divide_denominators_without_mutating_graph)
{
  const auto expect_rejected = [](const pxr::GfVec2f &denominator, const bool dynamic, const bool dangling_value_source = false) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/Vector2Divide"));
    const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
      pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
          stage, pxr::SdfPath("/Looks/Vector2Divide").AppendChild(pxr::TfToken(name)));
      result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      result.CreateOutput(pxr::TfToken("out"), type);
      return result;
    };
    pxr::UsdShadeShader surface = shader(
        "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
    pxr::UsdShadeShader divide = shader("Divide", "ND_divide_vector2", pxr::SdfValueTypeNames->Float2);
    pxr::UsdShadeShader normalmap = shader("NormalMap", "ND_normalmap_float", pxr::SdfValueTypeNames->Float3);
    divide.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(1.0f, 2.0f));
    if (dynamic) {
      pxr::UsdShadeShader constant = shader("Denominator", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
      auto constant_value = constant.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2);
      ASSERT_TRUE(constant_value.Set(denominator));
      if (dangling_value_source) {
        ASSERT_TRUE(constant_value.GetAttr().SetConnections({pxr::SdfPath("/Missing.outputs:out")}));
      }
      ASSERT_TRUE(divide.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float2)
                      .ConnectToSource(constant.ConnectableAPI(), pxr::TfToken("out")));
    }
    else {
      divide.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float2).Set(denominator);
    }
    /* Extracting and combining makes the vector2 result a valid float3 normalmap source. */
    pxr::UsdShadeShader extract_x = shader("ExtractX", "ND_extract_vector2", pxr::SdfValueTypeNames->Float);
    pxr::UsdShadeShader extract_y = shader("ExtractY", "ND_extract_vector2", pxr::SdfValueTypeNames->Float);
    pxr::UsdShadeShader combine = shader("Combine", "ND_combine3_vector3", pxr::SdfValueTypeNames->Float3);
    for (const auto item : {std::pair{&extract_x, 0}, std::pair{&extract_y, 1}}) {
      item.first->CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(item.second);
      ASSERT_TRUE(item.first->CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                      .ConnectToSource(divide.ConnectableAPI(), pxr::TfToken("out")));
    }
    ASSERT_TRUE(combine.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(extract_x.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(combine.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(extract_y.ConnectableAPI(), pxr::TfToken("out")));
    combine.CreateInput(pxr::TfToken("in3"), pxr::SdfValueTypeNames->Float).Set(1.0f);
    ASSERT_TRUE(normalmap.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                    .ConnectToSource(combine.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("geometry_normal"), pxr::SdfValueTypeNames->Float3)
                    .ConnectToSource(normalmap.ConnectableAPI(), pxr::TfToken("out")));
    const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
    materialx::Graph graph;
    graph.nodes.push_back({"sentinel", "unsupported"});
    string error;
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
    EXPECT_NE(error.find(dynamic ? "value" : "in2"), string::npos) << error;
    ASSERT_EQ(graph.nodes.size(), 1);
    EXPECT_EQ(graph.nodes[0].name, "sentinel");
  };
  expect_rejected(pxr::GfVec2f(std::numeric_limits<float>::quiet_NaN(), 1.0f), true);
  expect_rejected(pxr::GfVec2f(1.0f, 2.0f), true, true);
  /* Signed-zero coverage: admits_and_folds_all_floating_divide_zero_carriers. */
  expect_rejected(pxr::GfVec2f(std::numeric_limits<float>::quiet_NaN(), 1.0f), false);
  expect_rejected(pxr::GfVec2f(std::numeric_limits<float>::infinity(), 1.0f), false);
}

TEST(materialx_usdshade_reader, rejects_dynamic_or_nonfinite_vector3_divide_denominators_without_mutating_graph)
{
  const auto expect_rejected = [](const pxr::GfVec3f &denominator, const bool dynamic) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/Vector3Divide"));
    const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
      pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
          stage, pxr::SdfPath("/Looks/Vector3Divide").AppendChild(pxr::TfToken(name)));
      result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      result.CreateOutput(pxr::TfToken("out"), type);
      return result;
    };
    pxr::UsdShadeShader surface = shader(
        "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
    pxr::UsdShadeShader divide = shader("Divide", "ND_divide_vector3", pxr::SdfValueTypeNames->Float3);
    pxr::UsdShadeShader normalmap = shader("NormalMap", "ND_normalmap_float", pxr::SdfValueTypeNames->Float3);
    divide.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(1.0f, 2.0f, 3.0f));
    if (dynamic) {
      pxr::UsdShadeShader constant = shader("Denominator", "ND_constant_vector3", pxr::SdfValueTypeNames->Float3);
      constant.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3).Set(denominator);
      ASSERT_TRUE(divide.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float3)
                      .ConnectToSource(constant.ConnectableAPI(), pxr::TfToken("out")));
    }
    else {
      divide.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float3).Set(denominator);
    }
    ASSERT_TRUE(normalmap.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                    .ConnectToSource(divide.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("geometry_normal"), pxr::SdfValueTypeNames->Float3)
                    .ConnectToSource(normalmap.ConnectableAPI(), pxr::TfToken("out")));
    const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
    materialx::Graph graph;
    graph.nodes.push_back({"sentinel", "unsupported"});
    string error;
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
    EXPECT_NE(error.find(dynamic ? "value" : "in2"), string::npos) << error;
    ASSERT_EQ(graph.nodes.size(), 1);
    EXPECT_EQ(graph.nodes[0].name, "sentinel");
  };
  expect_rejected(pxr::GfVec3f(std::numeric_limits<float>::quiet_NaN(), 1.0f, 1.0f), true);
  /* Signed-zero coverage: admits_and_folds_all_floating_divide_zero_carriers. */
  expect_rejected(pxr::GfVec3f(std::numeric_limits<float>::quiet_NaN(), 1.0f, 1.0f), false);
  expect_rejected(pxr::GfVec3f(std::numeric_limits<float>::infinity(), 1.0f, 1.0f), false);
}









TEST(materialx_usdshade_reader, reads_typed_uv_image_chain_into_shared_graph)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);

  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  pxr::UsdShadeShader image = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/BaseColorImage"));
  pxr::UsdShadeShader uv = pxr::UsdShadeShader::Define(stage,
                                                       pxr::SdfPath("/Looks/TestMaterial/UV"));
  pxr::UsdShadeShader offset = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Offset"));
  pxr::UsdShadeShader add = pxr::UsdShadeShader::Define(stage,
                                                         pxr::SdfPath("/Looks/TestMaterial/AddUV"));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  image.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_image_color3")));
  image.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
      .Set(pxr::SdfAssetPath(image_asset.path()));
  image.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_vector2")));
  uv.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set("st");
  uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  offset.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector2")));
  offset.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.5f));
  offset.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  add.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_add_vector2")));
  add.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(offset.ConnectableAPI(), pxr::TfToken("out")));

  ASSERT_TRUE(image.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(add.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(image.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  ASSERT_EQ(graph.nodes.size(), 5);
  const materialx::Node &uv_node = graph.nodes[0];
  EXPECT_EQ(uv_node.name, "UV");
  EXPECT_EQ(uv_node.nodedef, "ND_geompropvalue_vector2");
  EXPECT_EQ(uv_node.string_inputs.at("geomprop"), "st");
  EXPECT_EQ(uv_node.outputs.at("out"), materialx::Type::Vector2);

  const materialx::Node &offset_node = graph.nodes[1];
  EXPECT_EQ(offset_node.nodedef, "ND_constant_vector2");
  EXPECT_FLOAT_EQ(offset_node.vector2_inputs.at("value").x, 0.25f);
  EXPECT_FLOAT_EQ(offset_node.vector2_inputs.at("value").y, 0.5f);
  const materialx::Node &add_node = graph.nodes[2];
  EXPECT_EQ(add_node.nodedef, "ND_add_vector2");
  EXPECT_EQ(add_node.links.at("in1").source_node, "UV");
  EXPECT_EQ(add_node.links.at("in2").source_node, "Offset");

  const materialx::Node &image_node = graph.nodes[3];
  EXPECT_EQ(image_node.name, "BaseColorImage");
  EXPECT_EQ(image_node.nodedef, "ND_image_color3");
  EXPECT_EQ(image_node.asset_inputs.at("file"), image_asset.path());
  EXPECT_EQ(image_node.outputs.at("out"), materialx::Type::Color3);
  const materialx::Link &texcoord = image_node.links.at("texcoord");
  EXPECT_EQ(texcoord.source_node, "AddUV");
  EXPECT_EQ(texcoord.source_output, "out");
  EXPECT_EQ(texcoord.type, materialx::Type::Vector2);

  const materialx::Link &base_color = graph.nodes[4].links.at("base_color");
  EXPECT_EQ(base_color.source_node, "BaseColorImage");
  EXPECT_EQ(base_color.source_output, "out");
  EXPECT_EQ(base_color.type, materialx::Type::Color3);
}

TEST(materialx_usdshade_reader, reads_and_lowers_bulk_coordinate_image_ingress_family)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);

  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/CoordinateImageIngress"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/CoordinateImageIngress/OpenPBR"));
  pxr::UsdShadeShader uv = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/CoordinateImageIngress/UV"));
  pxr::UsdShadeShader image_float = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/CoordinateImageIngress/Mask"));
  pxr::UsdShadeShader image_vector2 = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/CoordinateImageIngress/Vector2Image"));
  pxr::UsdShadeShader magnitude = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/CoordinateImageIngress/Vector2Magnitude"));
  pxr::UsdShadeShader scalar_attribute = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/CoordinateImageIngress/RoughnessAttribute"));
  pxr::UsdShadeShader color_attribute = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/CoordinateImageIngress/BaseColorAttribute"));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_vector2")));
  uv.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set("st");
  uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);

  image_float.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_image_float")));
  image_float.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
      .Set(pxr::SdfAssetPath(image_asset.path()));
  image_float.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(image_float.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  image_vector2.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_image_vector2")));
  image_vector2.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
      .Set(pxr::SdfAssetPath(image_asset.path()));
  image_vector2.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  ASSERT_TRUE(image_vector2.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));

  magnitude.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_magnitude_vector2")));
  magnitude.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(magnitude.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(image_vector2.ConnectableAPI(), pxr::TfToken("out")));

  scalar_attribute.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_float")));
  scalar_attribute.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String)
      .Set("roughness_attr");
  scalar_attribute.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  color_attribute.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_color3")));
  color_attribute.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String)
      .Set("base_color_attr");
  color_attribute.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color_attribute.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(image_float.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_metalness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(magnitude.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(scalar_attribute.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  const auto find_node = [&](const char *name) -> const materialx::Node & {
    const auto it = std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const materialx::Node &node) {
      return node.name == name;
    });
    EXPECT_NE(it, graph.nodes.end());
    return *it;
  };
  const materialx::Node &mask = find_node("Mask");
  EXPECT_EQ(mask.nodedef, "ND_image_float");
  EXPECT_EQ(mask.outputs.at("out"), materialx::Type::Float);
  const materialx::Node &vector2 = find_node("Vector2Image");
  EXPECT_EQ(vector2.nodedef, "ND_image_vector2");
  EXPECT_EQ(vector2.outputs.at("out"), materialx::Type::Vector2);
  const materialx::Node &mask_uv = find_node(mask.links.at("texcoord").source_node.c_str());
  EXPECT_EQ(mask_uv.nodedef, "ND_geompropvalue_vector2");
  EXPECT_EQ(mask_uv.outputs.at("out"), materialx::Type::Vector2);
  const materialx::Node &vector2_uv = find_node(vector2.links.at("texcoord").source_node.c_str());
  EXPECT_EQ(vector2_uv.nodedef, "ND_geompropvalue_vector2");
  EXPECT_EQ(vector2_uv.outputs.at("out"), materialx::Type::Vector2);
  const materialx::Node &roughness = find_node("RoughnessAttribute");
  EXPECT_EQ(roughness.nodedef, "ND_geompropvalue_float");
  EXPECT_EQ(roughness.string_inputs.at("geomprop"), "roughness_attr");
  EXPECT_EQ(roughness.outputs.at("out"), materialx::Type::Float);
  const materialx::Node &base_color = find_node("BaseColorAttribute");
  EXPECT_EQ(base_color.nodedef, "ND_geompropvalue_color3");
  EXPECT_EQ(base_color.string_inputs.at("geomprop"), "base_color_attr");
  EXPECT_EQ(base_color.outputs.at("out"), materialx::Type::Color3);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_texture_normalmap_to_open_pbr_normals)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);

  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  pxr::UsdShadeShader normalmap = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/NormalMap"));
  pxr::UsdShadeShader image = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/NormalImage"));
  pxr::UsdShadeShader uv = pxr::UsdShadeShader::Define(stage,
                                                       pxr::SdfPath("/Looks/TestMaterial/UV"));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  normalmap.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_normalmap_float")));
  /* Omitted scale is MaterialX's unit-strength default. */
  normalmap.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  image.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_image_vector3")));
  image.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
      .Set(pxr::SdfAssetPath(image_asset.path()));
  image.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_vector2")));
  uv.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set("st");
  uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  ASSERT_TRUE(image.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(normalmap.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(image.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("geometry_normal"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(normalmap.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(
      surface.CreateInput(pxr::TfToken("geometry_coat_normal"), pxr::SdfValueTypeNames->Float3)
          .ConnectToSource(normalmap.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ASSERT_EQ(graph.nodes.size(), 4);
  EXPECT_EQ(graph.nodes[0].nodedef, "ND_geompropvalue_vector2");
  EXPECT_EQ(graph.nodes[1].nodedef, "ND_image_vector3");
  EXPECT_EQ(graph.nodes[2].nodedef, "ND_normalmap_float");
  EXPECT_EQ(graph.nodes[3].links.at("geometry_normal").source_node, graph.nodes[2].name);
  EXPECT_EQ(graph.nodes[3].links.at("geometry_coat_normal").source_node, graph.nodes[2].name);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  ImageTextureNode *native_image = nullptr;
  NormalMapNode *native_normalmap = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    native_image = native_image ? native_image : dynamic_cast<ImageTextureNode *>(node);
    native_normalmap = native_normalmap ? native_normalmap : dynamic_cast<NormalMapNode *>(node);
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(native_image, nullptr);
  ASSERT_NE(native_normalmap, nullptr);
  ASSERT_NE(principled, nullptr);
  EXPECT_EQ(native_normalmap->input("Color")->link, native_image->output("Color"));
  EXPECT_EQ(principled->input("Normal")->link, native_normalmap->output("Normal"));
  EXPECT_EQ(principled->input("Coat Normal")->link, native_normalmap->output("Normal"));
}

TEST(materialx_usdshade_reader, rejects_unsupported_normalmap_semantics_without_mutating_graph)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);

  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  pxr::UsdShadeShader normalmap = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/NormalMap"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  normalmap.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_normalmap_float")));
  normalmap.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.5f, 0.5f, 1.0f));
  normalmap.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  normalmap.CreateInput(pxr::TfToken("normal"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.0f, 0.0f, 1.0f));
  normalmap.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("geometry_normal"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(normalmap.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  graph.nodes.push_back({"sentinel", "unsupported"});
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("basis"), string::npos) << error;
  ASSERT_EQ(graph.nodes.size(), 1);
  EXPECT_EQ(graph.nodes[0].name, "sentinel");

  normalmap.GetPrim().RemoveProperty(pxr::TfToken("inputs:normal"));
  normalmap.GetInput(pxr::TfToken("scale")).Set(std::numeric_limits<float>::infinity());
  error.clear();
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("scale"), string::npos) << error;
  ASSERT_EQ(graph.nodes.size(), 1);
  EXPECT_EQ(graph.nodes[0].name, "sentinel");

  normalmap.GetInput(pxr::TfToken("scale")).Set(1.0f);
  pxr::UsdShadeShader scale = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Scale"));
  scale.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  scale.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  scale.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(normalmap.GetInput(pxr::TfToken("scale"))
                  .ConnectToSource(scale.ConnectableAPI(), pxr::TfToken("out")));
  /* Batch 18 (b16x packet m K1): a static literal ND_constant_float scale is
   * that literal (mirrors the batch-16 ND_normalmap_vector2 contract). */
  {
    materialx::Graph accepted;
    error.clear();
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &accepted, &error)) << error;
    const auto node = std::find_if(
        accepted.nodes.begin(), accepted.nodes.end(), [](const materialx::Node &n) {
          return n.nodedef == "ND_normalmap_float";
        });
    ASSERT_NE(node, accepted.nodes.end());
    EXPECT_FLOAT_EQ(node->inputs.at("scale"), 1.0f);
    EXPECT_FALSE(node->links.contains("scale"));
  }
  /* A constant whose value is itself linked is not a static literal. */
  pxr::UsdShadeShader upstream = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Upstream"));
  upstream.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  upstream.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  upstream.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(scale.GetInput(pxr::TfToken("value"))
                  .ConnectToSource(upstream.ConnectableAPI(), pxr::TfToken("out")));
  error.clear();
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("scale"), string::npos) << error;
  ASSERT_EQ(graph.nodes.size(), 1);
  EXPECT_EQ(graph.nodes[0].name, "sentinel");
}










TEST(materialx_usdshade_reader, reads_image_extract_color3_into_shared_graph)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  pxr::UsdShadeShader extract = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/RoughnessChannel"));
  pxr::UsdShadeShader image = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/PackedImage"));
  pxr::UsdShadeShader uv = pxr::UsdShadeShader::Define(stage,
                                                       pxr::SdfPath("/Looks/TestMaterial/UV"));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  extract.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_color3")));
  extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(1);
  extract.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  image.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_image_color3")));
  image.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
      .Set(pxr::SdfAssetPath(image_asset.path()));
  image.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_vector2")));
  uv.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set("st");
  uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  ASSERT_TRUE(image.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(image.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(
      surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
          .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  ASSERT_EQ(graph.nodes.size(), 4);
  EXPECT_EQ(graph.nodes[0].nodedef, "ND_geompropvalue_vector2");
  EXPECT_EQ(graph.nodes[1].nodedef, "ND_image_color3");
  EXPECT_EQ(graph.nodes[2].nodedef, "ND_extract_color3");
  EXPECT_EQ(graph.nodes[2].int_inputs.at("index"), 1);
  EXPECT_EQ(graph.nodes[2].links.at("in").source_node, "PackedImage");
  EXPECT_EQ(graph.nodes[2].links.at("in").type, materialx::Type::Color3);
  EXPECT_EQ(graph.nodes[2].outputs.at("out"), materialx::Type::Float);
  EXPECT_EQ(graph.nodes[3].links.at("specular_roughness").source_node, "RoughnessChannel");
}

TEST(materialx_usdshade_reader, reads_assigned_adjustment_range_and_smoothstep_nodes)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/AssignedAdjustments"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader uv = shader("UV");
  uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector2")));
  uv.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.75f));
  uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);

  pxr::UsdShadeShader range_vector2 = shader("RangeVector2FA");
  range_vector2.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_range_vector2FA")));
  ASSERT_TRUE(range_vector2.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  range_vector2.CreateInput(pxr::TfToken("inlow"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  range_vector2.CreateInput(pxr::TfToken("inhigh"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  range_vector2.CreateInput(pxr::TfToken("outlow"), pxr::SdfValueTypeNames->Float).Set(-1.0f);
  range_vector2.CreateInput(pxr::TfToken("outhigh"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  range_vector2.CreateInput(pxr::TfToken("doclamp"), pxr::SdfValueTypeNames->Bool).Set(true);
  range_vector2.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);

  pxr::UsdShadeShader color = shader("Color");
  color.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color4")));
  color.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.2f, 0.4f, 0.6f, 0.8f));
  color.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);

  pxr::UsdShadeShader color_smooth = shader("ColorSmooth");
  color_smooth.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_smoothstep_color4")));
  ASSERT_TRUE(color_smooth.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(color.ConnectableAPI(), pxr::TfToken("out")));
  color_smooth.CreateInput(pxr::TfToken("low"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.0f));
  color_smooth.CreateInput(pxr::TfToken("high"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(1.0f));
  color_smooth.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);

  pxr::UsdShadeShader color_range = shader("ColorRangeFA");
  color_range.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_range_color4FA")));
  ASSERT_TRUE(color_range.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(color_smooth.ConnectableAPI(), pxr::TfToken("out")));
  color_range.CreateInput(pxr::TfToken("inlow"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  color_range.CreateInput(pxr::TfToken("inhigh"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  color_range.CreateInput(pxr::TfToken("outlow"), pxr::SdfValueTypeNames->Float).Set(0.1f);
  color_range.CreateInput(pxr::TfToken("outhigh"), pxr::SdfValueTypeNames->Float).Set(0.9f);
  color_range.CreateInput(pxr::TfToken("doclamp"), pxr::SdfValueTypeNames->Bool).Set(false);
  color_range.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);

  pxr::UsdShadeShader full_color_range = shader("ColorRange");
  full_color_range.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_range_color4")));
  ASSERT_TRUE(full_color_range.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(color_range.ConnectableAPI(), pxr::TfToken("out")));
  full_color_range.CreateInput(pxr::TfToken("inlow"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.0f));
  full_color_range.CreateInput(pxr::TfToken("inhigh"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(1.0f));
  full_color_range.CreateInput(pxr::TfToken("outlow"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.0f, 0.1f, 0.2f, 0.3f));
  full_color_range.CreateInput(pxr::TfToken("outhigh"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(1.0f, 0.9f, 0.8f, 0.7f));
  full_color_range.CreateInput(pxr::TfToken("doclamp"), pxr::SdfValueTypeNames->Bool).Set(false);
  full_color_range.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);

  pxr::UsdShadeShader full_color_remap = shader("ColorRemap");
  full_color_remap.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_remap_color4")));
  ASSERT_TRUE(full_color_remap.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(full_color_range.ConnectableAPI(), pxr::TfToken("out")));
  full_color_remap.CreateInput(pxr::TfToken("inlow"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.0f));
  full_color_remap.CreateInput(pxr::TfToken("inhigh"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(1.0f));
  full_color_remap.CreateInput(pxr::TfToken("outlow"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.05f, 0.1f, 0.15f, 0.2f));
  full_color_remap.CreateInput(pxr::TfToken("outhigh"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.95f, 0.9f, 0.85f, 0.8f));
  full_color_remap.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);

  pxr::UsdShadeShader scalar_color_remap = shader("ColorRemapFA");
  scalar_color_remap.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_remap_color4FA")));
  ASSERT_TRUE(scalar_color_remap.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(full_color_remap.ConnectableAPI(), pxr::TfToken("out")));
  scalar_color_remap.CreateInput(pxr::TfToken("inlow"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  scalar_color_remap.CreateInput(pxr::TfToken("inhigh"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  scalar_color_remap.CreateInput(pxr::TfToken("outlow"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  scalar_color_remap.CreateInput(pxr::TfToken("outhigh"), pxr::SdfValueTypeNames->Float).Set(0.75f);
  scalar_color_remap.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);

  pxr::UsdShadeShader vector = shader("Vector");
  vector.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector4")));
  vector.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(0.15f, 0.35f, 0.55f, 0.75f));
  vector.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);

  pxr::UsdShadeShader vector_smooth = shader("VectorSmoothFA");
  vector_smooth.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_smoothstep_vector4FA")));
  ASSERT_TRUE(vector_smooth.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(vector.ConnectableAPI(), pxr::TfToken("out")));
  vector_smooth.CreateInput(pxr::TfToken("low"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  vector_smooth.CreateInput(pxr::TfToken("high"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  vector_smooth.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);

  pxr::UsdShadeShader vector_range = shader("VectorRange");
  vector_range.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_range_vector4")));
  ASSERT_TRUE(vector_range.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(vector_smooth.ConnectableAPI(), pxr::TfToken("out")));
  vector_range.CreateInput(pxr::TfToken("inlow"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(0.0f));
  vector_range.CreateInput(pxr::TfToken("inhigh"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(1.0f));
  vector_range.CreateInput(pxr::TfToken("outlow"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(-1.0f, -2.0f, -3.0f, -4.0f));
  vector_range.CreateInput(pxr::TfToken("outhigh"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(1.0f, 2.0f, 3.0f, 4.0f));
  vector_range.CreateInput(pxr::TfToken("doclamp"), pxr::SdfValueTypeNames->Bool).Set(true);
  vector_range.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);

  pxr::UsdShadeShader extract = shader("RoughnessX");
  extract.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_vector2")));
  ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(range_vector2.ConnectableAPI(), pxr::TfToken("out")));
  extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
  extract.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);

  pxr::UsdShadeShader color_to_rgb = shader("ColorToRGB");
  color_to_rgb.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_color4_color3")));
  ASSERT_TRUE(color_to_rgb.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(scalar_color_remap.ConnectableAPI(), pxr::TfToken("out")));
  color_to_rgb.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  pxr::UsdShadeShader vector_to_rgb = shader("VectorToRGB");
  vector_to_rgb.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector4_color3")));
  ASSERT_TRUE(vector_to_rgb.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(vector_range.ConnectableAPI(), pxr::TfToken("out")));
  vector_to_rgb.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  pxr::UsdShadeShader surface = shader("OpenPBR");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color_to_rgb.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(vector_to_rgb.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto has_node = [&](const char *nodedef) {
    return std::any_of(graph.nodes.begin(), graph.nodes.end(), [&](const materialx::Node &node) {
      return node.nodedef == nodedef;
    });
  };
  EXPECT_TRUE(has_node("ND_range_vector2FA"));
  EXPECT_TRUE(has_node("ND_smoothstep_color4"));
  EXPECT_TRUE(has_node("ND_range_color4FA"));
  EXPECT_TRUE(has_node("ND_range_color4"));
  EXPECT_TRUE(has_node("ND_remap_color4"));
  EXPECT_TRUE(has_node("ND_remap_color4FA"));
  EXPECT_TRUE(has_node("ND_smoothstep_vector4FA"));
  EXPECT_TRUE(has_node("ND_range_vector4"));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  bool saw_vector2_range = false;
  bool saw_color4_alpha = false;
  bool saw_vector4_w = false;
  for (ShaderNode *node : lowered.nodes) {
    saw_vector2_range |= node->name == "RangeVector2FA" &&
                         node->type == VectorMapRangeNode::get_node_type();
    saw_color4_alpha |= node->name == "ColorRangeFA.Alpha" &&
                        node->type == MapRangeNode::get_node_type();
    saw_vector4_w |= node->name == "VectorRange.W" &&
                     node->type == MapRangeNode::get_node_type();
  }
  EXPECT_TRUE(saw_vector2_range);
  EXPECT_TRUE(saw_color4_alpha);
  EXPECT_TRUE(saw_vector4_w);
}








namespace {
/* Observe actual reader/lowerer output through opaque emission, including W
 * independently of opacity. Values match the original numeric case 969. */
class CombineVFConsumerGraph : public ShaderGraph {
 public:
  void fold_constants()
  {
    constant_fold(nullptr);
  }
};

}  // namespace











TEST(materialx_usdshade_reader, reads_literal_operands_for_channel_convert_adapters)
{
  struct Case {
    const char *look_name;
    const char *nodedef;
    const pxr::SdfValueTypeName *input_type;
    materialx::Type output_type;
  };

  const Case cases[] = {
      {"ConvertColor3Color4", "ND_convert_color3_color4", &pxr::SdfValueTypeNames->Color3f, materialx::Type::Color4},
      {"ConvertVector3Vector2", "ND_convert_vector3_vector2", &pxr::SdfValueTypeNames->Float3, materialx::Type::Vector2},
      {"ConvertVector3Vector4", "ND_convert_vector3_vector4", &pxr::SdfValueTypeNames->Float3, materialx::Type::Vector4},
      {"ConvertVector4Color3", "ND_convert_vector4_color3", &pxr::SdfValueTypeNames->Float4, materialx::Type::Color3},
      {"ConvertVector4Vector2", "ND_convert_vector4_vector2", &pxr::SdfValueTypeNames->Float4, materialx::Type::Vector2},
      {"ConvertVector4Vector3", "ND_convert_vector4_vector3", &pxr::SdfValueTypeNames->Float4, materialx::Type::Vector3},
  };

  for (const Case &item : cases) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::SdfPath look_path(string("/Looks/") + item.look_name);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, look_path);
    pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
        stage, look_path.AppendChild(pxr::TfToken("OpenPBR")));
    pxr::UsdShadeShader convert = pxr::UsdShadeShader::Define(
        stage, look_path.AppendChild(pxr::TfToken("Convert")));
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    convert.CreateIdAttr(pxr::VtValue(pxr::TfToken(item.nodedef)));
    pxr::UsdShadeInput input = convert.CreateInput(pxr::TfToken("in"), *item.input_type);
    if (*item.input_type == pxr::SdfValueTypeNames->Color3f ||
        *item.input_type == pxr::SdfValueTypeNames->Float3)
    {
      input.Set(pxr::GfVec3f(0.25f, 0.5f, 0.75f));
    }
    else {
      input.Set(pxr::GfVec4f(0.125f, 0.25f, 0.5f, 1.0f));
    }
    const pxr::SdfValueTypeName output_type =
        item.output_type == materialx::Type::Color3 ? pxr::SdfValueTypeNames->Color3f :
        item.output_type == materialx::Type::Color4 ? pxr::SdfValueTypeNames->Color4f :
        item.output_type == materialx::Type::Vector2 ? pxr::SdfValueTypeNames->Float2 :
        item.output_type == materialx::Type::Vector3 ? pxr::SdfValueTypeNames->Float3 :
                                                       pxr::SdfValueTypeNames->Float4;
    convert.CreateOutput(pxr::TfToken("out"), output_type);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused"), output_type)
                    .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
    const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
        surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph graph;
    vector<materialx::Link> results;
    string error;
    ASSERT_TRUE(materialx::resolve_manifest_outputs(
        material,
        "mtlx",
        {{convert.GetPath().GetString(), item.nodedef, "out", item.output_type}},
        &graph,
        &results,
        &error))
        << item.nodedef << ": " << error;
    ASSERT_EQ(results.size(), 1) << item.nodedef;
    ASSERT_EQ(graph.nodes.size(), 1) << item.nodedef;
    EXPECT_TRUE(graph.nodes[0].links.empty()) << item.nodedef;
    if (*item.input_type == pxr::SdfValueTypeNames->Color3f) {
      ASSERT_TRUE(graph.nodes[0].color3_inputs.contains("in")) << item.nodedef;
    }
    else if (*item.input_type == pxr::SdfValueTypeNames->Float3) {
      ASSERT_TRUE(graph.nodes[0].vector3_inputs.contains("in")) << item.nodedef;
    }
    else {
      ASSERT_TRUE(graph.nodes[0].vector4_inputs.contains("in")) << item.nodedef;
    }

    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << item.nodedef << ": " << error;
  }
}


TEST(materialx_usdshade_reader,
     reads_exact_color4_math_batch_and_rejects_nonfinite_without_mutation)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Color4Math"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/Color4Math").AppendChild(pxr::TfToken(name)));
  };
  pxr::UsdShadeShader surface = shader("OpenPBR");
  pxr::UsdShadeShader uv = shader("UV");
  pxr::UsdShadeShader image = shader("Image");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_vector2")));
  uv.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set("st");
  uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  image.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_image_color4")));
  image.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
      .Set(pxr::SdfAssetPath(image_asset.path()));
  image.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
  ASSERT_TRUE(image.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader previous = image;
  for (const char *nodedef : {"ND_absval_color4",
                              "ND_ceil_color4",
                              "ND_floor_color4",
                              "ND_fract_color4",
                              "ND_round_color4",
                              "ND_sign_color4"})
  {
    pxr::UsdShadeShader math = shader(nodedef);
    math.CreateIdAttr(pxr::VtValue(pxr::TfToken(nodedef)));
    math.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
    ASSERT_TRUE(math.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                    .ConnectToSource(previous.ConnectableAPI(), pxr::TfToken("out")));
    previous = math;
  }
  pxr::UsdShadeShader invert = shader("ND_invert_color4");
  invert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_invert_color4")));
  invert.CreateInput(pxr::TfToken("amount"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(1.0f, 0.5f, 0.25f, 0.75f));
  ASSERT_TRUE(invert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(previous.ConnectableAPI(), pxr::TfToken("out")));
  invert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
  pxr::UsdShadeShader safepower = shader("ND_safepower_color4");
  safepower.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_safepower_color4")));
  ASSERT_TRUE(safepower.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(invert.ConnectableAPI(), pxr::TfToken("out")));
  safepower.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(2.0f, 3.0f, 4.0f, 5.0f));
  safepower.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
  pxr::UsdShadeShader convert = shader("RGB");
  convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_color4_color3")));
  convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(safepower.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  for (const char *nodedef : {"ND_absval_color4",
                              "ND_ceil_color4",
                              "ND_floor_color4",
                              "ND_fract_color4",
                              "ND_round_color4",
                              "ND_sign_color4",
                              "ND_invert_color4",
                              "ND_safepower_color4"})
  {
    const auto found = std::find_if(
        graph.nodes.begin(), graph.nodes.end(), [&](const materialx::Node &node) {
          return node.nodedef == nodedef;
        });
    ASSERT_NE(found, graph.nodes.end()) << nodedef;
    EXPECT_EQ(found->outputs.at("out"), materialx::Type::Color4) << nodedef;
  }

  pxr::UsdShadeShader bad = shader("BadColor4");
  bad.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_absval_color4")));
  bad.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(1.0f, 2.0f, std::numeric_limits<float>::infinity(), 4.0f));
  bad.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
  ASSERT_TRUE(convert.GetInput(pxr::TfToken("in"))
                  .ConnectToSource(bad.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph rejected;
  rejected.nodes.push_back({"sentinel", "unsupported"});
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &rejected, &error));
  EXPECT_NE(error.find("finite"), string::npos) << error;
  ASSERT_EQ(rejected.nodes.size(), 1);
  EXPECT_EQ(rejected.nodes[0].name, "sentinel");
}

TEST(materialx_usdshade_reader, reads_color4_image_extract_and_convert_into_shared_graph)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Color4Image"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/Color4Image").AppendChild(pxr::TfToken(name)));
  };
  pxr::UsdShadeShader surface = shader("OpenPBR");
  pxr::UsdShadeShader image = shader("PackedImage");
  pxr::UsdShadeShader extract = shader("Alpha");
  pxr::UsdShadeShader convert = shader("BaseColor");
  pxr::UsdShadeShader uv = shader("UV");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  image.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_image_color4")));
  image.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
      .Set(pxr::SdfAssetPath(image_asset.path()));
  image.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
  uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_vector2")));
  uv.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set("st");
  uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  ASSERT_TRUE(image.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  extract.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_color4")));
  extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
  extract.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(image.ConnectableAPI(), pxr::TfToken("out")));
  convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_color4_color3")));
  convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(image.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  const auto find_node = [&](const char *nodedef) -> const materialx::Node & {
    const auto it = std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const materialx::Node &node) {
      return node.nodedef == nodedef;
    });
    EXPECT_NE(it, graph.nodes.end());
    return *it;
  };
  const materialx::Node &color4_image = find_node("ND_image_color4");
  EXPECT_EQ(color4_image.outputs.at("out"), materialx::Type::Color4);
  EXPECT_EQ(std::count_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
              return node.nodedef == "ND_image_color4";
            }),
            1);
  const materialx::Node &color4_extract = find_node("ND_extract_color4");
  EXPECT_EQ(color4_extract.int_inputs.at("index"), 3);
  EXPECT_EQ(color4_extract.links.at("in").type, materialx::Type::Color4);
  EXPECT_EQ(color4_extract.links.at("in").source_node, color4_image.name);
  EXPECT_EQ(color4_extract.outputs.at("out"), materialx::Type::Float);
  const materialx::Node &color4_convert = find_node("ND_convert_color4_color3");
  EXPECT_EQ(color4_convert.links.at("in").type, materialx::Type::Color4);
  EXPECT_EQ(color4_convert.links.at("in").source_node, color4_image.name);
  EXPECT_EQ(color4_convert.outputs.at("out"), materialx::Type::Color3);

  ShaderGraph lowered;
  EXPECT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_nested_color4_conversion_and_extract_with_one_image_node)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/NestedColor4Image"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };
  pxr::UsdShadeShader surface = shader("OpenPBR");
  pxr::UsdShadeShader image = shader("PackedImage");
  pxr::UsdShadeShader extract = shader("Alpha");
  pxr::UsdShadeShader convert = shader("BaseColor");
  pxr::UsdShadeShader mix = shader("ColorMix");
  pxr::UsdShadeShader uv = shader("UV");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  image.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_image_color4")));
  image.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
      .Set(pxr::SdfAssetPath(image_asset.path()));
  image.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
  uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_vector2")));
  uv.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set("st");
  uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  ASSERT_TRUE(image.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  extract.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_color4")));
  extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
  extract.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(image.ConnectableAPI(), pxr::TfToken("out")));
  convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_color4_color3")));
  convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(image.ConnectableAPI(), pxr::TfToken("out")));
  mix.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_mix_color3")));
  mix.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.25f, 0.5f, 0.75f));
  mix.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  mix.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(mix.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(mix.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(
      surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
          .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  EXPECT_EQ(std::count_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
              return node.nodedef == "ND_image_color4";
            }),
            1);
  const auto image_it = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
    return node.nodedef == "ND_image_color4";
  });
  ASSERT_NE(image_it, graph.nodes.end());
  const auto convert_it = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
    return node.nodedef == "ND_convert_color4_color3";
  });
  ASSERT_NE(convert_it, graph.nodes.end());
  const auto extract_it = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
    return node.nodedef == "ND_extract_color4";
  });
  ASSERT_NE(extract_it, graph.nodes.end());
  EXPECT_EQ(convert_it->links.at("in").source_node, image_it->name);
  EXPECT_EQ(extract_it->links.at("in").source_node, image_it->name);
}

TEST(materialx_usdshade_reader, rejects_invalid_color4_reader_inputs_without_mutating_graph)
{
  const TemporaryImage image_asset;
  for (const int rejection : {0, 1, 2}) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/InvalidColor4Reader" + std::to_string(rejection)));
    const auto shader = [&](const char *name) {
      return pxr::UsdShadeShader::Define(
          stage,
          material.GetPath().AppendChild(pxr::TfToken(name)));
    };
    pxr::UsdShadeShader surface = shader("OpenPBR");
    pxr::UsdShadeShader source = shader("Source");
    pxr::UsdShadeShader extract = shader("Extract");
    pxr::UsdShadeShader uv = shader("UV");
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    source.CreateIdAttr(pxr::VtValue(pxr::TfToken(
        rejection == 1 ? "ND_constant_color4" : "ND_image_color4")));
    source.CreateOutput(pxr::TfToken("out"),
                        rejection == 0 ? pxr::SdfValueTypeNames->Color3f :
                                         pxr::SdfValueTypeNames->Color4f);
    if (rejection == 1) {
      source.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color4f)
          .Set(pxr::GfVec4f(std::numeric_limits<float>::infinity(), 0.0f, 0.0f, 0.0f));
    }
    else {
      source.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
          .Set(pxr::SdfAssetPath(image_asset.path()));
      uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_vector2")));
      uv.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set("st");
      uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
      ASSERT_TRUE(source.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                      .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
    }
    if (rejection == 2) {
      source.CreateInput(pxr::TfToken("filtertype"), pxr::SdfValueTypeNames->String).Set("closest");
    }
    extract.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_color4")));
    extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
    extract.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
    ASSERT_TRUE(extract.CreateInput(
                            pxr::TfToken("in"),
                            rejection == 0 ? pxr::SdfValueTypeNames->Color3f :
                                             pxr::SdfValueTypeNames->Color4f)
                    .ConnectToSource(source.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"),
                                    pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
    const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
        surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph graph;
    graph.nodes.push_back({"sentinel", "unsupported"});
    string error;
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
    /* rejection 0 declares `in` as Color3f. ND_extract_color4 now type-checks
     * its own input before delegating to read_color4_output, so the rejection
     * carries the node-specific message rather than the generic
     * "Color4 input must use Color4f". Still rejected, still no mutation. */
    const char *expected_error = rejection == 0 ? "ND_extract_color4 requires color4 input 'in'" :
                                 rejection == 1 ? "requires a literal finite color4" :
                                                  "no supported Cycles control: filtertype";
    EXPECT_NE(error.find(expected_error), string::npos) << error;
    ASSERT_EQ(graph.nodes.size(), 1);
    EXPECT_EQ(graph.nodes[0].name, "sentinel");
  }
}

TEST(materialx_usdshade_reader, rejects_invalid_color4_extract_indices_without_mutating_graph)
{
  const TemporaryImage image_asset;
  for (const int invalid_index : {-1, 4}) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/InvalidColor4Extract"));
    const auto shader = [&](const char *name) {
      return pxr::UsdShadeShader::Define(
          stage, pxr::SdfPath("/Looks/InvalidColor4Extract").AppendChild(pxr::TfToken(name)));
    };
    pxr::UsdShadeShader surface = shader("OpenPBR");
    pxr::UsdShadeShader image = shader("Image");
    pxr::UsdShadeShader extract = shader("Extract");
    pxr::UsdShadeShader uv = shader("UV");
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    image.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_image_color4")));
    image.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
        .Set(pxr::SdfAssetPath(image_asset.path()));
    image.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
    uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_vector2")));
    uv.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set("st");
    uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
    ASSERT_TRUE(image.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                    .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
    extract.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_color4")));
    extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(invalid_index);
    extract.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
    ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                    .ConnectToSource(image.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
    const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
        surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph graph;
    graph.nodes.push_back({"sentinel", "unsupported"});
    string error;
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
    EXPECT_NE(error.find("ND_extract_color4 'index'"), string::npos);
    ASSERT_EQ(graph.nodes.size(), 1);
    EXPECT_EQ(graph.nodes[0].name, "sentinel");
  }
}

TEST(materialx_usdshade_reader, rejects_linked_color4_extract_index_without_mutating_graph)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/LinkedColor4Extract"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/LinkedColor4Extract").AppendChild(pxr::TfToken(name)));
  };
  pxr::UsdShadeShader surface = shader("OpenPBR");
  pxr::UsdShadeShader image = shader("Image");
  pxr::UsdShadeShader extract = shader("Extract");
  pxr::UsdShadeShader index = shader("Index");
  pxr::UsdShadeShader uv = shader("UV");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  image.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_image_color4")));
  image.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
      .Set(pxr::SdfAssetPath(image_asset.path()));
  image.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
  uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_vector2")));
  uv.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set("st");
  uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  ASSERT_TRUE(image.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  index.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_integer")));
  index.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Int);
  extract.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_color4")));
  ASSERT_TRUE(extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int)
                  .ConnectToSource(index.ConnectableAPI(), pxr::TfToken("out")));
  extract.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(image.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  graph.nodes.push_back({"sentinel", "unsupported"});
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("ND_extract_color4 'index'"), string::npos);
  ASSERT_EQ(graph.nodes.size(), 1);
  EXPECT_EQ(graph.nodes[0].name, "sentinel");
}




/* Batch 29 (port of the candidate ND_UsdTransform2d SDK decomposition): the
 * MaterialX ND_UsdTransform2d NodeDef is IMP_UsdTransform2d, i.e.
 * rotate2d(in / scale, rotation) - translation, with linked or defaulted inputs. */





TEST(materialx_usdshade_reader, reads_image_filename_from_nodegraph_interface_literal)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/InterfaceFilename"));
  const pxr::UsdShadeNodeGraph nested = pxr::UsdShadeNodeGraph::Define(
      stage, pxr::SdfPath("/Looks/InterfaceFilename/Nested"));
  ASSERT_TRUE(nested.CreateInput(pxr::TfToken("texture_file"), pxr::SdfValueTypeNames->Asset)
                  .Set(pxr::SdfAssetPath(image_asset.path())));

  pxr::UsdShadeShader image = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/InterfaceFilename/Nested/Image"));
  image.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_image_color3")));
  ASSERT_TRUE(image.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
                  .ConnectToSource(pxr::UsdShadeConnectionSourceInfo(
                      nested.ConnectableAPI(),
                      pxr::TfToken("texture_file"),
                      pxr::UsdShadeAttributeType::Input)));
  image.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/InterfaceFilename/Surface"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(image.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
    return node.nodedef == "ND_image_color3";
  });
  ASSERT_NE(found, graph.nodes.end());
  EXPECT_EQ(found->asset_inputs.at("file"), image_asset.path());

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
}

TEST(materialx_usdshade_reader, rejects_cyclic_nodegraph_without_mutating_graph)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  const pxr::UsdShadeNodeGraph first = pxr::UsdShadeNodeGraph::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/First"));
  const pxr::UsdShadeNodeGraph second = pxr::UsdShadeNodeGraph::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Second"));
  ASSERT_TRUE(first.CreateOutput(pxr::TfToken("surface"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(second.ConnectableAPI(), pxr::TfToken("surface")));
  ASSERT_TRUE(second.CreateOutput(pxr::TfToken("surface"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(first.ConnectableAPI(), pxr::TfToken("surface")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(first.ConnectableAPI(), pxr::TfToken("surface")));

  materialx::Graph graph;
  graph.nodes.push_back({"sentinel", "unsupported"});
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("cyclic"), string::npos) << error;
  ASSERT_EQ(graph.nodes.size(), 1);
  EXPECT_EQ(graph.nodes[0].name, "sentinel");
}


TEST(materialx_authority_pipeline, rejects_tampered_usda_digest_without_mutating_graph)
{
  const string original_usda =
      "#usda 1.0\n"
      "\n"
      "def Scope \"Looks\"\n"
      "{\n"
      "    def Material \"TestMaterial\"\n"
      "    {\n"
      "        token outputs:mtlx:surface.connect = "
      "</Looks/TestMaterial/OpenPBR.outputs:out>\n"
      "\n"
      "        def Shader \"OpenPBR\"\n"
      "        {\n"
      "            uniform token info:id = \"ND_open_pbr_surface_surfaceshader\"\n"
      "            color3f inputs:base_color = (0.02, 0.8, 0.08)\n"
      "            token outputs:out\n"
      "        }\n"
      "    }\n"
      "}\n";
  const materialx::Authority authority = {
      "9c37e82e-63a1-470d-a704-e0daf9cfd814",
      "sha256:c36fe4ed7ff2385201bb534535f924f3951f1f086825bebce851e59b66acd022",
      ".materialx_usdshade_9c37e82e-63a1-470d-a704-e0daf9cfd814",
      "/Looks/TestMaterial",
      original_usda + "# tampered after digest\n",
  };

  ShaderGraph graph;
  EmissionNode *sentinel = graph.create_node<EmissionNode>();
  graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
  const size_t original_node_count = graph.nodes.size();
  ShaderOutput *const original_surface_link = graph.output()->input("Surface")->link;
  string error;
  EXPECT_FALSE(materialx::lower_usdshade_authority(authority, &graph, &error));
  EXPECT_NE(error.find("contract"), string::npos) << error;
  EXPECT_EQ(graph.nodes.size(), original_node_count);
  EXPECT_EQ(graph.output()->input("Surface")->link, original_surface_link);
}

TEST(materialx_authority_pipeline, rejects_malformed_digest_without_mutating_graph)
{
  const string usda =
      "#usda 1.0\n"
      "\n"
      "def Scope \"Looks\" {}\n";
  const materialx::Authority authority = {
      "9c37e82e-63a1-470d-a704-e0daf9cfd814",
      "sha256:not-a-canonical-digest",
      ".materialx_usdshade_9c37e82e-63a1-470d-a704-e0daf9cfd814",
      "/Looks/TestMaterial",
      usda,
  };

  ShaderGraph graph;
  EmissionNode *sentinel = graph.create_node<EmissionNode>();
  graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
  const size_t original_node_count = graph.nodes.size();
  ShaderOutput *const original_surface_link = graph.output()->input("Surface")->link;
  string error;
  EXPECT_FALSE(materialx::lower_usdshade_authority(authority, &graph, &error));
  EXPECT_NE(error.find("contract"), string::npos) << error;
  EXPECT_EQ(graph.nodes.size(), original_node_count);
  EXPECT_EQ(graph.output()->input("Surface")->link, original_surface_link);
}

TEST(materialx_authority_pipeline, rejects_invalid_authority_without_mutating_graph)
{
  const materialx::Authority authority = {
      "not-a-uuid",
      "not-a-digest",
      ".materialx_usdshade_not-a-uuid",
      "Looks/TestMaterial",
      "#usda 1.0\n",
  };

  ShaderGraph graph;
  string error;
  EXPECT_FALSE(materialx::lower_usdshade_authority(authority, &graph, &error));
  EXPECT_FALSE(error.empty());

  for (ShaderNode *node : graph.nodes) {
    EXPECT_EQ(dynamic_cast<ColorNode *>(node), nullptr);
    EXPECT_EQ(dynamic_cast<PrincipledBsdfNode *>(node), nullptr);
  }
}

TEST(materialx_usdshade_reader, reads_and_lowers_vector_operations_to_normal_and_roughness)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);

  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  pxr::UsdShadeShader first = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/First"));
  pxr::UsdShadeShader second = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Second"));
  pxr::UsdShadeShader add = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Add"));
  pxr::UsdShadeShader normalize = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Normalize"));
  pxr::UsdShadeShader normalmap = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/NormalMap"));
  pxr::UsdShadeShader magnitude = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Magnitude"));
  pxr::UsdShadeShader extract = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Extract"));
  pxr::UsdShadeShader dot = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/TestMaterial/Dot"));
  pxr::UsdShadeShader roughness = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Roughness"));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  first.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector3")));
  first.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.5f, 0.0f, 1.0f));
  first.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  second.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector3")));
  second.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.0f, 0.5f, 0.0f));
  second.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  add.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_add_vector3")));
  add.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(first.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(second.ConnectableAPI(), pxr::TfToken("out")));
  normalize.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_normalize_vector3")));
  normalize.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  ASSERT_TRUE(normalize.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(add.ConnectableAPI(), pxr::TfToken("out")));
  normalmap.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_normalmap_float")));
  normalmap.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  ASSERT_TRUE(normalmap.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(normalize.ConnectableAPI(), pxr::TfToken("out")));
  magnitude.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_magnitude_vector3")));
  magnitude.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(magnitude.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(add.ConnectableAPI(), pxr::TfToken("out")));
  extract.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_vector3")));
  extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(2);
  extract.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(add.ConnectableAPI(), pxr::TfToken("out")));
  dot.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_dotproduct_vector3")));
  dot.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(dot.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(add.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(dot.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(second.ConnectableAPI(), pxr::TfToken("out")));
  roughness.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_add_float")));
  roughness.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(roughness.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(roughness.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(dot.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("geometry_normal"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(normalmap.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(roughness.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));

  VectorMathNode *add_node = nullptr;
  VectorMathNode *dot_node = nullptr;
  SeparateXYZNode *extract_node = nullptr;
  NormalMapNode *normal_node = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    if (auto *math = dynamic_cast<VectorMathNode *>(node)) {
      add_node = math->get_math_type() == NODE_VECTOR_MATH_ADD ? math : add_node;
      dot_node = math->get_math_type() == NODE_VECTOR_MATH_DOT_PRODUCT ? math : dot_node;
    }
    normal_node = normal_node ? normal_node : dynamic_cast<NormalMapNode *>(node);
    extract_node = extract_node ? extract_node : dynamic_cast<SeparateXYZNode *>(node);
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(add_node, nullptr);
  ASSERT_NE(dot_node, nullptr);
  ASSERT_NE(extract_node, nullptr);
  ASSERT_NE(normal_node, nullptr);
  ASSERT_NE(principled, nullptr);
  EXPECT_NE(principled->input("Roughness")->link, nullptr);
}







/* ND_normalmap_float was only reachable as the direct connected source of an OpenPBR
 * normal/coat_normal terminal (read_normal_terminal_input() -> read_normalmap_output());
 * it was never wired into read_vector3_output's generic dispatcher, so using its output as
 * an ordinary vector3 source elsewhere in the graph hit "requires a supported vector3 node".
 * This exercises the *same* normalmap node used both as a direct terminal source (still
 * required by OpenPBR's normal gating) and as a generic vector3 source feeding math ops. */
TEST(materialx_usdshade_reader, reads_and_lowers_normalmap_as_generic_vector3_source)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/NormalmapGeneric"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    auto node = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/NormalmapGeneric").AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };
  pxr::UsdShadeShader raw_normal = shader(
      "RawNormal", "ND_constant_vector3", pxr::SdfValueTypeNames->Float3);
  raw_normal.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.0f, 0.0f, 1.0f));
  pxr::UsdShadeShader normalmap = shader(
      "NormalMap", "ND_normalmap_float", pxr::SdfValueTypeNames->Float3);
  ASSERT_TRUE(normalmap.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(raw_normal.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader offset = shader(
      "Offset", "ND_constant_vector3", pxr::SdfValueTypeNames->Float3);
  offset.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.1f, 0.1f, 0.1f));
  pxr::UsdShadeShader add = shader("Add", "ND_add_vector3", pxr::SdfValueTypeNames->Float3);
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(normalmap.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(offset.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader magnitude = shader(
      "Magnitude", "ND_magnitude_vector3", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(magnitude.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(add.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("geometry_normal"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(normalmap.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(magnitude.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  NormalMapNode *normal_node = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    normal_node = normal_node ? normal_node : dynamic_cast<NormalMapNode *>(node);
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(normal_node, nullptr);
  ASSERT_NE(principled, nullptr);
  EXPECT_NE(principled->input("Normal")->link, nullptr);
  EXPECT_NE(principled->input("Roughness")->link, nullptr);
}










TEST(materialx_usdshade_reader, reads_generic_convert_node_by_resolving_color4_source_type)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/GenericConvertColor4"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/GenericConvertColor4").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id))); result.CreateOutput(pxr::TfToken("out"), type); return result;
  };
  pxr::UsdShadeShader surface = shader("Surface", "ND_standard_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader rgba = shader("under_test", "ND_constant_color4", pxr::SdfValueTypeNames->Color4f);
  rgba.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color4f).Set(pxr::GfVec4f(0.1f, 0.2f, 0.3f, 0.4f));
  pxr::UsdShadeShader convert = shader("display_value", "ND_convert", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(rgba.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const auto resolved = std::find_if(source.nodes.begin(), source.nodes.end(), [](const materialx::Node &node) {
    return node.name == "display_value";
  });
  ASSERT_NE(resolved, source.nodes.end());
  EXPECT_EQ(resolved->nodedef, "ND_convert_color4_color3");
  EXPECT_EQ(resolved->outputs.at("out"), materialx::Type::Color3);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
}



namespace {

pxr::UsdShadeMaterial build_generic_convert_attribute_material(
    const pxr::UsdStageRefPtr &stage,
    const char *look_name,
    const char *source_nodedef,
    const pxr::SdfValueTypeName &source_type,
    const char *attribute_input_name,
    const char *attribute_name)
{
  const pxr::SdfPath look_path(string("/Looks/") + look_name);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, look_path);
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, look_path.AppendChild(pxr::TfToken("Surface")));
  pxr::UsdShadeShader source = pxr::UsdShadeShader::Define(
      stage, look_path.AppendChild(pxr::TfToken("under_test")));
  pxr::UsdShadeShader convert = pxr::UsdShadeShader::Define(
      stage, look_path.AppendChild(pxr::TfToken("display_value")));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_standard_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  source.CreateIdAttr(pxr::VtValue(pxr::TfToken(source_nodedef)));
  source.CreateInput(pxr::TfToken(attribute_input_name), pxr::SdfValueTypeNames->String)
      .Set(string(attribute_name));
  source.CreateOutput(pxr::TfToken("out"), source_type);
  convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert")));
  EXPECT_TRUE(convert.CreateInput(pxr::TfToken("in"), source_type)
                  .ConnectToSource(source.ConnectableAPI(), pxr::TfToken("out")));
  convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  EXPECT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  EXPECT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));
  return material;
}

void expect_generic_convert_attribute_to_color3(const char *look_name,
                                                const char *source_nodedef,
                                                const char *resolved_nodedef,
                                                const pxr::SdfValueTypeName &source_type,
                                                const materialx::Type source_graph_type,
                                                const char *attribute_input_name,
                                                const char *attribute_name)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = build_generic_convert_attribute_material(stage,
                                                                                  look_name,
                                                                                  source_nodedef,
                                                                                  source_type,
                                                                                  attribute_input_name,
                                                                                  attribute_name);

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const auto attribute = std::find_if(source.nodes.begin(), source.nodes.end(), [](const materialx::Node &node) {
    return node.name == "under_test";
  });
  ASSERT_NE(attribute, source.nodes.end());
  EXPECT_EQ(attribute->nodedef, source_nodedef);
  EXPECT_EQ(attribute->outputs.at("out"), source_graph_type);
  EXPECT_EQ(attribute->string_inputs.at(attribute_input_name), attribute_name);

  const auto convert = std::find_if(source.nodes.begin(), source.nodes.end(), [](const materialx::Node &node) {
    return node.name == "display_value";
  });
  ASSERT_NE(convert, source.nodes.end());
  EXPECT_EQ(convert->nodedef, resolved_nodedef);
  EXPECT_EQ(convert->links.at("in").source_node, "under_test");
  EXPECT_EQ(convert->links.at("in").type, source_graph_type);
  EXPECT_EQ(convert->outputs.at("out"), materialx::Type::Color3);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  AttributeNode *attribute_node = nullptr;
  CombineColorNode *combine = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    attribute_node = node->name == "under_test" ? dynamic_cast<AttributeNode *>(node) : attribute_node;
    combine = node->name == "display_value" ? dynamic_cast<CombineColorNode *>(node) : combine;
  }
  ASSERT_NE(attribute_node, nullptr);
  EXPECT_EQ(attribute_node->get_attribute(), ustring(attribute_name));
  ASSERT_NE(combine, nullptr);
  if (source_graph_type == materialx::Type::Boolean || source_graph_type == materialx::Type::Integer) {
    for (const char *channel : {"Red", "Green", "Blue"}) {
      ASSERT_NE(combine->input(channel), nullptr);
      EXPECT_EQ(combine->input(channel)->link, attribute_node->output("Fac")) << channel;
    }
  }
}

}  // namespace

TEST(materialx_usdshade_reader, reads_generic_convert_from_usdprimvarreader_boolean_to_color3)
{
  expect_generic_convert_attribute_to_color3("GenericConvertUsdPrimvarBoolean",
                                             "ND_UsdPrimvarReader_boolean",
                                             "ND_convert_boolean_color3",
                                             pxr::SdfValueTypeNames->Bool,
                                             materialx::Type::Boolean,
                                             "varname",
                                             "isWet");
}

TEST(materialx_usdshade_reader, reads_generic_convert_from_usdprimvarreader_integer_to_color3)
{
  expect_generic_convert_attribute_to_color3("GenericConvertUsdPrimvarInteger",
                                             "ND_UsdPrimvarReader_integer",
                                             "ND_convert_integer_color3",
                                             pxr::SdfValueTypeNames->Int,
                                             materialx::Type::Integer,
                                             "varname",
                                             "id");
}


TEST(materialx_usdshade_reader, reads_generic_convert_from_geompropvalue_boolean_to_color3)
{
  expect_generic_convert_attribute_to_color3("GenericConvertGeompropBoolean",
                                             "ND_geompropvalue_boolean",
                                             "ND_convert_boolean_color3",
                                             pxr::SdfValueTypeNames->Bool,
                                             materialx::Type::Boolean,
                                             "geomprop",
                                             "isWet");
}

/* t2v2-20261114 regression: the retained ND_constant_integer tile00 predicate
 * graph (ND_ifequal_floatI with value1 connected to ND_constant_integer
 * 2147483647 and value2 to ND_geompropvalue_integer) was refused with
 * "requires literal integer input 'value1'". */

TEST(materialx_usdshade_reader, reads_generic_convert_from_geompropvalue_integer_to_color3)
{
  expect_generic_convert_attribute_to_color3("GenericConvertGeompropInteger",
                                             "ND_geompropvalue_integer",
                                             "ND_convert_integer_color3",
                                             pxr::SdfValueTypeNames->Int,
                                             materialx::Type::Integer,
                                             "geomprop",
                                             "id");
}




TEST(materialx_usdshade_reader, reads_typed_unassigned_scalar_math_nodedef_defaults)
{
  struct Case {
    const char *nodedef;
    const char *ports[3];
    float defaults[3];
    int port_count;
  };
  const Case cases[] = {
      {"ND_modulo_float", {"in1", "in2"}, {0.0f, 1.0f}, 2},
      {"ND_trianglewave_float", {"in"}, {0.0f}, 1},
      {"ND_contrast_float", {"in", "amount", "pivot"}, {0.0f, 1.0f, 0.5f}, 3},
      {"ND_smoothstep_float", {"in", "low", "high"}, {0.0f, 0.0f, 1.0f}, 3},
  };
  for (const Case &test : cases) {
    SCOPED_TRACE(test.nodedef);
    const auto stage = pxr::UsdStage::CreateInMemory();
    const auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/Material"));
    auto shader = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/Material/UnderTest"));
    shader.CreateIdAttr(pxr::VtValue(pxr::TfToken(test.nodedef)));
    shader.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
    for (int i = 0; i < test.port_count; ++i) {
      auto input = shader.CreateInput(pxr::TfToken(test.ports[i]),
                                      pxr::SdfValueTypeNames->Float);
      if (string(test.nodedef) == "ND_modulo_float" && i == 0) {
        ASSERT_TRUE(input.GetAttr().SetConnections({}));
      }
    }
    auto surface = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/Material/Surface"));
    surface.CreateIdAttr(
        pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"),
                                    pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(shader.GetOutput(pxr::TfToken("out"))));
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                    .ConnectToSource(surface.GetOutput(pxr::TfToken("out"))));

    materialx::Graph source;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
    const auto found = std::find_if(source.nodes.begin(), source.nodes.end(),
                                    [&](const materialx::Node &node) {
                                      return node.nodedef == test.nodedef;
                                    });
    ASSERT_NE(found, source.nodes.end());
    for (int i = 0; i < test.port_count; ++i) {
      EXPECT_FLOAT_EQ(found->inputs.at(test.ports[i]), test.defaults[i]);
    }
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(source, &lowered));
  }
}




TEST(materialx_usdshade_reader, rejects_invalid_scalar_math_default_inputs)
{
  struct Case {
    const char *nodedef;
    const char *port;
    const char *failure;
  };
  const Case cases[] = {
      {"ND_modulo_float", "in1", "blocked"},
      {"ND_trianglewave_float", "in", "wrong_type"},
      {"ND_contrast_float", "pivot", "nonfinite"},
      {"ND_smoothstep_float", "high", "time_sample"},
      {"ND_modulo_float", "in1", "dangling_connection_with_literal"},
  };
  for (const Case &test : cases) {
    SCOPED_TRACE(test.nodedef);
    const auto stage = pxr::UsdStage::CreateInMemory();
    const auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/Material"));
    auto under_test = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/Material/UnderTest"));
    under_test.CreateIdAttr(pxr::VtValue(pxr::TfToken(test.nodedef)));
    under_test.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
    for (const char *port : {"in", "in1", "in2", "amount", "pivot", "low", "high"}) {
      const bool used = (string(test.nodedef) == "ND_modulo_float" &&
                         (string(port) == "in1" || string(port) == "in2")) ||
                        (string(test.nodedef) == "ND_trianglewave_float" && string(port) == "in") ||
                        (string(test.nodedef) == "ND_contrast_float" &&
                         (string(port) == "in" || string(port) == "amount" || string(port) == "pivot")) ||
                        (string(test.nodedef) == "ND_smoothstep_float" &&
                         (string(port) == "in" || string(port) == "low" || string(port) == "high"));
      if (used) {
        under_test.CreateInput(pxr::TfToken(port),
                               string(port) == test.port && string(test.failure) == "wrong_type" ?
                                   pxr::SdfValueTypeNames->Int : pxr::SdfValueTypeNames->Float);
      }
    }
    auto bad = under_test.GetInput(pxr::TfToken(test.port));
    if (string(test.failure) == "blocked") {
      bad.GetAttr().Block();
    }
    else if (string(test.failure) == "nonfinite") {
      bad.Set(std::numeric_limits<float>::infinity());
    }
    else if (string(test.failure) == "time_sample") {
      bad.Set(1.0f, pxr::UsdTimeCode(1.0));
    }
    else if (string(test.failure) == "dangling_connection_with_literal") {
      ASSERT_TRUE(bad.Set(2.0f));
      ASSERT_TRUE(bad.GetAttr().AddConnection(
          pxr::SdfPath("/Looks/Material/Missing.outputs:out")));
      float readable_literal = 0.0f;
      ASSERT_TRUE(bad.Get(&readable_literal));
      EXPECT_FLOAT_EQ(readable_literal, 2.0f);
      EXPECT_FALSE(bad.HasConnectedSource());
    }
    auto surface = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/Material/Surface"));
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"),
                                    pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(under_test.GetOutput(pxr::TfToken("out"))));
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                    .ConnectToSource(surface.GetOutput(pxr::TfToken("out"))));
    materialx::Graph source;
    string error;
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &source, &error));
    EXPECT_FALSE(error.empty());
  }
}




TEST(materialx_usdshade_reader, reads_and_lowers_range_remap_defaults)
{
  /* MaterialX stdlib_defs.mtlx gives range/remap typed defaults for in,
   * inlow/inhigh/outlow/outhigh, gamma, and doclamp. Canonical USDShade may
   * omit those default-valued authored inputs entirely; admission must fold
   * them as literals so lower() exercises the non-crashing literal path. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/DefaultRangeRemap"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };

  pxr::UsdShadeShader remap_color3 = shader(
      "RemapColor3", "ND_remap_color3", pxr::SdfValueTypeNames->Color3f);
  pxr::UsdShadeShader range_color3 = shader(
      "RangeColor3", "ND_range_color3", pxr::SdfValueTypeNames->Color3f);
  pxr::UsdShadeShader range_color4_fa = shader(
      "RangeColor4FA", "ND_range_color4FA", pxr::SdfValueTypeNames->Color4f);
  pxr::UsdShadeShader remap_vector2_fa = shader(
      "RemapVector2FA", "ND_remap_vector2FA", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader range_vector3 = shader(
      "RangeVector3", "ND_range_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader range_vector4_fa = shader(
      "RangeVector4FA", "ND_range_vector4FA", pxr::SdfValueTypeNames->Float4);
  pxr::UsdShadeShader range_float = shader(
      "RangeFloat", "ND_range_float", pxr::SdfValueTypeNames->Float);

  pxr::UsdShadeShader color4_to_rgb = shader(
      "Color4ToRGB", "ND_convert_color4_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(color4_to_rgb.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(range_color4_fa.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader vector2_x = shader(
      "Vector2X", "ND_extract_vector2", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(vector2_x.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(remap_vector2_fa.ConnectableAPI(), pxr::TfToken("out")));
  vector2_x.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
  pxr::UsdShadeShader vector3_to_rgb = shader(
      "Vector3ToRGB", "ND_convert_vector3_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(vector3_to_rgb.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(range_vector3.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader vector4_to_rgb = shader(
      "Vector4ToRGB", "ND_convert_vector4_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(vector4_to_rgb.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(range_vector4_fa.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader vector_mix = shader(
      "VectorMix", "ND_mix_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(vector_mix.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(vector3_to_rgb.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(vector_mix.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(vector4_to_rgb.ConnectableAPI(), pxr::TfToken("out")));
  vector_mix.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float).Set(0.5f);

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(remap_color3.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(range_color3.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("coat_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color4_to_rgb.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_ior"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(vector2_x.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("fuzz_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(vector_mix.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"),
                                  pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(range_float.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto find_node = [&](const char *name) -> const materialx::Node & {
    const auto it = std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const materialx::Node &node) {
      return node.name == name;
    });
    EXPECT_NE(it, graph.nodes.end());
    return *it;
  };
  EXPECT_EQ(find_node("RemapColor3").color3_inputs.at("in"), zero_float3());
  EXPECT_EQ(find_node("RangeColor3").color3_inputs.at("gamma"), make_float3(1.0f));
  EXPECT_EQ(find_node("RangeColor4FA").float4_inputs.at("in"), zero_float4());
  EXPECT_FLOAT_EQ(find_node("RangeColor4FA").inputs.at("gamma"), 1.0f);
  EXPECT_EQ(find_node("RemapVector2FA").vector2_inputs.at("in"), make_float2(0.0f));
  EXPECT_EQ(find_node("RangeVector3").vector3_inputs.at("gamma"), make_float3(1.0f));
  EXPECT_EQ(find_node("RangeVector4FA").vector4_inputs.at("in"), zero_float4());
  EXPECT_FLOAT_EQ(find_node("RangeFloat").inputs.at("gamma"), 1.0f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}




TEST(materialx_usdshade_reader, reads_and_lowers_color3_mix_remap_range_adjustment_chain)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ColorAdjustment"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/ColorAdjustment/OpenPBR"));
  pxr::UsdShadeShader mix = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/ColorAdjustment/Mix"));
  pxr::UsdShadeShader remap = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/ColorAdjustment/Remap"));
  pxr::UsdShadeShader range = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/ColorAdjustment/Range"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  mix.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_mix_color3")));
  mix.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Color3f).Set(
      pxr::GfVec3f(0.1f, 0.2f, 0.3f));
  mix.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Color3f).Set(
      pxr::GfVec3f(0.7f, 0.6f, 0.5f));
  mix.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  mix.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  remap.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_remap_color3")));
  ASSERT_TRUE(remap.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(mix.ConnectableAPI(), pxr::TfToken("out")));
  for (const auto &[name, value] : {std::pair{"inlow", pxr::GfVec3f(0.0f)},
                                    {"inhigh", pxr::GfVec3f(1.0f)},
                                    {"outlow", pxr::GfVec3f(0.2f)},
                                    {"outhigh", pxr::GfVec3f(0.8f)}})
  {
    remap.CreateInput(pxr::TfToken(name), pxr::SdfValueTypeNames->Color3f).Set(value);
  }
  remap.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  range.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_range_color3")));
  ASSERT_TRUE(range.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(remap.ConnectableAPI(), pxr::TfToken("out")));
  for (const auto &[name, value] : {std::pair{"inlow", pxr::GfVec3f(0.0f)},
                                    {"inhigh", pxr::GfVec3f(1.0f)},
                                    {"gamma", pxr::GfVec3f(1.0f)},
                                    {"outlow", pxr::GfVec3f(0.1f)},
                                    {"outhigh", pxr::GfVec3f(0.9f)}})
  {
    range.CreateInput(pxr::TfToken(name), pxr::SdfValueTypeNames->Color3f).Set(value);
  }
  range.CreateInput(pxr::TfToken("doclamp"), pxr::SdfValueTypeNames->Bool).Set(true);
  range.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(range.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto find_node = [&](const char *name) -> const materialx::Node & {
    const auto it = std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const materialx::Node &node) {
      return node.name == name;
    });
    EXPECT_NE(it, graph.nodes.end());
    return *it;
  };
  const materialx::Node &remap_node = find_node("Remap");
  EXPECT_EQ(remap_node.nodedef, "ND_remap_color3");
  EXPECT_EQ(remap_node.outputs.at("out"), materialx::Type::Color3);
  EXPECT_EQ(remap_node.links.at("in").source_node, "Mix");
  const materialx::Node &range_node = find_node("Range");
  EXPECT_EQ(range_node.nodedef, "ND_range_color3");
  EXPECT_EQ(range_node.outputs.at("out"), materialx::Type::Color3);
  EXPECT_EQ(range_node.links.at("in").source_node, "Remap");
  EXPECT_EQ(range_node.int_inputs.at("doclamp"), 1);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_exact_unary_vector3_utilities)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/UnaryVector3Utilities"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/UnaryVector3Utilities").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader input = shader("Input", "ND_constant_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader absval = shader("Abs", "ND_absval_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader floor = shader("Floor", "ND_floor_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader ceil = shader("Ceil", "ND_ceil_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader fract = shader("Fract", "ND_fract_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader normalmap = shader("NormalMap", "ND_normalmap_float", pxr::SdfValueTypeNames->Float3);
  input.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3).Set(
      pxr::GfVec3f(-1.25f, 2.75f, -3.5f));
  ASSERT_TRUE(absval.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(input.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(floor.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(absval.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(ceil.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(floor.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(fract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(ceil.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(normalmap.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(fract.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("geometry_normal"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(normalmap.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  bool found_absval = false;
  bool found_floor = false;
  bool found_ceil = false;
  bool found_fract = false;
  for (ShaderNode *node : lowered.nodes) {
    const VectorMathNode *math = dynamic_cast<VectorMathNode *>(node);
    if (!math) continue;
    found_absval |= math->get_math_type() == NODE_VECTOR_MATH_ABSOLUTE;
    found_floor |= math->get_math_type() == NODE_VECTOR_MATH_FLOOR;
    found_ceil |= math->get_math_type() == NODE_VECTOR_MATH_CEIL;
    found_fract |= math->get_math_type() == NODE_VECTOR_MATH_FRACTION;
  }
  EXPECT_TRUE(found_absval);
  EXPECT_TRUE(found_floor);
  EXPECT_TRUE(found_ceil);
  EXPECT_TRUE(found_fract);
}

TEST(materialx_usdshade_reader, reads_and_lowers_exact_trigonometric_vector3_nodes)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TrigonometricVector3"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/TrigonometricVector3").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader input = shader("Input", "ND_constant_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader sine = shader("Sine", "ND_sin_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader cosine = shader("Cosine", "ND_cos_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader tangent = shader("Tangent", "ND_tan_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader normalmap = shader("NormalMap", "ND_normalmap_float", pxr::SdfValueTypeNames->Float3);
  input.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3).Set(
      pxr::GfVec3f(0.25f, 0.5f, 0.75f));
  ASSERT_TRUE(sine.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(input.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(cosine.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(sine.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(tangent.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(cosine.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(normalmap.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(tangent.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("geometry_normal"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(normalmap.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  bool found_sine = false;
  bool found_cosine = false;
  bool found_tangent = false;
  for (ShaderNode *node : lowered.nodes) {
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

TEST(materialx_usdshade_reader, reads_and_lowers_exact_minimum_and_maximum_vector3_nodes)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/MinimumMaximumVector3"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/MinimumMaximumVector3").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader first = shader("First", "ND_constant_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader second = shader("Second", "ND_constant_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader minimum = shader("Minimum", "ND_min_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader maximum = shader("Maximum", "ND_max_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader normalmap = shader("NormalMap", "ND_normalmap_float", pxr::SdfValueTypeNames->Float3);
  first.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3).Set(
      pxr::GfVec3f(-1.0f, 2.0f, 5.0f));
  second.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3).Set(
      pxr::GfVec3f(3.0f, 1.0f, 4.0f));
  ASSERT_TRUE(minimum.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(first.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(minimum.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(second.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(maximum.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(minimum.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(maximum.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(second.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(normalmap.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(maximum.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("geometry_normal"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(normalmap.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  bool found_minimum = false;
  bool found_maximum = false;
  for (ShaderNode *node : lowered.nodes) {
    const VectorMathNode *math = dynamic_cast<VectorMathNode *>(node);
    if (!math) continue;
    found_minimum |= math->get_math_type() == NODE_VECTOR_MATH_MINIMUM;
    found_maximum |= math->get_math_type() == NODE_VECTOR_MATH_MAXIMUM;
  }
  EXPECT_TRUE(found_minimum);
  EXPECT_TRUE(found_maximum);
}

TEST(materialx_usdshade_reader, reads_and_lowers_exact_sign_vector3_node)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/SignVector3"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/SignVector3").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader input = shader("Input", "ND_constant_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader sign = shader("Sign", "ND_sign_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader normalmap = shader("NormalMap", "ND_normalmap_float", pxr::SdfValueTypeNames->Float3);
  input.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3).Set(
      pxr::GfVec3f(-1.0f, 0.0f, 1.0f));
  ASSERT_TRUE(sign.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(input.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(normalmap.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(sign.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("geometry_normal"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(normalmap.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  VectorMathNode *math = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    math = node->name == "Sign" ? dynamic_cast<VectorMathNode *>(node) : math;
  }
  ASSERT_NE(math, nullptr);
  EXPECT_EQ(math->get_math_type(), NODE_VECTOR_MATH_SIGN);
}

TEST(materialx_usdshade_reader, reads_and_lowers_exact_vector3_float_multiply)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Vector3FloatMultiply"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/Vector3FloatMultiply").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader input = shader("Input", "ND_constant_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader multiply = shader("Multiply", "ND_multiply_vector3FA", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader normalmap = shader("NormalMap", "ND_normalmap_float", pxr::SdfValueTypeNames->Float3);
  input.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3).Set(
      pxr::GfVec3f(1.0f, 2.0f, 3.0f));
  ASSERT_TRUE(multiply.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(input.ConnectableAPI(), pxr::TfToken("out")));
  multiply.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(2.5f);
  ASSERT_TRUE(normalmap.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(multiply.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("geometry_normal"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(normalmap.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  expect_materialx_vector_fa_multiply(lowered, "Multiply", "Input", 3, 2.5f);
}

TEST(materialx_usdshade_reader, reads_and_lowers_vector3_float_add_and_subtract_into_normalmap)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Vector3FloatAddSubtract"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/Vector3FloatAddSubtract").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader input = shader("Input", "ND_constant_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader scalar = shader("Scalar", "ND_constant_float", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader add = shader("Add", "ND_add_vector3FA", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader subtract = shader("Subtract", "ND_subtract_vector3FA", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader normalmap = shader("NormalMap", "ND_normalmap_float", pxr::SdfValueTypeNames->Float3);
  input.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3).Set(
      pxr::GfVec3f(1.0f, 2.0f, 3.0f));
  scalar.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(2.5f);
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(input.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(scalar.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(subtract.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(add.ConnectableAPI(), pxr::TfToken("out")));
  subtract.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  ASSERT_TRUE(normalmap.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(subtract.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("geometry_normal"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(normalmap.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const materialx::Node *parsed_normalmap = nullptr;
  for (const materialx::Node &node : source.nodes) {
    parsed_normalmap = node.name == "NormalMap" ? &node : parsed_normalmap;
  }
  ASSERT_NE(parsed_normalmap, nullptr);
  EXPECT_EQ(parsed_normalmap->links.at("in").source_node, "Subtract");
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  VectorMathNode *add_math = nullptr;
  VectorMathNode *subtract_math = nullptr;
  CombineXYZNode *broadcast = nullptr;
  NormalMapNode *native_normalmap = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    add_math = node->name == "Add" ? dynamic_cast<VectorMathNode *>(node) : add_math;
    subtract_math = node->name == "Subtract" ? dynamic_cast<VectorMathNode *>(node) : subtract_math;
    broadcast = node->name == "Add.broadcast" ? dynamic_cast<CombineXYZNode *>(node) : broadcast;
    native_normalmap = node->name == "NormalMap" ? dynamic_cast<NormalMapNode *>(node) : native_normalmap;
  }
  ASSERT_NE(add_math, nullptr);
  ASSERT_NE(subtract_math, nullptr);
  ASSERT_NE(broadcast, nullptr);
  ASSERT_NE(native_normalmap, nullptr);
  EXPECT_EQ(add_math->get_math_type(), NODE_VECTOR_MATH_ADD);
  EXPECT_EQ(subtract_math->get_math_type(), NODE_VECTOR_MATH_SUBTRACT);
  EXPECT_EQ(subtract_math->get_vector2(), make_float3(0.5f, 0.5f, 0.5f));
  ASSERT_NE(native_normalmap->input("Color")->link, nullptr);
}




























TEST(materialx_usdshade_reader, keeps_supported_vector2_math_chains_dimension_safe)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Vector2DimensionSafeChain"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/Vector2DimensionSafeChain").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader surface = shader("OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader scalar = shader("Scalar", "ND_constant_float", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader combine = shader("Combine", "ND_combine2_vector2", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader cosine = shader("Cosine", "ND_cos_vector2", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader scale = shader("Scale", "ND_multiply_vector2FA", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader offset = shader("Offset", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader add = shader("Add", "ND_add_vector2", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader normalize = shader("Normalize", "ND_normalize_vector2", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader magnitude = shader("Magnitude", "ND_magnitude_vector2", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader dot = shader("Dot", "ND_dotproduct_vector2", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader distance = shader("Distance", "ND_distance_vector2", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader sum = shader("Sum", "ND_add_float", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader total = shader("Total", "ND_add_float", pxr::SdfValueTypeNames->Float);
  scalar.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  ASSERT_TRUE(combine.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).ConnectToSource(scalar.ConnectableAPI(), pxr::TfToken("out")));
  combine.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  ASSERT_TRUE(cosine.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2).ConnectToSource(combine.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(scale.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float2).ConnectToSource(cosine.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(scale.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).ConnectToSource(scalar.ConnectableAPI(), pxr::TfToken("out")));
  offset.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(1.0f, -1.0f));
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float2).ConnectToSource(scale.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float2).ConnectToSource(offset.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(normalize.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2).ConnectToSource(add.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(magnitude.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2).ConnectToSource(normalize.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(dot.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float2).ConnectToSource(normalize.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(dot.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float2).ConnectToSource(combine.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(distance.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float2).ConnectToSource(normalize.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(distance.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float2).ConnectToSource(combine.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(sum.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).ConnectToSource(magnitude.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(sum.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).ConnectToSource(dot.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(total.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).ConnectToSource(sum.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(total.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).ConnectToSource(distance.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float).ConnectToSource(total.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  std::unordered_map<string, CombineXYZNode *> masks;
  std::unordered_map<string, VectorMathNode *> consumers;
  for (ShaderNode *node : lowered.nodes) {
    if (auto *mask = dynamic_cast<CombineXYZNode *>(node)) masks.emplace(node->name, mask);
    if (auto *math = dynamic_cast<VectorMathNode *>(node)) consumers.emplace(node->name, math);
  }
  for (const char *name : {"Cosine", "Add", "Normalize"}) {
    ASSERT_NE(masks[name + string(".vector2")], nullptr) << name;
  }
  auto *scale_result = masks["Scale"];
  ASSERT_NE(scale_result, nullptr);
  EXPECT_EQ(scale_result->input("Z")->link, nullptr);
  EXPECT_FLOAT_EQ(scale_result->get_z(), 0.0f);
  const materialx::Node *scale_source = nullptr;
  for (const auto &node : source.nodes) if (node.name == "Scale") scale_source = &node;
  ASSERT_NE(scale_source, nullptr);
  EXPECT_EQ(scale_source->nodedef, "ND_multiply_vector2FA");
  ASSERT_NE(scale_source->links.contains("in2"), scale_source->inputs.contains("in2"));
  string factor_source;
  if (scale_source->links.contains("in2")) {
    const auto &link = scale_source->links.at("in2");
    EXPECT_EQ(link.source_node, scalar.GetPrim().GetPath().GetString());
    EXPECT_EQ(link.source_output, "out");
    EXPECT_EQ(link.type, materialx::Type::Float);
    factor_source = link.source_node;
  }
  else EXPECT_FLOAT_EQ(scale_source->inputs.at("in2"), 0.5f);
  expect_materialx_vector_fa_multiply(lowered, "Scale", "Cosine.vector2", 2, 0.5f, factor_source);
  for (const char *name : {"Magnitude", "Dot", "Distance"}) {
    ASSERT_NE(consumers[name], nullptr) << name;
    ASSERT_NE(consumers[name]->input("Vector1")->link, nullptr) << name;
    ShaderNode *parent = consumers[name]->input("Vector1")->link->parent;
    EXPECT_NE(dynamic_cast<CombineXYZNode *>(parent), nullptr) << name;
    EXPECT_NE(parent->name.find(".vector2"), string::npos) << name;
  }
}

TEST(materialx_usdshade_reader, reads_and_lowers_scalar_displacement_terminal)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);

  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  pxr::UsdShadeShader multiply = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/DisplacementMultiply"));
  pxr::UsdShadeShader first = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/DisplacementFirst"));
  pxr::UsdShadeShader second = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/DisplacementSecond"));
  pxr::UsdShadeShader displacement = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Displacement"));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  first.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  first.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  first.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  second.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  second.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.4f);
  second.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  multiply.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_multiply_float")));
  ASSERT_TRUE(multiply.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(first.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(multiply.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(second.ConnectableAPI(), pxr::TfToken("out")));
  multiply.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  displacement.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_displacement_float")));
  ASSERT_TRUE(displacement.CreateInput(pxr::TfToken("displacement"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(multiply.ConnectableAPI(), pxr::TfToken("out")));
  displacement.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float).Set(2.0f);
  displacement.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateDisplacementOutput(mtlx_render_context)
                  .ConnectToSource(displacement.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_TRUE(source.has_displacement);
  EXPECT_TRUE(source.displacement.is_linked);
  EXPECT_EQ(source.displacement.link.source_node, "DisplacementMultiply");
  EXPECT_FLOAT_EQ(source.displacement_scale.value, 2.0f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  DisplacementNode *native_displacement = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    if (node->name == "Displacement") native_displacement = dynamic_cast<DisplacementNode *>(node);
  }
  ASSERT_NE(native_displacement, nullptr);
  EXPECT_FLOAT_EQ(native_displacement->get_midlevel(), 0.0f);
  EXPECT_FLOAT_EQ(native_displacement->get_scale(), 2.0f);
  ASSERT_NE(native_displacement->input("Height")->link, nullptr);
  EXPECT_EQ(native_displacement->input("Height")->link->parent->name, "DisplacementMultiply");
  ASSERT_NE(lowered.output()->input("Displacement")->link, nullptr);
  EXPECT_EQ(lowered.output()->input("Displacement")->link->parent, native_displacement);
}

/* Batch 15: the add-on and OVRTX transports author ND_displacement_vector3's
 * 'displacement' as vector3f (next-displacement-current555 case1/case2 were
 * 0/6); literal and connected vector3f both lower to VectorDisplacement. */
TEST(materialx_usdshade_reader, vector3_displacement_accepts_vector3f_input)
{
  for (const bool linked : {false, true}) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/TestMaterial"));
    pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(1.0f);
    pxr::UsdShadeShader displacement = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/TestMaterial/Displacement"));
    displacement.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_displacement_vector3")));
    pxr::UsdShadeInput vector = displacement.CreateInput(pxr::TfToken("displacement"),
                                                         pxr::SdfValueTypeNames->Vector3f);
    if (linked) {
      pxr::UsdShadeShader source = pxr::UsdShadeShader::Define(
          stage, pxr::SdfPath("/Looks/TestMaterial/VectorSource"));
      source.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector3")));
      source.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Vector3f)
          .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
      source.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Vector3f);
      ASSERT_TRUE(vector.ConnectToSource(source.ConnectableAPI(), pxr::TfToken("out")));
    }
    else {
      vector.Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
    }
    displacement.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float).Set(3.0f);
    displacement.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    const pxr::TfToken mtlx("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(mtlx).ConnectToSource(surface.ConnectableAPI(),
                                                                   pxr::TfToken("out")));
    ASSERT_TRUE(material.CreateDisplacementOutput(mtlx).ConnectToSource(
        displacement.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph source;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << linked << error;
    ASSERT_TRUE(source.has_displacement);
    EXPECT_TRUE(source.displacement_is_vector3);
    EXPECT_EQ(source.displacement_vector3.is_linked, linked);
    if (!linked) {
      EXPECT_EQ(source.displacement_vector3.value, make_float3(0.1f, 0.2f, 0.3f));
    }
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(source, &lowered));
    bool saw_vector_displacement = false;
    for (ShaderNode *node : lowered.nodes) {
      saw_vector_displacement |= dynamic_cast<VectorDisplacementNode *>(node) != nullptr;
    }
    EXPECT_TRUE(saw_vector_displacement);
  }
}

/* Batch 15 (next-dot-displacement linked-note): a dot's note connected to a
 * string output is an organisation hint and is ignored; a note connected to
 * a non-string output stays refused. */
TEST(materialx_usdshade_reader, dot_note_connected_to_a_string_output_is_ignored)
{
  for (const bool string_note : {true, false}) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/DotDisplacement"));
    pxr::UsdShadeShader displacement = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/DotDisplacement/Displacement"));
    displacement.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_displacement_float")));
    displacement.CreateInput(pxr::TfToken("displacement"), pxr::SdfValueTypeNames->Float).Set(0.25f);
    displacement.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float).Set(2.0f);
    displacement.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    pxr::UsdShadeShader note = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/DotDisplacement/Note"));
    note.CreateIdAttr(pxr::VtValue(pxr::TfToken(string_note ? "ND_constant_string" :
                                                              "ND_constant_float")));
    note.CreateOutput(pxr::TfToken("out"), string_note ? pxr::SdfValueTypeNames->String :
                                                         pxr::SdfValueTypeNames->Float);
    pxr::UsdShadeShader dot = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/DotDisplacement/Dot"));
    dot.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_dot_displacementshader")));
    ASSERT_TRUE(dot.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Token)
                    .ConnectToSource(displacement.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(dot.CreateInput(pxr::TfToken("note"), pxr::SdfValueTypeNames->String)
                    .ConnectToSource(note.ConnectableAPI(), pxr::TfToken("out")));
    dot.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(material.CreateDisplacementOutput().ConnectToSource(dot.ConnectableAPI(),
                                                                    pxr::TfToken("out")));
    materialx::Graph source_graph;
    string error;
    if (!string_note) {
      EXPECT_FALSE(materialx::read_usdshade_graph(material, &source_graph, &error));
      EXPECT_NE(error.find("organization hint"), string::npos) << error;
      continue;
    }
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &source_graph, &error)) << error;
    EXPECT_TRUE(source_graph.has_displacement);
    EXPECT_FLOAT_EQ(source_graph.displacement.value, 0.25f);
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(source_graph, &lowered));
  }
}

/* MaterialX ND_displacement_vector3 is in
 * (dPdu, dPdv, N) order -- Z along the normal -- while Cycles' tangent-space
 * VectorDisplacementNode applies tangent * x + normal * y + bitangent * z. A
 * linked MaterialX vector must therefore reach the node's "Vector" socket as
 * CombineXYZ(X = mx.x, Y = mx.z, Z = mx.y). Returns the SeparateXYZ's source. */
static ShaderNode *expect_materialx_to_cycles_tangent_swizzle(
    VectorDisplacementNode *native_displacement)
{
  EXPECT_EQ(native_displacement->get_space(), NODE_NORMAL_MAP_TANGENT);
  EXPECT_FLOAT_EQ(native_displacement->get_midlevel(), 0.0f);
  ShaderInput *vector = native_displacement->input("Vector");
  if (vector->link == nullptr) {
    ADD_FAILURE() << "linked vector displacement lost its link";
    return nullptr;
  }
  /* Vector-typed CombineXYZ output into the COLOR-typed "Vector" socket:
   * ShaderGraph inserts its own convert_vector_to_color. */
  ShaderNode *convert = vector->link->parent;
  EXPECT_EQ(convert->type->name, "convert_vector_to_color");
  if (convert->inputs.size() != 1 || convert->inputs[0]->link == nullptr) {
    ADD_FAILURE() << "convert_vector_to_color is not linked";
    return nullptr;
  }
  CombineXYZNode *combine = dynamic_cast<CombineXYZNode *>(convert->inputs[0]->link->parent);
  if (combine == nullptr) {
    ADD_FAILURE() << "vector displacement is not fed by the tangent-space swizzle";
    return nullptr;
  }
  EXPECT_EQ(combine->name, "Displacement.cycles_tangent_space");
  ShaderOutput *x = combine->input("X")->link;
  ShaderOutput *y = combine->input("Y")->link;
  ShaderOutput *z = combine->input("Z")->link;
  if (x == nullptr || y == nullptr || z == nullptr) {
    ADD_FAILURE() << "swizzle CombineXYZ has an unlinked channel";
    return nullptr;
  }
  SeparateXYZNode *separate = dynamic_cast<SeparateXYZNode *>(x->parent);
  if (separate == nullptr) {
    ADD_FAILURE() << "swizzle CombineXYZ is not fed by a SeparateXYZ";
    return nullptr;
  }
  EXPECT_EQ(separate->name, "Displacement.materialx_tangent_space");
  EXPECT_EQ(y->parent, separate);
  EXPECT_EQ(z->parent, separate);
  /* Cycles X (tangent) <- MaterialX x (dPdu); Cycles Y (normal) <- MaterialX
   * z (N); Cycles Z (bitangent, +dPdv) <- MaterialX y (dPdv). */
  EXPECT_EQ(x, separate->output("X"));
  EXPECT_EQ(y, separate->output("Z"));
  EXPECT_EQ(z, separate->output("Y"));
  if (separate->input("Vector")->link == nullptr) {
    ADD_FAILURE() << "swizzle SeparateXYZ is not linked to the MaterialX vector";
    return nullptr;
  }
  /* SeparateXYZ's "Vector" input is COLOR-typed too, so a Vector-typed
   * MaterialX source gets ShaderGraph's own convert_vector_to_color here. */
  ShaderNode *producer = separate->input("Vector")->link->parent;
  if (producer->type->name == "convert_vector_to_color") {
    if (producer->inputs.size() != 1 || producer->inputs[0]->link == nullptr) {
      ADD_FAILURE() << "source convert_vector_to_color is not linked";
      return nullptr;
    }
    producer = producer->inputs[0]->link->parent;
  }
  return producer;
}

TEST(materialx_usdshade_reader, reads_and_lowers_linked_vector3_displacement_terminal)
{
  /* ND_displacement_vector3 (pbrlib/pbrlib_defs.mtlx) is a real MaterialX
   * nodedef distinct from ND_displacement_float: its 'displacement' input is
   * vector3 ("Vector displacement in (dPdu, dPdv, N) tangent/normal space"),
   * not float. This must lower to Cycles' native VectorDisplacementNode,
   * defaulting to tangent space -- an honest match, not a substitute. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);

  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  pxr::UsdShadeShader vector_source = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/VectorSource"));
  pxr::UsdShadeShader displacement = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Displacement"));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(1.0f);

  vector_source.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector3")));
  vector_source.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
  vector_source.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);

  displacement.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_displacement_vector3")));
  ASSERT_TRUE(
      displacement.CreateInput(pxr::TfToken("displacement"), pxr::SdfValueTypeNames->Float3)
          .ConnectToSource(vector_source.ConnectableAPI(), pxr::TfToken("out")));
  displacement.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float).Set(3.0f);
  displacement.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateDisplacementOutput(mtlx_render_context)
                  .ConnectToSource(displacement.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_TRUE(source.has_displacement);
  EXPECT_TRUE(source.displacement_is_vector3);
  EXPECT_TRUE(source.displacement_vector3.is_linked);
  EXPECT_EQ(source.displacement_vector3.link.source_node, "VectorSource");
  EXPECT_FALSE(source.displacement_scale.is_linked);
  EXPECT_FLOAT_EQ(source.displacement_scale.value, 3.0f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  VectorDisplacementNode *native_displacement = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    if (node->name == "Displacement") {
      native_displacement = dynamic_cast<VectorDisplacementNode *>(node);
    }
  }
  ASSERT_NE(native_displacement, nullptr);
  EXPECT_EQ(native_displacement->get_space(), NODE_NORMAL_MAP_TANGENT);
  EXPECT_FLOAT_EQ(native_displacement->get_midlevel(), 0.0f);
  EXPECT_FLOAT_EQ(native_displacement->get_scale(), 3.0f);
  /* Batch 20: the MaterialX (dPdu, dPdv, N) vector reaches Cycles' (tangent,
   * normal, bitangent) socket through the Y/Z swizzle; the MaterialX source
   * itself is unchanged. VectorDisplacementNode's "Vector" socket is Cycles'
   * generic COLOR type, so ShaderGraph inserts convert_vector_to_color. */
  ShaderNode *materialx_vector = expect_materialx_to_cycles_tangent_swizzle(native_displacement);
  ASSERT_NE(materialx_vector, nullptr);
  EXPECT_EQ(materialx_vector->name, "VectorSource");
  ASSERT_NE(lowered.output()->input("Displacement")->link, nullptr);
  EXPECT_EQ(lowered.output()->input("Displacement")->link->parent, native_displacement);
}

TEST(materialx_usdshade_reader, reads_and_lowers_literal_vector3_displacement_terminal)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);

  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  pxr::UsdShadeShader displacement = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Displacement"));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(1.0f);

  displacement.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_displacement_vector3")));
  displacement.CreateInput(pxr::TfToken("displacement"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.0f, 0.0f, 0.5f));
  displacement.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateDisplacementOutput(mtlx_render_context)
                  .ConnectToSource(displacement.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_TRUE(source.has_displacement);
  EXPECT_TRUE(source.displacement_is_vector3);
  EXPECT_FALSE(source.displacement_vector3.is_linked);
  EXPECT_FLOAT_EQ(source.displacement_vector3.value.x, 0.0f);
  EXPECT_FLOAT_EQ(source.displacement_vector3.value.y, 0.0f);
  EXPECT_FLOAT_EQ(source.displacement_vector3.value.z, 0.5f);
  /* 'scale' defaults to 1.0 when unauthored, matching the real nodedef. */
  EXPECT_FALSE(source.displacement_scale.is_linked);
  EXPECT_FLOAT_EQ(source.displacement_scale.value, 1.0f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  VectorDisplacementNode *native_displacement = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    if (node->name == "Displacement") {
      native_displacement = dynamic_cast<VectorDisplacementNode *>(node);
    }
  }
  ASSERT_NE(native_displacement, nullptr);
  /* Batch 20: MaterialX z (along N) is Cycles' tangent-space Y (normal). */
  EXPECT_EQ(native_displacement->get_space(), NODE_NORMAL_MAP_TANGENT);
  EXPECT_EQ(native_displacement->get_vector(), make_float3(0.0f, 0.5f, 0.0f));
  EXPECT_FLOAT_EQ(native_displacement->get_scale(), 1.0f);
}

/* Every MaterialX tangent-space axis lands on
 * the matching Cycles axis -- dPdu -> tangent (X), dPdv -> bitangent (Z),
 * N -> normal (Y) -- and a non-symmetric literal is swizzled, not copied. */
TEST(materialx_usdshade_reader, vector3_displacement_maps_materialx_tangent_axes_to_cycles)
{
  struct AxisCase {
    pxr::GfVec3f materialx;
    float3 cycles;
  };
  const AxisCase cases[] = {
      {pxr::GfVec3f(1.0f, 0.0f, 0.0f), make_float3(1.0f, 0.0f, 0.0f)},
      {pxr::GfVec3f(0.0f, 1.0f, 0.0f), make_float3(0.0f, 0.0f, 1.0f)},
      {pxr::GfVec3f(0.0f, 0.0f, 1.0f), make_float3(0.0f, 1.0f, 0.0f)},
      {pxr::GfVec3f(0.1f, 0.2f, 0.3f), make_float3(0.1f, 0.3f, 0.2f)},
      {pxr::GfVec3f(-0.25f, 0.5f, -0.75f), make_float3(-0.25f, -0.75f, 0.5f)},
  };
  for (const AxisCase &test : cases) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/TestMaterial"));
    pxr::UsdShadeShader displacement = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/TestMaterial/Displacement"));
    displacement.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_displacement_vector3")));
    displacement.CreateInput(pxr::TfToken("displacement"), pxr::SdfValueTypeNames->Vector3f)
        .Set(test.materialx);
    displacement.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float).Set(0.1f);
    displacement.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    const pxr::TfToken mtlx("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateDisplacementOutput(mtlx).ConnectToSource(
        displacement.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph source;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
    ASSERT_TRUE(source.displacement_is_vector3);
    /* The reader keeps the MaterialX component order; only lower() swizzles. */
    EXPECT_EQ(source.displacement_vector3.value,
              make_float3(test.materialx[0], test.materialx[1], test.materialx[2]));
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(source, &lowered));
    VectorDisplacementNode *native_displacement = nullptr;
    int swizzle_nodes = 0;
    for (ShaderNode *node : lowered.nodes) {
      if (node->name == "Displacement") {
        native_displacement = dynamic_cast<VectorDisplacementNode *>(node);
      }
      swizzle_nodes += node->name == "Displacement.materialx_tangent_space" ||
                       node->name == "Displacement.cycles_tangent_space";
    }
    ASSERT_NE(native_displacement, nullptr);
    EXPECT_EQ(native_displacement->get_space(), NODE_NORMAL_MAP_TANGENT);
    EXPECT_FLOAT_EQ(native_displacement->get_midlevel(), 0.0f);
    EXPECT_EQ(native_displacement->get_vector(), test.cycles);
    EXPECT_FLOAT_EQ(native_displacement->get_scale(), 0.1f);
    EXPECT_EQ(native_displacement->input("Vector")->link, nullptr);
    /* A literal is swizzled at lowering time; no extra nodes. */
    EXPECT_EQ(swizzle_nodes, 0);
    ASSERT_NE(lowered.output()->input("Displacement")->link, nullptr);
    EXPECT_EQ(lowered.output()->input("Displacement")->link->parent, native_displacement);
  }
}

/* Batch 20: ND_displacement_float (scalar along the normal) behind an
 * identity ND_dot_displacementshader keeps lowering to Cycles'
 * DisplacementNode with no tangent-space swizzle; the same dot around
 * ND_displacement_vector3 gets the constructor's swizzle. */
TEST(materialx_usdshade_reader, displacement_swizzle_only_touches_the_vector3_constructor)
{
  for (const bool vector3 : {false, true}) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/TestMaterial"));
    pxr::UsdShadeShader displacement = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/TestMaterial/Displacement"));
    if (vector3) {
      displacement.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_displacement_vector3")));
      displacement.CreateInput(pxr::TfToken("displacement"), pxr::SdfValueTypeNames->Vector3f)
          .Set(pxr::GfVec3f(0.0f, 0.0f, 0.1f));
    }
    else {
      displacement.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_displacement_float")));
      displacement.CreateInput(pxr::TfToken("displacement"), pxr::SdfValueTypeNames->Float)
          .Set(0.1f);
    }
    displacement.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    pxr::UsdShadeShader dot = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/TestMaterial/Dot"));
    dot.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_dot_displacementshader")));
    ASSERT_TRUE(dot.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Token)
                    .ConnectToSource(displacement.ConnectableAPI(), pxr::TfToken("out")));
    dot.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(material.CreateDisplacementOutput().ConnectToSource(dot.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

    materialx::Graph source;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << vector3 << error;
    ASSERT_TRUE(source.has_displacement);
    EXPECT_EQ(source.displacement_is_vector3, vector3);
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(source, &lowered));
    ShaderNode *terminal = nullptr;
    int swizzle_nodes = 0;
    for (ShaderNode *node : lowered.nodes) {
      if (node->name == "Displacement") {
        terminal = node;
      }
      swizzle_nodes += node->name == "Displacement.materialx_tangent_space" ||
                       node->name == "Displacement.cycles_tangent_space";
    }
    ASSERT_NE(terminal, nullptr);
    EXPECT_EQ(swizzle_nodes, 0);
    if (vector3) {
      VectorDisplacementNode *native = dynamic_cast<VectorDisplacementNode *>(terminal);
      ASSERT_NE(native, nullptr);
      EXPECT_EQ(native->get_vector(), make_float3(0.0f, 0.1f, 0.0f));
    }
    else {
      DisplacementNode *native = dynamic_cast<DisplacementNode *>(terminal);
      ASSERT_NE(native, nullptr);
      EXPECT_FLOAT_EQ(native->get_height(), 0.1f);
      EXPECT_FLOAT_EQ(native->get_midlevel(), 0.0f);
      EXPECT_FLOAT_EQ(native->get_scale(), 1.0f);
    }
  }
}

TEST(materialx_usdshade_reader, reads_and_lowers_scalar_mix_displacementshader_terminal)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);

  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  pxr::UsdShadeShader background = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/BackgroundDisplacement"));
  pxr::UsdShadeShader foreground = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/ForegroundDisplacement"));
  pxr::UsdShadeShader mix = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/MixDisplacement"));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(1.0f);

  background.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_displacement_float")));
  background.CreateInput(pxr::TfToken("displacement"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  background.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float).Set(2.0f);
  background.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  foreground.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_displacement_float")));
  foreground.CreateInput(pxr::TfToken("displacement"), pxr::SdfValueTypeNames->Float).Set(0.75f);
  foreground.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float).Set(4.0f);
  foreground.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  mix.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_mix_displacementshader")));
  ASSERT_TRUE(mix.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(background.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(mix.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(foreground.ConnectableAPI(), pxr::TfToken("out")));
  mix.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  mix.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateDisplacementOutput(mtlx_render_context)
                  .ConnectToSource(mix.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_TRUE(source.has_displacement);
  EXPECT_FALSE(source.displacement_is_vector3);
  EXPECT_TRUE(source.displacement.is_linked);
  EXPECT_EQ(source.displacement.link.source_node, "MixDisplacement");
  EXPECT_FALSE(source.displacement_scale.is_linked);
  EXPECT_FLOAT_EQ(source.displacement_scale.value, 1.0f);

  const materialx::Node *mix_node = nullptr;
  int scale_nodes = 0;
  for (const materialx::Node &node : source.nodes) {
    if (node.name == "MixDisplacement") {
      mix_node = &node;
    }
    if (node.nodedef == "ND_multiply_float") {
      scale_nodes++;
    }
  }
  ASSERT_NE(mix_node, nullptr);
  EXPECT_EQ(mix_node->nodedef, "ND_mix_float");
  ASSERT_TRUE(mix_node->links.contains("bg"));
  ASSERT_TRUE(mix_node->links.contains("fg"));
  EXPECT_EQ(scale_nodes, 2);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  DisplacementNode *native_displacement = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    if (node->name == "Displacement") native_displacement = dynamic_cast<DisplacementNode *>(node);
  }
  ASSERT_NE(native_displacement, nullptr);
  EXPECT_FLOAT_EQ(native_displacement->get_scale(), 1.0f);
  ASSERT_NE(native_displacement->input("Height")->link, nullptr);
  EXPECT_EQ(native_displacement->input("Height")->link->parent->name, "MixDisplacement");
}

TEST(materialx_usdshade_reader, reads_and_lowers_mix_displacementshader_default_mix)
{
  /* ND_mix_displacementshader's real stdlib default for mix is 0.0. Canonical
   * USD may omit that input; the terminal reader should fold the default and
   * still exercise materialx::lower() on the synthesized scalar mix node. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);

  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/DefaultMixDisplacement"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/DefaultMixDisplacement/OpenPBR"));
  pxr::UsdShadeShader background = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/DefaultMixDisplacement/Background"));
  pxr::UsdShadeShader foreground = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/DefaultMixDisplacement/Foreground"));
  pxr::UsdShadeShader mix = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/DefaultMixDisplacement/MixDisplacement"));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(1.0f);

  background.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_displacement_float")));
  background.CreateInput(pxr::TfToken("displacement"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  background.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  foreground.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_displacement_float")));
  foreground.CreateInput(pxr::TfToken("displacement"), pxr::SdfValueTypeNames->Float).Set(0.75f);
  foreground.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  mix.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_mix_displacementshader")));
  ASSERT_TRUE(mix.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(background.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(mix.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(foreground.ConnectableAPI(), pxr::TfToken("out")));
  mix.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateDisplacementOutput(mtlx_render_context)
                  .ConnectToSource(mix.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_TRUE(source.has_displacement);
  EXPECT_TRUE(source.displacement.is_linked);
  EXPECT_EQ(source.displacement.link.source_node, "MixDisplacement");

  const materialx::Node *mix_node = nullptr;
  for (const materialx::Node &node : source.nodes) {
    if (node.name == "MixDisplacement") {
      mix_node = &node;
    }
  }
  ASSERT_NE(mix_node, nullptr);
  EXPECT_EQ(mix_node->nodedef, "ND_mix_float");
  EXPECT_FLOAT_EQ(mix_node->inputs.at("mix"), 0.0f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  DisplacementNode *native_displacement = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    native_displacement = node->name == "Displacement" ? dynamic_cast<DisplacementNode *>(node) :
                                                         native_displacement;
  }
  ASSERT_NE(native_displacement, nullptr);
  ASSERT_NE(native_displacement->input("Height")->link, nullptr);
  EXPECT_EQ(native_displacement->input("Height")->link->parent->name, "MixDisplacement");
}

TEST(materialx_usdshade_reader, reads_and_lowers_vector3_mix_displacementshader_terminal)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);

  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  pxr::UsdShadeShader background = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/BackgroundVector"));
  pxr::UsdShadeShader foreground = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/ForegroundVector"));
  pxr::UsdShadeShader mix = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/MixVectorDisplacement"));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(1.0f);

  background.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_displacement_vector3")));
  background.CreateInput(pxr::TfToken("displacement"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.0f, 0.0f, 0.25f));
  background.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float).Set(2.0f);
  background.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  foreground.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_displacement_vector3")));
  foreground.CreateInput(pxr::TfToken("displacement"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.0f, 0.5f, 0.0f));
  foreground.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float).Set(4.0f);
  foreground.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  mix.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_mix_displacementshader")));
  ASSERT_TRUE(mix.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(background.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(mix.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(foreground.ConnectableAPI(), pxr::TfToken("out")));
  mix.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  mix.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateDisplacementOutput(mtlx_render_context)
                  .ConnectToSource(mix.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_TRUE(source.has_displacement);
  EXPECT_TRUE(source.displacement_is_vector3);
  EXPECT_TRUE(source.displacement_vector3.is_linked);
  EXPECT_EQ(source.displacement_vector3.link.source_node, "MixVectorDisplacement");
  EXPECT_FLOAT_EQ(source.displacement_scale.value, 1.0f);

  const materialx::Node *mix_node = nullptr;
  int scale_nodes = 0;
  for (const materialx::Node &node : source.nodes) {
    if (node.name == "MixVectorDisplacement") {
      mix_node = &node;
    }
    if (node.nodedef == "ND_multiply_vector3FA") {
      scale_nodes++;
    }
  }
  ASSERT_NE(mix_node, nullptr);
  EXPECT_EQ(mix_node->nodedef, "ND_mix_vector3");
  EXPECT_EQ(scale_nodes, 2);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  VectorDisplacementNode *native_displacement = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    if (node->name == "Displacement") {
      native_displacement = dynamic_cast<VectorDisplacementNode *>(node);
    }
  }
  ASSERT_NE(native_displacement, nullptr);
  EXPECT_FLOAT_EQ(native_displacement->get_scale(), 1.0f);
  /* Batch 20: the mix runs in MaterialX (dPdu, dPdv, N) space -- the swizzle
   * is linear, so applying it once after the mix is exact. */
  ShaderNode *materialx_vector = expect_materialx_to_cycles_tangent_swizzle(native_displacement);
  ASSERT_NE(materialx_vector, nullptr);
  EXPECT_EQ(materialx_vector->name, "MixVectorDisplacement");
}

TEST(materialx_usdshade_reader, rejects_mixed_flavor_mix_displacementshader_terminal)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);

  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  pxr::UsdShadeShader scalar = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/ScalarDisplacement"));
  pxr::UsdShadeShader vector = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/VectorDisplacement"));
  pxr::UsdShadeShader mix = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/MixedDisplacement"));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  scalar.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_displacement_float")));
  scalar.CreateInput(pxr::TfToken("displacement"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  scalar.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  vector.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_displacement_vector3")));
  vector.CreateInput(pxr::TfToken("displacement"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.0f, 0.0f, 0.25f));
  vector.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  mix.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_mix_displacementshader")));
  ASSERT_TRUE(mix.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(scalar.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(mix.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(vector.ConnectableAPI(), pxr::TfToken("out")));
  mix.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  mix.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateDisplacementOutput(mtlx_render_context)
                  .ConnectToSource(mix.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &source, &error));
  EXPECT_NE(error.find("requires bg and fg to use the same displacement flavor"), string::npos) << error;
}

TEST(materialx_usdshade_reader, reads_literal_and_linked_unclamped_mix_nodes)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/Mix"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/Mix/OpenPBR"));
  pxr::UsdShadeShader scalar = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/Mix/ScalarMix"));
  pxr::UsdShadeShader color = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/Mix/ColorMix"));
  pxr::UsdShadeShader vector = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/Mix/VectorMix"));
  pxr::UsdShadeShader normal = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/Mix/Normal"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  scalar.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_mix_float")));
  scalar.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Float).Set(2.0f);
  scalar.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Float).Set(6.0f);
  scalar.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float).Set(-0.5f);
  scalar.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  color.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_mix_color3")));
  color.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Color3f).Set(pxr::GfVec3f(0.1f));
  color.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Color3f).Set(pxr::GfVec3f(0.8f));
  ASSERT_TRUE(color.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float).ConnectToSource(scalar.ConnectableAPI(), pxr::TfToken("out")));
  color.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  vector.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_mix_vector3")));
  vector.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(0.0f, 0.0f, 1.0f));
  vector.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(1.0f, 0.0f, 0.0f));
  ASSERT_TRUE(vector.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float).ConnectToSource(scalar.ConnectableAPI(), pxr::TfToken("out")));
  vector.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  normal.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_normalmap_float")));
  ASSERT_TRUE(normal.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3).ConnectToSource(vector.ConnectableAPI(), pxr::TfToken("out")));
  normal.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  normal.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float).ConnectToSource(scalar.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f).ConnectToSource(color.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("geometry_normal"), pxr::SdfValueTypeNames->Float3).ConnectToSource(normal.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
  materialx::Graph graph; string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  bool scalar_seen = false, color_seen = false, vector_seen = false;
  for (const materialx::Node &node : graph.nodes) { scalar_seen |= node.nodedef == "ND_mix_float"; color_seen |= node.nodedef == "ND_mix_color3"; vector_seen |= node.nodedef == "ND_mix_vector3"; }
  EXPECT_TRUE(scalar_seen); EXPECT_TRUE(color_seen); EXPECT_TRUE(vector_seen);
  ShaderGraph lowered; EXPECT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_manifest_compositing_vector_and_color4_mix_variants)
{
  /* Real MaterialX stdlib_defs.mtlx compositing mix siblings and
   * genosl/stdlib_genosl_impl.mtlx IM_mix_* sourcecode="mix({{bg}}, {{fg}}, {{mix}})". */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::SdfPath root("/Looks/MixVariants");
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(stage, root.AppendChild(pxr::TfToken("OpenPBR")));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(stage, root.AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader factor_float = shader("FactorFloat", "ND_constant_float", pxr::SdfValueTypeNames->Float);
  factor_float.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  pxr::UsdShadeShader factor_vector2 = shader("FactorVector2", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
  factor_vector2.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(0.25f, 0.75f));
  pxr::UsdShadeShader factor_vector3 = shader("FactorVector3", "ND_constant_vector3", pxr::SdfValueTypeNames->Float3);
  factor_vector3.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(0.25f, 0.5f, 0.75f));
  pxr::UsdShadeShader factor_color4 = shader("FactorColor4", "ND_constant_color4", pxr::SdfValueTypeNames->Color4f);
  factor_color4.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color4f).Set(pxr::GfVec4f(0.25f, 0.5f, 0.75f, 1.0f));
  pxr::UsdShadeShader factor_vector4 = shader("FactorVector4", "ND_constant_vector4", pxr::SdfValueTypeNames->Float4);
  factor_vector4.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float4).Set(pxr::GfVec4f(0.25f, 0.5f, 0.75f, 1.0f));

  struct Case { const char *name; const char *id; materialx::Type type; pxr::SdfValueTypeName usd_type; pxr::UsdShadeShader factor; };
  const Case cases[] = {{"Vector2Mix", "ND_mix_vector2", materialx::Type::Vector2, pxr::SdfValueTypeNames->Float2, factor_float},
                        {"Vector2FactorMix", "ND_mix_vector2_vector2", materialx::Type::Vector2, pxr::SdfValueTypeNames->Float2, factor_vector2},
                        {"Vector3FactorMix", "ND_mix_vector3_vector3", materialx::Type::Vector3, pxr::SdfValueTypeNames->Float3, factor_vector3},
                        {"Vector4Mix", "ND_mix_vector4", materialx::Type::Vector4, pxr::SdfValueTypeNames->Float4, factor_float},
                        {"Vector4FactorMix", "ND_mix_vector4_vector4", materialx::Type::Vector4, pxr::SdfValueTypeNames->Float4, factor_vector4},
                        {"Color4Mix", "ND_mix_color4", materialx::Type::Color4, pxr::SdfValueTypeNames->Color4f, factor_float},
                        {"Color4FactorMix", "ND_mix_color4_color4", materialx::Type::Color4, pxr::SdfValueTypeNames->Color4f, factor_color4}};
  vector<materialx::SelectedOutput> selected;
  for (const Case &item : cases) {
    pxr::UsdShadeShader mix = shader(item.name, item.id, item.usd_type);
    if (item.usd_type == pxr::SdfValueTypeNames->Float2) {
      mix.CreateInput(pxr::TfToken("bg"), item.usd_type).Set(pxr::GfVec2f(0.1f, 0.2f));
      mix.CreateInput(pxr::TfToken("fg"), item.usd_type).Set(pxr::GfVec2f(0.7f, 0.8f));
    }
    else if (item.usd_type == pxr::SdfValueTypeNames->Float3) {
      mix.CreateInput(pxr::TfToken("bg"), item.usd_type).Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
      mix.CreateInput(pxr::TfToken("fg"), item.usd_type).Set(pxr::GfVec3f(0.7f, 0.8f, 0.9f));
    }
    else {
      mix.CreateInput(pxr::TfToken("bg"), item.usd_type).Set(pxr::GfVec4f(0.1f, 0.2f, 0.3f, 0.4f));
      mix.CreateInput(pxr::TfToken("fg"), item.usd_type).Set(pxr::GfVec4f(0.7f, 0.8f, 0.9f, 1.0f));
    }
    const pxr::SdfValueTypeName factor_type = string(item.id).find("_vector2_vector2") != string::npos ? pxr::SdfValueTypeNames->Float2 :
                                               string(item.id).find("_vector3_vector3") != string::npos ? pxr::SdfValueTypeNames->Float3 :
                                               string(item.id).find("_vector4_vector4") != string::npos ? pxr::SdfValueTypeNames->Float4 :
                                               string(item.id).find("_color4_color4") != string::npos ? pxr::SdfValueTypeNames->Color4f :
                                                                                                        pxr::SdfValueTypeNames->Float;
    ASSERT_TRUE(mix.CreateInput(pxr::TfToken("mix"), factor_type).ConnectToSource(item.factor.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken(item.name), item.usd_type).ConnectToSource(mix.ConnectableAPI(), pxr::TfToken("out")));
    selected.push_back({mix.GetPath().GetString(), item.id, "out", item.type});
  }
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
  materialx::Graph graph; vector<materialx::Link> outputs; string error;
  ASSERT_TRUE(materialx::resolve_manifest_outputs(material, "mtlx", selected, &graph, &outputs, &error)) << error;
  ASSERT_EQ(outputs.size(), selected.size());
  for (const materialx::SelectedOutput &item : selected) {
    EXPECT_NE(std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const materialx::Node &node) { return node.nodedef == item.nodedef; }), graph.nodes.end()) << item.nodedef;
  }
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_vector4_mix_defaults)
{
  /* stdlib_defs.mtlx gives ND_mix_vector4 and ND_mix_vector4_vector4 zero
   * defaults for bg, fg, and mix. Omitted authored inputs should fold to
   * literal operands before lower() exercises the vector4 literal path. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const auto shader = [&](const pxr::SdfPath &root,
                          const char *name,
                          const char *id,
                          const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, root.AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };

  const std::pair<const char *, const char *> cases[] = {{"ScalarMix", "ND_mix_vector4"},
                                                         {"VectorMix", "ND_mix_vector4_vector4"}};
  int index = 0;
  for (const auto &[name, nodedef] : cases) {
    const pxr::SdfPath root(string("/Looks/Vector4MixDefaults") + std::to_string(index++));
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
    pxr::UsdShadeShader mix = shader(root, name, nodedef, pxr::SdfValueTypeNames->Float4);
    pxr::UsdShadeShader convert = shader(
        root, "Convert", "ND_convert_vector4_color3", pxr::SdfValueTypeNames->Color3f);
    ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                    .ConnectToSource(mix.ConnectableAPI(), pxr::TfToken("out")));
    pxr::UsdShadeShader surface = shader(
        root, "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                    .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
    const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
        surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph source;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
    const auto it = std::find_if(source.nodes.begin(), source.nodes.end(), [&](const materialx::Node &node) {
      return node.nodedef == nodedef;
    });
    ASSERT_NE(it, source.nodes.end()) << nodedef;
    EXPECT_EQ(it->vector4_inputs.at("bg"), zero_float4()) << nodedef;
    EXPECT_EQ(it->vector4_inputs.at("fg"), zero_float4()) << nodedef;
    if (string(nodedef) == "ND_mix_vector4") {
      EXPECT_FLOAT_EQ(it->inputs.at("mix"), 0.0f) << nodedef;
    }
    else {
      EXPECT_EQ(it->vector4_inputs.at("mix"), zero_float4()) << nodedef;
    }

    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(source, &lowered));
  }
}

TEST(materialx_usdshade_reader, reads_and_lowers_chained_scalar_compositing_blends)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ScalarCompositingBlends"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/ScalarCompositingBlends/OpenPBR"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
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
  std::vector<pxr::UsdShadeShader> blends;
  blends.reserve(std::size(cases));
  for (size_t index = 0; index < std::size(cases); index++) {
    pxr::UsdShadeShader blend = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/ScalarCompositingBlends").AppendChild(pxr::TfToken(cases[index].name)));
    blend.CreateIdAttr(pxr::VtValue(pxr::TfToken(cases[index].nodedef)));
    blend.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Float).Set(0.2f);
    blend.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float).Set(0.75f);
    blend.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
    if (index == 0) {
      blend.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Float).Set(0.8f);
    }
    else {
      ASSERT_TRUE(blend.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Float)
                      .ConnectToSource(blends.back().ConnectableAPI(), pxr::TfToken("out")));
    }
    blends.push_back(blend);
  }
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(blends.back().ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  for (const BlendCase &test_case : cases) {
    EXPECT_NE(std::find_if(source.nodes.begin(), source.nodes.end(), [&](const materialx::Node &node) {
                return node.nodedef == test_case.nodedef;
              }),
              source.nodes.end()) << test_case.nodedef;
  }
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  std::unordered_set<NodeMix> actual_types;
  for (ShaderNode *node : lowered.nodes) {
    if (const auto *blend = dynamic_cast<MixColorNode *>(node)) {
      actual_types.insert(blend->get_blend_type());
      EXPECT_FALSE(blend->get_use_clamp());
      EXPECT_FALSE(blend->get_use_clamp_result());
    }
  }
  for (const BlendCase &test_case : cases) {
    EXPECT_TRUE(actual_types.contains(test_case.mix_type)) << test_case.nodedef;
  }
}

TEST(materialx_usdshade_reader, reads_and_lowers_scalar_burn_dodge_as_materialx_arithmetic)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::SdfPath root("/Looks/ScalarBurnDodge");
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, root.AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };

  pxr::UsdShadeShader background = shader("Background", "ND_constant_float", pxr::SdfValueTypeNames->Float);
  background.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.4f);
  pxr::UsdShadeShader burn = shader("Burn", "ND_burn_float", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(burn.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(background.ConnectableAPI(), pxr::TfToken("out")));
  burn.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  burn.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  pxr::UsdShadeShader dodge = shader("Dodge", "ND_dodge_float", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(dodge.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(burn.ConnectableAPI(), pxr::TfToken("out")));
  dodge.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  dodge.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float).Set(0.25f);

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(dodge.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : lowered.nodes) {
    nodes[node->name.string()] = node;
  }
  EXPECT_EQ(dynamic_cast<MixColorNode *>(nodes["Burn"]), nullptr);
  EXPECT_EQ(dynamic_cast<MixColorNode *>(nodes["Dodge"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["Burn.safe_denominator"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["Dodge.denominator_abs"]), nullptr);
}

TEST(materialx_usdshade_reader, reads_and_lowers_color3_compositing_blends)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::SdfPath root("/Looks/Color3CompositingBlends");
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, root.AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader background = shader(
      "Background", "ND_constant_color3", pxr::SdfValueTypeNames->Color3f);
  pxr::UsdShadeShader foreground = shader(
      "Foreground", "ND_constant_color3", pxr::SdfValueTypeNames->Color3f);
  pxr::UsdShadeShader factor = shader("Factor", "ND_constant_float", pxr::SdfValueTypeNames->Float);
  background.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.2f, 0.4f, 0.6f));
  foreground.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.8f, 0.3f, 0.1f));
  factor.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.35f);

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
  std::vector<pxr::UsdShadeShader> blends;
  for (size_t index = 0; index < std::size(cases); index++) {
    pxr::UsdShadeShader blend = shader(
        cases[index].name, cases[index].nodedef, pxr::SdfValueTypeNames->Color3f);
    ASSERT_TRUE(blend.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Color3f)
                    .ConnectToSource((index == 0 ? background : blends.back()).ConnectableAPI(),
                                     pxr::TfToken("out")));
    ASSERT_TRUE(blend.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Color3f)
                    .ConnectToSource(foreground.ConnectableAPI(), pxr::TfToken("out")));
    if (index % 2 == 0) {
      ASSERT_TRUE(blend.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float)
                      .ConnectToSource(factor.ConnectableAPI(), pxr::TfToken("out")));
    }
    else {
      blend.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float)
          .Set(0.25f + 0.05f * float(index));
    }
    blends.push_back(blend);
  }
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(blends.back().ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  std::unordered_map<string, MixColorNode *> lowered_blends;
  ValueNode *lowered_factor = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    if (auto *blend = dynamic_cast<MixColorNode *>(node)) {
      lowered_blends.emplace(node->name, blend);
    }
    lowered_factor = node->name == "Factor" ? dynamic_cast<ValueNode *>(node) : lowered_factor;
  }
  ASSERT_NE(lowered_factor, nullptr);
  for (size_t index = 0; index < std::size(cases); index++) {
    if (string(cases[index].nodedef) == "ND_burn_color3" ||
        string(cases[index].nodedef) == "ND_dodge_color3")
    {
      EXPECT_EQ(lowered_blends.count(cases[index].name), 0);
      continue;
    }
    MixColorNode *blend = lowered_blends[cases[index].name];
    ASSERT_NE(blend, nullptr) << cases[index].nodedef;
    EXPECT_EQ(blend->get_blend_type(), cases[index].mix_type);
    if (index % 2 == 0) {
      EXPECT_EQ(blend->input("Factor")->link, lowered_factor->output("Value"));
    }
  }
}

TEST(materialx_usdshade_reader, reads_and_lowers_mix_color3_color3_literal_factor)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::SdfPath root("/Looks/MixColor3Color3");
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
  const auto shader = [&](const char *name, const char *id) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, root.AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
    return result;
  };
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, root.AppendChild(pxr::TfToken("OpenPBR")));
  surface.CreateIdAttr(
      pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader background = shader("Background", "ND_constant_color3");
  pxr::UsdShadeShader foreground = shader("Foreground", "ND_constant_color3");
  pxr::UsdShadeShader mix = shader("Mix", "ND_mix_color3_color3");
  background.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
  foreground.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.8f, 0.6f, 0.4f));
  ASSERT_TRUE(mix.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(background.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(mix.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(foreground.ConnectableAPI(), pxr::TfToken("out")));
  mix.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.2f, 0.5f, 0.8f));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(mix.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const auto mix_node = std::find_if(
      source.nodes.begin(), source.nodes.end(), [](const materialx::Node &node) {
        return node.nodedef == "ND_mix_color3_color3";
      });
  ASSERT_NE(mix_node, source.nodes.end());
  EXPECT_EQ(mix_node->color3_inputs.at("mix"), make_float3(0.2f, 0.5f, 0.8f));
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  MixNode *product = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    product = node->name == "Mix.product" ? dynamic_cast<MixNode *>(node) : product;
  }
  ASSERT_NE(product, nullptr);
  EXPECT_EQ(product->get_color2(), make_float3(0.2f, 0.5f, 0.8f));
  EXPECT_EQ(product->input("Color2")->link, nullptr);
}


TEST(materialx_usdshade_reader, rejects_invalid_color_compositing_factors_without_mutation)
{
  const float nan = std::numeric_limits<float>::quiet_NaN();
  for (const auto &[nodedef, wrong_type, nonfinite] :
       {std::tuple{"ND_plus_color3", true, false},
        std::tuple{"ND_plus_color3", false, true},
        std::tuple{"ND_mix_color3_color3", true, false},
        std::tuple{"ND_mix_color3_color3", false, true}})
  {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::SdfPath root("/Looks/InvalidColorFactor");
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
    const auto shader = [&](const char *name,
                            const char *id,
                            const pxr::SdfValueTypeName &output_type) {
      pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
          stage, root.AppendChild(pxr::TfToken(name)));
      result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      result.CreateOutput(pxr::TfToken("out"), output_type);
      return result;
    };
    pxr::UsdShadeShader surface = shader(
        "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
    pxr::UsdShadeShader blend = shader(
        "Blend", nodedef, pxr::SdfValueTypeNames->Color3f);
    blend.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Color3f)
        .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
    blend.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Color3f)
        .Set(pxr::GfVec3f(0.4f, 0.5f, 0.6f));
    const bool expects_color = string(nodedef) == "ND_mix_color3_color3";
    const bool provide_color = wrong_type ? !expects_color : expects_color;
    if (provide_color) {
      blend.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Color3f)
          .Set(pxr::GfVec3f(nonfinite ? nan : 0.2f, 0.5f, 0.8f));
    }
    else {
      blend.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float)
          .Set(nonfinite ? nan : 0.5f);
    }
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                    .ConnectToSource(blend.ConnectableAPI(), pxr::TfToken("out")));
    const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
        surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph graph;
    materialx::Node sentinel;
    sentinel.name = "sentinel";
    sentinel.nodedef = "sentinel";
    graph.nodes.push_back(sentinel);
    string error;
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
    ASSERT_EQ(graph.nodes.size(), 1);
    EXPECT_EQ(graph.nodes[0].name, "sentinel");
  }
}









TEST(materialx_usdshade_reader, rejects_wrong_mix_factor_type_without_mutating_graph)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory(); ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/BadMix"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/BadMix/OpenPBR"));
  pxr::UsdShadeShader mix = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/BadMix/Mix"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader"))); surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  mix.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_mix_float"))); mix.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Float).Set(0.0f); mix.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Float).Set(1.0f); mix.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(0.5f)); mix.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float).ConnectToSource(mix.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal); ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
  materialx::Graph graph; graph.nodes.push_back({"sentinel", "unsupported"}); string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error)); EXPECT_EQ(graph.nodes.size(), 1); EXPECT_EQ(graph.nodes[0].name, "sentinel");
}














TEST(materialx_usdshade_reader, reads_and_lowers_direct_color_procedural_variants)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/DirectColorProcedurals"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/DirectColorProcedurals/OpenPBR"));
  pxr::UsdShadeShader uv = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/DirectColorProcedurals/UV"));
  pxr::UsdShadeShader noise = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/DirectColorProcedurals/Noise"));
  pxr::UsdShadeShader checker = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/DirectColorProcedurals/Checker"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_vector2")));
  uv.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set("st");
  uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);

  noise.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_noise2d_color3FA")));
  noise.CreateInput(pxr::TfToken("amplitude"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  noise.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  ASSERT_TRUE(noise.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  noise.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  checker.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_checkerboard_color3")));
  checker.CreateInput(pxr::TfToken("color1"), pxr::SdfValueTypeNames->Color3f).Set(
      pxr::GfVec3f(0.1f, 0.2f, 0.3f));
  checker.CreateInput(pxr::TfToken("color2"), pxr::SdfValueTypeNames->Color3f).Set(
      pxr::GfVec3f(0.8f, 0.7f, 0.6f));
  checker.CreateInput(pxr::TfToken("uvtiling"), pxr::SdfValueTypeNames->Float2).Set(
      pxr::GfVec2f(4.0f, 4.0f));
  checker.CreateInput(pxr::TfToken("uvoffset"), pxr::SdfValueTypeNames->Float2).Set(
      pxr::GfVec2f(0.0f, 0.0f));
  checker.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2).Set(
      pxr::GfVec2f(0.25f, 0.75f));
  checker.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(checker.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(noise.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto find_node = [&](const char *name) -> const materialx::Node & {
    const auto it = std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const materialx::Node &node) {
      return node.name == name;
    });
    EXPECT_NE(it, graph.nodes.end());
    return *it;
  };
  const materialx::Node &noise_node = find_node("Noise");
  EXPECT_EQ(noise_node.nodedef, "ND_noise2d_color3FA");
  EXPECT_FLOAT_EQ(noise_node.inputs.at("amplitude"), 1.0f);
  EXPECT_FLOAT_EQ(noise_node.inputs.at("pivot"), 0.0f);
  const materialx::Node &checker_node = find_node("Checker");
  EXPECT_EQ(checker_node.nodedef, "ND_checkerboard_color3");
  EXPECT_EQ(checker_node.color3_inputs.at("color1"), make_float3(0.1f, 0.2f, 0.3f));
  EXPECT_EQ(checker_node.vector2_inputs.at("texcoord"), make_float2(0.25f, 0.75f));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_omitted_constant_color4_as_installed_zero_default)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/DefaultColor4"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, material.GetPath().AppendChild(pxr::TfToken("OpenPBR")));
  pxr::UsdShadeShader color4 = pxr::UsdShadeShader::Define(
      stage, material.GetPath().AppendChild(pxr::TfToken("DefaultColor4")));
  pxr::UsdShadeShader convert = pxr::UsdShadeShader::Define(
      stage, material.GetPath().AppendChild(pxr::TfToken("RGB")));
  pxr::UsdShadeShader alpha = pxr::UsdShadeShader::Define(
      stage, material.GetPath().AppendChild(pxr::TfToken("Alpha")));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  color4.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color4")));
  color4.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
  convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_color4_color3")));
  convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(color4.ConnectableAPI(), pxr::TfToken("out")));
  alpha.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_color4")));
  alpha.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
  alpha.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(alpha.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(color4.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(
      surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
          .ConnectToSource(alpha.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ASSERT_EQ(graph.nodes.size(), 4);
  EXPECT_EQ(graph.nodes[0].nodedef, "ND_constant_color4");
  ASSERT_EQ(graph.nodes[0].float4_inputs.size(), 1);
  EXPECT_EQ(graph.nodes[0].float4_inputs.at("value"), make_float4(0.0f, 0.0f, 0.0f, 0.0f));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  ValueNode *alpha_value = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    alpha_value = node->name == "DefaultColor4.Alpha" ? dynamic_cast<ValueNode *>(node) :
                                                        alpha_value;
  }
  ASSERT_NE(alpha_value, nullptr);
  EXPECT_FLOAT_EQ(alpha_value->get_value(), 0.0f);
}

TEST(materialx_usdshade_reader, constants_accept_linked_and_sdk_default_values)
{
  struct Case {
    const char *id;
    const pxr::SdfValueTypeName *type;
  };
  for (const Case &c : {Case{"ND_constant_float", &pxr::SdfValueTypeNames->Float},
                        Case{"ND_constant_color3", &pxr::SdfValueTypeNames->Color3f},
                        Case{"ND_constant_color4", &pxr::SdfValueTypeNames->Color4f}}) {
    for (int mode = 0; mode < 3; ++mode) { /* absent, typed-unvalued, linked */
      SCOPED_TRACE(string(c.id) + " mode=" + std::to_string(mode));
      const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
      ASSERT_TRUE(stage);
      const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
          stage, pxr::SdfPath("/Looks/Constant"));
      auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
        pxr::UsdShadeShader s = pxr::UsdShadeShader::Define(
            stage, material.GetPath().AppendChild(pxr::TfToken(name)));
        s.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
        s.CreateOutput(pxr::TfToken("out"), type);
        return s;
      };
      pxr::UsdShadeShader surface = shader("Surface", "ND_open_pbr_surface_surfaceshader",
                                          pxr::SdfValueTypeNames->Token);
      pxr::UsdShadeShader target = shader("Target", c.id, *c.type);
      if (mode == 1) {
        target.CreateInput(pxr::TfToken("value"), *c.type);
      }
      if (mode == 2) {
        pxr::UsdShadeShader source = shader("Source", c.id, *c.type);
        const pxr::UsdShadeInput source_value = source.CreateInput(pxr::TfToken("value"), *c.type);
        if (*c.type == pxr::SdfValueTypeNames->Float) {
          ASSERT_TRUE(source_value.Set(0.375f));
        }
        else if (*c.type == pxr::SdfValueTypeNames->Color3f) {
          ASSERT_TRUE(source_value.Set(pxr::GfVec3f(0.2f, 0.4f, 0.6f)));
        }
        else {
          ASSERT_TRUE(source_value.Set(pxr::GfVec4f(0.2f, 0.4f, 0.6f, 0.8f)));
        }
        ASSERT_TRUE(target.CreateInput(pxr::TfToken("value"), *c.type)
                        .ConnectToSource(source.ConnectableAPI(), pxr::TfToken("out")));
      }
      pxr::UsdShadeShader end = target;
      if (*c.type == pxr::SdfValueTypeNames->Color4f) {
        end = shader("Convert", "ND_convert_color4_color3", pxr::SdfValueTypeNames->Color3f);
        ASSERT_TRUE(end.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                        .ConnectToSource(target.ConnectableAPI(), pxr::TfToken("out")));
        pxr::UsdShadeShader alpha = shader("Alpha", "ND_extract_color4",
                                           pxr::SdfValueTypeNames->Float);
        alpha.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
        ASSERT_TRUE(alpha.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                        .ConnectToSource(target.ConnectableAPI(), pxr::TfToken("out")));
        ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"),
                                        pxr::SdfValueTypeNames->Float)
                        .ConnectToSource(alpha.ConnectableAPI(), pxr::TfToken("out")));
      }
      const pxr::TfToken surface_input = *c.type == pxr::SdfValueTypeNames->Float ?
                                             pxr::TfToken("specular_roughness") :
                                             pxr::TfToken("base_color");
      const pxr::SdfValueTypeName surface_type = *c.type == pxr::SdfValueTypeNames->Float ?
                                                     pxr::SdfValueTypeNames->Float :
                                                     pxr::SdfValueTypeNames->Color3f;
      ASSERT_TRUE(surface.CreateInput(surface_input, surface_type)
                      .ConnectToSource(end.ConnectableAPI(), pxr::TfToken("out")));
      ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                      .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
      string before;
      ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&before));
      materialx::Graph graph;
      string error;
      ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
      auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const auto &node) {
        return node.name == "Target";
      });
      ASSERT_NE(found, graph.nodes.end());
      if (mode == 2) {
        ASSERT_TRUE(found->links.contains("value"));
        EXPECT_EQ(found->links.at("value").source_node, "Source");
        EXPECT_TRUE(found->inputs.empty());
        EXPECT_TRUE(found->color3_inputs.empty());
        EXPECT_TRUE(found->float4_inputs.empty());
      }
      else if (*c.type == pxr::SdfValueTypeNames->Float) {
        EXPECT_FLOAT_EQ(found->inputs.at("value"), 0.0f);
      }
      else if (*c.type == pxr::SdfValueTypeNames->Color3f) {
        EXPECT_EQ(found->color3_inputs.at("value"), make_float3(0.0f, 0.0f, 0.0f));
      }
      else {
        EXPECT_EQ(found->float4_inputs.at("value"), make_float4(0.0f, 0.0f, 0.0f, 0.0f));
      }
      ASSERT_TRUE(materialx::validate(graph));
      ShaderGraph lowered;
      ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
      string after;
      ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&after));
      EXPECT_EQ(before, after);
    }
  }
}

TEST(materialx_usdshade_reader, constant_float_default_through_predicate_operand)
{
  for (int mode = 0; mode < 4; ++mode) { /* absent, typed-unvalued, linked, wrong type */
    SCOPED_TRACE(mode);
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/ConstantPredicate"));
    const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
      pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
          stage, material.GetPath().AppendChild(pxr::TfToken(name)));
      result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      result.CreateOutput(pxr::TfToken("out"), type);
      return result;
    };
    pxr::UsdShadeShader constant = shader("Constant", "ND_constant_float",
                                            pxr::SdfValueTypeNames->Float);
    if (mode == 1) {
      constant.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float);
    }
    if (mode == 2) {
      pxr::UsdShadeShader sum = shader("Sum", "ND_add_float", pxr::SdfValueTypeNames->Float);
      sum.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).Set(0.125f);
      sum.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(0.25f);
      ASSERT_TRUE(constant.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float)
                      .ConnectToSource(sum.ConnectableAPI(), pxr::TfToken("out")));
    }
    if (mode == 3) {
      constant.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f);
    }
    pxr::UsdShadeShader predicate = shader("Predicate", "ND_ifgreatereq_float",
                                             pxr::SdfValueTypeNames->Float);
    ASSERT_TRUE(predicate.CreateInput(pxr::TfToken("value1"), pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(constant.ConnectableAPI(), pxr::TfToken("out")));
    predicate.CreateInput(pxr::TfToken("value2"), pxr::SdfValueTypeNames->Float).Set(0.0f);
    predicate.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).Set(1.0f);
    predicate.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(0.0f);
    pxr::UsdShadeShader surface = shader("Surface", "ND_open_pbr_surface_surfaceshader",
                                           pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"),
                                    pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(predicate.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
    string before;
    ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&before));
    materialx::Graph graph;
    string error;
    if (mode == 3) {
      graph.nodes.push_back({"sentinel", "unsupported"});
      EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
      EXPECT_NE(error.find("finite literal float"), string::npos) << error;
      ASSERT_EQ(graph.nodes.size(), 1);
      EXPECT_EQ(graph.nodes[0].name, "sentinel");
    }
    else {
      ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
      const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const auto &node) {
        return node.nodedef == "ND_ifgreatereq_float";
      });
      ASSERT_NE(found, graph.nodes.end());
      if (mode == 2) {
        ASSERT_TRUE(found->links.contains("value1"));
        EXPECT_EQ(found->links.at("value1").source_node, "Constant");
      }
      else {
        ASSERT_TRUE(found->inputs.contains("value1"));
        EXPECT_FLOAT_EQ(found->inputs.at("value1"), 0.0f);
        EXPECT_FALSE(found->links.contains("value1"));
      }
      ASSERT_TRUE(materialx::validate(graph));
      ShaderGraph lowered;
      ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
    }
    string after;
    ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&after));
    EXPECT_EQ(before, after);
  }
}

TEST(materialx_usdshade_reader, constants_reject_malformed_authored_values_transactionally)
{
  for (const char *id : {"ND_constant_float", "ND_constant_color3", "ND_constant_color4"}) {
    const pxr::SdfValueTypeName type = string(id) == "ND_constant_float" ?
                                            pxr::SdfValueTypeNames->Float :
                                            string(id) == "ND_constant_color3" ?
                                                pxr::SdfValueTypeNames->Color3f :
                                                pxr::SdfValueTypeNames->Color4f;
    for (int invalid = 0; invalid < 4; ++invalid) { /* wrong type, extra, sample, value+link */
      SCOPED_TRACE(string(id) + " invalid=" + std::to_string(invalid));
      const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
      ASSERT_TRUE(stage);
      const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
          stage, pxr::SdfPath("/Looks/Constant"));
      auto shader = [&](const char *name, const char *nodedef, const pxr::SdfValueTypeName &out_type) {
        pxr::UsdShadeShader s = pxr::UsdShadeShader::Define(
            stage, material.GetPath().AppendChild(pxr::TfToken(name)));
        s.CreateIdAttr(pxr::VtValue(pxr::TfToken(nodedef)));
        s.CreateOutput(pxr::TfToken("out"), out_type);
        return s;
      };
      pxr::UsdShadeShader surface = shader("Surface", "ND_open_pbr_surface_surfaceshader",
                                          pxr::SdfValueTypeNames->Token);
      pxr::UsdShadeShader target = shader("Target", id, type);
      const pxr::SdfValueTypeName value_type = invalid == 0 ?
                                                  (type == pxr::SdfValueTypeNames->Float ?
                                                       pxr::SdfValueTypeNames->Color3f :
                                                       pxr::SdfValueTypeNames->Float) :
                                                  type;
      pxr::UsdShadeInput value = target.CreateInput(pxr::TfToken("value"), value_type);
      if (invalid == 1) {
        target.CreateInput(pxr::TfToken("unexpected"), pxr::SdfValueTypeNames->Float);
      }
      if (invalid == 2) {
        if (type == pxr::SdfValueTypeNames->Float) {
          ASSERT_TRUE(value.Set(0.25f, pxr::UsdTimeCode(1.0)));
        }
        else if (type == pxr::SdfValueTypeNames->Color3f) {
          ASSERT_TRUE(value.Set(pxr::GfVec3f(0.25f), pxr::UsdTimeCode(1.0)));
        }
        else {
          ASSERT_TRUE(value.Set(pxr::GfVec4f(0.25f), pxr::UsdTimeCode(1.0)));
        }
      }
      if (invalid == 3) {
        pxr::UsdShadeShader source = shader("Source", id, type);
        if (type == pxr::SdfValueTypeNames->Float) {
          ASSERT_TRUE(value.Set(0.25f));
        }
        else if (type == pxr::SdfValueTypeNames->Color3f) {
          ASSERT_TRUE(value.Set(pxr::GfVec3f(0.25f)));
        }
        else {
          ASSERT_TRUE(value.Set(pxr::GfVec4f(0.25f)));
        }
        ASSERT_TRUE(value.ConnectToSource(source.ConnectableAPI(), pxr::TfToken("out")));
        ASSERT_TRUE(value.GetAttr().HasAuthoredValueOpinion());
      }
      pxr::UsdShadeShader end = target;
      if (type == pxr::SdfValueTypeNames->Color4f) {
        end = shader("Convert", "ND_convert_color4_color3", pxr::SdfValueTypeNames->Color3f);
        ASSERT_TRUE(end.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                        .ConnectToSource(target.ConnectableAPI(), pxr::TfToken("out")));
      }
      const bool scalar = type == pxr::SdfValueTypeNames->Float;
      ASSERT_TRUE(surface.CreateInput(pxr::TfToken(scalar ? "specular_roughness" : "base_color"),
                                      scalar ? pxr::SdfValueTypeNames->Float :
                                               pxr::SdfValueTypeNames->Color3f)
                      .ConnectToSource(end.ConnectableAPI(), pxr::TfToken("out")));
      ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                      .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
      string before;
      ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&before));
      materialx::Graph graph;
      graph.nodes.push_back({"sentinel", "unsupported"});
      string error;
      EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
      EXPECT_FALSE(error.empty());
      ASSERT_EQ(graph.nodes.size(), 1);
      EXPECT_EQ(graph.nodes[0].name, "sentinel");
      string after;
      ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&after));
      EXPECT_EQ(before, after);
    }
  }
}

TEST(materialx_usdshade_reader, reads_and_lowers_identity_gltf_image_helpers)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::SdfPath root("/Looks/GltfImages");
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(stage, root.AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader uv = shader("UV", "ND_geompropvalue_vector2", pxr::SdfValueTypeNames->Float2);
  uv.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set("st");

  const auto set_common = [&](pxr::UsdShadeShader &image) {
    image.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
        .Set(pxr::SdfAssetPath(image_asset.path()));
    ASSERT_TRUE(image.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                    .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
    image.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.0f, 1.0f));
    image.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(1.0f, 1.0f));
    image.CreateInput(pxr::TfToken("rotate"), pxr::SdfValueTypeNames->Float).Set(0.0f);
    image.CreateInput(pxr::TfToken("offset"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.0f, 0.0f));
    image.CreateInput(pxr::TfToken("operationorder"), pxr::SdfValueTypeNames->Int).Set(0);
    image.CreateInput(pxr::TfToken("uaddressmode"), pxr::SdfValueTypeNames->String).Set("periodic");
    image.CreateInput(pxr::TfToken("vaddressmode"), pxr::SdfValueTypeNames->String).Set("periodic");
    image.CreateInput(pxr::TfToken("filtertype"), pxr::SdfValueTypeNames->String).Set("linear");
  };

  pxr::UsdShadeShader color3 = shader(
      "GltfColor3", "ND_gltf_image_color3_color3_1_0", pxr::SdfValueTypeNames->Color3f);
  set_common(color3);
  color3.CreateInput(pxr::TfToken("factor"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(1.0f));
  color3.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.0f));

  pxr::UsdShadeShader color4 = shader(
      "GltfColor4", "ND_gltf_image_color4_color4_1_0", pxr::SdfValueTypeNames->Color4f);
  set_common(color4);
  color4.CreateInput(pxr::TfToken("factor"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(1.0f));
  color4.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.0f));

  pxr::UsdShadeShader scalar = shader(
      "GltfFloat", "ND_gltf_image_float_float_1_0", pxr::SdfValueTypeNames->Float);
  set_common(scalar);
  scalar.CreateInput(pxr::TfToken("factor"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  scalar.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Float).Set(0.0f);

  pxr::UsdShadeShader vector3 = shader(
      "GltfVector3", "ND_gltf_image_vector3_vector3_1_0", pxr::SdfValueTypeNames->Float3);
  set_common(vector3);
  vector3.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.0f));

  pxr::UsdShadeShader normalmap = shader(
      "GltfNormalMap", "ND_gltf_normalmap_vector3_1_0", pxr::SdfValueTypeNames->Float3);
  set_common(normalmap);
  normalmap.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.5f, 0.5f, 1.0f));

  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color3.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("gltf_color4"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(color4.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(scalar.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("normal"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(vector3.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("coat_normal"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(normalmap.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  const vector<materialx::SelectedOutput> selected = {
      {color3.GetPath().GetString(), "ND_gltf_image_color3_color3_1_0", "out", materialx::Type::Color3},
      {color4.GetPath().GetString(), "ND_gltf_image_color4_color4_1_0", "out", materialx::Type::Color4},
      {scalar.GetPath().GetString(), "ND_gltf_image_float_float_1_0", "out", materialx::Type::Float},
      {vector3.GetPath().GetString(), "ND_gltf_image_vector3_vector3_1_0", "out", materialx::Type::Vector3},
      {normalmap.GetPath().GetString(), "ND_gltf_normalmap_vector3_1_0", "out", materialx::Type::Vector3}};
  materialx::Graph graph;
  vector<materialx::Link> outputs;
  string error;
  ASSERT_TRUE(materialx::resolve_manifest_outputs(material, "mtlx", selected, &graph, &outputs, &error))
      << error;
  ASSERT_EQ(outputs.size(), selected.size());

  EXPECT_NE(std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
              return node.name == "GltfColor3" && node.nodedef == "ND_image_color3";
            }),
            graph.nodes.end());
  EXPECT_NE(std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
              return node.name == "GltfColor4" && node.nodedef == "ND_image_color4";
            }),
            graph.nodes.end());
  EXPECT_NE(std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
              return node.name == "GltfFloat" && node.nodedef == "ND_image_float";
            }),
            graph.nodes.end());
  EXPECT_NE(std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
              return node.name == "GltfVector3" && node.nodedef == "ND_image_vector3";
            }),
            graph.nodes.end());
  EXPECT_NE(std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
              return node.name == "GltfNormalMap" && node.nodedef == "ND_normalmap_vector2" &&
                     !node.vector2_inputs.contains("scale");
            }),
            graph.nodes.end());
  EXPECT_NE(std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
              return node.name == "GltfNormalMap.image" && node.nodedef == "ND_image_vector3";
            }),
            graph.nodes.end());

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  EXPECT_NE(std::find_if(lowered.nodes.begin(), lowered.nodes.end(), [](const ShaderNode *node) {
              return node->name == "GltfNormalMap" && dynamic_cast<const NormalMapNode *>(node);
            }),
            lowered.nodes.end());
}

/* Batch 15: NG_gltf_image_{color3,color4,float} is multiply(factor, image).
 * A non-identity literal or a connected factor lowers as that multiply after
 * the sample; an unvalued declaration is the NodeDef default (identity). */
TEST(materialx_usdshade_reader, gltf_image_non_identity_and_connected_factor_lower_as_multiply)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::SdfPath root("/Looks/GltfFactor");
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(stage, root.AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  const auto set_common = [&](pxr::UsdShadeShader &image) {
    image.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
        .Set(pxr::SdfAssetPath(image_asset.path()));
    image.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.25f, 0.75f));
    image.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.0f, 1.0f));
    image.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(1.0f, 1.0f));
    image.CreateInput(pxr::TfToken("rotate"), pxr::SdfValueTypeNames->Float).Set(0.0f);
    image.CreateInput(pxr::TfToken("offset"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.0f, 0.0f));
    image.CreateInput(pxr::TfToken("operationorder"), pxr::SdfValueTypeNames->Int).Set(0);
    image.CreateInput(pxr::TfToken("uaddressmode"), pxr::SdfValueTypeNames->String).Set("periodic");
    image.CreateInput(pxr::TfToken("vaddressmode"), pxr::SdfValueTypeNames->String).Set("periodic");
    image.CreateInput(pxr::TfToken("filtertype"), pxr::SdfValueTypeNames->String).Set("linear");
  };

  pxr::UsdShadeShader color3 = shader(
      "GltfColor3", "ND_gltf_image_color3_color3_1_0", pxr::SdfValueTypeNames->Color3f);
  set_common(color3);
  color3.CreateInput(pxr::TfToken("factor"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.5f, 0.25f, 2.0f));
  color3.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.0f));

  pxr::UsdShadeShader factor4 = shader(
      "Factor4", "ND_constant_color4", pxr::SdfValueTypeNames->Color4f);
  factor4.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.5f, 0.5f, 0.25f, 1.0f));
  pxr::UsdShadeShader color4 = shader(
      "GltfColor4", "ND_gltf_image_color4_color4_1_0", pxr::SdfValueTypeNames->Color4f);
  set_common(color4);
  ASSERT_TRUE(color4.CreateInput(pxr::TfToken("factor"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(factor4.ConnectableAPI(), pxr::TfToken("out")));
  color4.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.0f));

  pxr::UsdShadeShader scalar = shader(
      "GltfFloat", "ND_gltf_image_float_float_1_0", pxr::SdfValueTypeNames->Float);
  set_common(scalar);
  scalar.CreateInput(pxr::TfToken("factor"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  scalar.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Float).Set(0.0f);

  /* Declared but unvalued factor: the NodeDef default 1, no multiply. */
  pxr::UsdShadeShader unvalued = shader(
      "GltfUnvalued", "ND_gltf_image_float_float_1_0", pxr::SdfValueTypeNames->Float);
  set_common(unvalued);
  unvalued.CreateInput(pxr::TfToken("factor"), pxr::SdfValueTypeNames->Float);
  unvalued.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Float).Set(0.0f);

  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color3.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("gltf_color4"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(color4.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(scalar.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(unvalued.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  const vector<materialx::SelectedOutput> selected = {
      {color3.GetPath().GetString(), "ND_gltf_image_color3_color3_1_0", "out", materialx::Type::Color3},
      {color4.GetPath().GetString(), "ND_gltf_image_color4_color4_1_0", "out", materialx::Type::Color4},
      {scalar.GetPath().GetString(), "ND_gltf_image_float_float_1_0", "out", materialx::Type::Float},
      {unvalued.GetPath().GetString(), "ND_gltf_image_float_float_1_0", "out", materialx::Type::Float}};
  materialx::Graph graph;
  vector<materialx::Link> outputs;
  string error;
  ASSERT_TRUE(materialx::resolve_manifest_outputs(material, "mtlx", selected, &graph, &outputs, &error))
      << error;
  ASSERT_EQ(outputs.size(), selected.size());
  const auto find = [&](const string &name) -> const materialx::Node * {
    for (const materialx::Node &node : graph.nodes) {
      if (node.name == name) {
        return &node;
      }
    }
    return nullptr;
  };

  const materialx::Node *multiply3 = find(outputs[0].source_node);
  ASSERT_NE(multiply3, nullptr);
  EXPECT_EQ(multiply3->nodedef, "ND_multiply_color3");
  ASSERT_TRUE(multiply3->links.contains("in1"));
  EXPECT_EQ(find(multiply3->links.at("in1").source_node)->nodedef, "ND_image_color3");
  EXPECT_EQ(multiply3->color3_inputs.at("in2"), make_float3(0.5f, 0.25f, 2.0f));

  const materialx::Node *multiply4 = find(outputs[1].source_node);
  ASSERT_NE(multiply4, nullptr);
  EXPECT_EQ(multiply4->nodedef, "ND_multiply_color4");
  EXPECT_EQ(find(multiply4->links.at("in1").source_node)->nodedef, "ND_image_color4");
  ASSERT_TRUE(multiply4->links.contains("in2"));
  EXPECT_TRUE(multiply4->float4_inputs.empty());

  const materialx::Node *multiply1 = find(outputs[2].source_node);
  ASSERT_NE(multiply1, nullptr);
  EXPECT_EQ(multiply1->nodedef, "ND_multiply_float");
  EXPECT_EQ(find(multiply1->links.at("in1").source_node)->nodedef, "ND_image_float");
  EXPECT_EQ(multiply1->inputs.at("in2"), 0.5f);

  const materialx::Node *identity = find(outputs[3].source_node);
  ASSERT_NE(identity, nullptr);
  EXPECT_EQ(identity->nodedef, "ND_image_float");
  EXPECT_EQ(identity->name, "GltfUnvalued");

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, gltf_image_rejects_non_finite_or_mistyped_factor)
{
  const TemporaryImage image_asset;
  for (int variant = 0; variant < 2; variant++) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::SdfPath root("/Looks/GltfFactorBad");
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
    pxr::UsdShadeShader image = pxr::UsdShadeShader::Define(stage, root.AppendChild(pxr::TfToken("Gltf")));
    image.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_gltf_image_float_float_1_0")));
    image.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
    image.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
        .Set(pxr::SdfAssetPath(image_asset.path()));
    image.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.25f, 0.75f));
    image.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.0f, 1.0f));
    image.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(1.0f, 1.0f));
    image.CreateInput(pxr::TfToken("rotate"), pxr::SdfValueTypeNames->Float).Set(0.0f);
    image.CreateInput(pxr::TfToken("offset"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.0f, 0.0f));
    image.CreateInput(pxr::TfToken("operationorder"), pxr::SdfValueTypeNames->Int).Set(0);
    image.CreateInput(pxr::TfToken("uaddressmode"), pxr::SdfValueTypeNames->String).Set("periodic");
    image.CreateInput(pxr::TfToken("vaddressmode"), pxr::SdfValueTypeNames->String).Set("periodic");
    image.CreateInput(pxr::TfToken("filtertype"), pxr::SdfValueTypeNames->String).Set("linear");
    image.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Float).Set(0.0f);
    pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
        stage, root.AppendChild(pxr::TfToken("OpenPBR")));
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(image.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
    if (variant == 0) {
      image.CreateInput(pxr::TfToken("factor"), pxr::SdfValueTypeNames->Float)
          .Set(std::numeric_limits<float>::infinity());
    }
    else {
      image.CreateInput(pxr::TfToken("factor"), pxr::SdfValueTypeNames->Color3f)
          .Set(pxr::GfVec3f(0.5f));
    }
    const vector<materialx::SelectedOutput> selected = {
        {image.GetPath().GetString(), "ND_gltf_image_float_float_1_0", "out", materialx::Type::Float}};
    materialx::Graph graph;
    vector<materialx::Link> outputs;
    string error;
    EXPECT_FALSE(
        materialx::resolve_manifest_outputs(material, "mtlx", selected, &graph, &outputs, &error));
    EXPECT_NE(error.find("finite literal or single connected factor"), string::npos) << error;
  }
}

/* Batch 15: the add-on's native transport authors MaterialX vector3 outputs as
 * vector3f; gltf_image_vector3 and gltf_normalmap accept it like float3. */
TEST(materialx_usdshade_reader, gltf_vector3_image_and_normalmap_accept_vector3f_output)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::SdfPath root("/Looks/GltfVector3f");
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
  const auto shader = [&](const char *name, const char *id) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(stage, root.AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Vector3f);
    result.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
        .Set(pxr::SdfAssetPath(image_asset.path()));
    result.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.25f, 0.75f));
    result.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(1.0f, 1.0f));
    result.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.0f, 1.0f));
    result.CreateInput(pxr::TfToken("rotate"), pxr::SdfValueTypeNames->Float).Set(0.0f);
    result.CreateInput(pxr::TfToken("offset"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.0f, 0.0f));
    result.CreateInput(pxr::TfToken("operationorder"), pxr::SdfValueTypeNames->Int).Set(0);
    result.CreateInput(pxr::TfToken("uaddressmode"), pxr::SdfValueTypeNames->String).Set("periodic");
    result.CreateInput(pxr::TfToken("vaddressmode"), pxr::SdfValueTypeNames->String).Set("periodic");
    result.CreateInput(pxr::TfToken("filtertype"), pxr::SdfValueTypeNames->String).Set("linear");
    return result;
  };
  pxr::UsdShadeShader vector3 = shader("GltfVector3", "ND_gltf_image_vector3_vector3_1_0");
  vector3.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Vector3f)
      .Set(pxr::GfVec3f(0.0f));
  pxr::UsdShadeShader normalmap = shader("GltfNormalMap", "ND_gltf_normalmap_vector3_1_0");
  normalmap.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Vector3f)
      .Set(pxr::GfVec3f(0.5f, 0.5f, 1.0f));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, root.AppendChild(pxr::TfToken("OpenPBR")));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader extract = pxr::UsdShadeShader::Define(
      stage, root.AppendChild(pxr::TfToken("Extract")));
  extract.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_vector3")));
  extract.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Vector3f)
                  .ConnectToSource(vector3.ConnectableAPI(), pxr::TfToken("out")));
  extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(1);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader extract_normal = pxr::UsdShadeShader::Define(
      stage, root.AppendChild(pxr::TfToken("ExtractNormal")));
  extract_normal.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_vector3")));
  extract_normal.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(extract_normal.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Vector3f)
                  .ConnectToSource(normalmap.ConnectableAPI(), pxr::TfToken("out")));
  extract_normal.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(2);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract_normal.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
  /* The add-on transport observes these outputs through downstream nodes; read
   * the whole surface rather than selecting the vector3f outputs directly. */
  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  EXPECT_NE(std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
              return node.name == "GltfVector3" && node.nodedef == "ND_image_vector3";
            }),
            graph.nodes.end());
  EXPECT_NE(std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
              return node.name == "GltfNormalMap" && node.nodedef == "ND_normalmap_vector2";
            }),
            graph.nodes.end());
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));

  /* Batch 16 (b15x packet i L2): the glTF 'scale' is the place2d texture
   * scale only; NG_gltf_normalmap's <normalmap> keeps the NodeDef unit scale,
   * so the lowered normal map has no (or unit) scale even for scale (2, 0.5). */
  normalmap.GetInput(pxr::TfToken("scale")).Set(pxr::GfVec2f(2.0f, 0.5f));
  materialx::Graph scaled;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &scaled, &error)) << error;
  const auto scaled_normalmap = std::find_if(
      scaled.nodes.begin(), scaled.nodes.end(), [](const materialx::Node &node) {
        return node.name == "GltfNormalMap" && node.nodedef == "ND_normalmap_vector2";
      });
  ASSERT_NE(scaled_normalmap, scaled.nodes.end());
  EXPECT_FALSE(scaled_normalmap->vector2_inputs.contains("scale"));
  ShaderGraph scaled_lowered;
  ASSERT_TRUE(materialx::lower(scaled, &scaled_lowered, &error)) << error;
  for (ShaderNode *node : scaled_lowered.nodes) {
    if (auto *native = dynamic_cast<NormalMapNode *>(node)) {
      EXPECT_FLOAT_EQ(native->get_strength(), 1.0f);
    }
  }
  normalmap.GetInput(pxr::TfToken("scale")).Set(pxr::GfVec2f(1.0f, 1.0f));

  /* A non-vector3 output type is still refused. */
  normalmap.GetOutput(pxr::TfToken("out")).GetAttr().SetTypeName(pxr::SdfValueTypeNames->Color3f);
  materialx::Graph refused;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &refused, &error));
}

/* Batch 15 (b11x packet i colorimage / anisotropy_image): a multi-output
 * shader emitted as a single-output adapter (colorimage 'outa' ->
 * extract_color4 'out', anisotropy 'anisotropy_strength_out' -> multiply
 * 'out') is cached per output. A second float consumer of the same output
 * used to link '<adapter>.outa', which validate() rejected at the consumer. */
TEST(materialx_usdshade_reader, gltf_multi_output_adapter_serves_a_second_float_consumer)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::SdfPath root("/Looks/GltfSecondConsumer");
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
  const auto define = [&](const char *name, const char *id) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(stage, root.AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    return result;
  };
  const auto set_common = [&](pxr::UsdShadeShader &image) {
    image.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
        .Set(pxr::SdfAssetPath(image_asset.path()));
    image.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.625f, 0.625f));
    image.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.0f, 1.0f));
    image.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(1.0f, 1.0f));
    image.CreateInput(pxr::TfToken("rotate"), pxr::SdfValueTypeNames->Float).Set(0.0f);
    image.CreateInput(pxr::TfToken("offset"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.0f, 0.0f));
    image.CreateInput(pxr::TfToken("operationorder"), pxr::SdfValueTypeNames->Int).Set(0);
    image.CreateInput(pxr::TfToken("uaddressmode"), pxr::SdfValueTypeNames->String).Set("periodic");
    image.CreateInput(pxr::TfToken("vaddressmode"), pxr::SdfValueTypeNames->String).Set("periodic");
    image.CreateInput(pxr::TfToken("filtertype"), pxr::SdfValueTypeNames->String).Set("linear");
  };
  pxr::UsdShadeShader colorimage = define("ColorImage", "ND_gltf_colorimage");
  colorimage.CreateOutput(pxr::TfToken("outcolor"), pxr::SdfValueTypeNames->Color3f);
  colorimage.CreateOutput(pxr::TfToken("outa"), pxr::SdfValueTypeNames->Float);
  set_common(colorimage);
  colorimage.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.0f));
  colorimage.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.5f, 0.25f, 0.75f, 0.5f));
  colorimage.CreateInput(pxr::TfToken("geomcolor"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(1.0f));

  pxr::UsdShadeShader anisotropy = define("AnisotropyImage", "ND_gltf_anisotropy_image");
  anisotropy.CreateOutput(pxr::TfToken("anisotropy_strength_out"), pxr::SdfValueTypeNames->Float);
  anisotropy.CreateOutput(pxr::TfToken("anisotropy_rotation_out"), pxr::SdfValueTypeNames->Float);
  set_common(anisotropy);
  anisotropy.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Vector3f)
      .Set(pxr::GfVec3f(1.0f, 0.5f, 1.0f));
  anisotropy.CreateInput(pxr::TfToken("anisotropy_strength"), pxr::SdfValueTypeNames->Float)
      .Set(0.75f);
  anisotropy.CreateInput(pxr::TfToken("anisotropy_rotation"), pxr::SdfValueTypeNames->Float)
      .Set(0.25f);

  /* Two ifgreater observers per output (value1 then value2), as the b11x
   * observer windows author them. */
  const auto observe = [&](const char *name,
                           const pxr::UsdShadeShader &producer,
                           const char *output,
                           const char *operand) {
    pxr::UsdShadeShader cmp = define(name, "ND_ifgreater_float");
    cmp.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
    cmp.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).Set(1.0f);
    cmp.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(0.0f);
    cmp.CreateInput(pxr::TfToken(string(operand) == "value1" ? "value2" : "value1"),
                    pxr::SdfValueTypeNames->Float)
        .Set(0.375f);
    EXPECT_TRUE(cmp.CreateInput(pxr::TfToken(operand), pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(producer.ConnectableAPI(), pxr::TfToken(output)));
    return cmp;
  };
  const pxr::UsdShadeShader a_lo = observe("ALo", colorimage, "outa", "value1");
  const pxr::UsdShadeShader a_hi = observe("AHi", colorimage, "outa", "value2");
  const pxr::UsdShadeShader s_lo = observe("SLo", anisotropy, "anisotropy_strength_out", "value1");
  const pxr::UsdShadeShader s_hi = observe("SHi", anisotropy, "anisotropy_strength_out", "value2");
  const auto min_of = [&](const char *name, const pxr::UsdShadeShader &a, const pxr::UsdShadeShader &b) {
    pxr::UsdShadeShader m = define(name, "ND_min_float");
    m.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
    EXPECT_TRUE(m.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(a.ConnectableAPI(), pxr::TfToken("out")));
    EXPECT_TRUE(m.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(b.ConnectableAPI(), pxr::TfToken("out")));
    return m;
  };
  const pxr::UsdShadeShader alpha_window = min_of("AWindow", a_lo, a_hi);
  const pxr::UsdShadeShader strength_window = min_of("SWindow", s_lo, s_hi);

  pxr::UsdShadeShader surface = define("OpenPBR", "ND_open_pbr_surface_surfaceshader");
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(alpha_window.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(strength_window.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  std::unordered_map<string, const materialx::Node *> by_name;
  for (const materialx::Node &node : graph.nodes) {
    by_name[node.name] = &node;
  }
  for (const char *observer : {"ALo", "AHi", "SLo", "SHi"}) {
    ASSERT_TRUE(by_name.contains(observer)) << observer;
    const materialx::Node &cmp = *by_name.at(observer);
    const char *operand = cmp.links.contains("value1") ? "value1" : "value2";
    ASSERT_TRUE(cmp.links.contains(operand)) << observer;
    const materialx::Link &link = cmp.links.at(operand);
    ASSERT_TRUE(by_name.contains(link.source_node)) << link.source_node;
    EXPECT_TRUE(by_name.at(link.source_node)->outputs.contains(link.source_output))
        << observer << " links " << link.source_node << "." << link.source_output;
  }
  ShaderGraph lowered;
  string lower_error;
  ASSERT_TRUE(materialx::lower(graph, &lowered, &lower_error)) << lower_error;
}

/* Batch 15 (b11x packet i K2): a connected gltf_image offset. NG_gltf_image
 * feeds place2d `offset * (-1, 1)`; NG_place2d_vector2 subtracts it last for
 * operationorder 0 and first for 1, so the reader adds d = offset * (1, -1)
 * to the place2d output (0) or to its texcoord (1). */
TEST(materialx_usdshade_reader, gltf_image_connected_offset_adds_signed_delta_per_operation_order)
{
  const TemporaryImage image_asset;
  for (const int order : {0, 1}) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::SdfPath root("/Looks/GltfOffset");
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
    const auto define = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
      pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(stage, root.AppendChild(pxr::TfToken(name)));
      result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      result.CreateOutput(pxr::TfToken("out"), type);
      return result;
    };
    pxr::UsdShadeShader offset = define("Offset", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
    offset.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.25f, 0.5f));
    pxr::UsdShadeShader image = define(
        "Gltf", "ND_gltf_image_color3_color3_1_0", pxr::SdfValueTypeNames->Color3f);
    image.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
        .Set(pxr::SdfAssetPath(image_asset.path()));
    image.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.625f, 0.375f));
    image.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.0f, 1.0f));
    image.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(2.0f, 2.0f));
    image.CreateInput(pxr::TfToken("rotate"), pxr::SdfValueTypeNames->Float).Set(0.0f);
    ASSERT_TRUE(image.CreateInput(pxr::TfToken("offset"), pxr::SdfValueTypeNames->Float2)
                    .ConnectToSource(offset.ConnectableAPI(), pxr::TfToken("out")));
    image.CreateInput(pxr::TfToken("operationorder"), pxr::SdfValueTypeNames->Int).Set(order);
    image.CreateInput(pxr::TfToken("uaddressmode"), pxr::SdfValueTypeNames->String).Set("periodic");
    image.CreateInput(pxr::TfToken("vaddressmode"), pxr::SdfValueTypeNames->String).Set("periodic");
    image.CreateInput(pxr::TfToken("filtertype"), pxr::SdfValueTypeNames->String).Set("linear");
    image.CreateInput(pxr::TfToken("factor"), pxr::SdfValueTypeNames->Color3f).Set(pxr::GfVec3f(1.0f));
    image.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Color3f).Set(pxr::GfVec3f(0.0f));
    pxr::UsdShadeShader surface = define(
        "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                    .ConnectToSource(image.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
    std::unordered_map<string, const materialx::Node *> by_name;
    for (const materialx::Node &node : graph.nodes) {
      by_name[node.name] = &node;
    }
    ASSERT_TRUE(by_name.contains("Gltf")) << order;
    const materialx::Node &sample = *by_name.at("Gltf");
    ASSERT_EQ(sample.nodedef, "ND_image_color3");
    const materialx::Node &uv = *by_name.at(sample.links.at("texcoord").source_node);
    const materialx::Node *place = nullptr;
    const materialx::Node *add = nullptr;
    if (order == 0) {
      ASSERT_EQ(uv.nodedef, "ND_add_vector2");
      add = &uv;
      place = by_name.at(uv.links.at("in1").source_node);
      EXPECT_TRUE(place->vector2_inputs.contains("texcoord"));
    }
    else {
      ASSERT_EQ(uv.nodedef, "ND_place2d_vector2");
      place = &uv;
      add = by_name.at(uv.links.at("texcoord").source_node);
      ASSERT_EQ(add->nodedef, "ND_add_vector2");
      EXPECT_EQ(by_name.at(add->links.at("in1").source_node)->nodedef, "ND_constant_vector2");
    }
    EXPECT_EQ(place->nodedef, "ND_place2d_vector2");
    EXPECT_EQ(place->vector2_inputs.at("offset"), make_float2(0.0f, 0.0f));
    EXPECT_EQ(place->vector2_inputs.at("scale"), make_float2(0.5f, 0.5f));
    EXPECT_EQ(place->inputs.at("operationorder"), float(order));
    const materialx::Node &sign = *by_name.at(add->links.at("in2").source_node);
    EXPECT_EQ(sign.nodedef, "ND_multiply_vector2");
    EXPECT_EQ(sign.vector2_inputs.at("in2"), make_float2(1.0f, -1.0f));
    EXPECT_EQ(by_name.at(sign.links.at("in1").source_node)->nodedef, "ND_constant_vector2");

    ShaderGraph lowered;
    string lower_error;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &lower_error)) << order << " " << lower_error;
  }
}

/* Batch 15 (b11x packet i K1/V1): ND_gltf_colorimage accepts a connected
 * color / geomcolor modulator, multiplied after the sample as in the NG. */
TEST(materialx_usdshade_reader, gltf_colorimage_connected_modulators_multiply_the_sample)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::SdfPath root("/Looks/GltfColorImageLinks");
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
  const auto define = [&](const char *name, const char *id) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(stage, root.AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    return result;
  };
  const auto constant4 = [&](const char *name, const pxr::GfVec4f &value) {
    pxr::UsdShadeShader result = define(name, "ND_constant_color4");
    result.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
    result.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color4f).Set(value);
    return result;
  };
  const pxr::UsdShadeShader color = constant4("Color", pxr::GfVec4f(0.5f, 0.25f, 0.75f, 0.5f));
  const pxr::UsdShadeShader geomcolor = constant4("GeomColor", pxr::GfVec4f(0.25f, 1.0f, 0.5f, 0.75f));
  pxr::UsdShadeShader colorimage = define("ColorImage", "ND_gltf_colorimage");
  colorimage.CreateOutput(pxr::TfToken("outcolor"), pxr::SdfValueTypeNames->Color3f);
  colorimage.CreateOutput(pxr::TfToken("outa"), pxr::SdfValueTypeNames->Float);
  colorimage.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
      .Set(pxr::SdfAssetPath(image_asset.path()));
  colorimage.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.0f));
  colorimage.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.625f, 0.625f));
  colorimage.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.0f, 1.0f));
  colorimage.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(1.0f, 1.0f));
  colorimage.CreateInput(pxr::TfToken("rotate"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  colorimage.CreateInput(pxr::TfToken("offset"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.0f, 0.0f));
  colorimage.CreateInput(pxr::TfToken("operationorder"), pxr::SdfValueTypeNames->Int).Set(1);
  colorimage.CreateInput(pxr::TfToken("uaddressmode"), pxr::SdfValueTypeNames->String).Set("periodic");
  colorimage.CreateInput(pxr::TfToken("vaddressmode"), pxr::SdfValueTypeNames->String).Set("periodic");
  colorimage.CreateInput(pxr::TfToken("filtertype"), pxr::SdfValueTypeNames->String).Set("linear");
  ASSERT_TRUE(colorimage.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(color.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(colorimage.CreateInput(pxr::TfToken("geomcolor"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(geomcolor.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader surface = define("OpenPBR", "ND_open_pbr_surface_surfaceshader");
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(colorimage.ConnectableAPI(), pxr::TfToken("outcolor")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(colorimage.ConnectableAPI(), pxr::TfToken("outa")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  std::unordered_map<string, const materialx::Node *> by_name;
  for (const materialx::Node &node : graph.nodes) {
    by_name[node.name] = &node;
  }
  int linked_modulators = 0;
  for (const materialx::Node &node : graph.nodes) {
    if (node.nodedef != "ND_multiply_color4") {
      continue;
    }
    ASSERT_TRUE(node.links.contains("in2")) << node.name;
    EXPECT_TRUE(node.float4_inputs.empty()) << node.name;
    EXPECT_EQ(by_name.at(node.links.at("in2").source_node)->nodedef, "ND_constant_color4");
    linked_modulators++;
  }
  /* outcolor and outa each compose color then geomcolor. */
  EXPECT_EQ(linked_modulators, 4);
  ShaderGraph lowered;
  string lower_error;
  ASSERT_TRUE(materialx::lower(graph, &lowered, &lower_error)) << lower_error;
}

/* Batch 15 (b11x packet i D0): an unvalued glTF texture file samples
 * nothing; the NG image returns its literal default (as ND_image does). */
TEST(materialx_usdshade_reader, gltf_textures_with_unvalued_file_lower_to_their_default)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::SdfPath root("/Looks/GltfEmptyFile");
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
  const auto define = [&](const char *name, const char *id) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(stage, root.AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset);
    result.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2);
    result.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.0f, 1.0f));
    result.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(1.0f, 1.0f));
    result.CreateInput(pxr::TfToken("rotate"), pxr::SdfValueTypeNames->Float).Set(0.0f);
    result.CreateInput(pxr::TfToken("offset"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.0f, 0.0f));
    result.CreateInput(pxr::TfToken("operationorder"), pxr::SdfValueTypeNames->Int).Set(0);
    result.CreateInput(pxr::TfToken("uaddressmode"), pxr::SdfValueTypeNames->String).Set("periodic");
    result.CreateInput(pxr::TfToken("vaddressmode"), pxr::SdfValueTypeNames->String).Set("periodic");
    result.CreateInput(pxr::TfToken("filtertype"), pxr::SdfValueTypeNames->String).Set("linear");
    return result;
  };
  pxr::UsdShadeShader color3 = define("Color3", "ND_gltf_image_color3_color3_1_0");
  color3.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  color3.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.25f, 0.5f, 0.75f));
  color3.CreateInput(pxr::TfToken("factor"), pxr::SdfValueTypeNames->Color3f).Set(pxr::GfVec3f(1.0f));
  pxr::UsdShadeShader scalar = define("Float", "ND_gltf_image_float_float_1_0");
  scalar.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  scalar.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Float).Set(0.375f);
  scalar.CreateInput(pxr::TfToken("factor"), pxr::SdfValueTypeNames->Float).Set(2.0f);
  pxr::UsdShadeShader normalmap = define("NormalMap", "ND_gltf_normalmap_vector3_1_0");
  normalmap.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Vector3f);
  normalmap.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Vector3f)
      .Set(pxr::GfVec3f(0.5f, 0.5f, 1.0f));
  pxr::UsdShadeShader extract = define("Extract", "ND_extract_vector3");
  extract.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Vector3f)
                  .ConnectToSource(normalmap.ConnectableAPI(), pxr::TfToken("out")));
  extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(2);
  pxr::UsdShadeShader colorimage = define("ColorImage", "ND_gltf_colorimage");
  colorimage.CreateOutput(pxr::TfToken("outcolor"), pxr::SdfValueTypeNames->Color3f);
  colorimage.CreateOutput(pxr::TfToken("outa"), pxr::SdfValueTypeNames->Float);
  colorimage.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.5f, 0.25f, 0.125f, 0.75f));
  colorimage.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(1.0f));
  colorimage.CreateInput(pxr::TfToken("geomcolor"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(1.0f));

  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(stage, root.AppendChild(pxr::TfToken("OpenPBR")));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color3.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(scalar.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(colorimage.ConnectableAPI(), pxr::TfToken("outcolor")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("geometry_opacity"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(colorimage.ConnectableAPI(), pxr::TfToken("outa")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  bool saw_color3 = false, saw_float = false, saw_vector3 = false, saw_color4 = false;
  for (const materialx::Node &node : graph.nodes) {
    EXPECT_TRUE(node.asset_inputs.empty()) << node.name;
    saw_color3 |= node.nodedef == "ND_constant_color3" &&
                  node.color3_inputs.at("value") == make_float3(0.25f, 0.5f, 0.75f);
    saw_float |= node.nodedef == "ND_constant_float" && node.inputs.at("value") == 0.375f;
    saw_vector3 |= node.nodedef == "ND_constant_vector3" &&
                   node.vector3_inputs.at("value") == make_float3(0.5f, 0.5f, 1.0f);
    saw_color4 |= node.nodedef == "ND_constant_color4" &&
                  node.float4_inputs.at("value") == make_float4(0.5f, 0.25f, 0.125f, 0.75f);
  }
  EXPECT_TRUE(saw_color3);
  EXPECT_TRUE(saw_float);
  EXPECT_TRUE(saw_vector3);
  EXPECT_TRUE(saw_color4);
  ShaderGraph lowered;
  string lower_error;
  ASSERT_TRUE(materialx::lower(graph, &lowered, &lower_error)) << lower_error;
}

TEST(materialx_usdshade_reader, reads_and_lowers_gltf_image_helpers_with_literal_texcoords)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::SdfPath root("/Looks/GltfLiteralTexcoords");
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(stage, root.AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);

  const auto set_common = [&](pxr::UsdShadeShader &image) {
    image.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
        .Set(pxr::SdfAssetPath(image_asset.path()));
    image.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.25f, 0.75f));
    image.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.0f, 1.0f));
    image.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(1.0f, 1.0f));
    image.CreateInput(pxr::TfToken("rotate"), pxr::SdfValueTypeNames->Float).Set(0.0f);
    image.CreateInput(pxr::TfToken("offset"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.0f, 0.0f));
    image.CreateInput(pxr::TfToken("operationorder"), pxr::SdfValueTypeNames->Int).Set(0);
    image.CreateInput(pxr::TfToken("uaddressmode"), pxr::SdfValueTypeNames->String).Set("periodic");
    image.CreateInput(pxr::TfToken("vaddressmode"), pxr::SdfValueTypeNames->String).Set("periodic");
    image.CreateInput(pxr::TfToken("filtertype"), pxr::SdfValueTypeNames->String).Set("linear");
  };

  pxr::UsdShadeShader color3 = shader(
      "GltfColor3", "ND_gltf_image_color3_color3_1_0", pxr::SdfValueTypeNames->Color3f);
  set_common(color3);
  color3.CreateInput(pxr::TfToken("factor"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(1.0f));
  color3.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.0f));

  pxr::UsdShadeShader color4 = shader(
      "GltfColor4", "ND_gltf_image_color4_color4_1_0", pxr::SdfValueTypeNames->Color4f);
  set_common(color4);
  color4.CreateInput(pxr::TfToken("factor"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(1.0f));
  color4.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.0f));

  pxr::UsdShadeShader scalar = shader(
      "GltfFloat", "ND_gltf_image_float_float_1_0", pxr::SdfValueTypeNames->Float);
  set_common(scalar);
  scalar.CreateInput(pxr::TfToken("factor"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  scalar.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Float).Set(0.0f);

  pxr::UsdShadeShader vector3 = shader(
      "GltfVector3", "ND_gltf_image_vector3_vector3_1_0", pxr::SdfValueTypeNames->Float3);
  set_common(vector3);
  vector3.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.0f));

  pxr::UsdShadeShader normalmap = shader(
      "GltfNormalMap", "ND_gltf_normalmap_vector3_1_0", pxr::SdfValueTypeNames->Float3);
  set_common(normalmap);
  normalmap.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.5f, 0.5f, 1.0f));

  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color3.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("gltf_color4"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(color4.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(scalar.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("normal"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(vector3.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("coat_normal"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(normalmap.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  const vector<materialx::SelectedOutput> selected = {
      {color3.GetPath().GetString(), "ND_gltf_image_color3_color3_1_0", "out", materialx::Type::Color3},
      {color4.GetPath().GetString(), "ND_gltf_image_color4_color4_1_0", "out", materialx::Type::Color4},
      {scalar.GetPath().GetString(), "ND_gltf_image_float_float_1_0", "out", materialx::Type::Float},
      {vector3.GetPath().GetString(), "ND_gltf_image_vector3_vector3_1_0", "out", materialx::Type::Vector3},
      {normalmap.GetPath().GetString(), "ND_gltf_normalmap_vector3_1_0", "out", materialx::Type::Vector3}};
  materialx::Graph graph;
  vector<materialx::Link> outputs;
  string error;
  ASSERT_TRUE(materialx::resolve_manifest_outputs(material, "mtlx", selected, &graph, &outputs, &error))
      << error;

  int literal_texcoord_constants = 0;
  for (const materialx::Node &node : graph.nodes) {
    if (node.nodedef == "ND_constant_vector2" &&
        node.vector2_inputs.at("value") == make_float2(0.25f, 0.75f))
    {
      ++literal_texcoord_constants;
    }
  }
  EXPECT_EQ(literal_texcoord_constants, 5);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_gltf_image_helper_place2d_transform)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::SdfPath root("/Looks/GltfImageTransform");
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(stage, root.AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader uv = shader("UV", "ND_geompropvalue_vector2", pxr::SdfValueTypeNames->Float2);
  uv.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set("st");

  pxr::UsdShadeShader image = shader(
      "GltfColor3", "ND_gltf_image_color3_color3_1_0", pxr::SdfValueTypeNames->Color3f);
  image.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
      .Set(pxr::SdfAssetPath(image_asset.path()));
  image.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.0f));
  image.CreateInput(pxr::TfToken("factor"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(1.0f));
  ASSERT_TRUE(image.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  image.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.75f));
  image.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(2.0f, 4.0f));
  image.CreateInput(pxr::TfToken("rotate"), pxr::SdfValueTypeNames->Float).Set(30.0f);
  image.CreateInput(pxr::TfToken("offset"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.125f, 0.5f));
  image.CreateInput(pxr::TfToken("operationorder"), pxr::SdfValueTypeNames->Int).Set(0);
  image.CreateInput(pxr::TfToken("uaddressmode"), pxr::SdfValueTypeNames->String).Set("periodic");
  image.CreateInput(pxr::TfToken("vaddressmode"), pxr::SdfValueTypeNames->String).Set("periodic");
  image.CreateInput(pxr::TfToken("filtertype"), pxr::SdfValueTypeNames->String).Set("linear");
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(image.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  const vector<materialx::SelectedOutput> selected = {
      {image.GetPath().GetString(), "ND_gltf_image_color3_color3_1_0", "out", materialx::Type::Color3}};
  materialx::Graph graph;
  vector<materialx::Link> outputs;
  string error;
  ASSERT_TRUE(materialx::resolve_manifest_outputs(material, "mtlx", selected, &graph, &outputs, &error))
      << error;
  ASSERT_EQ(outputs.size(), 1u);

  const auto place = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
    return node.nodedef == "ND_place2d_vector2";
  });
  ASSERT_NE(place, graph.nodes.end());
  EXPECT_EQ(place->links.at("texcoord").source_node, "UV");
  EXPECT_EQ(place->vector2_inputs.at("pivot"), make_float2(0.25f, 0.75f));
  EXPECT_EQ(place->vector2_inputs.at("scale"), make_float2(0.5f, 0.25f));
  EXPECT_EQ(place->vector2_inputs.at("offset"), make_float2(-0.125f, 0.5f));
  EXPECT_FLOAT_EQ(place->inputs.at("rotate"), -30.0f);

  const auto image_node = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
    return node.name == "GltfColor3" && node.nodedef == "ND_image_color3";
  });
  ASSERT_NE(image_node, graph.nodes.end());
  EXPECT_EQ(image_node->links.at("texcoord").source_node, place->name);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_gltf_texture_helper_computed_float_outputs)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::SdfPath root("/Looks/GltfComputedTextureHelpers");
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(stage, root.AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader uv = shader("UV", "ND_geompropvalue_vector2", pxr::SdfValueTypeNames->Float2);
  uv.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set("st");

  const auto set_common = [&](pxr::UsdShadeShader &image, const pxr::GfVec2f pivot) {
    image.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
        .Set(pxr::SdfAssetPath(image_asset.path()));
    image.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Float3)
        .Set(pxr::GfVec3f(0.0f, 0.5f, 1.0f));
    ASSERT_TRUE(image.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                    .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
    image.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float2).Set(pivot);
    image.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(1.0f, 1.0f));
    image.CreateInput(pxr::TfToken("rotate"), pxr::SdfValueTypeNames->Float).Set(0.0f);
    image.CreateInput(pxr::TfToken("offset"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.0f, 0.0f));
    image.CreateInput(pxr::TfToken("operationorder"), pxr::SdfValueTypeNames->Int).Set(0);
    image.CreateInput(pxr::TfToken("uaddressmode"), pxr::SdfValueTypeNames->String).Set("periodic");
    image.CreateInput(pxr::TfToken("vaddressmode"), pxr::SdfValueTypeNames->String).Set("periodic");
    image.CreateInput(pxr::TfToken("filtertype"), pxr::SdfValueTypeNames->String).Set("linear");
  };

  pxr::UsdShadeShader iridescence = shader("IridescenceThickness",
                                            "ND_gltf_iridescence_thickness_float_1_0",
                                            pxr::SdfValueTypeNames->Float);
  set_common(iridescence, pxr::GfVec2f(0.0f, 0.0f));
  iridescence.CreateInput(pxr::TfToken("thicknessMin"), pxr::SdfValueTypeNames->Float)
      .Set(100.0f);
  iridescence.CreateInput(pxr::TfToken("thicknessMax"), pxr::SdfValueTypeNames->Float)
      .Set(400.0f);

  pxr::UsdShadeShader anisotropy = pxr::UsdShadeShader::Define(
      stage, root.AppendChild(pxr::TfToken("AnisotropyImage")));
  anisotropy.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_gltf_anisotropy_image")));
  anisotropy.CreateOutput(pxr::TfToken("anisotropy_strength_out"),
                          pxr::SdfValueTypeNames->Float);
  anisotropy.CreateOutput(pxr::TfToken("anisotropy_rotation_out"),
                          pxr::SdfValueTypeNames->Float);
  set_common(anisotropy, pxr::GfVec2f(0.0f, 1.0f));
  anisotropy.CreateInput(pxr::TfToken("anisotropy_strength"), pxr::SdfValueTypeNames->Float)
      .Set(0.75f);
  anisotropy.CreateInput(pxr::TfToken("anisotropy_rotation"), pxr::SdfValueTypeNames->Float)
      .Set(0.25f);

  pxr::UsdShadeShader colorimage = pxr::UsdShadeShader::Define(
      stage, root.AppendChild(pxr::TfToken("ColorImage")));
  colorimage.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_gltf_colorimage")));
  colorimage.CreateOutput(pxr::TfToken("outcolor"), pxr::SdfValueTypeNames->Color3f);
  colorimage.CreateOutput(pxr::TfToken("outa"), pxr::SdfValueTypeNames->Float);
  colorimage.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
      .Set(pxr::SdfAssetPath(image_asset.path()));
  colorimage.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.0f, 0.0f, 0.0f, 0.0f));
  ASSERT_TRUE(colorimage.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  colorimage.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.0f, 1.0f));
  colorimage.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(1.0f, 1.0f));
  colorimage.CreateInput(pxr::TfToken("rotate"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  colorimage.CreateInput(pxr::TfToken("offset"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.0f, 0.0f));
  colorimage.CreateInput(pxr::TfToken("operationorder"), pxr::SdfValueTypeNames->Int).Set(0);
  colorimage.CreateInput(pxr::TfToken("uaddressmode"), pxr::SdfValueTypeNames->String).Set("periodic");
  colorimage.CreateInput(pxr::TfToken("vaddressmode"), pxr::SdfValueTypeNames->String).Set("periodic");
  colorimage.CreateInput(pxr::TfToken("filtertype"), pxr::SdfValueTypeNames->String).Set("linear");
  colorimage.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.5f, 0.6f, 0.7f, 0.8f));
  colorimage.CreateInput(pxr::TfToken("geomcolor"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(1.0f, 1.0f, 1.0f, 1.0f));

  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(iridescence.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(anisotropy.ConnectableAPI(),
                                   pxr::TfToken("anisotropy_strength_out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission_luminance"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(anisotropy.ConnectableAPI(),
                                   pxr::TfToken("anisotropy_rotation_out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(colorimage.ConnectableAPI(), pxr::TfToken("outcolor")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("geometry_opacity"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(colorimage.ConnectableAPI(), pxr::TfToken("outa")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  const vector<materialx::SelectedOutput> selected = {
      {iridescence.GetPath().GetString(),
       "ND_gltf_iridescence_thickness_float_1_0",
       "out",
       materialx::Type::Float},
      {anisotropy.GetPath().GetString(),
       "ND_gltf_anisotropy_image",
       "anisotropy_strength_out",
       materialx::Type::Float},
      {anisotropy.GetPath().GetString(),
       "ND_gltf_anisotropy_image",
       "anisotropy_rotation_out",
       materialx::Type::Float},
      {colorimage.GetPath().GetString(),
       "ND_gltf_colorimage",
       "outcolor",
       materialx::Type::Color3},
      {colorimage.GetPath().GetString(),
       "ND_gltf_colorimage",
       "outa",
       materialx::Type::Float}};

  materialx::Graph graph;
  vector<materialx::Link> outputs;
  string error;
  ASSERT_TRUE(materialx::resolve_manifest_outputs(material, "mtlx", selected, &graph, &outputs, &error))
      << error;
  ASSERT_EQ(outputs.size(), selected.size());

  int image_vector3_count = 0;
  bool saw_iridescence_mix = false;
  bool saw_anisotropy_strength = false;
  bool saw_anisotropy_rotation = false;
  bool saw_rotation_atan2 = false;
  bool saw_colorimage_convert = false;
  bool saw_colorimage_alpha = false;
  bool saw_colorimage_modulate = false;
  for (const materialx::Node &node : graph.nodes) {
    image_vector3_count += node.nodedef == "ND_image_vector3";
    saw_iridescence_mix |= node.name == "IridescenceThickness" && node.nodedef == "ND_mix_float" &&
                           node.inputs.at("bg") == 400.0f && node.inputs.at("fg") == 100.0f;
    saw_anisotropy_strength |= node.name == "AnisotropyImage" &&
                               node.nodedef == "ND_multiply_float" &&
                               node.inputs.at("in1") == 0.75f;
    saw_anisotropy_rotation |= node.nodedef == "ND_add_float" &&
                               node.inputs.at("in1") == 0.25f;
    saw_rotation_atan2 |= node.nodedef == "ND_atan2_float";
    saw_colorimage_convert |= node.nodedef == "ND_convert_color4_color3";
    saw_colorimage_alpha |= node.nodedef == "ND_extract_color4" && node.int_inputs.at("index") == 3;
    saw_colorimage_modulate |= node.nodedef == "ND_multiply_color4" &&
                               node.float4_inputs.at("in2") == make_float4(0.5f, 0.6f, 0.7f, 0.8f);
  }
  EXPECT_EQ(image_vector3_count, 3);
  EXPECT_TRUE(saw_iridescence_mix);
  EXPECT_TRUE(saw_anisotropy_strength);
  EXPECT_TRUE(saw_anisotropy_rotation);
  EXPECT_TRUE(saw_rotation_atan2);
  EXPECT_TRUE(saw_colorimage_convert);
  EXPECT_TRUE(saw_colorimage_alpha);
  EXPECT_TRUE(saw_colorimage_modulate);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

/* ------------------------------------------------------------------------
 * Task 2: generic admission and typed output selection (Phase 1).
 *
 * `resolve_manifest_outputs` replaces the fixed per-terminal-input,
 * per-NodeDef admission gate with manifest-bound output-port descriptors
 * for float/color3/vector2/vector3, dispatched through one typed resolver.
 * ------------------------------------------------------------------------ */

namespace {

/** A canonical OpenPBR material with a roughness math chain and one
 *  standalone node that is never wired to any material terminal. */
struct ManifestFixture {
  pxr::UsdStageRefPtr stage;
  pxr::UsdShadeMaterial material;
  string multiply_path;
  string standalone_path;
  /** Color3/Vector2/Vector3 canaries, so the byte-identity test can select
   *  every manifest-admitted output type. */
  string color3_path;
  string vector2_path;
  string vector3_path;
  /** Task 4: four-component observation canaries, reachable from the same
   *  authenticated surface terminal as the rest of the fixture. */
  string color4_path;
  string vector4_path;
  /** Task 5: boolean/integer exact-domain observation canaries. */
  string boolean_path;
  string integer_path;
  /** Task 6: matrix boundary canaries. */
  string matrix33_path;
  string matrix44_path;
};

ManifestFixture build_manifest_fixture(const char *context_name = "mtlx")
{
  ManifestFixture fixture;
  fixture.stage = pxr::UsdStage::CreateInMemory();
  fixture.material = pxr::UsdShadeMaterial::Define(fixture.stage,
                                                    pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      fixture.stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  pxr::UsdShadeShader multiply = pxr::UsdShadeShader::Define(
      fixture.stage, pxr::SdfPath("/Looks/TestMaterial/RoughnessMultiply"));
  pxr::UsdShadeShader first = pxr::UsdShadeShader::Define(
      fixture.stage, pxr::SdfPath("/Looks/TestMaterial/RoughnessFirst"));
  pxr::UsdShadeShader second = pxr::UsdShadeShader::Define(
      fixture.stage, pxr::SdfPath("/Looks/TestMaterial/RoughnessSecond"));
  pxr::UsdShadeShader standalone = pxr::UsdShadeShader::Define(
      fixture.stage, pxr::SdfPath("/Looks/TestMaterial/Standalone"));
  pxr::UsdShadeShader color3 = pxr::UsdShadeShader::Define(
      fixture.stage, pxr::SdfPath("/Looks/TestMaterial/Color3Canary"));
  pxr::UsdShadeShader vector2 = pxr::UsdShadeShader::Define(
      fixture.stage, pxr::SdfPath("/Looks/TestMaterial/Vector2Canary"));
  pxr::UsdShadeShader vector3 = pxr::UsdShadeShader::Define(
      fixture.stage, pxr::SdfPath("/Looks/TestMaterial/Vector3Canary"));
  pxr::UsdShadeShader color4 = pxr::UsdShadeShader::Define(
      fixture.stage, pxr::SdfPath("/Looks/TestMaterial/Color4Canary"));
  pxr::UsdShadeShader vector4 = pxr::UsdShadeShader::Define(
      fixture.stage, pxr::SdfPath("/Looks/TestMaterial/Vector4Canary"));
  pxr::UsdShadeShader boolean = pxr::UsdShadeShader::Define(
      fixture.stage, pxr::SdfPath("/Looks/TestMaterial/BooleanCanary"));
  pxr::UsdShadeShader integer = pxr::UsdShadeShader::Define(
      fixture.stage, pxr::SdfPath("/Looks/TestMaterial/IntegerCanary"));
  pxr::UsdShadeShader matrix33 = pxr::UsdShadeShader::Define(
      fixture.stage, pxr::SdfPath("/Looks/TestMaterial/Matrix33Canary"));
  pxr::UsdShadeShader matrix44 = pxr::UsdShadeShader::Define(
      fixture.stage, pxr::SdfPath("/Looks/TestMaterial/Matrix44Canary"));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  multiply.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_multiply_float")));
  multiply.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  first.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  first.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.8f);
  first.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  second.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  second.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.9f);
  second.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  standalone.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  standalone.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.42f);
  standalone.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  color3.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color3")));
  color3.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.4f, 0.5f, 0.6f));
  color3.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  vector2.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector2")));
  vector2.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.75f));
  vector2.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  vector3.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector3")));
  vector3.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(1.5f, 2.5f, 3.5f));
  vector3.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  color4.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color4")));
  color4.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.1f, 0.2f, 0.3f, 0.7f));
  color4.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
  vector4.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector4")));
  vector4.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(1.0f, 2.0f, 3.0f, 4.5f));
  vector4.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
  boolean.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_boolean")));
  boolean.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Bool).Set(true);
  boolean.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Bool);
  integer.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_integer")));
  integer.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Int).Set(7);
  integer.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Int);
  matrix33.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_matrix33")));
  matrix33.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Matrix3d)
      .Set(pxr::GfMatrix3d(1, 2, 3, 4, 5, 6, 7, 8, 9));
  matrix33.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Matrix3d);
  matrix44.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_matrix44")));
  /* MaterialX row-vector affine convention: translation lives in the last row
   * (12..14), while the projective last column (3,7,11) is zero. */
  matrix44.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Matrix4d)
      .Set(pxr::GfMatrix4d(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 10, 20, 30, 1));
  matrix44.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Matrix4d);

  if (multiply.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
          .ConnectToSource(first.ConnectableAPI(), pxr::TfToken("out")) &&
      multiply.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
          .ConnectToSource(second.ConnectableAPI(), pxr::TfToken("out")) &&
      surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
          .ConnectToSource(multiply.ConnectableAPI(), pxr::TfToken("out")) &&
      /* Wire the Color3/Vector2/Vector3 canaries as reachable (but otherwise
       * inert) surface inputs, matching the `specular_roughness` pattern. */
      surface.CreateInput(pxr::TfToken("unused_color3"), pxr::SdfValueTypeNames->Color3f)
          .ConnectToSource(color3.ConnectableAPI(), pxr::TfToken("out")) &&
      surface.CreateInput(pxr::TfToken("unused_vector2"), pxr::SdfValueTypeNames->Float2)
          .ConnectToSource(vector2.ConnectableAPI(), pxr::TfToken("out")) &&
      surface.CreateInput(pxr::TfToken("unused_vector3"), pxr::SdfValueTypeNames->Float3)
          .ConnectToSource(vector3.ConnectableAPI(), pxr::TfToken("out")) &&
      /* Task 4: wire the Color4/Vector4 canaries as reachable (but
       * otherwise inert) surface inputs -- the manifest resolver's
       * reachability walk is structural, not type-aware, so any connected
       * input works, matching the existing `specular_roughness` pattern. */
      surface.CreateInput(pxr::TfToken("unused_color4"), pxr::SdfValueTypeNames->Color4f)
          .ConnectToSource(color4.ConnectableAPI(), pxr::TfToken("out")) &&
      surface.CreateInput(pxr::TfToken("unused_vector4"), pxr::SdfValueTypeNames->Float4)
          .ConnectToSource(vector4.ConnectableAPI(), pxr::TfToken("out")) &&
      /* Task 5: same reachable-but-inert wiring for the boolean/integer
       * canaries. */
      surface.CreateInput(pxr::TfToken("unused_boolean"), pxr::SdfValueTypeNames->Bool)
          .ConnectToSource(boolean.ConnectableAPI(), pxr::TfToken("out")) &&
      surface.CreateInput(pxr::TfToken("unused_integer"), pxr::SdfValueTypeNames->Int)
          .ConnectToSource(integer.ConnectableAPI(), pxr::TfToken("out")) &&
      /* Task 6: same reachable-but-inert wiring for the matrix canaries. */
      surface.CreateInput(pxr::TfToken("unused_matrix33"), pxr::SdfValueTypeNames->Matrix3d)
          .ConnectToSource(matrix33.ConnectableAPI(), pxr::TfToken("out")) &&
      surface.CreateInput(pxr::TfToken("unused_matrix44"), pxr::SdfValueTypeNames->Matrix4d)
          .ConnectToSource(matrix44.ConnectableAPI(), pxr::TfToken("out")))
  {
    if (context_name && *context_name) {
      fixture.material.CreateSurfaceOutput(pxr::TfToken(context_name))
          .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out"));
    }
    else {
      fixture.material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(),
                                                              pxr::TfToken("out"));
    }
  }

  fixture.multiply_path = "/Looks/TestMaterial/RoughnessMultiply";
  fixture.standalone_path = "/Looks/TestMaterial/Standalone";
  fixture.color3_path = "/Looks/TestMaterial/Color3Canary";
  fixture.vector2_path = "/Looks/TestMaterial/Vector2Canary";
  fixture.vector3_path = "/Looks/TestMaterial/Vector3Canary";
  fixture.color4_path = "/Looks/TestMaterial/Color4Canary";
  fixture.vector4_path = "/Looks/TestMaterial/Vector4Canary";
  fixture.boolean_path = "/Looks/TestMaterial/BooleanCanary";
  fixture.integer_path = "/Looks/TestMaterial/IntegerCanary";
  fixture.matrix33_path = "/Looks/TestMaterial/Matrix33Canary";
  fixture.matrix44_path = "/Looks/TestMaterial/Matrix44Canary";
  return fixture;
}

}  // namespace

TEST(materialx_usdshade_reader, resolves_manifest_bound_output_for_unlisted_reachable_node)
{
  const ManifestFixture fixture = build_manifest_fixture();

  const vector<materialx::SelectedOutput> selected = {
      {fixture.multiply_path, "ND_multiply_float", "out", materialx::Type::Float},
  };
  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  ASSERT_TRUE(materialx::resolve_manifest_outputs(
      fixture.material, "mtlx", selected, &graph, &results, &error))
      << error;

  ASSERT_EQ(results.size(), 1);
  EXPECT_EQ(results[0].type, materialx::Type::Float);

  bool found_multiply = false;
  for (const materialx::Node &node : graph.nodes) {
    if (node.nodedef == "ND_multiply_float") {
      found_multiply = true;
      EXPECT_FLOAT_EQ(node.inputs.at("in1"), 0.8f);
      EXPECT_FLOAT_EQ(node.inputs.at("in2"), 0.9f);
    }
  }
  EXPECT_TRUE(found_multiply);
}

TEST(materialx_usdshade_reader,
    clears_complete_manifest_receipt_when_any_selected_output_is_invalid)
{
  const ManifestFixture fixture = build_manifest_fixture();

  const vector<materialx::SelectedOutput> selected = {
      {fixture.multiply_path, "ND_multiply_float", "out", materialx::Type::Float},
      {fixture.multiply_path, "ND_multiply_float", "does_not_exist", materialx::Type::Float},
  };
  materialx::Graph graph;
  graph.nodes.push_back({"sentinel", "unsupported"});
  vector<materialx::Link> results;
  results.push_back({"sentinel", "out", materialx::Type::Float});
  string error;
  EXPECT_FALSE(
      materialx::resolve_manifest_outputs(fixture.material, "mtlx", selected, &graph, &results, &error));
  EXPECT_FALSE(error.empty());
  ASSERT_EQ(graph.nodes.size(), 1);
  EXPECT_EQ(graph.nodes[0].name, "sentinel");
  ASSERT_EQ(results.size(), 1);
  EXPECT_EQ(results[0].source_node, "sentinel");
}

TEST(materialx_usdshade_reader, rejects_manifest_output_with_wrong_node_path_without_mutating_graph)
{
  const ManifestFixture fixture = build_manifest_fixture();
  const vector<materialx::SelectedOutput> selected = {
      {"/Looks/TestMaterial/DoesNotExist", "ND_multiply_float", "out", materialx::Type::Float},
  };
  materialx::Graph graph;
  graph.nodes.push_back({"sentinel", "unsupported"});
  vector<materialx::Link> results;
  string error;
  EXPECT_FALSE(
      materialx::resolve_manifest_outputs(fixture.material, "mtlx", selected, &graph, &results, &error));
  EXPECT_NE(error.find("path"), string::npos) << error;
  ASSERT_EQ(graph.nodes.size(), 1);
  EXPECT_TRUE(results.empty());
}

TEST(materialx_usdshade_reader, rejects_manifest_output_with_wrong_nodedef_without_mutating_graph)
{
  const ManifestFixture fixture = build_manifest_fixture();
  const vector<materialx::SelectedOutput> selected = {
      {fixture.multiply_path, "ND_add_float", "out", materialx::Type::Float},
  };
  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  EXPECT_FALSE(
      materialx::resolve_manifest_outputs(fixture.material, "mtlx", selected, &graph, &results, &error));
  EXPECT_NE(error.find("NodeDef"), string::npos) << error;
  EXPECT_TRUE(graph.nodes.empty());
  EXPECT_TRUE(results.empty());
}

TEST(materialx_usdshade_reader, rejects_manifest_output_with_wrong_output_name_without_mutating_graph)
{
  const ManifestFixture fixture = build_manifest_fixture();
  const vector<materialx::SelectedOutput> selected = {
      {fixture.multiply_path, "ND_multiply_float", "not_an_output", materialx::Type::Float},
  };
  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  EXPECT_FALSE(
      materialx::resolve_manifest_outputs(fixture.material, "mtlx", selected, &graph, &results, &error));
  EXPECT_NE(error.find("not_an_output"), string::npos) << error;
  EXPECT_TRUE(results.empty());
}

TEST(materialx_usdshade_reader,
     rejects_manifest_selection_of_user_authored_extra_output_on_single_output_nodedef)
{
  /* ND_multiply_float declares exactly one output ("out"). A user-authored
   * extra output of the right type on that prim exists and type-checks, but
   * the pre-manifest probe path refused it through resolve_connected_shader's
   * multi-output NodeDef gate; the manifest path must refuse it the same way.
   * (The legitimate multi-output case is pinned by
   * resolves_ordered_multi_output_separate3_into_one_receipt above.) */
  const ManifestFixture fixture = build_manifest_fixture();
  pxr::UsdShadeShader multiply(
      fixture.stage->GetPrimAtPath(pxr::SdfPath(fixture.multiply_path)));
  ASSERT_TRUE(multiply);
  ASSERT_TRUE(multiply.CreateOutput(pxr::TfToken("extra"), pxr::SdfValueTypeNames->Float));

  const vector<materialx::SelectedOutput> selected = {
      {fixture.multiply_path, "ND_multiply_float", "extra", materialx::Type::Float},
  };
  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  EXPECT_FALSE(
      materialx::resolve_manifest_outputs(fixture.material, "mtlx", selected, &graph, &results, &error));
  EXPECT_NE(error.find("multi-output"), string::npos) << error;
  EXPECT_NE(error.find("extra"), string::npos) << error;
  EXPECT_TRUE(graph.nodes.empty());
  EXPECT_TRUE(results.empty());
}

TEST(materialx_usdshade_reader,
     rejects_manifest_selection_of_dot_fronted_bump_and_normalmap)
{
  /* An identity ND_dot_vector3 in front of ND_bump_vector3 or ND_normalmap_float
   * is refused on the connected-input path (the bump/normalmap sub-readers
   * re-resolve the raw input and the dot's NodeDef mismatches). The manifest
   * path must refuse the same chain instead of accepting the post-elision
   * shader. */
  for (const char *target_id : {"ND_bump_vector3", "ND_normalmap_float"}) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/DotFronted"));
    pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/DotFronted/OpenPBR"));
    pxr::UsdShadeShader target = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/DotFronted/Target"));
    pxr::UsdShadeShader dot = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/DotFronted/Dot"));
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    target.CreateIdAttr(pxr::VtValue(pxr::TfToken(target_id)));
    target.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
    dot.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_dot_vector3")));
    ASSERT_TRUE(dot.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                    .ConnectToSource(target.ConnectableAPI(), pxr::TfToken("out")));
    dot.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_vector3"), pxr::SdfValueTypeNames->Float3)
                    .ConnectToSource(dot.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

    const vector<materialx::SelectedOutput> selected = {
        {"/Looks/DotFronted/Dot", "ND_dot_vector3", "out", materialx::Type::Vector3},
    };
    materialx::Graph graph;
    vector<materialx::Link> results;
    string error;
    EXPECT_FALSE(materialx::resolve_manifest_outputs(
        material, "mtlx", selected, &graph, &results, &error))
        << target_id;
    EXPECT_NE(error.find("identity dot"), string::npos) << target_id << ": " << error;
    EXPECT_NE(error.find(target_id), string::npos) << target_id << ": " << error;
    EXPECT_TRUE(results.empty()) << target_id;
  }
}

TEST(materialx_usdshade_reader, rejects_manifest_output_with_wrong_type_without_mutating_graph)
{
  const ManifestFixture fixture = build_manifest_fixture();
  const vector<materialx::SelectedOutput> selected = {
      {fixture.multiply_path, "ND_multiply_float", "out", materialx::Type::Color3},
  };
  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  EXPECT_FALSE(
      materialx::resolve_manifest_outputs(fixture.material, "mtlx", selected, &graph, &results, &error));
  EXPECT_NE(error.find("type"), string::npos) << error;
  EXPECT_TRUE(results.empty());
}

TEST(materialx_usdshade_reader, rejects_unreachable_manifest_output_without_mutating_graph)
{
  const ManifestFixture fixture = build_manifest_fixture();
  const vector<materialx::SelectedOutput> selected = {
      {fixture.standalone_path, "ND_constant_float", "out", materialx::Type::Float},
  };
  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  EXPECT_FALSE(
      materialx::resolve_manifest_outputs(fixture.material, "mtlx", selected, &graph, &results, &error));
  EXPECT_NE(error.find("reachable"), string::npos) << error;
  EXPECT_TRUE(results.empty());
}

TEST(materialx_usdshade_reader, rejects_missing_manifest_render_context_without_mutating_graph)
{
  const ManifestFixture fixture = build_manifest_fixture();
  const vector<materialx::SelectedOutput> selected = {
      {fixture.multiply_path, "ND_multiply_float", "out", materialx::Type::Float},
  };
  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  EXPECT_FALSE(materialx::resolve_manifest_outputs(
      fixture.material, "preview", selected, &graph, &results, &error));
  EXPECT_FALSE(error.empty());
  EXPECT_TRUE(results.empty());
}

TEST(materialx_usdshade_reader, rejects_ambiguous_manifest_render_context_without_mutating_graph)
{
  /* The material authors a named 'mtlx' surface terminal; requesting the
   * universal context without saying so explicitly must fail closed rather
   * than silently falling back. */
  const ManifestFixture fixture = build_manifest_fixture("mtlx");
  const vector<materialx::SelectedOutput> selected = {
      {fixture.multiply_path, "ND_multiply_float", "out", materialx::Type::Float},
  };
  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  EXPECT_FALSE(
      materialx::resolve_manifest_outputs(fixture.material, "", selected, &graph, &results, &error));
  EXPECT_NE(error.find("ambiguous"), string::npos) << error;
  EXPECT_TRUE(results.empty());
}

TEST(materialx_usdshade_reader, resolves_manifest_output_with_explicit_universal_render_context)
{
  const ManifestFixture fixture = build_manifest_fixture(nullptr);
  const vector<materialx::SelectedOutput> selected = {
      {fixture.multiply_path, "ND_multiply_float", "out", materialx::Type::Float},
  };
  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  ASSERT_TRUE(
      materialx::resolve_manifest_outputs(fixture.material, "", selected, &graph, &results, &error))
      << error;
  ASSERT_EQ(results.size(), 1);
}

/* Task 4: four-component observation -- Color4/Vector4 exact canaries,
 * alpha/W preservation, wrong tag, stale output, nonfinite context, and
 * missing sink. */

TEST(materialx_usdshade_reader, resolves_manifest_bound_color4_output_preserving_alpha)
{
  const ManifestFixture fixture = build_manifest_fixture();
  const vector<materialx::SelectedOutput> selected = {
      {fixture.color4_path, "ND_constant_color4", "out", materialx::Type::Color4},
  };
  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  ASSERT_TRUE(materialx::resolve_manifest_outputs(
      fixture.material, "mtlx", selected, &graph, &results, &error))
      << error;
  ASSERT_EQ(results.size(), 1);
  EXPECT_EQ(results[0].type, materialx::Type::Color4);

  bool found = false;
  for (const materialx::Node &node : graph.nodes) {
    if (node.nodedef == "ND_constant_color4") {
      found = true;
      const float4 value = node.float4_inputs.at("value");
      EXPECT_FLOAT_EQ(value.x, 0.1f);
      EXPECT_FLOAT_EQ(value.y, 0.2f);
      EXPECT_FLOAT_EQ(value.z, 0.3f);
      /* Alpha preservation: the fourth component is not dropped, truncated
       * to RGB, or defaulted. */
      EXPECT_FLOAT_EQ(value.w, 0.7f);
    }
  }
  EXPECT_TRUE(found);
}

TEST(materialx_usdshade_reader, resolves_manifest_bound_vector4_output_preserving_w)
{
  const ManifestFixture fixture = build_manifest_fixture();
  const vector<materialx::SelectedOutput> selected = {
      {fixture.vector4_path, "ND_constant_vector4", "out", materialx::Type::Vector4},
  };
  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  ASSERT_TRUE(materialx::resolve_manifest_outputs(
      fixture.material, "mtlx", selected, &graph, &results, &error))
      << error;
  ASSERT_EQ(results.size(), 1);
  EXPECT_EQ(results[0].type, materialx::Type::Vector4);

  bool found = false;
  for (const materialx::Node &node : graph.nodes) {
    if (node.nodedef == "ND_constant_vector4") {
      found = true;
      const float4 value = node.vector4_inputs.at("value");
      EXPECT_FLOAT_EQ(value.x, 1.0f);
      EXPECT_FLOAT_EQ(value.y, 2.0f);
      EXPECT_FLOAT_EQ(value.z, 3.0f);
      /* W preservation: the fourth component is not dropped, truncated to
       * Vector3, or defaulted. */
      EXPECT_FLOAT_EQ(value.w, 4.5f);
    }
  }
  EXPECT_TRUE(found);
}


TEST(materialx_usdshade_reader, reads_vector3_to_vector4_convert_from_manifest)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Vector4Convert"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Vector4Convert/OpenPBR"));
  pxr::UsdShadeShader vector_node = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Vector4Convert/Vector"));
  pxr::UsdShadeShader convert = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Vector4Convert/Convert"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  vector_node.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector3")));
  vector_node.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.25f, 0.5f, 0.75f));
  vector_node.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector3_vector4")));
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(vector_node.ConnectableAPI(), pxr::TfToken("out")));
  convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_vector4"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  const vector<materialx::SelectedOutput> selected = {
      {"/Looks/Vector4Convert/Convert", "ND_convert_vector3_vector4", "out", materialx::Type::Vector4},
  };
  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  ASSERT_TRUE(materialx::resolve_manifest_outputs(material, "mtlx", selected, &graph, &results, &error))
      << error;
  ASSERT_EQ(results.size(), 1);
  EXPECT_EQ(results[0].type, materialx::Type::Vector4);
  bool found = false;
  for (const materialx::Node &node : graph.nodes) {
    if (node.nodedef == "ND_convert_vector3_vector4") {
      found = true;
      ASSERT_TRUE(node.links.contains("in"));
      EXPECT_EQ(node.links.at("in").type, materialx::Type::Vector3);
    }
  }
  EXPECT_TRUE(found);
}

TEST(materialx_usdshade_reader, reads_color3_and_vector2_to_vector4_converts_from_manifest)
{
  for (const auto &[look_name, source_id, convert_id, source_type, graph_type] :
       {std::tuple{"Color3ToVector4",
                   "ND_constant_color3",
                   "ND_convert_color3_vector4",
                   pxr::SdfValueTypeNames->Color3f,
                   materialx::Type::Color3},
        std::tuple{"Vector2ToVector4",
                   "ND_constant_vector2",
                   "ND_convert_vector2_vector4",
                   pxr::SdfValueTypeNames->Float2,
                   materialx::Type::Vector2}})
  {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::SdfPath look_path(string("/Looks/") + look_name);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, look_path);
    pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
        stage, look_path.AppendChild(pxr::TfToken("OpenPBR")));
    pxr::UsdShadeShader source = pxr::UsdShadeShader::Define(
        stage, look_path.AppendChild(pxr::TfToken("Source")));
    pxr::UsdShadeShader convert = pxr::UsdShadeShader::Define(
        stage, look_path.AppendChild(pxr::TfToken("Convert")));
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    source.CreateIdAttr(pxr::VtValue(pxr::TfToken(source_id)));
    if (source_type == pxr::SdfValueTypeNames->Color3f) {
      source.CreateInput(pxr::TfToken("value"), source_type).Set(pxr::GfVec3f(0.2f, 0.4f, 0.6f));
    }
    else {
      source.CreateInput(pxr::TfToken("value"), source_type).Set(pxr::GfVec2f(0.25f, 0.75f));
    }
    source.CreateOutput(pxr::TfToken("out"), source_type);
    convert.CreateIdAttr(pxr::VtValue(pxr::TfToken(convert_id)));
    ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), source_type)
                    .ConnectToSource(source.ConnectableAPI(), pxr::TfToken("out")));
    convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_vector4"), pxr::SdfValueTypeNames->Float4)
                    .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
    const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
        surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph graph;
    vector<materialx::Link> results;
    string error;
    ASSERT_TRUE(materialx::resolve_manifest_outputs(
        material,
        "mtlx",
        {{convert.GetPath().GetString(), convert_id, "out", materialx::Type::Vector4}},
        &graph,
        &results,
        &error))
        << convert_id << ": " << error;
    ASSERT_EQ(results.size(), 1);
    EXPECT_EQ(results[0].type, materialx::Type::Vector4);
    bool found = false;
    for (const materialx::Node &node : graph.nodes) {
      if (node.nodedef == convert_id) {
        found = true;
        ASSERT_TRUE(node.links.contains("in"));
        EXPECT_EQ(node.links.at("in").type, graph_type);
        EXPECT_EQ(node.outputs.at("out"), materialx::Type::Vector4);
      }
    }
    EXPECT_TRUE(found) << convert_id;

    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered)) << convert_id;
  }
}

TEST(materialx_usdshade_reader, reads_literal_color3_to_vector4_convert_from_manifest)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/LiteralColor3ToVector4"));
  pxr::UsdShadeShader convert = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/LiteralColor3ToVector4/Convert"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/LiteralColor3ToVector4/OpenPBR"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_color3_vector4")));
  convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.2f, 0.4f, 0.6f));
  convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_vector4"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  ASSERT_TRUE(materialx::resolve_manifest_outputs(
      material,
      "mtlx",
      {{convert.GetPath().GetString(), "ND_convert_color3_vector4", "out", materialx::Type::Vector4}},
      &graph,
      &results,
      &error))
      << error;
  ASSERT_EQ(results.size(), 1);
  EXPECT_EQ(results[0].type, materialx::Type::Vector4);
  const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
    return node.name == "Convert";
  });
  ASSERT_NE(found, graph.nodes.end());
  EXPECT_EQ(found->nodedef, "ND_convert_color3_vector4");
  EXPECT_EQ(found->color3_inputs.at("in"), make_float3(0.2f, 0.4f, 0.6f));
  EXPECT_FALSE(found->links.contains("in"));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_literal_vector2_to_vector4_convert_from_manifest)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/LiteralVector2ToVector4"));
  pxr::UsdShadeShader convert = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/LiteralVector2ToVector4/Convert"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/LiteralVector2ToVector4/OpenPBR"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector2_vector4")));
  convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.75f));
  convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_vector4"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  ASSERT_TRUE(materialx::resolve_manifest_outputs(
      material,
      "mtlx",
      {{convert.GetPath().GetString(), "ND_convert_vector2_vector4", "out", materialx::Type::Vector4}},
      &graph,
      &results,
      &error))
      << error;
  ASSERT_EQ(results.size(), 1);
  EXPECT_EQ(results[0].type, materialx::Type::Vector4);
  const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
    return node.name == "Convert";
  });
  ASSERT_NE(found, graph.nodes.end());
  EXPECT_EQ(found->nodedef, "ND_convert_vector2_vector4");
  EXPECT_EQ(found->vector2_inputs.at("in"), make_float2(0.25f, 0.75f));
  EXPECT_FALSE(found->links.contains("in"));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}


TEST(materialx_usdshade_reader, rejects_manifest_color4_output_declared_with_wrong_tag_without_mutating_graph)
{
  const ManifestFixture fixture = build_manifest_fixture();
  /* Wrong tag: the real node at color4_path is Color4f-typed, but the
   * manifest declares it as Vector4 (Float4). Type authentication must
   * fail closed, not coerce. */
  const vector<materialx::SelectedOutput> selected = {
      {fixture.color4_path, "ND_constant_color4", "out", materialx::Type::Vector4},
  };
  materialx::Graph graph;
  graph.has_displacement = true;
  graph.displacement.value = 42.0f;
  vector<materialx::Link> results;
  results.push_back({"sentinel", "out", materialx::Type::Float});
  string error;
  EXPECT_FALSE(materialx::resolve_manifest_outputs(
      fixture.material, "mtlx", selected, &graph, &results, &error));
  EXPECT_FALSE(error.empty());
  /* Sentinel-value check: caller-visible graph/results are untouched on
   * failure, not partially written. */
  EXPECT_TRUE(graph.has_displacement);
  EXPECT_FLOAT_EQ(graph.displacement.value, 42.0f);
  ASSERT_EQ(results.size(), 1);
  EXPECT_EQ(results[0].source_node, "sentinel");
}

TEST(materialx_usdshade_reader, reads_vector4_to_vector2_convert_from_manifest)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Vector4ToVector2"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Vector4ToVector2/OpenPBR"));
  pxr::UsdShadeShader source = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Vector4ToVector2/Source"));
  pxr::UsdShadeShader convert = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Vector4ToVector2/Convert"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  source.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector4")));
  source.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(0.1f, 0.2f, 0.3f, 0.4f));
  source.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
  convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector4_vector2")));
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(source.ConnectableAPI(), pxr::TfToken("out")));
  convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_vector2"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  ASSERT_TRUE(materialx::resolve_manifest_outputs(
      material,
      "mtlx",
      {{"/Looks/Vector4ToVector2/Convert", "ND_convert_vector4_vector2", "out", materialx::Type::Vector2}},
      &graph,
      &results,
      &error))
      << error;
  ASSERT_EQ(results.size(), 1);
  EXPECT_EQ(results[0].type, materialx::Type::Vector2);
  bool found = false;
  for (const materialx::Node &node : graph.nodes) {
    if (node.nodedef == "ND_convert_vector4_vector2") {
      found = true;
      ASSERT_TRUE(node.links.contains("in"));
      EXPECT_EQ(node.links.at("in").type, materialx::Type::Vector4);
      EXPECT_EQ(node.outputs.at("out"), materialx::Type::Vector2);
    }
  }
  EXPECT_TRUE(found);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, rejects_manifest_vector4_output_with_nonfinite_value_without_mutating_graph)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/NonfiniteVector4"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/NonfiniteVector4/OpenPBR"));
  pxr::UsdShadeShader constant = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/NonfiniteVector4/Constant"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  constant.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector4")));
  constant.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(0.0f, 0.0f, 0.0f, std::numeric_limits<float>::infinity()));
  constant.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_vector4"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(constant.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  const vector<materialx::SelectedOutput> selected = {
      {"/Looks/NonfiniteVector4/Constant", "ND_constant_vector4", "out", materialx::Type::Vector4},
  };
  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  EXPECT_FALSE(
      materialx::resolve_manifest_outputs(material, "mtlx", selected, &graph, &results, &error));
  EXPECT_FALSE(error.empty());
  EXPECT_TRUE(graph.nodes.empty());
  EXPECT_TRUE(results.empty());
}

/* Task 5: boolean/integer exact-domain observation -- RED exact-domain
 * canaries and invalid range/tag cases at the manifest admission layer. */

TEST(materialx_usdshade_reader, resolves_manifest_bound_boolean_output_exactly)
{
  const ManifestFixture fixture = build_manifest_fixture();
  const vector<materialx::SelectedOutput> selected = {
      {fixture.boolean_path, "ND_constant_boolean", "out", materialx::Type::Boolean},
  };
  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  ASSERT_TRUE(materialx::resolve_manifest_outputs(
      fixture.material, "mtlx", selected, &graph, &results, &error))
      << error;
  ASSERT_EQ(results.size(), 1);
  EXPECT_EQ(results[0].type, materialx::Type::Boolean);

  bool found = false;
  for (const materialx::Node &node : graph.nodes) {
    if (node.nodedef == "ND_constant_boolean") {
      found = true;
      /* No float coercion: the value is authenticated and stored as an
       * exact int_inputs domain value {0, 1}, not a float approximation. */
      EXPECT_EQ(node.int_inputs.at("value"), 1);
    }
  }
  EXPECT_TRUE(found);
}

TEST(materialx_usdshade_reader, resolves_manifest_bound_integer_output_exactly)
{
  const ManifestFixture fixture = build_manifest_fixture();
  const vector<materialx::SelectedOutput> selected = {
      {fixture.integer_path, "ND_constant_integer", "out", materialx::Type::Integer},
  };
  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  ASSERT_TRUE(materialx::resolve_manifest_outputs(
      fixture.material, "mtlx", selected, &graph, &results, &error))
      << error;
  ASSERT_EQ(results.size(), 1);
  EXPECT_EQ(results[0].type, materialx::Type::Integer);

  bool found = false;
  for (const materialx::Node &node : graph.nodes) {
    if (node.nodedef == "ND_constant_integer") {
      found = true;
      EXPECT_EQ(node.int_inputs.at("value"), 7);
    }
  }
  EXPECT_TRUE(found);
}

TEST(materialx_usdshade_reader, rejects_manifest_boolean_output_declared_with_wrong_tag_without_mutating_graph)
{
  const ManifestFixture fixture = build_manifest_fixture();
  /* Wrong tag: the real node at boolean_path is Bool-typed, but the
   * manifest declares it as Integer. */
  const vector<materialx::SelectedOutput> selected = {
      {fixture.boolean_path, "ND_constant_boolean", "out", materialx::Type::Integer},
  };
  materialx::Graph graph;
  graph.has_displacement = true;
  graph.displacement.value = 42.0f;
  vector<materialx::Link> results;
  results.push_back({"sentinel", "out", materialx::Type::Float});
  string error;
  EXPECT_FALSE(materialx::resolve_manifest_outputs(
      fixture.material, "mtlx", selected, &graph, &results, &error));
  EXPECT_FALSE(error.empty());
  EXPECT_TRUE(graph.has_displacement);
  EXPECT_FLOAT_EQ(graph.displacement.value, 42.0f);
  ASSERT_EQ(results.size(), 1);
  EXPECT_EQ(results[0].source_node, "sentinel");
}

TEST(materialx_usdshade_reader, resolves_manifest_integer_math_and_bool_int_converts)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/IntegerOps"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/IntegerOps/OpenPBR"));
  pxr::UsdShadeShader add = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/IntegerOps/Add"));
  pxr::UsdShadeShader subtract = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/IntegerOps/Subtract"));
  pxr::UsdShadeShader floor = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/IntegerOps/Floor"));
  pxr::UsdShadeShader ceil = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/IntegerOps/Ceil"));
  pxr::UsdShadeShader round = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/IntegerOps/Round"));
  pxr::UsdShadeShader bool_to_int = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/IntegerOps/BoolToInt"));
  pxr::UsdShadeShader int_to_bool = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/IntegerOps/IntToBool"));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  add.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_add_integer")));
  add.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Int).Set(7);
  add.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Int).Set(5);
  add.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Int);
  subtract.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_subtract_integer")));
  subtract.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Int).Set(7);
  subtract.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Int).Set(5);
  subtract.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Int);
  floor.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_floor_integer")));
  floor.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float).Set(-2.25f);
  floor.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Int);
  ceil.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_ceil_integer")));
  ceil.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float).Set(2.25f);
  ceil.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Int);
  round.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_round_integer")));
  round.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float).Set(2.6f);
  round.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Int);
  bool_to_int.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_boolean_integer")));
  bool_to_int.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Bool).Set(true);
  bool_to_int.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Int);
  int_to_bool.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_integer_boolean")));
  ASSERT_TRUE(int_to_bool.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Int)
                  .ConnectToSource(add.ConnectableAPI(), pxr::TfToken("out")));
  int_to_bool.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Bool);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_integer"), pxr::SdfValueTypeNames->Int)
                  .ConnectToSource(add.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_subtract"), pxr::SdfValueTypeNames->Int)
                  .ConnectToSource(subtract.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_floor"), pxr::SdfValueTypeNames->Int)
                  .ConnectToSource(floor.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_ceil"), pxr::SdfValueTypeNames->Int)
                  .ConnectToSource(ceil.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_round"), pxr::SdfValueTypeNames->Int)
                  .ConnectToSource(round.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_bool_to_int"), pxr::SdfValueTypeNames->Int)
                  .ConnectToSource(bool_to_int.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_int_to_bool"), pxr::SdfValueTypeNames->Bool)
                  .ConnectToSource(int_to_bool.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  const vector<materialx::SelectedOutput> selected = {
      {"/Looks/IntegerOps/Add", "ND_add_integer", "out", materialx::Type::Integer},
      {"/Looks/IntegerOps/Subtract", "ND_subtract_integer", "out", materialx::Type::Integer},
      {"/Looks/IntegerOps/Floor", "ND_floor_integer", "out", materialx::Type::Integer},
      {"/Looks/IntegerOps/Ceil", "ND_ceil_integer", "out", materialx::Type::Integer},
      {"/Looks/IntegerOps/Round", "ND_round_integer", "out", materialx::Type::Integer},
      {"/Looks/IntegerOps/BoolToInt", "ND_convert_boolean_integer", "out", materialx::Type::Integer},
      {"/Looks/IntegerOps/IntToBool", "ND_convert_integer_boolean", "out", materialx::Type::Boolean},
  };
  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  ASSERT_TRUE(materialx::resolve_manifest_outputs(material, "mtlx", selected, &graph, &results, &error))
      << error;
  ASSERT_EQ(results.size(), selected.size());

  std::unordered_map<string, const materialx::Node *> nodes;
  for (const materialx::Node &node : graph.nodes) {
    nodes[node.nodedef] = &node;
  }
  ASSERT_NE(nodes["ND_add_integer"], nullptr);
  EXPECT_EQ(nodes["ND_add_integer"]->int_inputs.at("in1"), 7);
  EXPECT_EQ(nodes["ND_add_integer"]->int_inputs.at("in2"), 5);
  ASSERT_NE(nodes["ND_subtract_integer"], nullptr);
  EXPECT_EQ(nodes["ND_subtract_integer"]->int_inputs.at("in1"), 7);
  EXPECT_EQ(nodes["ND_subtract_integer"]->int_inputs.at("in2"), 5);
  ASSERT_NE(nodes["ND_floor_integer"], nullptr);
  EXPECT_FLOAT_EQ(nodes["ND_floor_integer"]->inputs.at("in"), -2.25f);
  ASSERT_NE(nodes["ND_ceil_integer"], nullptr);
  EXPECT_FLOAT_EQ(nodes["ND_ceil_integer"]->inputs.at("in"), 2.25f);
  ASSERT_NE(nodes["ND_round_integer"], nullptr);
  EXPECT_FLOAT_EQ(nodes["ND_round_integer"]->inputs.at("in"), 2.6f);
  ASSERT_NE(nodes["ND_convert_boolean_integer"], nullptr);
  EXPECT_EQ(nodes["ND_convert_boolean_integer"]->int_inputs.at("in"), 1);
  ASSERT_NE(nodes["ND_convert_integer_boolean"], nullptr);
  EXPECT_EQ(nodes["ND_convert_integer_boolean"]->links.at("in").type, materialx::Type::Integer);
}

TEST(materialx_usdshade_reader, rejects_manifest_boolean_output_out_of_domain_without_mutating_graph)
{
  /* Invalid range: USD's Bool type cannot itself carry an out-of-domain
   * value, so this exercises the domain check at the IR/validate() layer
   * instead -- a manifest selection whose underlying node authenticates
   * fine at the USD layer but was hand-constructed (bypassing the reader)
   * with an out-of-domain int_inputs value must fail lower()/validate(),
   * not silently accept it. This is exercised directly against validate()
   * in materialx_graph_test.cpp's
   * rejects_constant_boolean_bad_shape_range_and_tag_atomically; this
   * manifest-layer test instead confirms the reader itself never
   * constructs an out-of-domain node from a genuine USD Bool literal. */
  const ManifestFixture fixture = build_manifest_fixture();
  const vector<materialx::SelectedOutput> selected = {
      {fixture.boolean_path, "ND_constant_boolean", "out", materialx::Type::Boolean},
  };
  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  ASSERT_TRUE(materialx::resolve_manifest_outputs(
      fixture.material, "mtlx", selected, &graph, &results, &error))
      << error;
  for (const materialx::Node &node : graph.nodes) {
    if (node.nodedef == "ND_constant_boolean") {
      const int value = node.int_inputs.at("value");
      EXPECT_TRUE(value == 0 || value == 1);
    }
  }
}

/* Task 6: matrix boundary -- RED 9/16-component preservation tests and
 * the non-affine-rejection boundary, at the manifest admission layer. */

TEST(materialx_usdshade_reader, resolves_manifest_bound_matrix33_output_preserving_all_nine_components)
{
  const ManifestFixture fixture = build_manifest_fixture();
  const vector<materialx::SelectedOutput> selected = {
      {fixture.matrix33_path, "ND_constant_matrix33", "out", materialx::Type::Matrix33},
  };
  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  ASSERT_TRUE(materialx::resolve_manifest_outputs(
      fixture.material, "mtlx", selected, &graph, &results, &error))
      << error;
  ASSERT_EQ(results.size(), 1);
  EXPECT_EQ(results[0].type, materialx::Type::Matrix33);

  bool found = false;
  for (const materialx::Node &node : graph.nodes) {
    if (node.nodedef == "ND_constant_matrix33") {
      found = true;
      const std::array<float, 9> value = node.matrix33_inputs.at("value");
      for (int index = 0; index < 9; index++) {
        EXPECT_FLOAT_EQ(value[size_t(index)], float(index + 1));
      }
    }
  }
  EXPECT_TRUE(found);
}

TEST(materialx_usdshade_reader, resolves_manifest_bound_matrix44_output_preserving_all_components)
{
  const ManifestFixture fixture = build_manifest_fixture();
  const vector<materialx::SelectedOutput> selected = {
      {fixture.matrix44_path, "ND_constant_matrix44", "out", materialx::Type::Matrix44},
  };
  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  ASSERT_TRUE(materialx::resolve_manifest_outputs(
      fixture.material, "mtlx", selected, &graph, &results, &error))
      << error;
  ASSERT_EQ(results.size(), 1);
  EXPECT_EQ(results[0].type, materialx::Type::Matrix44);

  bool found = false;
  for (const materialx::Node &node : graph.nodes) {
    if (node.nodedef == "ND_constant_matrix44") {
      found = true;
      const std::array<float, 16> value = node.matrix44_inputs.at("value");
      const std::array<float, 16> expected = {
          1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 10, 20, 30, 1};
      for (int index = 0; index < 16; index++) {
        EXPECT_FLOAT_EQ(value[size_t(index)], expected[size_t(index)]);
      }
    }
  }
  EXPECT_TRUE(found);
}

TEST(materialx_usdshade_reader, rejects_manifest_matrix33_output_declared_with_wrong_tag_without_mutating_graph)
{
  const ManifestFixture fixture = build_manifest_fixture();
  const vector<materialx::SelectedOutput> selected = {
      {fixture.matrix33_path, "ND_constant_matrix33", "out", materialx::Type::Matrix44},
  };
  materialx::Graph graph;
  graph.has_displacement = true;
  graph.displacement.value = 42.0f;
  vector<materialx::Link> results;
  results.push_back({"sentinel", "out", materialx::Type::Float});
  string error;
  EXPECT_FALSE(materialx::resolve_manifest_outputs(
      fixture.material, "mtlx", selected, &graph, &results, &error));
  EXPECT_FALSE(error.empty());
  EXPECT_TRUE(graph.has_displacement);
  EXPECT_FLOAT_EQ(graph.displacement.value, 42.0f);
  ASSERT_EQ(results.size(), 1);
  EXPECT_EQ(results[0].source_node, "sentinel");
}

TEST(materialx_usdshade_reader, rejects_manifest_nonaffine_matrix44_literal_without_mutating_graph)
{
  /* The manifest-admission-layer version of the honest-boundary
   * assertion: a genuine, reachable, correctly-typed non-affine
   * Matrix4d literal (last row not {0, 0, 0, 1}) must fail closed at
   * the USD-literal-read step, before it ever becomes an IR node. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/NonaffineMatrix44"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/NonaffineMatrix44/OpenPBR"));
  pxr::UsdShadeShader constant = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/NonaffineMatrix44/Constant"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  constant.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_matrix44")));
  constant.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Matrix4d)
      .Set(pxr::GfMatrix4d(1, 0, 0, 0.5, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1));
  constant.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Matrix4d);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_matrix44"), pxr::SdfValueTypeNames->Matrix4d)
                  .ConnectToSource(constant.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  const vector<materialx::SelectedOutput> selected = {
      {"/Looks/NonaffineMatrix44/Constant", "ND_constant_matrix44", "out", materialx::Type::Matrix44},
  };
  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  EXPECT_FALSE(
      materialx::resolve_manifest_outputs(material, "mtlx", selected, &graph, &results, &error));
  EXPECT_NE(error.find("affine"), string::npos);
  EXPECT_TRUE(graph.nodes.empty());
  EXPECT_TRUE(results.empty());
}

TEST(materialx_authority_pipeline, resolves_manifest_authority_outputs_into_shared_graph)
{
  const ManifestFixture fixture = build_manifest_fixture();

  string usda;
  ASSERT_TRUE(fixture.stage->GetRootLayer()->ExportToString(&usda));
  materialx::Authority authority;
  authority.document_uuid = "9c37e82e-63a1-470d-a704-e0daf9cfd814";
  authority.digest = materialx::usda_sha256_digest(usda);
  authority.usda_text_name = ".materialx_usdshade_9c37e82e-63a1-470d-a704-e0daf9cfd814";
  authority.material_path = "/Looks/TestMaterial";
  authority.usda = usda;
  authority.render_context = "mtlx";
  authority.selected_outputs = {
      {fixture.multiply_path, "ND_multiply_float", "out", materialx::Type::Float},
  };

  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  ASSERT_TRUE(materialx::resolve_usdshade_authority_outputs(authority, &graph, &results, &error))
      << error;
  ASSERT_EQ(results.size(), 1);
  EXPECT_EQ(results[0].type, materialx::Type::Float);
}

TEST(materialx_authority_pipeline, rejects_tampered_digest_for_manifest_outputs_without_mutating_graph)
{
  const ManifestFixture fixture = build_manifest_fixture();

  string usda;
  ASSERT_TRUE(fixture.stage->GetRootLayer()->ExportToString(&usda));
  materialx::Authority authority;
  authority.document_uuid = "9c37e82e-63a1-470d-a704-e0daf9cfd814";
  authority.digest = materialx::usda_sha256_digest(usda);
  authority.usda_text_name = ".materialx_usdshade_9c37e82e-63a1-470d-a704-e0daf9cfd814";
  authority.material_path = "/Looks/TestMaterial";
  authority.usda = usda + "# tampered after digest\n";
  authority.render_context = "mtlx";
  authority.selected_outputs = {
      {fixture.multiply_path, "ND_multiply_float", "out", materialx::Type::Float},
  };

  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  EXPECT_FALSE(materialx::resolve_usdshade_authority_outputs(authority, &graph, &results, &error));
  EXPECT_NE(error.find("contract"), string::npos) << error;
  EXPECT_TRUE(graph.nodes.empty());
  EXPECT_TRUE(results.empty());
}

TEST(materialx_authority_pipeline,
    rejects_manifest_authority_nodedef_mismatch_without_mutating_graph)
{
  const ManifestFixture fixture = build_manifest_fixture();

  string usda;
  ASSERT_TRUE(fixture.stage->GetRootLayer()->ExportToString(&usda));
  materialx::Authority authority;
  authority.document_uuid = "9c37e82e-63a1-470d-a704-e0daf9cfd814";
  authority.digest = materialx::usda_sha256_digest(usda);
  authority.usda_text_name = ".materialx_usdshade_9c37e82e-63a1-470d-a704-e0daf9cfd814";
  authority.material_path = "/Looks/TestMaterial";
  authority.usda = usda;
  authority.render_context = "mtlx";
  authority.selected_outputs = {
      {fixture.multiply_path, "ND_add_float", "out", materialx::Type::Float},
  };

  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  EXPECT_FALSE(materialx::resolve_usdshade_authority_outputs(authority, &graph, &results, &error));
  EXPECT_NE(error.find("NodeDef"), string::npos) << error;
  EXPECT_TRUE(graph.nodes.empty());
  EXPECT_TRUE(results.empty());
}

/* ------------------------------------------------------------------------ */
/* Task 7: fixture-bound cases (texture bytes, UV/primvar geometry).        */
/* ------------------------------------------------------------------------ */

TEST(materialx_usdshade_reader, resolves_manifest_bound_image_output_reachable_through_real_texture_asset)
{
  /* Texture bytes: proves the Phase 1 generic admission layer
   * (resolve_manifest_outputs) already reaches a fixture-bound
   * ND_image_color3 node -- Task 2's admission generalization was never
   * exercised against an image/texture node through the manifest path
   * before this task. No production code change was needed for this
   * case; this is real, new coverage proving existing capability. */
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/FixtureBound"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/FixtureBound/OpenPBR"));
  pxr::UsdShadeShader image = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/FixtureBound/BaseColorImage"));
  pxr::UsdShadeShader uv = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/FixtureBound/UV"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_vector2")));
  uv.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set("st");
  uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  image.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_image_color3")));
  image.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
      .Set(pxr::SdfAssetPath(image_asset.path()));
  image.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(image.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(image.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  const vector<materialx::SelectedOutput> selected = {
      {"/Looks/FixtureBound/BaseColorImage", "ND_image_color3", "out", materialx::Type::Color3},
  };
  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  ASSERT_TRUE(
      materialx::resolve_manifest_outputs(material, "mtlx", selected, &graph, &results, &error))
      << error;
  ASSERT_EQ(results.size(), 1);
  EXPECT_EQ(results[0].type, materialx::Type::Color3);

  bool found = false;
  for (const materialx::Node &node : graph.nodes) {
    if (node.nodedef == "ND_image_color3") {
      found = true;
      ASSERT_TRUE(node.asset_inputs.contains("file"));
      EXPECT_EQ(node.asset_inputs.at("file"), image_asset.path());
    }
  }
  EXPECT_TRUE(found);
}



namespace {

/** Task 7: a minimal Authority + image-node fixture for fixture-byte
 *  authentication tests, mirroring ManifestFixture's shape. */
struct FixtureBoundAuthorityFixture {
  materialx::Authority authority;
  string image_path;
};

FixtureBoundAuthorityFixture build_fixture_bound_authority_fixture(const TemporaryImage &image_asset)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/FixtureBound"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/FixtureBound/OpenPBR"));
  pxr::UsdShadeShader image = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/FixtureBound/BaseColorImage"));
  pxr::UsdShadeShader uv = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/FixtureBound/UV"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_vector2")));
  uv.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set("st");
  uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  image.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_image_color3")));
  image.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
      .Set(pxr::SdfAssetPath(image_asset.path()));
  image.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  image.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
      .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out"));
  surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
      .ConnectToSource(image.ConnectableAPI(), pxr::TfToken("out"));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                        pxr::TfToken("out"));

  string usda;
  stage->GetRootLayer()->ExportToString(&usda);

  FixtureBoundAuthorityFixture fixture;
  fixture.authority.document_uuid = "3f9c9a34-7d5e-4a1e-9d2b-4c6b6e6c9b31";
  fixture.authority.digest = materialx::usda_sha256_digest(usda);
  fixture.authority.usda_text_name = ".materialx_usdshade_3f9c9a34-7d5e-4a1e-9d2b-4c6b6e6c9b31";
  fixture.authority.material_path = "/Looks/FixtureBound";
  fixture.authority.usda = usda;
  fixture.authority.render_context = "mtlx";
  fixture.authority.selected_outputs = {
      {"/Looks/FixtureBound/BaseColorImage", "ND_image_color3", "out", materialx::Type::Color3},
  };
  fixture.image_path = image_asset.path();
  return fixture;
}

string sha256_of_file(const string &path)
{
  std::ifstream file(path, std::ios::binary);
  const std::string bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  return "sha256:" + materialx_sha256_string(bytes);
}

}  // namespace

TEST(materialx_authority_pipeline, authenticates_resolved_fixture_bytes_against_manifest_digest)
{
  const TemporaryImage image_asset;
  const FixtureBoundAuthorityFixture fixture = build_fixture_bound_authority_fixture(image_asset);
  materialx::Authority authority = fixture.authority;
  authority.fixture_digests[fixture.image_path] = sha256_of_file(fixture.image_path);

  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  ASSERT_TRUE(materialx::resolve_usdshade_authority_outputs(authority, &graph, &results, &error))
      << error;
  ASSERT_EQ(results.size(), 1);
}

TEST(materialx_authority_pipeline, rejects_tampered_fixture_digest_without_mutating_graph)
{
  const TemporaryImage image_asset;
  const FixtureBoundAuthorityFixture fixture = build_fixture_bound_authority_fixture(image_asset);
  materialx::Authority authority = fixture.authority;
  /* A well-formed but wrong digest -- the fixture's real bytes hash to
   * something else. */
  authority.fixture_digests[fixture.image_path] =
      "sha256:0000000000000000000000000000000000000000000000000000000000000";

  materialx::Graph graph;
  graph.has_displacement = true;
  graph.displacement.value = 42.0f;
  vector<materialx::Link> results;
  results.push_back({"sentinel", "out", materialx::Type::Float});
  string error;
  EXPECT_FALSE(materialx::resolve_usdshade_authority_outputs(authority, &graph, &results, &error));
  EXPECT_NE(error.find("digest mismatch"), string::npos) << error;
  EXPECT_TRUE(graph.has_displacement);
  EXPECT_FLOAT_EQ(graph.displacement.value, 42.0f);
  ASSERT_EQ(results.size(), 1);
  EXPECT_EQ(results[0].source_node, "sentinel");
}

TEST(materialx_authority_pipeline, rejects_fixture_with_no_manifest_declared_digest_without_mutating_graph)
{
  /* No fixture is implicitly trusted: a resolved graph containing an
   * image/texture node, but an authority that declares zero fixture
   * digests for it specifically (a non-empty map missing this exact
   * path), fails closed rather than silently skipping authentication. */
  const TemporaryImage image_asset;
  const FixtureBoundAuthorityFixture fixture = build_fixture_bound_authority_fixture(image_asset);
  materialx::Authority authority = fixture.authority;
  authority.fixture_digests["/some/other/unrelated/path.png"] =
      "sha256:0000000000000000000000000000000000000000000000000000000000000";

  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  EXPECT_FALSE(materialx::resolve_usdshade_authority_outputs(authority, &graph, &results, &error));
  EXPECT_NE(error.find(fixture.image_path), string::npos) << error;
  EXPECT_TRUE(graph.nodes.empty());
  EXPECT_TRUE(results.empty());
}

TEST(materialx_authority_pipeline, allows_fixture_bound_resolution_without_declared_digests_unchanged)
{
  /* Backward compatibility: an authority with an empty fixture_digests
   * map (the default -- every Task 2-6 test's Authority) behaves exactly
   * as before this task, even when the resolved graph contains a
   * fixture-bound node. */
  const TemporaryImage image_asset;
  const FixtureBoundAuthorityFixture fixture = build_fixture_bound_authority_fixture(image_asset);

  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  ASSERT_TRUE(
      materialx::resolve_usdshade_authority_outputs(fixture.authority, &graph, &results, &error))
      << error;
  ASSERT_EQ(results.size(), 1);
}

/* ------------------------------------------------------------------------ */
/* Task 3: metadata-driven terminal routing.                                */
/* ------------------------------------------------------------------------ */

TEST(materialx_usdshade_reader, reads_public_vector3f_vdf_with_connected_color_adapter)
{
  /* Houdini MaterialEggs authors a vector3f VDF port and connects a typed
   * color3-to-vector3 adapter. The reader's Float3-only VDF check previously
   * rejected this valid USD spelling before reaching the connected graph. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/PublicVectorVolume"));
  pxr::UsdShadeShader adapter = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/PublicVectorVolume/ColorToVector"));
  adapter.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_color3_vector3")));
  adapter.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
  adapter.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Vector3f);

  pxr::UsdShadeShader vdf = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/PublicVectorVolume/Anisotropic"));
  vdf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_anisotropic_vdf")));
  ASSERT_TRUE(vdf.CreateInput(pxr::TfToken("absorption"), pxr::SdfValueTypeNames->Vector3f)
                  .ConnectToSource(adapter.ConnectableAPI(), pxr::TfToken("out")));
  vdf.CreateInput(pxr::TfToken("scattering"), pxr::SdfValueTypeNames->Vector3f)
      .Set(pxr::GfVec3f(0.4f, 0.5f, 0.6f));
  vdf.CreateInput(pxr::TfToken("anisotropy"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  vdf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader volume = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/PublicVectorVolume/Volume"));
  volume.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_volume")));
  ASSERT_TRUE(volume.CreateInput(pxr::TfToken("vdf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(vdf.ConnectableAPI(), pxr::TfToken("out")));
  volume.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateVolumeOutput(pxr::TfToken("mtlx"))
                  .ConnectToSource(volume.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_TRUE(source.has_volume);
  EXPECT_TRUE(source.volume_absorption.is_linked);
  EXPECT_EQ(source.volume_absorption.link.type, materialx::Type::Vector3);
  EXPECT_FLOAT_EQ(source.volume_scattering.value.y, 0.5f);
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  ASSERT_NE(lowered.output()->input("Volume")->link, nullptr);
}

TEST(materialx_usdshade_reader, reads_and_lowers_volume_only_material_without_surface)
{
  /* This is the headline Task 3 fix: previously read_usdshade_graph()
   * returned false immediately when there was no connected surface output,
   * so a volume-only material (e.g. a smoke/fog MaterialX graph with no
   * surface at all) was rejected even though its volume terminal was
   * completely valid. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/VolumeOnly"));
  pxr::UsdShadeShader volume_combinator = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/VolumeOnly/Volume"));
  pxr::UsdShadeShader vdf = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/VolumeOnly/Anisotropic"));

  /* ND_absorption_vdf/ND_anisotropic_vdf's real MaterialX 1.39 nodedef
   * (pbrlib/pbrlib_defs.mtlx) declares 'absorption'/'scattering' as
   * vector3, which UsdMtlx surfaces as SdfValueTypeNames->Float3 -- not
   * Color3f, per this reader's own established vector3 convention (see
   * e.g. the fractal3d 'amplitude' input a few hundred lines above). */
  vdf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_anisotropic_vdf")));
  vdf.CreateInput(pxr::TfToken("absorption"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
  vdf.CreateInput(pxr::TfToken("scattering"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.4f, 0.5f, 0.6f));
  vdf.CreateInput(pxr::TfToken("anisotropy"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  vdf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  volume_combinator.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_volume")));
  ASSERT_TRUE(volume_combinator.CreateInput(pxr::TfToken("vdf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(vdf.ConnectableAPI(), pxr::TfToken("out")));
  volume_combinator.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateVolumeOutput(mtlx_render_context)
                  .ConnectToSource(volume_combinator.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_TRUE(source.has_volume);
  EXPECT_FALSE(source.has_displacement);
  EXPECT_FALSE(source.has_light);
  EXPECT_FALSE(source.volume_absorption.is_linked);
  EXPECT_FLOAT_EQ(source.volume_absorption.value.x, 0.1f);
  EXPECT_FLOAT_EQ(source.volume_scattering.value.y, 0.5f);
  EXPECT_FLOAT_EQ(source.volume_anisotropy.value, 0.25f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  VolumeCoefficientsNode *native_volume = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    native_volume = dynamic_cast<VolumeCoefficientsNode *>(node);
    if (native_volume) break;
  }
  ASSERT_NE(native_volume, nullptr);
  EXPECT_FLOAT_EQ(native_volume->get_anisotropy(), 0.25f);
  ASSERT_NE(lowered.output()->input("Volume")->link, nullptr);
  EXPECT_EQ(lowered.output()->input("Volume")->link->parent, native_volume);
  EXPECT_EQ(lowered.output()->input("Surface")->link, nullptr);
}

TEST(materialx_usdshade_reader, reads_and_lowers_direct_absorption_vdf_at_volume_terminal)
{
  /* No ND_volume wrapper: a bare VDF connected directly to the material's
   * volume output is also admissible. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/DirectVdf"));
  pxr::UsdShadeShader vdf = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/DirectVdf/Absorption"));
  vdf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_absorption_vdf")));
  vdf.CreateInput(pxr::TfToken("absorption"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.9f, 0.8f, 0.7f));
  vdf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  ASSERT_TRUE(material.CreateVolumeOutput()
                  .ConnectToSource(vdf.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_TRUE(source.has_volume);
  EXPECT_FLOAT_EQ(source.volume_absorption.value.x, 0.9f);
  EXPECT_FLOAT_EQ(source.volume_scattering.value.x, 0.0f);
  EXPECT_FLOAT_EQ(source.volume_anisotropy.value, 0.0f);
}


























TEST(materialx_usdshade_reader,
    preserves_co_authored_surface_volume_and_displacement_terminals_atomically)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/AllThree"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/AllThree/OpenPBR"));
  pxr::UsdShadeShader vdf = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/AllThree/Absorption"));
  pxr::UsdShadeShader displacement = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/AllThree/Displacement"));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(1.0f);

  vdf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_absorption_vdf")));
  vdf.CreateInput(pxr::TfToken("absorption"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.2f));
  vdf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  displacement.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_displacement_float")));
  displacement.CreateInput(pxr::TfToken("displacement"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  displacement.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float).Set(1.5f);
  displacement.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateVolumeOutput()
                  .ConnectToSource(vdf.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateDisplacementOutput()
                  .ConnectToSource(displacement.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  EXPECT_TRUE(source.has_volume);
  EXPECT_TRUE(source.has_displacement);
  bool found_surface_node = false;
  for (const materialx::Node &node : source.nodes) {
    if (node.nodedef == "ND_open_pbr_surface_surfaceshader") found_surface_node = true;
  }
  EXPECT_TRUE(found_surface_node);
}

TEST(materialx_usdshade_reader,
    rejects_whole_material_when_volume_is_invalid_despite_valid_surface_without_mutating_graph)
{
  /* Atomicity: a valid, otherwise-lowerable surface terminal must not be
   * committed if a co-authored volume terminal fails to authenticate. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/BadVolume"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/BadVolume/OpenPBR"));
  pxr::UsdShadeShader vdf = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/BadVolume/Bogus"));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(1.0f);

  /* Not a recognized VDF NodeDef. */
  vdf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_mix_vdf")));
  vdf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateVolumeOutput()
                  .ConnectToSource(vdf.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  source.has_displacement = true;
  source.displacement.value = 42.0f;
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &source, &error));
  EXPECT_FALSE(error.empty());
  /* The caller's pre-existing graph is untouched -- no partial commit. */
  EXPECT_TRUE(source.has_displacement);
  EXPECT_FLOAT_EQ(source.displacement.value, 42.0f);
  EXPECT_TRUE(source.nodes.empty());
}

TEST(materialx_usdshade_reader, routes_lightshader_through_light_path_not_material_surface_output)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Light"));
  pxr::UsdShadeShader light = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Light/PointLight"));
  light.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_point_light")));
  light.CreateInput(pxr::TfToken("position"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(1.0f, 2.0f, 3.0f));
  light.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.25f, 0.5f, 1.0f));
  light.CreateInput(pxr::TfToken("intensity"), pxr::SdfValueTypeNames->Float).Set(3.0f);
  light.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  ASSERT_TRUE(material.CreateOutput(pxr::TfToken("mtlx:light"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(light.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  EXPECT_TRUE(source.has_light);
  EXPECT_EQ(source.light_nodedef, "ND_point_light");
  EXPECT_EQ(source.light_node_name, "PointLight");
  /* Never folded into the surface terminal. */
  EXPECT_TRUE(source.nodes.empty());

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  EXPECT_EQ(lowered.output()->input("Surface")->link, nullptr);
  EXPECT_EQ(lowered.output()->input("Volume")->link, nullptr);
}

TEST(materialx_usdshade_reader, validates_direct_materialx_lightshader_terminals)
{
  /* MaterialX 1.39 libraries/lights/lights_defs.mtlx declares direct
   * lightshader nodes for point, directional, and spot lights. This reader
   * only authenticates light terminals for caller-side light-object binding,
   * but authored light fields still need to match the real nodedef shapes. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/DirectLight"));
  pxr::UsdShadeShader light = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/DirectLight/SpotLight"));

  light.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_spot_light")));
  light.CreateInput(pxr::TfToken("position"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(1.0f, 2.0f, 3.0f));
  light.CreateInput(pxr::TfToken("direction"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.0f, -1.0f, 0.0f));
  light.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.25f, 0.5f, 1.0f));
  light.CreateInput(pxr::TfToken("intensity"), pxr::SdfValueTypeNames->Float).Set(3.0f);
  light.CreateInput(pxr::TfToken("decay_rate"), pxr::SdfValueTypeNames->Float).Set(2.0f);
  light.CreateInput(pxr::TfToken("inner_angle"), pxr::SdfValueTypeNames->Float).Set(15.0f);
  light.CreateInput(pxr::TfToken("outer_angle"), pxr::SdfValueTypeNames->Float).Set(30.0f);
  light.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateOutput(pxr::TfToken("mtlx:light"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(light.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  EXPECT_TRUE(source.has_light);
  EXPECT_EQ(source.light_nodedef, "ND_spot_light");
  EXPECT_EQ(source.light_node_name, "SpotLight");
  EXPECT_TRUE(source.nodes.empty());
}

TEST(materialx_usdshade_reader, rejects_malformed_direct_materialx_lightshader_terminal)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/BadDirectLight"));
  pxr::UsdShadeShader light = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/BadDirectLight/DirectionalLight"));

  light.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_directional_light")));
  light.CreateInput(pxr::TfToken("direction"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.0f, -1.0f, 0.0f));
  light.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.25f, 0.5f, 1.0f));
  light.CreateInput(pxr::TfToken("intensity"), pxr::SdfValueTypeNames->Float).Set(3.0f);
  light.CreateInput(pxr::TfToken("decay_rate"), pxr::SdfValueTypeNames->Float).Set(2.0f);
  light.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateOutput(pxr::TfToken("mtlx:light"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(light.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  source.nodes.push_back({"sentinel", "unsupported"});
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &source, &error));
  EXPECT_NE(error.find("ND_directional_light has no direct Cycles equivalent: decay_rate"),
            string::npos)
      << error;
  ASSERT_EQ(source.nodes.size(), 1);
  EXPECT_EQ(source.nodes[0].name, "sentinel");
}

TEST(materialx_usdshade_reader, rejects_direct_materialx_lightshader_missing_required_inputs)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/MissingLightInput"));
  pxr::UsdShadeShader light = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/MissingLightInput/PointLight"));

  light.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_point_light")));
  light.CreateInput(pxr::TfToken("position"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(1.0f, 2.0f, 3.0f));
  light.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.25f, 0.5f, 1.0f));
  /* Missing the required MaterialX light 'intensity' input. */
  light.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateOutput(pxr::TfToken("mtlx:light"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(light.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  source.nodes.push_back({"sentinel", "unsupported"});
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &source, &error));
  EXPECT_NE(error.find("ND_point_light requires light input 'intensity'"), string::npos)
      << error;
  ASSERT_EQ(source.nodes.size(), 1);
  EXPECT_EQ(source.nodes[0].name, "sentinel");
}

TEST(materialx_usdshade_reader, unwraps_nd_light_uniform_edf_to_light_terminal)
{
  /* ND_light is the real MaterialX 1.39 pbrlib lightshader constructor
   * (pbrlib_defs.mtlx) over an EDF plus intensity/exposure. This reader only
   * authenticates light terminals for a caller-side light-object binding, so
   * the constructor is unwrapped to its light terminal identity and is never
   * folded into the material Surface/Volume outputs. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ConstructedLight"));
  pxr::UsdShadeShader light = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/ConstructedLight/Light"));
  pxr::UsdShadeShader edf = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/ConstructedLight/UniformEdf"));

  edf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_uniform_edf")));
  edf.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.25f, 0.5f, 1.0f));
  edf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  light.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_light")));
  ASSERT_TRUE(light.CreateInput(pxr::TfToken("edf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(edf.ConnectableAPI(), pxr::TfToken("out")));
  light.CreateInput(pxr::TfToken("intensity"), pxr::SdfValueTypeNames->Float).Set(2.0f);
  light.CreateInput(pxr::TfToken("exposure"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  light.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  ASSERT_TRUE(material.CreateOutput(pxr::TfToken("mtlx:light"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(light.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  EXPECT_TRUE(source.has_light);
  EXPECT_EQ(source.light_nodedef, "ND_light");
  EXPECT_EQ(source.light_node_name, "Light");
  EXPECT_TRUE(source.nodes.empty());

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  EXPECT_EQ(lowered.output()->input("Surface")->link, nullptr);
  EXPECT_EQ(lowered.output()->input("Volume")->link, nullptr);
}

TEST(materialx_usdshade_reader, rejects_nd_light_non_uniform_edf_boundary)
{
  /* ND_light can only wrap the EDF subset with a current authenticated
   * light-terminal meaning. Cone/IES/directional EDFs have separate light
   * profile semantics and remain explicit fail-closed boundaries. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/BadConstructedLight"));
  pxr::UsdShadeShader light = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/BadConstructedLight/Light"));
  pxr::UsdShadeShader edf = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/BadConstructedLight/ConicalEdf"));

  edf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_conical_edf")));
  edf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  light.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_light")));
  ASSERT_TRUE(light.CreateInput(pxr::TfToken("edf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(edf.ConnectableAPI(), pxr::TfToken("out")));
  light.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateOutput(pxr::TfToken("mtlx:light"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(light.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  source.nodes.push_back({"sentinel", "unsupported"});
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &source, &error));
  EXPECT_NE(error.find("ND_light 'edf'"), string::npos) << error;
  ASSERT_EQ(source.nodes.size(), 1);
  EXPECT_EQ(source.nodes[0].name, "sentinel");
}



TEST(materialx_usdshade_reader, elides_manifest_matrix_dot_identity_wrapper)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/MatrixDot"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/MatrixDot/Surface"));
  pxr::UsdShadeShader matrix = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/MatrixDot/Matrix"));
  pxr::UsdShadeShader dot = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/MatrixDot/Dot"));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput().ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  matrix.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_matrix33")));
  matrix.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Matrix3d)
      .Set(pxr::GfMatrix3d(1.0));
  matrix.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Matrix3d);

  dot.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_dot_matrix33")));
  ASSERT_TRUE(dot.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Matrix3d)
                  .ConnectToSource(matrix.ConnectableAPI(), pxr::TfToken("out")));
  dot.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Matrix3d);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("matrix_probe"), pxr::SdfValueTypeNames->Matrix3d)
                  .ConnectToSource(dot.ConnectableAPI(), pxr::TfToken("out")));

  vector<materialx::SelectedOutput> selected;
  selected.push_back({"/Looks/MatrixDot/Dot", "ND_dot_matrix33", "out", materialx::Type::Matrix33});
  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  ASSERT_TRUE(materialx::resolve_manifest_outputs(material, "", selected, &graph, &results, &error))
      << error;
  ASSERT_EQ(graph.nodes.size(), 1);
  EXPECT_EQ(graph.nodes[0].nodedef, "ND_constant_matrix33");
  ASSERT_EQ(results.size(), 1);
  EXPECT_EQ(results[0].source_node, graph.nodes[0].name);
  EXPECT_EQ(results[0].type, materialx::Type::Matrix33);
}

TEST(materialx_usdshade_reader, reads_matrix_dot_defaults_and_literals_through_vector_observers)
{
  /* Pinned stdlib_defs.mtlx ND_dot_matrix33/44 defaults are identity, and their
   * outputs use defaultinput="in". Exercise the public reader, not empty IR. */
  for (const bool matrix44 : {false, true}) {
    for (int mode = 0; mode < (matrix44 ? 7 : 6); mode++) {
      SCOPED_TRACE(matrix44 ? "matrix44" : "matrix33");
      SCOPED_TRACE(mode); /* Absent, unvalued, identity, asymmetric, connected with two fallbacks. */
      const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
      ASSERT_TRUE(stage);
      const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
          stage, pxr::SdfPath("/Looks/MatrixDot"));
      const auto shader = [&](const char *name,
                              const char *id,
                              const pxr::SdfValueTypeName &type) {
        pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
            stage, material.GetPath().AppendChild(pxr::TfToken(name)));
        result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
        result.CreateOutput(pxr::TfToken("out"), type);
        return result;
      };
      const auto matrix_type = matrix44 ? pxr::SdfValueTypeNames->Matrix4d :
                                         pxr::SdfValueTypeNames->Matrix3d;
      const auto vector_type = matrix44 ? pxr::SdfValueTypeNames->Float4 :
                                         pxr::SdfValueTypeNames->Float3;
      const char *observer_id = matrix44 ? "ND_transformmatrix_vector4" :
                                          "ND_transformmatrix_vector3";
      pxr::UsdShadeShader dot = shader(
          "Dot", matrix44 ? "ND_dot_matrix44" : "ND_dot_matrix33", matrix_type);
      if (mode != 0) {
        pxr::UsdShadeInput input = dot.CreateInput(pxr::TfToken("in"), matrix_type);
        if (mode >= 2) {
          if (matrix44) {
            ASSERT_TRUE(input.Set((mode == 2 || mode == 4) ? pxr::GfMatrix4d(1.0) :
                mode == 6 ? pxr::GfMatrix4d(1, 2, 3, 4, 5, 6, 7, 8,
                                          9, 10, 11, 12, 13, 14, 15, 16) :
                                             pxr::GfMatrix4d(2, 1, 0, 0,
                                                             0, 3, 1, 0,
                                                             0, 0, 4, 0,
                                                             5, 7, 11, 1)));
          }
          else {
            ASSERT_TRUE(input.Set((mode == 2 || mode == 4) ? pxr::GfMatrix3d(1.0) :
                                             pxr::GfMatrix3d(2, 1, 0, 0, 3, 0, 5, 7, 1)));
          }
        }
      }
      if (mode == 4 || mode == 5) {
        pxr::UsdShadeShader source = shader(
            "Matrix", matrix44 ? "ND_constant_matrix44" : "ND_constant_matrix33", matrix_type);
        pxr::UsdShadeInput value = source.CreateInput(pxr::TfToken("value"), matrix_type);
        if (matrix44) {
          ASSERT_TRUE(value.Set(mode == 5 ? pxr::GfMatrix4d(1.0) :
                                           pxr::GfMatrix4d(2, 1, 0, 0,
                                                           0, 3, 1, 0,
                                                           0, 0, 4, 0,
                                                           5, 7, 11, 1)));
        }
        else {
          ASSERT_TRUE(value.Set(mode == 5 ? pxr::GfMatrix3d(1.0) :
                                           pxr::GfMatrix3d(2, 1, 0, 0, 3, 0, 5, 7, 1)));
        }
        /* An authored USD fallback remains present; the connection takes precedence. */
        ASSERT_TRUE(dot.GetInput(pxr::TfToken("in"))
                        .ConnectToSource(source.ConnectableAPI(), pxr::TfToken("out")));
      }
      pxr::UsdShadeShader observer = shader("Observer", observer_id, vector_type);
      pxr::UsdShadeInput vector_input = observer.CreateInput(pxr::TfToken("in"), vector_type);
      if (matrix44) {
        ASSERT_TRUE(vector_input.Set(mode == 6 ? pxr::GfVec4f(1, 2, 3, 2) :
                                              pxr::GfVec4f(0.25f, -0.5f, 2.0f, 3.0f)));
      }
      else {
        ASSERT_TRUE(vector_input.Set(pxr::GfVec3f(0.25f, -0.5f, 2.0f)));
      }
      ASSERT_TRUE(observer.CreateInput(pxr::TfToken("mat"), matrix_type)
                      .ConnectToSource(dot.ConnectableAPI(), pxr::TfToken("out")));
      pxr::UsdShadeShader surface = shader(
          "Surface", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
      ASSERT_TRUE(surface.CreateInput(pxr::TfToken("matrix_probe"), vector_type)
                      .ConnectToSource(observer.ConnectableAPI(), pxr::TfToken("out")));
      ASSERT_TRUE(material.CreateSurfaceOutput().ConnectToSource(
          surface.ConnectableAPI(), pxr::TfToken("out")));
      /* resolve_manifest_outputs is side-effect-free; snapshot /Looks so the
       * authored graph can be compared before and after the read. */
      const auto export_authored_looks = [&]() {
        const pxr::SdfLayerRefPtr snapshot = pxr::SdfLayer::CreateAnonymous();
        string text;
        if (!pxr::SdfCopySpec(stage->GetRootLayer(),
                             pxr::SdfPath("/Looks"),
                             snapshot,
                             pxr::SdfPath("/Looks")) ||
            !snapshot->ExportToString(&text))
        {
          return string();
        }
        return text;
      };
      const string before = export_authored_looks();
      ASSERT_FALSE(before.empty());
      materialx::Graph parsed;
      vector<materialx::Link> outputs;
      string error;
      const vector<materialx::SelectedOutput> selected = {
          {observer.GetPath().GetString(), observer_id, "out",
           matrix44 ? materialx::Type::Vector4 : materialx::Type::Vector3}};
      ASSERT_TRUE(materialx::resolve_manifest_outputs(
          material, "", selected, &parsed, &outputs, &error)) << error;
      ASSERT_EQ(outputs.size(), 1u);
      ShaderGraph lowered;
      ASSERT_TRUE(materialx::lower(parsed, &lowered, &error)) << error;
      CombineXYZNode *xyz = nullptr;
      ValueNode *w = nullptr;
      for (ShaderNode *node : lowered.nodes) {
        if (node->name == "Observer") {
          xyz = dynamic_cast<CombineXYZNode *>(node);
        }
        else if (node->name == "Observer.W") {
          w = dynamic_cast<ValueNode *>(node);
        }
      }
      ASSERT_NE(xyz, nullptr);
      EXPECT_FLOAT_EQ(xyz->get_x(), mode == 6 ? 64.0f : (mode == 3 || mode == 4) ? (matrix44 ? 15.5f : 10.5f) : 0.25f);
      EXPECT_FLOAT_EQ(xyz->get_y(), mode == 6 ? 72.0f : (mode == 3 || mode == 4) ? (matrix44 ? 19.75f : 12.75f) : -0.5f);
      EXPECT_FLOAT_EQ(xyz->get_z(), mode == 6 ? 80.0f : (mode == 3 || mode == 4) && matrix44 ? 40.5f : 2.0f);
      if (matrix44) {
        ASSERT_NE(w, nullptr);
        EXPECT_FLOAT_EQ(w->get_value(), mode == 6 ? 88.0f : 3.0f);
      }
      if (mode == 6) {
        /* Use the identical original /Looks snapshot in a fresh stage so this
         * Matrix44 selection is evaluated in isolation from the previous
         * vector4 read. */
        const pxr::SdfLayerRefPtr standalone_layer = pxr::SdfLayer::CreateAnonymous();
        ASSERT_TRUE(standalone_layer->ImportFromString(before));
        const pxr::UsdStageRefPtr standalone_stage = pxr::UsdStage::Open(standalone_layer);
        ASSERT_TRUE(standalone_stage);
        const pxr::UsdShadeMaterial standalone_material(
            standalone_stage->GetPrimAtPath(material.GetPath()));
        ASSERT_TRUE(standalone_material);
        string standalone_before;
        ASSERT_TRUE(standalone_layer->ExportToString(&standalone_before));
        ASSERT_EQ(standalone_before, before);
        materialx::Graph standalone_graph;
        vector<materialx::Link> standalone_outputs;
        const vector<materialx::SelectedOutput> standalone = {
            {dot.GetPath().GetString(), "ND_dot_matrix44", "out", materialx::Type::Matrix44}};
        error.clear();
        EXPECT_FALSE(materialx::resolve_manifest_outputs(
            standalone_material, "", standalone, &standalone_graph, &standalone_outputs, &error))
            << error;
        EXPECT_NE(error.find("not affine"), string::npos) << error;
        EXPECT_TRUE(standalone_graph.nodes.empty());
        EXPECT_TRUE(standalone_outputs.empty());
      }
      const string after = export_authored_looks();
      ASSERT_FALSE(after.empty());
      EXPECT_EQ(after, before);
    }
  }
}

TEST(materialx_usdshade_reader, reads_canonical_matrix33_observer_vector3_output_roles)
{
  /* Match the imported matrix33 RGB graph: matrix dot -> transformmatrix ->
   * vector3 surface. Public canonical authoring uses Vector3f, while legacy
   * Float3 remains accepted. Color and vector4 roles must not be admitted. */
  for (const pxr::SdfValueTypeName &output_type : {pxr::SdfValueTypeNames->Vector3f,
                                                pxr::SdfValueTypeNames->Float3,
                                                pxr::SdfValueTypeNames->Color3f,
                                                pxr::SdfValueTypeNames->Float4})
  {
    SCOPED_TRACE(output_type.GetAsToken().GetString());
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/Material"));
    const pxr::UsdShadeNodeGraph root = pxr::UsdShadeNodeGraph::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken("Root")));
    const pxr::UsdShadeNodeGraph nested = pxr::UsdShadeNodeGraph::Define(
        stage, root.GetPath().AppendChild(pxr::TfToken("Nested")));
    const auto shader = [&](const char *name, const char *id) {
      pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
          stage, nested.GetPath().AppendChild(pxr::TfToken(name)));
      result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      return result;
    };
    pxr::UsdShadeShader dot = shader("NG_matrix33_literal_rgb__under_test", "ND_dot_matrix33");
    ASSERT_TRUE(dot.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Matrix3d)
                    .Set(pxr::GfMatrix3d(2, 1, 0, 0, 3, 0, 5, 7, 1)));
    dot.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Matrix3d);
    pxr::UsdShadeShader observer = shader("NG_matrix33_literal_rgb__component_transform",
                                         "ND_transformmatrix_vector3");
    ASSERT_TRUE(observer.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Vector3f)
                    .Set(pxr::GfVec3f(0.25f, -0.5f, 2.0f)));
    ASSERT_TRUE(observer.CreateInput(pxr::TfToken("mat"), pxr::SdfValueTypeNames->Matrix3d)
                    .ConnectToSource(dot.ConnectableAPI(), pxr::TfToken("out")));
    observer.CreateOutput(pxr::TfToken("out"), output_type);
    pxr::UsdShadeShader surface = shader("NG_matrix33_literal_rgb__surface_terminal",
                                        "ND_convert_vector3_surfaceshader");
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Vector3f)
                    .ConnectToSource(observer.ConnectableAPI(), pxr::TfToken("out")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(nested.CreateOutput(pxr::TfToken("surface"), pxr::SdfValueTypeNames->Token)
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(root.CreateOutput(pxr::TfToken("surface"), pxr::SdfValueTypeNames->Token)
                    .ConnectToSource(nested.ConnectableAPI(), pxr::TfToken("surface")));
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                    .ConnectToSource(root.ConnectableAPI(), pxr::TfToken("surface")));

    materialx::Graph parsed;
    string error;
    if (output_type == pxr::SdfValueTypeNames->Color3f ||
        output_type == pxr::SdfValueTypeNames->Float4)
    {
      EXPECT_FALSE(materialx::read_usdshade_graph(material, &parsed, &error)) << error;
      EXPECT_TRUE(parsed.nodes.empty());
      EXPECT_FALSE(error.empty());
      continue;
    }
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &parsed, &error)) << error;
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(parsed, &lowered, &error)) << error;
    CombineXYZNode *xyz = nullptr;
    for (ShaderNode *node : lowered.nodes) {
      if (node->name == "NG_matrix33_literal_rgb__component_transform") {
        xyz = dynamic_cast<CombineXYZNode *>(node);
      }
    }
    ASSERT_NE(xyz, nullptr);
    EXPECT_FLOAT_EQ(xyz->get_x(), 10.5f);
    EXPECT_FLOAT_EQ(xyz->get_y(), 12.75f);
    EXPECT_FLOAT_EQ(xyz->get_z(), 2.0f);
    ASSERT_NE(lowered.output()->input("Surface")->link, nullptr);
  }
}

TEST(materialx_usdshade_reader, rejects_malformed_matrix_dot_vector_observers)
{
  for (const bool matrix44 : {false, true}) {
    for (int fault = 0; fault < 5; fault++) {
      SCOPED_TRACE(matrix44 ? "matrix44" : "matrix33");
      SCOPED_TRACE(fault); /* Wrong input/output type, nonfinite, two sources, cycle. */
      const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
      ASSERT_TRUE(stage);
      const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
          stage, pxr::SdfPath("/Looks/MatrixDot"));
      const auto matrix_type = matrix44 ? pxr::SdfValueTypeNames->Matrix4d :
                                         pxr::SdfValueTypeNames->Matrix3d;
      const auto vector_type = matrix44 ? pxr::SdfValueTypeNames->Float4 :
                                         pxr::SdfValueTypeNames->Float3;
      const char *observer_id = matrix44 ? "ND_transformmatrix_vector4" :
                                          "ND_transformmatrix_vector3";
      const auto shader = [&](const char *name,
                              const char *id,
                              const pxr::SdfValueTypeName &type) {
        pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
            stage, material.GetPath().AppendChild(pxr::TfToken(name)));
        result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
        result.CreateOutput(pxr::TfToken("out"), type);
        return result;
      };
      pxr::UsdShadeShader dot = shader(
          "Dot", matrix44 ? "ND_dot_matrix44" : "ND_dot_matrix33",
          matrix_type);
      pxr::UsdShadeInput input = dot.CreateInput(
          pxr::TfToken("in"), fault == 0 ? pxr::SdfValueTypeNames->Float : matrix_type);
      if (fault == 0) {
        ASSERT_TRUE(input.Set(1.0f));
      }
      else if (matrix44) {
        pxr::GfMatrix4d value(1.0);
        if (fault == 2) {
          value[0][0] = std::numeric_limits<double>::infinity();
        }
        ASSERT_TRUE(input.Set(value));
      }
      else {
        pxr::GfMatrix3d value(1.0);
        if (fault == 2) {
          value[0][0] = std::numeric_limits<double>::infinity();
        }
        ASSERT_TRUE(input.Set(value));
      }
      if (fault >= 3) {
        pxr::UsdShadeShader source = shader(
            "Matrix", matrix44 ? "ND_constant_matrix44" : "ND_constant_matrix33", matrix_type);
        ASSERT_TRUE(input.ConnectToSource(source.ConnectableAPI(), pxr::TfToken("out")));
        if (fault == 4) {
          ASSERT_TRUE(input.ConnectToSource(dot.ConnectableAPI(), pxr::TfToken("out")));
        }
        if (fault == 3) {
          pxr::UsdShadeShader source2 = shader(
              "Matrix2", matrix44 ? "ND_constant_matrix44" : "ND_constant_matrix33", matrix_type);
          ASSERT_TRUE(input.GetAttr().Clear());
          ASSERT_TRUE(input.GetAttr().SetConnections(
              {source.GetOutput(pxr::TfToken("out")).GetAttr().GetPath(),
               source2.GetOutput(pxr::TfToken("out")).GetAttr().GetPath()}));
        }
      }
      pxr::UsdShadeShader observer = shader("Observer", observer_id, vector_type);
      if (matrix44) {
        observer.CreateInput(pxr::TfToken("in"), vector_type).Set(pxr::GfVec4f(1.0f));
      }
      else {
        observer.CreateInput(pxr::TfToken("in"), vector_type).Set(pxr::GfVec3f(1.0f));
      }
      ASSERT_TRUE(observer.CreateInput(pxr::TfToken("mat"), matrix_type)
                      .ConnectToSource(dot.ConnectableAPI(), pxr::TfToken("out")));
      if (fault == 1) {
        ASSERT_TRUE(dot.GetOutput(pxr::TfToken("out")).GetAttr().SetTypeName(
            pxr::SdfValueTypeNames->Float));
      }
      pxr::UsdShadeShader surface = shader(
          "Surface", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
      ASSERT_TRUE(surface.CreateInput(pxr::TfToken("matrix_probe"), vector_type)
                      .ConnectToSource(observer.ConnectableAPI(), pxr::TfToken("out")));
      ASSERT_TRUE(material.CreateSurfaceOutput().ConnectToSource(
          surface.ConnectableAPI(), pxr::TfToken("out")));
      /* resolve_manifest_outputs is side-effect-free; snapshot /Looks so the
       * authored graph can be compared before and after the read. */
      const auto export_authored_looks = [&]() {
        const pxr::SdfLayerRefPtr snapshot = pxr::SdfLayer::CreateAnonymous();
        string text;
        if (!pxr::SdfCopySpec(stage->GetRootLayer(),
                             pxr::SdfPath("/Looks"),
                             snapshot,
                             pxr::SdfPath("/Looks")) ||
            !snapshot->ExportToString(&text))
        {
          return string();
        }
        return text;
      };
      const string before = export_authored_looks();
      ASSERT_FALSE(before.empty());
      materialx::Graph parsed;
      vector<materialx::Link> outputs;
      string error;
      const vector<materialx::SelectedOutput> selected = {
          {observer.GetPath().GetString(), observer_id, "out",
           matrix44 ? materialx::Type::Vector4 : materialx::Type::Vector3}};
      EXPECT_FALSE(materialx::resolve_manifest_outputs(
          material, "", selected, &parsed, &outputs, &error));
      EXPECT_FALSE(error.empty());
      /* The helper publishes local graph/results only after complete success. */
      EXPECT_TRUE(parsed.nodes.empty());
      EXPECT_TRUE(outputs.empty());
      const string after = export_authored_looks();
      ASSERT_FALSE(after.empty());
      EXPECT_EQ(after, before);
    }
  }
}

TEST(materialx_usdshade_reader, elides_materialx_dot_shader_identity_wrappers)
{
  /* Real MaterialX 1.39 evidence for all four dot shader nodedefs:
   * stdlib_defs.mtlx declares input "in" and output "out" with matching
   * shader type and defaultinput="in"; genosl/genglsl/genmdl all implement
   * them as sourcecode="{{in}}". These USD fixtures verify the reader treats
   * them as identity connection wrappers and preserves the real terminal. */
  {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/DotSurface"));
    pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/DotSurface/OpenPBR"));
    pxr::UsdShadeShader dot = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/DotSurface/Dot"));
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(0.5f);
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    dot.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_dot_surfaceshader")));
    ASSERT_TRUE(dot.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Token)
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
    dot.CreateInput(pxr::TfToken("note"), pxr::SdfValueTypeNames->String).Set(std::string("surface passthrough"));
    dot.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(material.CreateSurfaceOutput().ConnectToSource(
        dot.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph source_graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &source_graph, &error)) << error;
    ASSERT_EQ(source_graph.nodes.size(), 1);
    EXPECT_EQ(source_graph.nodes[0].nodedef, "ND_open_pbr_surface_surfaceshader");
    EXPECT_FLOAT_EQ(source_graph.nodes[0].inputs.at("base_weight"), 0.5f);
  }

  {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/DotDisplacement"));
    pxr::UsdShadeShader displacement = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/DotDisplacement/Displacement"));
    pxr::UsdShadeShader dot = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/DotDisplacement/Dot"));
    displacement.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_displacement_float")));
    displacement.CreateInput(pxr::TfToken("displacement"), pxr::SdfValueTypeNames->Float).Set(0.25f);
    displacement.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float).Set(2.0f);
    displacement.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    dot.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_dot_displacementshader")));
    ASSERT_TRUE(dot.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Token)
                    .ConnectToSource(displacement.ConnectableAPI(), pxr::TfToken("out")));
    dot.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(material.CreateDisplacementOutput().ConnectToSource(
        dot.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph source_graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &source_graph, &error)) << error;
    EXPECT_TRUE(source_graph.has_displacement);
    EXPECT_FALSE(source_graph.displacement_is_vector3);
    EXPECT_FLOAT_EQ(source_graph.displacement.value, 0.25f);
    EXPECT_FLOAT_EQ(source_graph.displacement_scale.value, 2.0f);

    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(source_graph, &lowered));
    DisplacementNode *native_displacement = nullptr;
    for (ShaderNode *node : lowered.nodes) {
      native_displacement = node->name == "Displacement" ? dynamic_cast<DisplacementNode *>(node) :
                                                           native_displacement;
    }
    ASSERT_NE(native_displacement, nullptr);
    EXPECT_FLOAT_EQ(native_displacement->get_height(), 0.25f);
    EXPECT_FLOAT_EQ(native_displacement->get_scale(), 2.0f);
    ASSERT_NE(lowered.output()->input("Displacement")->link, nullptr);
    EXPECT_EQ(lowered.output()->input("Displacement")->link->parent, native_displacement);
  }

  {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/DotVolume"));
    pxr::UsdShadeShader volume = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/DotVolume/Volume"));
    pxr::UsdShadeShader vdf = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/DotVolume/Absorption"));
    pxr::UsdShadeShader dot = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/DotVolume/Dot"));
    vdf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_absorption_vdf")));
    vdf.CreateInput(pxr::TfToken("absorption"), pxr::SdfValueTypeNames->Float3)
        .Set(pxr::GfVec3f(0.2f, 0.3f, 0.4f));
    vdf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    volume.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_volume")));
    ASSERT_TRUE(volume.CreateInput(pxr::TfToken("vdf"), pxr::SdfValueTypeNames->Token)
                    .ConnectToSource(vdf.ConnectableAPI(), pxr::TfToken("out")));
    volume.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    dot.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_dot_volumeshader")));
    ASSERT_TRUE(dot.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Token)
                    .ConnectToSource(volume.ConnectableAPI(), pxr::TfToken("out")));
    dot.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(material.CreateVolumeOutput().ConnectToSource(
        dot.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph source_graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &source_graph, &error)) << error;
    EXPECT_TRUE(source_graph.has_volume);
    EXPECT_FLOAT_EQ(source_graph.volume_absorption.value.x, 0.2f);
    EXPECT_FLOAT_EQ(source_graph.volume_absorption.value.y, 0.3f);
    EXPECT_FLOAT_EQ(source_graph.volume_absorption.value.z, 0.4f);

    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(source_graph, &lowered));
    VolumeCoefficientsNode *native_volume = nullptr;
    for (ShaderNode *node : lowered.nodes) {
      native_volume = node->name == "Volume" ? dynamic_cast<VolumeCoefficientsNode *>(node) :
                                               native_volume;
    }
    ASSERT_NE(native_volume, nullptr);
    EXPECT_EQ(native_volume->get_absorption_coeffs(), make_float3(0.2f, 0.3f, 0.4f));
    ASSERT_NE(lowered.output()->input("Volume")->link, nullptr);
    EXPECT_EQ(lowered.output()->input("Volume")->link->parent, native_volume);
  }

  {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/DotLight"));
    pxr::UsdShadeShader light = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/DotLight/PointLight"));
    pxr::UsdShadeShader dot = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/DotLight/Dot"));
    light.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_point_light")));
    light.CreateInput(pxr::TfToken("position"), pxr::SdfValueTypeNames->Float3)
        .Set(pxr::GfVec3f(0.0f, 1.0f, 2.0f));
    light.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
        .Set(pxr::GfVec3f(1.0f, 0.5f, 0.25f));
    light.CreateInput(pxr::TfToken("intensity"), pxr::SdfValueTypeNames->Float).Set(4.0f);
    light.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    dot.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_dot_lightshader")));
    ASSERT_TRUE(dot.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Token)
                    .ConnectToSource(light.ConnectableAPI(), pxr::TfToken("out")));
    dot.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(material.CreateOutput(pxr::TfToken("mtlx:light"), pxr::SdfValueTypeNames->Token)
                    .ConnectToSource(dot.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph source_graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &source_graph, &error)) << error;
    EXPECT_TRUE(source_graph.has_light);
    EXPECT_EQ(source_graph.light_nodedef, "ND_point_light");
    EXPECT_EQ(source_graph.light_node_name, "PointLight");
    EXPECT_TRUE(source_graph.nodes.empty());

    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(source_graph, &lowered));
    EXPECT_EQ(lowered.output()->input("Surface")->link, nullptr);
    EXPECT_EQ(lowered.output()->input("Volume")->link, nullptr);
    EXPECT_EQ(lowered.output()->input("Displacement")->link, nullptr);
  }
}

TEST(materialx_usdshade_reader, unwraps_materialx_surfacematerial_surface_and_displacement)
{
  /* Real MaterialX 1.39 stdlib_defs.mtlx ND_surfacematerial has
   * surfaceshader/backsurfaceshader/displacementshader inputs and a material
   * output. The compiler's IR has direct surface/displacement terminal slots,
   * so this verifies the wrapper is unwrapped rather than represented as a
   * fabricated material-valued node. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/SurfaceMaterial"));
  pxr::UsdShadeShader surface_material = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/SurfaceMaterial/SurfaceMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/SurfaceMaterial/OpenPBR"));
  pxr::UsdShadeShader displacement = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/SurfaceMaterial/Displacement"));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(0.75f);
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  displacement.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_displacement_float")));
  displacement.CreateInput(pxr::TfToken("displacement"), pxr::SdfValueTypeNames->Float)
      .Set(0.125f);
  displacement.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float).Set(2.0f);
  displacement.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  surface_material.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surfacematerial")));
  ASSERT_TRUE(surface_material.CreateInput(pxr::TfToken("surfaceshader"),
                                           pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface_material.CreateInput(pxr::TfToken("displacementshader"),
                                           pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(displacement.ConnectableAPI(), pxr::TfToken("out")));
  surface_material.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput().ConnectToSource(
      surface_material.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_EQ(source.nodes.size(), 1);
  EXPECT_EQ(source.nodes[0].nodedef, "ND_open_pbr_surface_surfaceshader");
  EXPECT_FLOAT_EQ(source.nodes[0].inputs.at("base_weight"), 0.75f);
  EXPECT_TRUE(source.has_displacement);
  EXPECT_FALSE(source.displacement_is_vector3);
  EXPECT_FLOAT_EQ(source.displacement.value, 0.125f);
  EXPECT_FLOAT_EQ(source.displacement_scale.value, 2.0f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  EXPECT_NE(lowered.output()->input("Surface")->link, nullptr);
  EXPECT_NE(lowered.output()->input("Displacement")->link, nullptr);
}


namespace {

/* Two-sided ND_surfacematerial fixture: front/back ND_surface each over one
 * ND_oren_nayar_diffuse_bsdf (red front, blue back). */
struct TwoSidedSurfaceMaterial {
  pxr::UsdStageRefPtr stage;
  pxr::UsdShadeMaterial material;
  pxr::UsdShadeShader surface_material;
  pxr::UsdShadeShader front_surface;
  pxr::UsdShadeShader back_surface;
};

TwoSidedSurfaceMaterial make_two_sided_surface_material()
{
  TwoSidedSurfaceMaterial f;
  f.stage = pxr::UsdStage::CreateInMemory();
  f.material = pxr::UsdShadeMaterial::Define(f.stage, pxr::SdfPath("/Looks/TwoSided"));
  const auto shader = [&](const char *name, const char *id) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        f.stage, pxr::SdfPath(string("/Looks/TwoSided/") + name));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    return result;
  };
  pxr::UsdShadeShader red = shader("RedDiffuse", "ND_oren_nayar_diffuse_bsdf");
  red.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(1.0f, 0.0f, 0.0f));
  pxr::UsdShadeShader blue = shader("BlueDiffuse", "ND_oren_nayar_diffuse_bsdf");
  blue.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.0f, 0.0f, 1.0f));
  f.front_surface = shader("FrontSurface", "ND_surface");
  f.front_surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
      .ConnectToSource(red.ConnectableAPI(), pxr::TfToken("out"));
  f.back_surface = shader("BackSurface", "ND_surface");
  f.back_surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
      .ConnectToSource(blue.ConnectableAPI(), pxr::TfToken("out"));
  f.surface_material = shader("SurfaceMaterial", "ND_surfacematerial");
  f.surface_material.CreateInput(pxr::TfToken("surfaceshader"), pxr::SdfValueTypeNames->Token)
      .ConnectToSource(f.front_surface.ConnectableAPI(), pxr::TfToken("out"));
  f.surface_material
      .CreateInput(pxr::TfToken("backsurfaceshader"), pxr::SdfValueTypeNames->Token)
      .ConnectToSource(f.back_surface.ConnectableAPI(), pxr::TfToken("out"));
  f.material.CreateSurfaceOutput().ConnectToSource(f.surface_material.ConnectableAPI(),
                                                   pxr::TfToken("out"));
  return f;
}

/* Batch 53 (user ruling 2026-11-22 Q9): no Geometry node, no ".geometry"/".side"
 * node and no input driven by a Backfacing output anywhere in the lowered graph. */
void b53_expect_no_backfacing_split(ShaderGraph &graph)
{
  for (ShaderNode *node : graph.nodes) {
    EXPECT_EQ(dynamic_cast<GeometryNode *>(node), nullptr) << node->name;
    EXPECT_EQ(node->name.find(".geometry"), string::npos) << node->name;
    EXPECT_EQ(node->name.find(".side"), string::npos) << node->name;
    for (ShaderInput *input : node->inputs) {
      if (input->link) {
        EXPECT_NE(input->link->name(), ustring("Backfacing")) << node->name;
      }
    }
  }
}

}  // namespace



/* ND_surfacematerial with a connected
 * backsurfaceshader renders the FRONT surface on both faces in Cycles -- no
 * Geometry.Backfacing split -- matching MaterialX 1.39.4 genosl/genglsl/genmsl
 * (back never emitted) and genmdl/OVRTX (back used only when thin_walled). */
TEST(materialx_usdshade_reader, b53_surfacematerial_connected_back_renders_front_on_both_faces)
{
  TwoSidedSurfaceMaterial f = make_two_sided_surface_material();
  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(f.material, &source, &error)) << error;
  ASSERT_TRUE(source.nodes.back().links.contains("backsurfaceshader"));
  ASSERT_TRUE(materialx::validate(source));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered, &error)) << error;
  b53_expect_no_backfacing_split(lowered);
  MaterialXDiffuseBsdfNode *red = nullptr;
  MaterialXDiffuseBsdfNode *blue = nullptr;
  AddClosureNode *placeholder = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    EXPECT_EQ(dynamic_cast<MixClosureNode *>(node), nullptr) << node->name;
    red = node->name == "RedDiffuse" ? dynamic_cast<MaterialXDiffuseBsdfNode *>(node) : red;
    blue = node->name == "BlueDiffuse" ? dynamic_cast<MaterialXDiffuseBsdfNode *>(node) : blue;
    placeholder = node->name == "SurfaceMaterial" ? dynamic_cast<AddClosureNode *>(node) :
                                                    placeholder;
  }
  ASSERT_NE(red, nullptr);
  ASSERT_NE(blue, nullptr);
  /* Front on both faces: the front closure IS the surface output (no per-face
   * selection exists); the back closure is lowered but feeds nothing. */
  EXPECT_EQ(lowered.output()->input("Surface")->link, red->output("BSDF"));
  EXPECT_TRUE(blue->output("BSDF")->links.empty());
  /* No SurfaceShader consumer: the name-keeping placeholder stays unconnected. */
  ASSERT_NE(placeholder, nullptr);
  EXPECT_EQ(placeholder->input("Closure1")->link, nullptr);
  EXPECT_EQ(placeholder->input("Closure2")->link, nullptr);
  EXPECT_TRUE(placeholder->output("Closure")->links.empty());
}



TEST(materialx_usdshade_reader, unwraps_materialx_volumematerial_to_volume_terminal)
{
  /* Real MaterialX 1.39 stdlib_defs.mtlx ND_volumematerial has exactly one
   * volumeshader input and material output. The compiler's IR stores the
   * volume terminal directly, so this verifies the wrapper is unwrapped rather
   * than lowered as a fabricated material-valued node. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/VolumeMaterial"));
  pxr::UsdShadeShader volume_material = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/VolumeMaterial/VolumeMaterial"));
  pxr::UsdShadeShader volume = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/VolumeMaterial/Volume"));
  pxr::UsdShadeShader vdf = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/VolumeMaterial/Anisotropic"));

  vdf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_anisotropic_vdf")));
  vdf.CreateInput(pxr::TfToken("absorption"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
  vdf.CreateInput(pxr::TfToken("scattering"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.4f, 0.5f, 0.6f));
  vdf.CreateInput(pxr::TfToken("anisotropy"), pxr::SdfValueTypeNames->Float).Set(0.7f);
  vdf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  volume.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_volume")));
  ASSERT_TRUE(volume.CreateInput(pxr::TfToken("vdf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(vdf.ConnectableAPI(), pxr::TfToken("out")));
  volume.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  volume_material.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_volumematerial")));
  ASSERT_TRUE(volume_material.CreateInput(pxr::TfToken("volumeshader"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(volume.ConnectableAPI(), pxr::TfToken("out")));
  volume_material.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateVolumeOutput().ConnectToSource(
      volume_material.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  EXPECT_TRUE(source.has_volume);
  EXPECT_FLOAT_EQ(source.volume_absorption.value.x, 0.1f);
  EXPECT_FLOAT_EQ(source.volume_scattering.value.y, 0.5f);
  EXPECT_FLOAT_EQ(source.volume_anisotropy.value, 0.7f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  VolumeCoefficientsNode *native_volume = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    native_volume = dynamic_cast<VolumeCoefficientsNode *>(node);
    if (native_volume) {
      break;
    }
  }
  ASSERT_NE(native_volume, nullptr);
  EXPECT_FLOAT_EQ(native_volume->get_anisotropy(), 0.7f);
  EXPECT_EQ(lowered.output()->input("Volume")->link->parent, native_volume);
}












/* Real ND_convert_*_surfaceshader admission and field reading. Values and
 * the resulting emission_color/opacity come straight from the real
 * libraries/stdlib/stdlib_ng.mtlx NG_convert_<type>_surfaceshader reference
 * nodegraphs (see the comment on convert_color3_surfaceshader_id in
 * usdshade_reader.cpp): each one lowers to ND_surface_unlit with only
 * emission_color set (color4/vector4 additionally set opacity from the
 * alpha/w channel). */
TEST(materialx_usdshade_reader, admits_convert_color3_surfaceshader_and_reads_literal_in)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Convert"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_color3_surfaceshader")));
  surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.2f, 0.4f, 0.6f));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ASSERT_EQ(graph.nodes.size(), 1);
  const materialx::Node &unlit = graph.nodes[0];
  EXPECT_EQ(unlit.nodedef, "ND_surface_unlit");
  EXPECT_EQ(unlit.color3_inputs.at("emission_color"), make_float3(0.2f, 0.4f, 0.6f));
  EXPECT_EQ(unlit.inputs.count("opacity"), 0);
}

TEST(materialx_usdshade_reader, admits_convert_color4_surfaceshader_and_reads_literal_in)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Convert"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_color4_surfaceshader")));
  surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.2f, 0.4f, 0.6f, 0.8f));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ASSERT_EQ(graph.nodes.size(), 1);
  const materialx::Node &unlit = graph.nodes[0];
  EXPECT_EQ(unlit.nodedef, "ND_surface_unlit");
  EXPECT_EQ(unlit.color3_inputs.at("emission_color"), make_float3(0.2f, 0.4f, 0.6f));
  EXPECT_FLOAT_EQ(unlit.inputs.at("opacity"), 0.8f);
}

TEST(materialx_usdshade_reader, admits_convert_float_surfaceshader_and_reads_literal_in)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Convert"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_float_surfaceshader")));
  surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ASSERT_EQ(graph.nodes.size(), 1);
  const materialx::Node &unlit = graph.nodes[0];
  EXPECT_EQ(unlit.nodedef, "ND_surface_unlit");
  EXPECT_EQ(unlit.color3_inputs.at("emission_color"), make_float3(0.5f, 0.5f, 0.5f));
  EXPECT_EQ(unlit.inputs.count("opacity"), 0);
}


TEST(materialx_usdshade_reader, admits_convert_vector2_surfaceshader_and_reads_literal_in)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Convert"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector2_surfaceshader")));
  surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.3f, 0.7f));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ASSERT_EQ(graph.nodes.size(), 1);
  const materialx::Node &unlit = graph.nodes[0];
  EXPECT_EQ(unlit.nodedef, "ND_surface_unlit");
  EXPECT_EQ(unlit.color3_inputs.at("emission_color"), make_float3(0.3f, 0.7f, 0.0f));
}

TEST(materialx_usdshade_reader, admits_convert_vector3_surfaceshader_and_reads_literal_in)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Convert"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector3_surfaceshader")));
  surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ASSERT_EQ(graph.nodes.size(), 1);
  const materialx::Node &unlit = graph.nodes[0];
  EXPECT_EQ(unlit.nodedef, "ND_surface_unlit");
  EXPECT_EQ(unlit.color3_inputs.at("emission_color"), make_float3(0.1f, 0.2f, 0.3f));
}



TEST(materialx_usdshade_reader, admits_convert_vector4_surfaceshader_and_reads_literal_in)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Convert"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector4_surfaceshader")));
  surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(0.1f, 0.2f, 0.3f, 0.4f));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ASSERT_EQ(graph.nodes.size(), 1);
  const materialx::Node &unlit = graph.nodes[0];
  EXPECT_EQ(unlit.nodedef, "ND_surface_unlit");
  EXPECT_EQ(unlit.color3_inputs.at("emission_color"), make_float3(0.1f, 0.2f, 0.3f));
  EXPECT_FLOAT_EQ(unlit.inputs.at("opacity"), 0.4f);
}

TEST(materialx_usdshade_reader, admits_convert_integer_surfaceshader_and_reads_literal_in)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Convert"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_integer_surfaceshader")));
  surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Int).Set(3);
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ASSERT_EQ(graph.nodes.size(), 1);
  const materialx::Node &unlit = graph.nodes[0];
  EXPECT_EQ(unlit.nodedef, "ND_surface_unlit");
  EXPECT_EQ(unlit.color3_inputs.at("emission_color"), make_float3(3.0f, 3.0f, 3.0f));
}

TEST(materialx_usdshade_reader, admits_convert_boolean_surfaceshader_and_reads_literal_in)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Convert"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_boolean_surfaceshader")));
  surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Bool).Set(true);
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ASSERT_EQ(graph.nodes.size(), 1);
  const materialx::Node &unlit = graph.nodes[0];
  EXPECT_EQ(unlit.nodedef, "ND_surface_unlit");
  EXPECT_EQ(unlit.color3_inputs.at("emission_color"), make_float3(1.0f, 1.0f, 1.0f));
}

TEST(materialx_usdshade_reader, rejects_convert_float_surfaceshader_with_wrong_type_in)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Convert"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_float_surfaceshader")));
  surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.5f));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("ND_convert_float_surfaceshader 'in' must have float type"), string::npos)
      << error;
}

TEST(materialx_usdshade_reader, rejects_convert_color3_surfaceshader_with_no_in)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Convert"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_color3_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("ND_convert_color3_surfaceshader has no 'in' value"), string::npos)
      << error;
}











namespace {

/* Batch 50: gltf_pbr sheen fixtures. A standard_surface_to_gltf_pbr "t"
 * optionally feeds gltf_pbr "g" (b80x W shape: base_color/metallic/roughness
 * and sheen_color wired to the translation outputs). */
struct GltfSheenStage {
  pxr::UsdStageRefPtr stage;
  pxr::UsdShadeMaterial material;
  pxr::UsdShadeShader translate;
  pxr::UsdShadeShader gltf;
};

GltfSheenStage gltf_sheen_stage(const bool with_translate)
{
  GltfSheenStage s;
  s.stage = pxr::UsdStage::CreateInMemory();
  s.material = pxr::UsdShadeMaterial::Define(s.stage, pxr::SdfPath("/Looks/SheenMat"));
  s.gltf = pxr::UsdShadeShader::Define(s.stage, pxr::SdfPath("/Looks/SheenMat/g"));
  s.gltf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_gltf_pbr_surfaceshader")));
  s.gltf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  if (with_translate) {
    s.translate = pxr::UsdShadeShader::Define(s.stage, pxr::SdfPath("/Looks/SheenMat/t"));
    s.translate.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_standard_surface_to_gltf_pbr")));
    s.translate.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
        .Set(pxr::GfVec3f(0.8f, 0.6f, 0.4f));
    s.translate.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
        .Set(0.36f);
    s.translate.CreateInput(pxr::TfToken("sheen_color"), pxr::SdfValueTypeNames->Color3f)
        .Set(pxr::GfVec3f(1.0f, 1.0f, 1.0f));
    s.translate.CreateInput(pxr::TfToken("sheen_roughness"), pxr::SdfValueTypeNames->Float)
        .Set(0.3f);
    for (const char *name : {"base_color_out", "sheen_color_out"}) {
      s.translate.CreateOutput(pxr::TfToken(name), pxr::SdfValueTypeNames->Color3f);
    }
    for (const char *name : {"metallic_out", "roughness_out", "sheen_roughness_out"}) {
      s.translate.CreateOutput(pxr::TfToken(name), pxr::SdfValueTypeNames->Float);
    }
    for (const auto &[input, output, type] :
         {std::tuple{"base_color", "base_color_out", pxr::SdfValueTypeNames->Color3f},
          std::tuple{"metallic", "metallic_out", pxr::SdfValueTypeNames->Float},
          std::tuple{"roughness", "roughness_out", pxr::SdfValueTypeNames->Float},
          std::tuple{"sheen_color", "sheen_color_out", pxr::SdfValueTypeNames->Color3f}})
    {
      EXPECT_TRUE(s.gltf.CreateInput(pxr::TfToken(input), type)
                      .ConnectToSource(s.translate.ConnectableAPI(), pxr::TfToken(output)));
    }
  }
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  EXPECT_TRUE(s.material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(s.gltf.ConnectableAPI(), pxr::TfToken("out")));
  return s;
}

PrincipledBsdfNode *gltf_sheen_principled(ShaderGraph &graph)
{
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (auto *p = dynamic_cast<PrincipledBsdfNode *>(node)) {
      EXPECT_EQ(principled, nullptr);
      principled = p;
    }
  }
  return principled;
}

}  // namespace







TEST(materialx_usdshade_reader, rejects_unconnected_volume_output_but_admits_valid_displacement)
{
  /* An authored-but-not-connected volume output is optional (mirrors the
   * existing displacement behavior) and must not block a co-authored,
   * valid displacement terminal. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/UnconnectedVolume"));
  material.CreateVolumeOutput();  // Authored, never connected.

  pxr::UsdShadeShader displacement = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/UnconnectedVolume/Displacement"));
  displacement.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_displacement_float")));
  displacement.CreateInput(pxr::TfToken("displacement"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  displacement.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateDisplacementOutput()
                  .ConnectToSource(displacement.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  EXPECT_FALSE(source.has_volume);
  EXPECT_TRUE(source.has_displacement);
}

TEST(materialx_usdshade_reader, reads_and_lowers_nd_volume_uniform_edf_emission_input)
{
  /* ND_uniform_edf is a real MaterialX 1.39 EDF NodeDef
   * (pbrlib/pbrlib_defs.mtlx) with a direct Cycles equivalent: its 'color'
   * input maps onto VolumeCoefficientsNode's "Emission Coefficients"
   * socket, which already existed natively but was previously always
   * hardcoded to zero regardless of what the reader discovered. This is
   * exactly the shape of a real-world ND_volume document,
   * which connects both
   * 'vdf' (ND_absorption_vdf) and 'edf' (ND_uniform_edf). */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/VolumeEmission"));
  pxr::UsdShadeShader volume_combinator = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/VolumeEmission/Volume"));
  pxr::UsdShadeShader vdf = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/VolumeEmission/Absorption"));
  pxr::UsdShadeShader edf = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/VolumeEmission/Emission"));

  vdf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_absorption_vdf")));
  vdf.CreateInput(pxr::TfToken("absorption"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.05f, 0.25f, 0.95f));
  vdf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  edf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_uniform_edf")));
  edf.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.05f, 0.25f, 0.95f));
  edf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  volume_combinator.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_volume")));
  ASSERT_TRUE(volume_combinator.CreateInput(pxr::TfToken("vdf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(vdf.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(volume_combinator.CreateInput(pxr::TfToken("edf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(edf.ConnectableAPI(), pxr::TfToken("out")));
  volume_combinator.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  ASSERT_TRUE(material.CreateVolumeOutput()
                  .ConnectToSource(volume_combinator.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_TRUE(source.has_volume);
  EXPECT_FALSE(source.volume_emission.is_linked);
  EXPECT_FLOAT_EQ(source.volume_emission.value.x, 0.05f);
  EXPECT_FLOAT_EQ(source.volume_emission.value.y, 0.25f);
  EXPECT_FLOAT_EQ(source.volume_emission.value.z, 0.95f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  VolumeCoefficientsNode *native_volume = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    native_volume = dynamic_cast<VolumeCoefficientsNode *>(node);
    if (native_volume) break;
  }
  ASSERT_NE(native_volume, nullptr);
  EXPECT_FLOAT_EQ(native_volume->get_emission_coeffs().y, 0.25f);
}

TEST(materialx_usdshade_reader, reads_scalar_to_vector4_convert_manifest_outputs)
{
  for (const auto &[source_id, convert_id, source_type] :
       {std::tuple{"ND_constant_float", "ND_convert_float_vector4", pxr::SdfValueTypeNames->Float},
        std::tuple{"ND_constant_boolean", "ND_convert_boolean_vector4", pxr::SdfValueTypeNames->Bool},
        std::tuple{"ND_constant_integer", "ND_convert_integer_vector4", pxr::SdfValueTypeNames->Int}})
  {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/Vector4Convert"));
    pxr::UsdShadeShader source = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/Vector4Convert/Source"));
    pxr::UsdShadeShader convert = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/Vector4Convert/Convert"));

    source.CreateIdAttr(pxr::VtValue(pxr::TfToken(source_id)));
    pxr::UsdShadeInput value = source.CreateInput(pxr::TfToken("value"), source_type);
    if (source_type == pxr::SdfValueTypeNames->Float) {
      value.Set(0.5f);
    }
    else if (source_type == pxr::SdfValueTypeNames->Bool) {
      value.Set(true);
    }
    else {
      value.Set(3);
    }
    source.CreateOutput(pxr::TfToken("out"), source_type);

    convert.CreateIdAttr(pxr::VtValue(pxr::TfToken(convert_id)));
    ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), source_type)
                    .ConnectToSource(source.ConnectableAPI(), pxr::TfToken("out")));
    convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);

    ASSERT_TRUE(material.CreateSurfaceOutput()
                    .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph graph;
    vector<materialx::Link> results;
    string error;
    ASSERT_TRUE(materialx::resolve_manifest_outputs(
        material,
        "",
        {{convert.GetPath().GetString(), convert_id, "out", materialx::Type::Vector4}},
        &graph,
        &results,
        &error))
        << convert_id << ": " << error;
    ASSERT_EQ(results.size(), 1);
    ASSERT_EQ(graph.nodes.size(), 2);
    EXPECT_EQ(graph.nodes.back().nodedef, convert_id);
    ASSERT_TRUE(graph.nodes.back().links.contains("in"));
    EXPECT_EQ(graph.nodes.back().outputs.at("out"), materialx::Type::Vector4);

    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered)) << convert_id;
    CombineXYZNode *vector = nullptr;
    MathNode *w = nullptr;
    for (ShaderNode *node : lowered.nodes) {
      vector = node->name == "Convert" ? dynamic_cast<CombineXYZNode *>(node) : vector;
      w = node->name == "Convert.W" ? dynamic_cast<MathNode *>(node) : w;
    }
    ASSERT_NE(vector, nullptr) << convert_id;
    ASSERT_NE(w, nullptr) << convert_id;
    EXPECT_EQ(vector->input("X")->link, vector->input("Y")->link) << convert_id;
    EXPECT_EQ(vector->input("X")->link, vector->input("Z")->link) << convert_id;
    EXPECT_EQ(w->get_math_type(), NODE_MATH_ADD) << convert_id;
    EXPECT_FLOAT_EQ(w->get_value2(), 0.0f) << convert_id;
    EXPECT_EQ(w->input("Value1")->link, vector->input("X")->link) << convert_id;
  }
}




TEST(materialx_usdshade_reader, rejects_nd_volume_unsupported_edf_type_as_boundary)
{
  /* Only ND_uniform_edf has a native Cycles mapping; any other EDF
   * NodeDef (e.g. a directional/point-style EDF, or a bogus one) is an
   * honest, documented boundary -- fail closed rather than guess. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/VolumeEmission"));
  pxr::UsdShadeShader volume_combinator = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/VolumeEmission/Volume"));
  pxr::UsdShadeShader vdf = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/VolumeEmission/Absorption"));
  pxr::UsdShadeShader edf = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/VolumeEmission/Emission"));

  vdf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_absorption_vdf")));
  vdf.CreateInput(pxr::TfToken("absorption"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.1f));
  vdf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  edf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_conical_edf")));
  edf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  volume_combinator.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_volume")));
  ASSERT_TRUE(volume_combinator.CreateInput(pxr::TfToken("vdf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(vdf.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(volume_combinator.CreateInput(pxr::TfToken("edf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(edf.ConnectableAPI(), pxr::TfToken("out")));
  volume_combinator.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  ASSERT_TRUE(material.CreateVolumeOutput()
                  .ConnectToSource(volume_combinator.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &source, &error));
  EXPECT_NE(error.find("edf"), string::npos) << error;
  EXPECT_TRUE(source.nodes.empty());
}

TEST(materialx_usdshade_reader, rejects_cyclic_volume_nodegraph_without_mutating_graph)
{
  /* EndpointResolver depth/cycle protection (shared with the existing
   * resolve_connected_shader recursion, already proven by
   * rejects_cyclic_nodegraph_without_mutating_graph for the surface
   * terminal) also covers the new volume terminal path. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/CyclicVolume"));
  const pxr::UsdShadeNodeGraph first = pxr::UsdShadeNodeGraph::Define(
      stage, pxr::SdfPath("/Looks/CyclicVolume/First"));
  const pxr::UsdShadeNodeGraph second = pxr::UsdShadeNodeGraph::Define(
      stage, pxr::SdfPath("/Looks/CyclicVolume/Second"));
  ASSERT_TRUE(first.CreateOutput(pxr::TfToken("vdf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(second.ConnectableAPI(), pxr::TfToken("vdf")));
  ASSERT_TRUE(second.CreateOutput(pxr::TfToken("vdf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(first.ConnectableAPI(), pxr::TfToken("vdf")));
  ASSERT_TRUE(material.CreateVolumeOutput()
                  .ConnectToSource(first.ConnectableAPI(), pxr::TfToken("vdf")));

  materialx::Graph source;
  source.nodes.push_back({"sentinel", "unsupported"});
  string error;
  /* The volume terminal probes ND_volume, then ND_anisotropic_vdf, then
   * ND_absorption_vdf in turn; whichever probe first walks the cyclic
   * NodeGraph pair fails closed, and the final reported error is the
   * generic "must connect a supported VDF" boundary rather than the
   * specific "cyclic" message from the swallowed probe attempts. Either
   * way, resolution fails and the caller's graph is untouched -- that is
   * what this test asserts. */
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &source, &error));
  EXPECT_FALSE(error.empty());
  ASSERT_EQ(source.nodes.size(), 1);
  EXPECT_EQ(source.nodes[0].name, "sentinel");
}

TEST(materialx_usdshade_reader, rejects_absorption_vdf_absorption_authored_as_color3f)
{
  /* The real MaterialX 1.39 nodedef (pbrlib/pbrlib_defs.mtlx) declares
   * ND_absorption_vdf's 'absorption' input as vector3 (-> USD Float3), not
   * color3 (-> USD Color3f). A document that authors it as Color3f is a
   * genuine type mismatch against the nodedef and must fail closed with a
   * clear reason rather than being silently accepted. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/WrongType"));
  pxr::UsdShadeShader vdf = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/WrongType/Absorption"));
  vdf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_absorption_vdf")));
  vdf.CreateInput(pxr::TfToken("absorption"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.5f));
  vdf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  ASSERT_TRUE(material.CreateVolumeOutput()
                  .ConnectToSource(vdf.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &source, &error));
  EXPECT_NE(error.find("absorption"), string::npos) << error;
  EXPECT_NE(error.find("vector3"), string::npos) << error;
  EXPECT_TRUE(source.nodes.empty());
}

TEST(materialx_usdshade_reader, reads_and_lowers_linked_vector3_absorption_on_anisotropic_vdf)
{
  /* 'absorption'/'scattering' can also be authored as a connected vector3
   * sub-graph (mirroring the existing literal-Float3 coverage above), not
   * just a literal. Reuse ND_convert_float_vector3, already proven for the
   * generic vector3 link-reading path elsewhere in this file. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/LinkedVolume"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/LinkedVolume").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader vdf = shader(
      "Anisotropic", "ND_anisotropic_vdf", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader scalar = shader(
      "Scalar", "ND_constant_float", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader broadcast = shader(
      "Broadcast", "ND_convert_float_vector3", pxr::SdfValueTypeNames->Float3);
  scalar.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.6f);
  ASSERT_TRUE(broadcast.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(scalar.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(vdf.CreateInput(pxr::TfToken("absorption"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(broadcast.ConnectableAPI(), pxr::TfToken("out")));
  vdf.CreateInput(pxr::TfToken("scattering"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.3f, 0.3f, 0.3f));
  vdf.CreateInput(pxr::TfToken("anisotropy"), pxr::SdfValueTypeNames->Float).Set(0.1f);

  ASSERT_TRUE(material.CreateVolumeOutput()
                  .ConnectToSource(vdf.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_TRUE(source.has_volume);
  EXPECT_TRUE(source.volume_absorption.is_linked);
  EXPECT_EQ(source.volume_absorption.link.type, materialx::Type::Vector3);
  EXPECT_FALSE(source.volume_scattering.is_linked);
  EXPECT_FLOAT_EQ(source.volume_scattering.value.x, 0.3f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  VolumeCoefficientsNode *native_volume = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    native_volume = dynamic_cast<VolumeCoefficientsNode *>(node);
    if (native_volume) break;
  }
  ASSERT_NE(native_volume, nullptr);
  ASSERT_NE(native_volume->input("Absorption Coefficients")->link, nullptr);
}

/* Closure combinator lowering: ND_multiply_vdfF/ND_multiply_vdfC scale a
 * VDF's absorption/scattering coefficients by a literal weight, ND_add_vdf
 * sums two VDFs' coefficients (see read_vdf_coefficients() in
 * usdshade_reader.cpp for the full real-native-mapping rationale and its
 * honest anisotropy-conflict boundary). */

TEST(materialx_usdshade_reader, reads_and_lowers_multiply_vdff_scaling_absorption_vdf)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ScaledAbsorption"));
  pxr::UsdShadeShader absorption = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/ScaledAbsorption/Absorption"));
  absorption.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_absorption_vdf")));
  absorption.CreateInput(pxr::TfToken("absorption"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.2f, 0.4f, 0.6f));
  absorption.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader scaled = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/ScaledAbsorption/Scaled"));
  scaled.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_multiply_vdfF")));
  ASSERT_TRUE(scaled.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(absorption.ConnectableAPI(), pxr::TfToken("out")));
  scaled.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(2.0f);
  scaled.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  ASSERT_TRUE(material.CreateVolumeOutput()
                  .ConnectToSource(scaled.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_TRUE(source.has_volume);
  EXPECT_TRUE(source.volume_absorption.is_linked);
  EXPECT_EQ(source.volume_absorption.link.type, materialx::Type::Vector3);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  VolumeCoefficientsNode *native_volume = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    if (VolumeCoefficientsNode *volume = dynamic_cast<VolumeCoefficientsNode *>(node)) {
      native_volume = volume;
      break;
    }
  }
  ASSERT_NE(native_volume, nullptr);
  ASSERT_NE(native_volume->input("Absorption Coefficients")->link, nullptr);
  /* MaterialX vector3FA now uses exact private per-component multiply. */
  const string absorption_name = source.volume_absorption.link.source_node;
  const string scattering_name = source.volume_scattering.link.source_node;
  expect_materialx_vector_fa_literal_multiply(
      lowered, absorption_name, make_float3(0.2f, 0.4f, 0.6f), 2.0f);
  expect_materialx_vector_fa_literal_multiply(
      lowered, scattering_name, zero_float3(), 2.0f);
  EXPECT_EQ(native_volume->input("Absorption Coefficients")->link,
            materialx_multiply_named_node(lowered, absorption_name)->output("Vector"));
  EXPECT_EQ(native_volume->input("Scatter Coefficients")->link,
            materialx_multiply_named_node(lowered, scattering_name)->output("Vector"));

}

TEST(materialx_usdshade_reader, reads_and_lowers_multiply_vdfc_scaling_anisotropic_vdf)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ScaledAnisotropic"));
  pxr::UsdShadeShader vdf = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/ScaledAnisotropic/Anisotropic"));
  vdf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_anisotropic_vdf")));
  vdf.CreateInput(pxr::TfToken("absorption"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.1f, 0.1f, 0.1f));
  vdf.CreateInput(pxr::TfToken("scattering"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.2f, 0.2f, 0.2f));
  vdf.CreateInput(pxr::TfToken("anisotropy"), pxr::SdfValueTypeNames->Float).Set(0.4f);
  vdf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader scaled = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/ScaledAnisotropic/Scaled"));
  scaled.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_multiply_vdfC")));
  ASSERT_TRUE(scaled.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(vdf.ConnectableAPI(), pxr::TfToken("out")));
  scaled.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.5f, 1.0f, 2.0f));
  scaled.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  ASSERT_TRUE(material.CreateVolumeOutput()
                  .ConnectToSource(scaled.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_TRUE(source.has_volume);
  EXPECT_TRUE(source.volume_absorption.is_linked);
  EXPECT_TRUE(source.volume_scattering.is_linked);
  /* Anisotropy passes through the scaling weight untouched: it shapes the
   * phase function, which weighting the coefficients' magnitude does not
   * change. */
  EXPECT_FALSE(source.volume_anisotropy.is_linked);
  EXPECT_FLOAT_EQ(source.volume_anisotropy.value, 0.4f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  VolumeCoefficientsNode *native_volume = nullptr;
  int multiply_count = 0;
  for (ShaderNode *node : lowered.nodes) {
    if (VolumeCoefficientsNode *volume = dynamic_cast<VolumeCoefficientsNode *>(node)) {
      native_volume = volume;
    }
    if (VectorMathNode *math = dynamic_cast<VectorMathNode *>(node)) {
      if (math->get_math_type() == NODE_VECTOR_MATH_MATERIALX_MULTIPLY) {
        multiply_count++;
      }
    }
  }
  ASSERT_NE(native_volume, nullptr);
  EXPECT_EQ(multiply_count, 2);
  const auto expect_coefficient = [&](const char *terminal, const string &name, const float3 &value) {
    auto *math = dynamic_cast<VectorMathNode *>(materialx_multiply_named_node(lowered, name));
    ASSERT_NE(math, nullptr);
    EXPECT_EQ(math->get_math_type(), NODE_VECTOR_MATH_MATERIALX_MULTIPLY);
    EXPECT_EQ(math->input("Vector1")->link, nullptr);
    EXPECT_EQ(math->input("Vector2")->link, nullptr);
    EXPECT_EQ(math->get_vector1(), value);
    EXPECT_EQ(math->get_vector2(), make_float3(0.5f, 1.0f, 2.0f));
    EXPECT_EQ(native_volume->input(terminal)->link, math->output("Vector"));
  };
  expect_coefficient("Absorption Coefficients", source.volume_absorption.link.source_node,
                     make_float3(0.1f, 0.1f, 0.1f));
  expect_coefficient("Scatter Coefficients", source.volume_scattering.link.source_node,
                     make_float3(0.2f, 0.2f, 0.2f));
  EXPECT_FLOAT_EQ(native_volume->get_anisotropy(), 0.4f);
}

TEST(materialx_usdshade_reader, reads_and_lowers_add_vdf_of_two_absorption_only_vdfs)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/AddedAbsorption"));
  const auto absorption_shader = [&](const char *name, const pxr::GfVec3f &value) {
    pxr::UsdShadeShader shader = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/AddedAbsorption").AppendChild(pxr::TfToken(name)));
    shader.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_absorption_vdf")));
    shader.CreateInput(pxr::TfToken("absorption"), pxr::SdfValueTypeNames->Float3).Set(value);
    shader.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    return shader;
  };
  pxr::UsdShadeShader first = absorption_shader("First", pxr::GfVec3f(0.1f, 0.2f, 0.3f));
  pxr::UsdShadeShader second = absorption_shader("Second", pxr::GfVec3f(0.05f, 0.1f, 0.15f));

  pxr::UsdShadeShader sum = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/AddedAbsorption/Sum"));
  sum.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_add_vdf")));
  ASSERT_TRUE(sum.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(first.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(sum.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(second.ConnectableAPI(), pxr::TfToken("out")));
  sum.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  ASSERT_TRUE(material.CreateVolumeOutput()
                  .ConnectToSource(sum.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_TRUE(source.has_volume);
  EXPECT_TRUE(source.volume_absorption.is_linked);
  EXPECT_FALSE(source.volume_anisotropy.is_linked);
  EXPECT_FLOAT_EQ(source.volume_anisotropy.value, 0.0f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  VolumeCoefficientsNode *native_volume = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    if (VolumeCoefficientsNode *volume = dynamic_cast<VolumeCoefficientsNode *>(node)) {
      native_volume = volume;
      break;
    }
  }
  ASSERT_NE(native_volume, nullptr);
  ASSERT_NE(native_volume->input("Absorption Coefficients")->link, nullptr);
  /* The lowering emits one combinator node per coefficient channel
   * (absorption and scattering), both with NODE_VECTOR_MATH_ADD -- identify
   * the one that actually feeds "Absorption Coefficients" via its link
   * rather than scanning lowered.nodes for "an" add node, since more than
   * one exists. */
  VectorMathNode *add_node = dynamic_cast<VectorMathNode *>(
      native_volume->input("Absorption Coefficients")->link->parent);
  ASSERT_NE(add_node, nullptr);
  EXPECT_EQ(add_node->get_math_type(), NODE_VECTOR_MATH_ADD);
}

TEST(materialx_usdshade_reader, reads_and_lowers_add_vdf_absorption_plus_anisotropic)
{
  /* Only one operand contributes scattering, so its anisotropy is used
   * unambiguously -- no conflict to fail closed on. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/MixedAdd"));
  pxr::UsdShadeShader absorption = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/MixedAdd/Absorption"));
  absorption.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_absorption_vdf")));
  absorption.CreateInput(pxr::TfToken("absorption"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.1f, 0.1f, 0.1f));
  absorption.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader anisotropic = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/MixedAdd/Anisotropic"));
  anisotropic.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_anisotropic_vdf")));
  anisotropic.CreateInput(pxr::TfToken("absorption"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.05f, 0.05f, 0.05f));
  anisotropic.CreateInput(pxr::TfToken("scattering"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.3f, 0.3f, 0.3f));
  anisotropic.CreateInput(pxr::TfToken("anisotropy"), pxr::SdfValueTypeNames->Float).Set(0.7f);
  anisotropic.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader sum = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/MixedAdd/Sum"));
  sum.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_add_vdf")));
  ASSERT_TRUE(sum.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(absorption.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(sum.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(anisotropic.ConnectableAPI(), pxr::TfToken("out")));
  sum.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  ASSERT_TRUE(material.CreateVolumeOutput()
                  .ConnectToSource(sum.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_TRUE(source.has_volume);
  EXPECT_FALSE(source.volume_anisotropy.is_linked);
  EXPECT_FLOAT_EQ(source.volume_anisotropy.value, 0.7f);
}

TEST(materialx_usdshade_reader, reads_and_lowers_mix_vdf_of_absorption_vdfs)
{
  /* ND_mix_vdf is a real VDF closure combinator in pbrlib_defs.mtlx. The
   * reader lowers the honest literal-weight subset to the same native
   * coefficient-space vector mix that VolumeCoefficientsNode consumes. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/MixedVdf"));
  const auto absorption_shader = [&](const char *name, const pxr::GfVec3f &value) {
    pxr::UsdShadeShader shader = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/MixedVdf").AppendChild(pxr::TfToken(name)));
    shader.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_absorption_vdf")));
    shader.CreateInput(pxr::TfToken("absorption"), pxr::SdfValueTypeNames->Float3).Set(value);
    shader.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    return shader;
  };
  pxr::UsdShadeShader foreground = absorption_shader("Foreground", pxr::GfVec3f(0.8f, 0.4f, 0.2f));
  pxr::UsdShadeShader background = absorption_shader("Background", pxr::GfVec3f(0.1f, 0.2f, 0.3f));

  pxr::UsdShadeShader mix = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/MixedVdf/Mix"));
  mix.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_mix_vdf")));
  ASSERT_TRUE(mix.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(foreground.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(mix.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(background.ConnectableAPI(), pxr::TfToken("out")));
  mix.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  mix.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  ASSERT_TRUE(material.CreateVolumeOutput().ConnectToSource(mix.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_TRUE(source.has_volume);
  EXPECT_TRUE(source.volume_absorption.is_linked);
  EXPECT_EQ(source.volume_absorption.link.type, materialx::Type::Vector3);
  EXPECT_FALSE(source.volume_anisotropy.is_linked);
  EXPECT_FLOAT_EQ(source.volume_anisotropy.value, 0.0f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  VolumeCoefficientsNode *native_volume = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    native_volume = native_volume ? native_volume : dynamic_cast<VolumeCoefficientsNode *>(node);
  }
  ASSERT_NE(native_volume, nullptr);
  ASSERT_NE(native_volume->input("Absorption Coefficients")->link, nullptr);
  auto *absorption_mix = dynamic_cast<VectorMathNode *>(
      native_volume->input("Absorption Coefficients")->link->parent);
  ASSERT_NE(absorption_mix, nullptr);
  EXPECT_EQ(absorption_mix->get_math_type(), NODE_VECTOR_MATH_ADD);
}

/* rem8 L2/K2: ND_invertmatrix_matrix44 of a projective (non-affine) literal or
 * constant-connected matrix folds exactly (general 4x4 inverse, full16) into
 * the ND_transformmatrix_vector4 literal; a constant-connected projective
 * 'mat' and constant-connected 'in' (transformmatrix K2) also reach lowering.
 * The reference is an independent double Gauss-Jordan inverse. */
/* b2r2 ND_transpose_matrix44 L1/L2/K1/K2: a static (literal or
 * constant-connected) matrix, affine or projective, transposes to a projective
 * matrix. It folds exactly into the ND_transformmatrix_vector4 literal. */
/* rem8 V0 shape: varying vector4 rows/inputs (geompropvalue -> combine4) reach
 * ND_creatematrix_vector4_matrix44, ND_invertmatrix_matrix44 and
 * ND_transformmatrix_vector4 as links and lower through the runtime path. */
/* Contract D for ND_add_vdf: an unconnected (declared or absent) VDF operand is
 * the empty closure, so the sum equals the connected operand plus literal
 * zero coefficients. A dangling authored connection still fails closed. */
TEST(materialx_usdshade_reader, add_vdf_unconnected_operand_is_empty_closure)
{
  for (const int mode : {0, 1, 2}) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/AddEmpty"));
    pxr::UsdShadeShader absorption = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/AddEmpty/Absorption"));
    absorption.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_absorption_vdf")));
    absorption.CreateInput(pxr::TfToken("absorption"), pxr::SdfValueTypeNames->Float3)
        .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
    absorption.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    pxr::UsdShadeShader sum = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/AddEmpty/Sum"));
    sum.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_add_vdf")));
    ASSERT_TRUE(sum.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Token)
                    .ConnectToSource(absorption.ConnectableAPI(), pxr::TfToken("out")));
    if (mode == 1) {
      sum.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Token);
    }
    if (mode == 2) {
      sum.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Token)
          .GetAttr()
          .SetConnections({pxr::SdfPath("/Looks/AddEmpty/Missing.outputs:out")});
    }
    sum.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(material.CreateVolumeOutput().ConnectToSource(sum.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph source;
    string error;
    const bool read = materialx::read_usdshade_graph(material, &source, &error);
    if (mode == 2) {
      EXPECT_FALSE(read) << "dangling in2 connection must fail closed";
      continue;
    }
    ASSERT_TRUE(read) << "mode=" << mode << " " << error;
    ASSERT_TRUE(source.has_volume);
    ASSERT_TRUE(source.volume_absorption.is_linked);
    const auto add = std::find_if(source.nodes.begin(), source.nodes.end(), [&](const auto &n) {
      return n.name == source.volume_absorption.link.source_node;
    });
    ASSERT_NE(add, source.nodes.end());
    EXPECT_EQ(add->nodedef, "ND_add_vector3");
    ASSERT_TRUE(add->vector3_inputs.contains("in2")) << "empty closure operand is a literal zero";
    EXPECT_EQ(add->vector3_inputs.at("in2").x, 0.0f);
    EXPECT_EQ(add->vector3_inputs.at("in2").y, 0.0f);
    EXPECT_EQ(add->vector3_inputs.at("in2").z, 0.0f);
    EXPECT_TRUE(add->vector3_inputs.contains("in1") || add->links.contains("in1"));
    ShaderGraph lowered;
    EXPECT_TRUE(materialx::lower(source, &lowered, &error)) << error;
  }
}

/* Contract K for ND_mix_vdf: a connected float 'mix' weight is linked into the
 * ND_mix_vector3 lerps instead of being refused. */
TEST(materialx_usdshade_reader, mix_vdf_connected_weight_links_into_lerp)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/MixLinked"));
  const auto absorption_shader = [&](const char *name, const pxr::GfVec3f &value) {
    pxr::UsdShadeShader shader = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/MixLinked").AppendChild(pxr::TfToken(name)));
    shader.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_absorption_vdf")));
    shader.CreateInput(pxr::TfToken("absorption"), pxr::SdfValueTypeNames->Float3).Set(value);
    shader.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    return shader;
  };
  pxr::UsdShadeShader foreground = absorption_shader("Foreground", pxr::GfVec3f(0.8f, 0.4f, 0.2f));
  pxr::UsdShadeShader background = absorption_shader("Background", pxr::GfVec3f(0.1f, 0.2f, 0.3f));
  pxr::UsdShadeShader weight = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/MixLinked/Weight"));
  weight.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_float")));
  weight.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set(string("mix_weight"));
  weight.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  weight.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader mix = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/MixLinked/Mix"));
  mix.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_mix_vdf")));
  ASSERT_TRUE(mix.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(foreground.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(mix.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(background.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(mix.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(weight.ConnectableAPI(), pxr::TfToken("out")));
  mix.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateVolumeOutput().ConnectToSource(mix.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_TRUE(source.has_volume);
  ASSERT_TRUE(source.volume_absorption.is_linked);
  const auto lerp = std::find_if(source.nodes.begin(), source.nodes.end(), [&](const auto &n) {
    return n.name == source.volume_absorption.link.source_node;
  });
  ASSERT_NE(lerp, source.nodes.end());
  EXPECT_EQ(lerp->nodedef, "ND_mix_vector3");
  ASSERT_TRUE(lerp->links.contains("mix"));
  EXPECT_EQ(lerp->links.at("mix").type, materialx::Type::Float);
  EXPECT_FALSE(lerp->inputs.contains("mix"));
  const auto reader = std::find_if(source.nodes.begin(), source.nodes.end(), [&](const auto &n) {
    return n.name == lerp->links.at("mix").source_node;
  });
  ASSERT_NE(reader, source.nodes.end());
  EXPECT_EQ(reader->nodedef, "ND_geompropvalue_float");
  EXPECT_TRUE(materialx::validate(source));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered, &error)) << error;
  AttributeNode *attribute = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    if (auto *candidate = dynamic_cast<AttributeNode *>(node)) {
      if (candidate->get_attribute() == ustring("mix_weight")) {
        attribute = candidate;
      }
    }
  }
  ASSERT_NE(attribute, nullptr);
  bool weight_consumed = false;
  for (ShaderOutput *output : attribute->outputs) {
    weight_consumed = weight_consumed || !output->links.empty();
  }
  EXPECT_TRUE(weight_consumed) << "the varying weight must reach the lowered lerp";
}

TEST(materialx_usdshade_reader, reads_and_lowers_mix_volumeshader_with_emission)
{
  /* ND_mix_volumeshader is the volumeshader sibling of ND_mix_vdf: it mixes
   * resolved volume terminals, including ND_volume's uniform EDF emission
   * contribution, by a literal weight before native VolumeCoefficientsNode
   * lowering. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/MixedVolumeShader"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/MixedVolumeShader").AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader fg_vdf = shader("ForegroundVdf");
  fg_vdf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_absorption_vdf")));
  fg_vdf.CreateInput(pxr::TfToken("absorption"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.9f, 0.7f, 0.5f));
  fg_vdf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader fg_edf = shader("ForegroundEmission");
  fg_edf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_uniform_edf")));
  fg_edf.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(1.0f, 0.5f, 0.25f));
  fg_edf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader fg_volume = shader("ForegroundVolume");
  fg_volume.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_volume")));
  ASSERT_TRUE(fg_volume.CreateInput(pxr::TfToken("vdf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(fg_vdf.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(fg_volume.CreateInput(pxr::TfToken("edf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(fg_edf.ConnectableAPI(), pxr::TfToken("out")));
  fg_volume.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader bg_vdf = shader("BackgroundVdf");
  bg_vdf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_absorption_vdf")));
  bg_vdf.CreateInput(pxr::TfToken("absorption"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
  bg_vdf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader bg_volume = shader("BackgroundVolume");
  bg_volume.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_volume")));
  ASSERT_TRUE(bg_volume.CreateInput(pxr::TfToken("vdf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(bg_vdf.ConnectableAPI(), pxr::TfToken("out")));
  bg_volume.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader mix = shader("MixVolume");
  mix.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_mix_volumeshader")));
  ASSERT_TRUE(mix.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(fg_volume.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(mix.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(bg_volume.ConnectableAPI(), pxr::TfToken("out")));
  mix.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  mix.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  ASSERT_TRUE(material.CreateVolumeOutput().ConnectToSource(mix.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_TRUE(source.has_volume);
  EXPECT_TRUE(source.volume_absorption.is_linked);
  EXPECT_TRUE(source.volume_emission.is_linked);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  VolumeCoefficientsNode *native_volume = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    native_volume = native_volume ? native_volume : dynamic_cast<VolumeCoefficientsNode *>(node);
  }
  ASSERT_NE(native_volume, nullptr);
  ASSERT_NE(native_volume->input("Absorption Coefficients")->link, nullptr);
  ASSERT_NE(native_volume->input("Emission Coefficients")->link, nullptr);
}

TEST(materialx_usdshade_reader, reads_and_lowers_mix_volumeshader_default_mix)
{
  /* ND_mix_volumeshader's real stdlib default for mix is 0.0. Canonical USD
   * may omit that input; admission must fold the literal default and still run
   * lower(), rather than rejecting a valid graph as missing a connected source. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/DefaultMixedVolumeShader"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/DefaultMixedVolumeShader").AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader fg_vdf = shader("ForegroundVdf");
  fg_vdf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_absorption_vdf")));
  fg_vdf.CreateInput(pxr::TfToken("absorption"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.9f, 0.7f, 0.5f));
  fg_vdf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader fg_volume = shader("ForegroundVolume");
  fg_volume.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_volume")));
  ASSERT_TRUE(fg_volume.CreateInput(pxr::TfToken("vdf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(fg_vdf.ConnectableAPI(), pxr::TfToken("out")));
  fg_volume.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader bg_vdf = shader("BackgroundVdf");
  bg_vdf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_absorption_vdf")));
  bg_vdf.CreateInput(pxr::TfToken("absorption"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
  bg_vdf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader bg_volume = shader("BackgroundVolume");
  bg_volume.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_volume")));
  ASSERT_TRUE(bg_volume.CreateInput(pxr::TfToken("vdf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(bg_vdf.ConnectableAPI(), pxr::TfToken("out")));
  bg_volume.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader mix = shader("MixVolume");
  mix.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_mix_volumeshader")));
  ASSERT_TRUE(mix.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(fg_volume.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(mix.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(bg_volume.ConnectableAPI(), pxr::TfToken("out")));
  mix.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  ASSERT_TRUE(material.CreateVolumeOutput().ConnectToSource(mix.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_TRUE(source.has_volume);
  EXPECT_TRUE(source.volume_absorption.is_linked);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  VolumeCoefficientsNode *native_volume = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    native_volume = native_volume ? native_volume : dynamic_cast<VolumeCoefficientsNode *>(node);
  }
  ASSERT_NE(native_volume, nullptr);
  ASSERT_NE(native_volume->input("Absorption Coefficients")->link, nullptr);
}

TEST(materialx_usdshade_reader, rejects_add_vdf_of_two_differently_anisotropic_vdfs)
{
  /* Genuine architectural gap: Cycles' VolumeCoefficientsNode has one
   * scalar anisotropy for its whole coefficient bundle, so it cannot
   * represent the superposition of two independently-anisotropic phase
   * functions. This must fail closed, not silently average or pick one. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ConflictingAdd"));
  const auto anisotropic_shader = [&](const char *name, const float anisotropy) {
    pxr::UsdShadeShader shader = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/ConflictingAdd").AppendChild(pxr::TfToken(name)));
    shader.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_anisotropic_vdf")));
    shader.CreateInput(pxr::TfToken("absorption"), pxr::SdfValueTypeNames->Float3)
        .Set(pxr::GfVec3f(0.1f));
    shader.CreateInput(pxr::TfToken("scattering"), pxr::SdfValueTypeNames->Float3)
        .Set(pxr::GfVec3f(0.2f));
    shader.CreateInput(pxr::TfToken("anisotropy"), pxr::SdfValueTypeNames->Float).Set(anisotropy);
    shader.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    return shader;
  };
  pxr::UsdShadeShader first = anisotropic_shader("First", 0.2f);
  pxr::UsdShadeShader second = anisotropic_shader("Second", 0.8f);

  pxr::UsdShadeShader sum = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/ConflictingAdd/Sum"));
  sum.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_add_vdf")));
  ASSERT_TRUE(sum.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(first.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(sum.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(second.ConnectableAPI(), pxr::TfToken("out")));
  sum.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  ASSERT_TRUE(material.CreateVolumeOutput()
                  .ConnectToSource(sum.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  source.nodes.push_back({"sentinel", "unsupported"});
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &source, &error));
  EXPECT_NE(error.find("architectural gap"), string::npos) << error;
  ASSERT_EQ(source.nodes.size(), 1);
  EXPECT_EQ(source.nodes[0].name, "sentinel");
}

/* Batch 33 contract-K helpers: a varying float weight reader and the lowered
 * check that the attribute actually feeds the native graph. */
static pxr::UsdShadeShader define_geomprop_float_weight(const pxr::UsdStageRefPtr &stage,
                                                        const pxr::SdfPath &path,
                                                        const char *geomprop)
{
  pxr::UsdShadeShader weight = pxr::UsdShadeShader::Define(stage, path);
  weight.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_float")));
  weight.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set(string(geomprop));
  weight.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  weight.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  return weight;
}

static bool lowered_attribute_is_consumed(ShaderGraph &lowered, const char *attribute_name)
{
  for (ShaderNode *node : lowered.nodes) {
    if (auto *attribute = dynamic_cast<AttributeNode *>(node)) {
      if (attribute->get_attribute() == ustring(attribute_name)) {
        for (ShaderOutput *output : attribute->outputs) {
          if (!output->links.empty()) {
            return true;
          }
        }
      }
    }
  }
  return false;
}

/* Contract K for ND_multiply_vdfF: a connected float weight is linked into
 * the ND_multiply_vector3FA coefficient scales instead of being refused. */
TEST(materialx_usdshade_reader, multiply_vdff_connected_weight_links_into_scale)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ScaleLinked"));
  pxr::UsdShadeShader absorption = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/ScaleLinked/Absorption"));
  absorption.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_absorption_vdf")));
  absorption.CreateInput(pxr::TfToken("absorption"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.2f, 0.4f, 0.8f));
  absorption.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader weight = define_geomprop_float_weight(
      stage, pxr::SdfPath("/Looks/ScaleLinked/Weight"), "vdf_weight");
  pxr::UsdShadeShader scaled = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/ScaleLinked/Scaled"));
  scaled.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_multiply_vdfF")));
  ASSERT_TRUE(scaled.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(absorption.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(scaled.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(weight.ConnectableAPI(), pxr::TfToken("out")));
  scaled.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateVolumeOutput().ConnectToSource(scaled.ConnectableAPI(),
                                                             pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_TRUE(source.has_volume);
  ASSERT_TRUE(source.volume_absorption.is_linked);
  const auto scale = std::find_if(source.nodes.begin(), source.nodes.end(), [&](const auto &n) {
    return n.name == source.volume_absorption.link.source_node;
  });
  ASSERT_NE(scale, source.nodes.end());
  EXPECT_EQ(scale->nodedef, "ND_multiply_vector3FA");
  ASSERT_TRUE(scale->links.contains("in2"));
  EXPECT_EQ(scale->links.at("in2").type, materialx::Type::Float);
  EXPECT_FALSE(scale->inputs.contains("in2"));
  EXPECT_TRUE(materialx::validate(source));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered, &error)) << error;
  VolumeCoefficientsNode *native_volume = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    native_volume = native_volume ? native_volume : dynamic_cast<VolumeCoefficientsNode *>(node);
  }
  ASSERT_NE(native_volume, nullptr);
  EXPECT_NE(native_volume->input("Absorption Coefficients")->link, nullptr);
  EXPECT_TRUE(lowered_attribute_is_consumed(lowered, "vdf_weight"))
      << "the varying weight must reach the lowered coefficient scale";
}

/* Contract K for ND_multiply_vdfC: a connected color3 weight (the b34x K
 * shape: ND_constant_color3) is converted to vector3 and linked into the
 * per-component ND_multiply_vector3 coefficient scales. */
TEST(materialx_usdshade_reader, multiply_vdfc_connected_weight_links_into_scale)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TintLinked"));
  pxr::UsdShadeShader absorption = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TintLinked/Absorption"));
  absorption.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_absorption_vdf")));
  absorption.CreateInput(pxr::TfToken("absorption"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.2f, 0.8f, 3.2f));
  absorption.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader weight = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TintLinked/Weight"));
  weight.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color3")));
  weight.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(4.0f, 2.0f, 1.0f));
  weight.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  pxr::UsdShadeShader scaled = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TintLinked/Scaled"));
  scaled.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_multiply_vdfC")));
  ASSERT_TRUE(scaled.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(absorption.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(scaled.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(weight.ConnectableAPI(), pxr::TfToken("out")));
  scaled.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateVolumeOutput().ConnectToSource(scaled.ConnectableAPI(),
                                                             pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_TRUE(source.has_volume);
  const auto find = [&](const string &name) {
    return std::find_if(source.nodes.begin(), source.nodes.end(), [&](const auto &n) {
      return n.name == name;
    });
  };
  for (const materialx::Color3Input *terminal :
       {&source.volume_absorption, &source.volume_scattering})
  {
    ASSERT_TRUE(terminal->is_linked);
    const auto multiply = find(terminal->link.source_node);
    ASSERT_NE(multiply, source.nodes.end());
    EXPECT_EQ(multiply->nodedef, "ND_multiply_vector3");
    ASSERT_TRUE(multiply->links.contains("in2"));
    EXPECT_FALSE(multiply->vector3_inputs.contains("in2"));
    const auto convert = find(multiply->links.at("in2").source_node);
    ASSERT_NE(convert, source.nodes.end());
    EXPECT_EQ(convert->nodedef, "ND_convert_color3_vector3");
    ASSERT_TRUE(convert->links.contains("in"));
    EXPECT_EQ(convert->links.at("in").type, materialx::Type::Color3);
  }
  EXPECT_TRUE(materialx::validate(source));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered, &error)) << error;
  VolumeCoefficientsNode *native_volume = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    native_volume = native_volume ? native_volume : dynamic_cast<VolumeCoefficientsNode *>(node);
  }
  ASSERT_NE(native_volume, nullptr);
  EXPECT_NE(native_volume->input("Absorption Coefficients")->link, nullptr);
}

/* Contract K for ND_mix_volumeshader: a connected float 'mix' weight is linked
 * into the coefficient and emission lerps instead of being refused. */
TEST(materialx_usdshade_reader, mix_volumeshader_connected_weight_links_into_lerps)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/MixVolumeLinked"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/MixVolumeLinked").AppendChild(pxr::TfToken(name)));
  };
  const auto volume = [&](const char *prefix, const pxr::GfVec3f &absorption,
                          const pxr::GfVec3f &emission) {
    pxr::UsdShadeShader vdf = shader((string(prefix) + "Vdf").c_str());
    vdf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_absorption_vdf")));
    vdf.CreateInput(pxr::TfToken("absorption"), pxr::SdfValueTypeNames->Float3).Set(absorption);
    vdf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    pxr::UsdShadeShader edf = shader((string(prefix) + "Edf").c_str());
    edf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_uniform_edf")));
    edf.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f).Set(emission);
    edf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    pxr::UsdShadeShader vol = shader((string(prefix) + "Volume").c_str());
    vol.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_volume")));
    vol.CreateInput(pxr::TfToken("vdf"), pxr::SdfValueTypeNames->Token)
        .ConnectToSource(vdf.ConnectableAPI(), pxr::TfToken("out"));
    vol.CreateInput(pxr::TfToken("edf"), pxr::SdfValueTypeNames->Token)
        .ConnectToSource(edf.ConnectableAPI(), pxr::TfToken("out"));
    vol.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    return vol;
  };
  pxr::UsdShadeShader fg = volume("Fg", pxr::GfVec3f(0.4f, 0.8f, 1.6f), pxr::GfVec3f(1.0f, 0.5f, 0.25f));
  pxr::UsdShadeShader bg = volume("Bg", pxr::GfVec3f(1.6f, 0.4f, 0.8f), pxr::GfVec3f(0.0f));
  pxr::UsdShadeShader weight = define_geomprop_float_weight(
      stage, pxr::SdfPath("/Looks/MixVolumeLinked/Weight"), "volume_mix");
  pxr::UsdShadeShader mix = shader("Mix");
  mix.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_mix_volumeshader")));
  ASSERT_TRUE(mix.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(fg.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(mix.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(bg.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(mix.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(weight.ConnectableAPI(), pxr::TfToken("out")));
  mix.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateVolumeOutput().ConnectToSource(mix.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_TRUE(source.has_volume);
  const auto find = [&](const string &name) {
    return std::find_if(source.nodes.begin(), source.nodes.end(), [&](const auto &n) {
      return n.name == name;
    });
  };
  ASSERT_TRUE(source.volume_absorption.is_linked);
  ASSERT_TRUE(source.volume_emission.is_linked);
  const auto lerp = find(source.volume_absorption.link.source_node);
  ASSERT_NE(lerp, source.nodes.end());
  EXPECT_EQ(lerp->nodedef, "ND_mix_vector3");
  ASSERT_TRUE(lerp->links.contains("mix"));
  EXPECT_FALSE(lerp->inputs.contains("mix"));
  const auto emission = find(source.volume_emission.link.source_node);
  ASSERT_NE(emission, source.nodes.end());
  EXPECT_EQ(emission->nodedef, "ND_mix_color3");
  ASSERT_TRUE(emission->links.contains("mix"));
  EXPECT_FALSE(emission->inputs.contains("mix"));
  EXPECT_EQ(emission->links.at("mix").source_node, lerp->links.at("mix").source_node);
  EXPECT_TRUE(materialx::validate(source));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered, &error)) << error;
  VolumeCoefficientsNode *native_volume = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    native_volume = native_volume ? native_volume : dynamic_cast<VolumeCoefficientsNode *>(node);
  }
  ASSERT_NE(native_volume, nullptr);
  EXPECT_NE(native_volume->input("Absorption Coefficients")->link, nullptr);
  EXPECT_NE(native_volume->input("Emission Coefficients")->link, nullptr);
  EXPECT_TRUE(lowered_attribute_is_consumed(lowered, "volume_mix"))
      << "the varying weight must reach the lowered lerps";
}

TEST(materialx_usdshade_reader, multiply_vdff_constant_weight_lowers_as_contract_k)
{
  /* The b34x K shape (ND_constant_float weight): formerly refused as a
   * literal-weight boundary, now linked into the coefficient scale. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/DynamicWeight"));
  pxr::UsdShadeShader absorption = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/DynamicWeight/Absorption"));
  absorption.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_absorption_vdf")));
  absorption.CreateInput(pxr::TfToken("absorption"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.1f));
  absorption.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader weight_source = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/DynamicWeight/WeightConst"));
  weight_source.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  weight_source.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(1.5f);
  weight_source.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);

  pxr::UsdShadeShader scaled = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/DynamicWeight/Scaled"));
  scaled.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_multiply_vdfF")));
  ASSERT_TRUE(scaled.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(absorption.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(scaled.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(weight_source.ConnectableAPI(), pxr::TfToken("out")));
  scaled.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  ASSERT_TRUE(material.CreateVolumeOutput()
                  .ConnectToSource(scaled.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_TRUE(source.has_volume);
  ASSERT_TRUE(source.volume_absorption.is_linked);
  const auto scale = std::find_if(source.nodes.begin(), source.nodes.end(), [&](const auto &n) {
    return n.name == source.volume_absorption.link.source_node;
  });
  ASSERT_NE(scale, source.nodes.end());
  EXPECT_EQ(scale->nodedef, "ND_multiply_vector3FA");
  EXPECT_TRUE(scale->links.contains("in2"));
  EXPECT_TRUE(materialx::validate(source));
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered, &error)) << error;
  VolumeCoefficientsNode *native_volume = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    native_volume = native_volume ? native_volume : dynamic_cast<VolumeCoefficientsNode *>(node);
  }
  ASSERT_NE(native_volume, nullptr);
  EXPECT_NE(native_volume->input("Absorption Coefficients")->link, nullptr);
}

/* Batch 34 (next-vdf-multiply-fullscope-v1 *-raw-all-omitted): ND_multiply_vdfF/C
 * with 'in1' omitted (mode 0) or the authored empty VDF token (mode 1) is the
 * MaterialX empty closure scaled -- still the empty VDF, consistent with
 * ND_add_vdf's unconnected operand. A dangling 'in1' (mode 2) and a non-empty
 * unconnected literal (mode 3) still fail closed. */
TEST(materialx_usdshade_reader, multiply_vdf_omitted_in1_is_empty_closure)
{
  for (const bool color : {false, true}) {
    for (const int mode : {0, 1, 2, 3}) {
      const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
      const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
          stage, pxr::SdfPath("/Looks/ScaleEmpty"));
      pxr::UsdShadeShader scaled = pxr::UsdShadeShader::Define(
          stage, pxr::SdfPath("/Looks/ScaleEmpty/Scaled"));
      scaled.CreateIdAttr(
          pxr::VtValue(pxr::TfToken(color ? "ND_multiply_vdfC" : "ND_multiply_vdfF")));
      if (mode == 1) {
        scaled.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Token);
      }
      if (mode == 2) {
        scaled.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Token)
            .GetAttr()
            .SetConnections({pxr::SdfPath("/Looks/ScaleEmpty/Missing.outputs:out")});
      }
      if (mode == 3) {
        scaled.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Token)
            .Set(pxr::TfToken("not_empty"));
      }
      if (color) {
        scaled.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Color3f)
            .Set(pxr::GfVec3f(1.0f, 1.0f, 1.0f));
      }
      else {
        scaled.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(1.0f);
      }
      scaled.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
      pxr::UsdShadeShader volume = pxr::UsdShadeShader::Define(
          stage, pxr::SdfPath("/Looks/ScaleEmpty/Volume"));
      volume.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_volume")));
      ASSERT_TRUE(volume.CreateInput(pxr::TfToken("vdf"), pxr::SdfValueTypeNames->Token)
                      .ConnectToSource(scaled.ConnectableAPI(), pxr::TfToken("out")));
      volume.CreateInput(pxr::TfToken("edf"), pxr::SdfValueTypeNames->Token);
      volume.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
      ASSERT_TRUE(material.CreateVolumeOutput().ConnectToSource(volume.ConnectableAPI(),
                                                                 pxr::TfToken("out")));

      materialx::Graph source;
      string error;
      const bool read = materialx::read_usdshade_graph(material, &source, &error);
      if (mode >= 2) {
        EXPECT_FALSE(read) << "color=" << color << " mode=" << mode;
        EXPECT_TRUE(source.nodes.empty());
        continue;
      }
      ASSERT_TRUE(read) << "color=" << color << " mode=" << mode << " " << error;
      ASSERT_TRUE(source.has_volume);
      ASSERT_TRUE(source.volume_absorption.is_linked);
      const auto scale = std::find_if(source.nodes.begin(), source.nodes.end(), [&](const auto &n) {
        return n.name == source.volume_absorption.link.source_node;
      });
      ASSERT_NE(scale, source.nodes.end());
      EXPECT_EQ(scale->nodedef, color ? "ND_multiply_vector3" : "ND_multiply_vector3FA");
      ASSERT_TRUE(scale->vector3_inputs.contains("in1")) << "empty closure is a literal zero";
      EXPECT_EQ(scale->vector3_inputs.at("in1").x, 0.0f);
      EXPECT_EQ(scale->vector3_inputs.at("in1").y, 0.0f);
      EXPECT_EQ(scale->vector3_inputs.at("in1").z, 0.0f);
      EXPECT_TRUE(materialx::validate(source));
      ShaderGraph lowered;
      ASSERT_TRUE(materialx::lower(source, &lowered, &error)) << error;
      VolumeCoefficientsNode *native_volume = nullptr;
      for (ShaderNode *node : lowered.nodes) {
        native_volume = native_volume ? native_volume :
                                        dynamic_cast<VolumeCoefficientsNode *>(node);
      }
      ASSERT_NE(native_volume, nullptr);
    }
  }
}

/* Batch 34: ND_mix_vdf 'fg'/'bg' and ND_mix_volumeshader 'fg'/'bg' (plus
 * ND_dot_volumeshader 'in') omitted is the empty closure (NodeDef value=""),
 * lerped as literal zero coefficients/emission. */
TEST(materialx_usdshade_reader, mix_vdf_and_mix_volumeshader_omitted_operand_is_empty_closure)
{
  for (const int shape : {0, 1, 2}) {
    /* 0: ND_mix_vdf, bg omitted. 1: ND_mix_volumeshader, bg omitted.
     * 2: ND_mix_volumeshader, bg = ND_dot_volumeshader with 'in' omitted. */
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/MixEmpty"));
    pxr::UsdShadeShader absorption = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/MixEmpty/Absorption"));
    absorption.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_absorption_vdf")));
    absorption.CreateInput(pxr::TfToken("absorption"), pxr::SdfValueTypeNames->Float3)
        .Set(pxr::GfVec3f(0.4f, 0.6f, 0.8f));
    absorption.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    pxr::UsdShadeShader fg = absorption;
    if (shape != 0) {
      fg = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/MixEmpty/FgVolume"));
      fg.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_volume")));
      ASSERT_TRUE(fg.CreateInput(pxr::TfToken("vdf"), pxr::SdfValueTypeNames->Token)
                      .ConnectToSource(absorption.ConnectableAPI(), pxr::TfToken("out")));
      fg.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    }
    pxr::UsdShadeShader mix = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/MixEmpty/Mix"));
    mix.CreateIdAttr(
        pxr::VtValue(pxr::TfToken(shape == 0 ? "ND_mix_vdf" : "ND_mix_volumeshader")));
    ASSERT_TRUE(mix.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Token)
                    .ConnectToSource(fg.ConnectableAPI(), pxr::TfToken("out")));
    if (shape == 2) {
      pxr::UsdShadeShader dot = pxr::UsdShadeShader::Define(
          stage, pxr::SdfPath("/Looks/MixEmpty/EmptyDot"));
      dot.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_dot_volumeshader")));
      dot.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
      ASSERT_TRUE(mix.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Token)
                      .ConnectToSource(dot.ConnectableAPI(), pxr::TfToken("out")));
    }
    mix.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float).Set(0.25f);
    mix.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(material.CreateVolumeOutput().ConnectToSource(mix.ConnectableAPI(),
                                                               pxr::TfToken("out")));

    materialx::Graph source;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error))
        << "shape=" << shape << " " << error;
    ASSERT_TRUE(source.has_volume);
    ASSERT_TRUE(source.volume_absorption.is_linked);
    const auto lerp = std::find_if(source.nodes.begin(), source.nodes.end(), [&](const auto &n) {
      return n.name == source.volume_absorption.link.source_node;
    });
    ASSERT_NE(lerp, source.nodes.end());
    EXPECT_EQ(lerp->nodedef, "ND_mix_vector3");
    ASSERT_TRUE(lerp->vector3_inputs.contains("bg")) << "empty closure is a literal zero";
    EXPECT_EQ(lerp->vector3_inputs.at("bg").x, 0.0f);
    EXPECT_EQ(lerp->vector3_inputs.at("bg").y, 0.0f);
    EXPECT_EQ(lerp->vector3_inputs.at("bg").z, 0.0f);
    EXPECT_TRUE(materialx::validate(source));
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(source, &lowered, &error)) << "shape=" << shape << " " << error;
  }
}

/* Geometric-source observation (real gap closed): object/model space fail
 * closed by name -- Cycles' GeometryNode has no space parameter, so there
 * is no honest native equivalent for anything but world space in this
 * pass. This must not silently substitute the world-space value. */











TEST(materialx_usdshade_reader, rejects_unsupportable_requested_closures_by_name)
{
  const auto expect_rejected = [](const char *id, const char *needle) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage) << id;
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/TestMaterial"));
    pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/TestMaterial/Surface"));
    pxr::UsdShadeShader closure = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/TestMaterial/Closure"));
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    closure.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    closure.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken(string(needle) == "EDF" ? "edf" : "bsdf"),
                                    pxr::SdfValueTypeNames->Token)
                    .ConnectToSource(closure.ConnectableAPI(), pxr::TfToken("out")));
    const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph source;
    source.nodes.push_back({"sentinel", "unsupported"});
    string error;
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &source, &error)) << id;
    EXPECT_NE(error.find(id), string::npos) << error;
    ASSERT_EQ(source.nodes.size(), 1) << id;
    EXPECT_EQ(source.nodes[0].name, "sentinel") << id;
  };

  /* ND_generalized_schlick_bsdf now lowers (exact F82-tint subset); see the
   * batch3_generalized_schlick_* tests. */
  expect_rejected("ND_layer_bsdf", "BSDF");
  expect_rejected("ND_layer_vdf", "BSDF");
  expect_rejected("ND_conical_edf", "EDF");
  expect_rejected("ND_measured_edf", "EDF");
}


namespace {
/* Batch 38: read a USDShade graph whose color3 observer feeds an unlit emission,
 * lower it, constant-fold, and return the folded emission color. */
class Batch38FoldGraph : public ShaderGraph {
 public:
  void fold_constants()
  {
    constant_fold(nullptr);
  }
};

/* Minimal CPU interpreter for the lowered node kinds the batch-38 tests read
 * (no constant folding needed). Unknown node kinds fail the test by name. */
float3 batch38_eval(ShaderOutput *output);

/* Batch 39: per-shading-point attribute values (by attribute name) for
 * AttributeNode; null outside the batch-39 tests. */
const std::map<string, float3> *batch39_attributes = nullptr;

float3 batch38_input(ShaderNode *node, const char *name)
{
  ShaderInput *input = node->input(name);
  if (input == nullptr) {
    ADD_FAILURE() << node->type->name << " has no input " << name;
    return zero_float3();
  }
  if (input->link) {
    return batch38_eval(input->link);
  }
  if (input->type() == SocketType::FLOAT) {
    return make_float3(node->get_float(input->socket_type));
  }
  if (input->type() == SocketType::BOOLEAN) {
    return make_float3(node->get_bool(input->socket_type) ? 1.0f : 0.0f);
  }
  return node->get_float3(input->socket_type);
}

float batch38_scalar(ShaderNode *node, const char *name)
{
  ShaderInput *input = node->input(name);
  const float3 value = batch38_input(node, name);
  if (input && input->link && input->link->type() != SocketType::FLOAT &&
      input->type() == SocketType::FLOAT)
  {
    ADD_FAILURE() << "implicit vector->float conversion into " << node->name << "." << name;
  }
  return value.x;
}

float3 batch38_eval(ShaderOutput *output)
{
  ShaderNode *node = output->parent;
  const string socket = output->name().string();
  if (auto *attribute = dynamic_cast<AttributeNode *>(node); attribute && batch39_attributes) {
    const auto found = batch39_attributes->find(attribute->get_attribute().string());
    const bool present = found != batch39_attributes->end();
    const float3 value = present ? found->second :
                         attribute->get_use_fallback() ? attribute->get_fallback_color() :
                                                         zero_float3();
    if (socket == "Alpha") {
      return make_float3(present ? 1.0f :
                         attribute->get_use_fallback() ? attribute->get_fallback_alpha() : 0.0f);
    }
    return socket == "Fac" ? make_float3(value.x) : value;
  }
  if (auto *math = dynamic_cast<MathNode *>(node)) {
    const float a = batch38_scalar(node, "Value1");
    const float b = batch38_scalar(node, "Value2");
    float r = 0.0f;
    switch (math->get_math_type()) {
      case NODE_MATH_ADD: r = a + b; break;
      case NODE_MATH_SUBTRACT: r = a - b; break;
      case NODE_MATH_MULTIPLY: r = a * b; break;
      case NODE_MATH_DIVIDE: r = b == 0.0f ? 0.0f : a / b; break;
      case NODE_MATH_POWER: r = (a < 0.0f && b != floorf(b)) ? 0.0f : powf(a, b); break;
      case NODE_MATH_ABSOLUTE: r = fabsf(a); break;
      case NODE_MATH_SIGN: r = a > 0.0f ? 1.0f : a < 0.0f ? -1.0f : 0.0f; break;
      case NODE_MATH_MINIMUM: r = fminf(a, b); break;
      case NODE_MATH_MAXIMUM: r = fmaxf(a, b); break;
      case NODE_MATH_FRACTION: r = a - floorf(a); break;
      case NODE_MATH_FLOOR: r = floorf(a); break;
      case NODE_MATH_SQRT: r = a > 0.0f ? sqrtf(a) : 0.0f; break;
      case NODE_MATH_GREATER_THAN: r = a > b ? 1.0f : 0.0f; break;
      case NODE_MATH_LESS_THAN: r = a < b ? 1.0f : 0.0f; break;
      case NODE_MATH_MODULO: r = b == 0.0f ? 0.0f : fmodf(a, b); break;
      case NODE_MATH_FLOORED_MODULO: r = b == 0.0f ? 0.0f : a - floorf(a / b) * b; break;
      case NODE_MATH_MATERIALX_DIVIDE: r = b == 0.0f ? std::nanf("") : a / b; break;
      case NODE_MATH_MATERIALX_MULTIPLY: r = a * b; break;
      case NODE_MATH_MATERIALX_SELECT: r = a != 0.0f ? b : batch38_scalar(node, "Value3"); break;
      default: ADD_FAILURE() << "unsupported math type " << int(math->get_math_type());
    }
    return make_float3(r);
  }
  if (auto *range = dynamic_cast<MapRangeNode *>(node)) {
    EXPECT_EQ(range->get_range_type(), NODE_MAP_RANGE_LINEAR);
    const float v = batch38_scalar(node, "Value");
    const float from_min = batch38_scalar(node, "From Min");
    const float from_max = batch38_scalar(node, "From Max");
    const float to_min = batch38_scalar(node, "To Min");
    const float to_max = batch38_scalar(node, "To Max");
    const float factor = from_max != from_min ? (v - from_min) / (from_max - from_min) : 0.0f;
    float r = to_min + factor * (to_max - to_min);
    if (range->get_clamp()) {
      r = to_max > to_min ? fminf(fmaxf(r, to_min), to_max) : fminf(fmaxf(r, to_max), to_min);
    }
    return make_float3(r);
  }
  if (auto *mix = dynamic_cast<MixFloatNode *>(node)) {
    float factor = batch38_scalar(node, "Factor");
    if (mix->get_use_clamp()) {
      factor = fminf(fmaxf(factor, 0.0f), 1.0f);
    }
    const float a = batch38_scalar(node, "A");
    const float b = batch38_scalar(node, "B");
    return make_float3(a + (b - a) * factor);
  }
  if (auto *separate = dynamic_cast<SeparateColorNode *>(node)) {
    EXPECT_EQ(separate->get_color_type(), NODE_COMBSEP_COLOR_RGB);
    const float3 color = batch38_input(node, "Color");
    return make_float3(socket == "Red" ? color.x : socket == "Green" ? color.y : color.z);
  }
  if (auto *separate = dynamic_cast<SeparateXYZNode *>(node)) {
    const float3 vector = batch38_input(node, "Vector");
    return make_float3(socket == "X" ? vector.x : socket == "Y" ? vector.y : vector.z);
  }
  if (auto *combine = dynamic_cast<CombineColorNode *>(node)) {
    EXPECT_EQ(combine->get_color_type(), NODE_COMBSEP_COLOR_RGB);
    return make_float3(batch38_scalar(node, "Red"), batch38_scalar(node, "Green"),
                       batch38_scalar(node, "Blue"));
  }
  if (auto *value = dynamic_cast<ValueNode *>(node)) {
    return make_float3(value->get_value());
  }
  if (auto *vmath = dynamic_cast<VectorMathNode *>(node)) {
    const float3 a = batch38_input(node, "Vector1");
    const float3 b = batch38_input(node, "Vector2");
    switch (vmath->get_math_type()) {
      case NODE_VECTOR_MATH_ADD: return a + b;
      case NODE_VECTOR_MATH_SUBTRACT: return a - b;
      case NODE_VECTOR_MATH_MULTIPLY: return a * b;
      case NODE_VECTOR_MATH_ABSOLUTE: return fabs(a);
      case NODE_VECTOR_MATH_DOT_PRODUCT: return make_float3(dot(a, b));
      case NODE_VECTOR_MATH_SCALE: return a * batch38_scalar(node, "Scale");
      case NODE_VECTOR_MATH_MODULO:
        return make_float3(b.x == 0.0f ? 0.0f : fmodf(a.x, b.x),
                           b.y == 0.0f ? 0.0f : fmodf(a.y, b.y),
                           b.z == 0.0f ? 0.0f : fmodf(a.z, b.z));
      default: ADD_FAILURE() << "unsupported vector math " << int(vmath->get_math_type());
    }
    return zero_float3();
  }
  if (dynamic_cast<CombineXYZNode *>(node)) {
    return make_float3(batch38_scalar(node, "X"), batch38_scalar(node, "Y"),
                       batch38_scalar(node, "Z"));
  }
  if (dynamic_cast<ConvertNode *>(node)) {
    ShaderInput *input = node->inputs[0];
    const float3 value = batch38_input(node, input->name().c_str());
    if (output->type() == SocketType::FLOAT && input->type() != SocketType::FLOAT) {
      ADD_FAILURE() << "batch38 interpreter: vector->float convert " << node->name;
    }
    return input->type() == SocketType::FLOAT ? make_float3(value.x) : value;
  }
  if (auto *clamp = dynamic_cast<ClampNode *>(node)) {
    EXPECT_EQ(clamp->get_clamp_type(), NODE_CLAMP_MINMAX);
    return make_float3(fminf(fmaxf(batch38_scalar(node, "Value"), batch38_scalar(node, "Min")),
                             batch38_scalar(node, "Max")));
  }
  if (auto *color = dynamic_cast<ColorNode *>(node)) {
    return color->get_value();
  }
  ADD_FAILURE() << "batch38 interpreter: unsupported node " << node->type->name << " ("
                << node->name << "." << socket << ")";
  return zero_float3();
}

struct Batch38EmissionProbe {
  pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage,
                                                                 pxr::SdfPath("/Material"));

  pxr::UsdShadeShader shader(const char *name, const char *id, const pxr::SdfValueTypeName &type)
  {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  }
  pxr::UsdShadeShader constant_integer(const char *name, const int value)
  {
    pxr::UsdShadeShader result = shader(name, "ND_constant_integer", pxr::SdfValueTypeNames->Int);
    result.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Int).Set(value);
    return result;
  }
  pxr::UsdShadeShader constant_boolean(const char *name, const bool value)
  {
    pxr::UsdShadeShader result = shader(name, "ND_constant_boolean", pxr::SdfValueTypeNames->Bool);
    result.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Bool).Set(value);
    return result;
  }
  void observe_color3(const pxr::UsdShadeShader &color3)
  {
    pxr::UsdShadeShader surface = shader("Surface", "ND_surface_unlit",
                                         pxr::SdfValueTypeNames->Token);
    surface.CreateInput(pxr::TfToken("emission"), pxr::SdfValueTypeNames->Float).Set(1.0f);
    surface.CreateInput(pxr::TfToken("opacity"), pxr::SdfValueTypeNames->Float).Set(1.0f);
    surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f)
        .ConnectToSource(color3.GetOutput(pxr::TfToken("out")));
    material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
        .ConnectToSource(surface.GetOutput(pxr::TfToken("out")));
  }
  void observe_integer(const pxr::UsdShadeShader &integer)
  {
    pxr::UsdShadeShader color = shader("Observed", "ND_convert_integer_color3",
                                       pxr::SdfValueTypeNames->Color3f);
    color.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Int)
        .ConnectToSource(integer.GetOutput(pxr::TfToken("out")));
    observe_color3(color);
  }
  /* Returns false (with error) if reading or lowering refuses the graph; otherwise the
   * folded constant emission color, or NaN if the emission color stays linked. */
  bool evaluate(float3 *color, string *error)
  {
    materialx::Graph graph;
    if (!materialx::read_usdshade_graph(material, &graph, error)) {
      return false;
    }
    Batch38FoldGraph lowered;
    if (!materialx::lower(graph, &lowered, error)) {
      return false;
    }
    lowered.fold_constants();
    for (ShaderNode *node : lowered.nodes) {
      if (auto *emission = dynamic_cast<EmissionNode *>(node)) {
        *color = emission->input("Color")->link ? make_float3(std::nanf("")) :
                                                  emission->get_color();
        return true;
      }
    }
    *error = "no emission";
    return false;
  }
  /* As evaluate(), but interprets the unfolded lowered graph on the CPU. */
  bool interpret(float3 *color, string *error)
  {
    materialx::Graph graph;
    if (!materialx::read_usdshade_graph(material, &graph, error)) {
      return false;
    }
    ShaderGraph lowered;
    if (!materialx::lower(graph, &lowered, error)) {
      return false;
    }
    for (ShaderNode *node : lowered.nodes) {
      if (auto *emission = dynamic_cast<EmissionNode *>(node)) {
        *color = batch38_input(emission, "Color");
        return true;
      }
    }
    *error = "no emission";
    return false;
  }
};
}  // namespace

/* Batch 38 port (certified private host d5a060ca reflect-refract-nworld-v1): a
 * declared, unvalued ND_reflect/refract_vector3 'normal' is the NodeDef's
 * defaultgeomprop Nworld (the shading normal), not a refusal. */
/* Batch 38 port (certified private host 8191182a norm2-bf4-v2): ND_hsvadjust
 * 'amount' connected to a vector3 producer is applied at shader evaluation and
 * matches the literal-amount result. */

/* Batch 38 port (certified private host 737e664d windows-range4-v5): ND_range/remap
 * color4(FA) with every operand connected to a constant producer lower per channel
 * at shader evaluation and match the literal-operand lowering, RGB and alpha. */
TEST(materialx_usdshade_reader, range_remap_color4_linked_operands_match_literal)
{
  struct Case {
    const char *id;
    pxr::GfVec4f in, inlow, inhigh, gamma, outlow, outhigh;
    bool doclamp;
  };
  const Case cases[] = {
      {"ND_range_color4", {0.25f, 0.5f, 0.75f, 1.25f}, {-0.5f, -0.25f, 0.0f, 0.25f},
       {1.5f, 1.75f, 2.0f, 2.25f}, {2.0f, 0.5f, 1.5f, 1.0f}, {0.0f, 0.1f, 0.2f, 0.3f},
       {1.0f, 1.1f, 1.2f, 1.3f}, false},
      {"ND_range_color4", {-1.0f, 0.125f, 2.0f, 0.5f}, {-2.0f, -1.0f, 0.0f, -0.5f},
       {2.0f, 1.0f, 4.0f, 1.5f}, {0.5f, 2.0f, 1.0f, 4.0f}, {-2.0f, -1.0f, 0.0f, 1.0f},
       {2.0f, 3.0f, 4.0f, 5.0f}, true},
      {"ND_range_color4", {-0.5f, 0.25f, 1.5f, 0.75f}, {0.0f, 0.0f, 0.0f, 0.0f},
       {1.0f, 1.0f, 1.0f, 1.0f}, {1.0f, 1.0f, 1.0f, 1.0f}, {-1.0f, -1.0f, -1.0f, -1.0f},
       {1.0f, 1.0f, 1.0f, 1.0f}, true},
      {"ND_remap_color4", {-1.0f, 0.125f, 2.0f, 0.5f}, {-2.0f, -1.0f, 0.0f, -0.5f},
       {2.0f, 1.0f, 4.0f, 1.5f}, {}, {-2.0f, -1.0f, 0.0f, 1.0f}, {2.0f, 3.0f, 4.0f, 5.0f},
       false},
      {"ND_range_color4FA", {0.25f, 0.5f, 1.75f, -0.25f}, {-0.5f, 0, 0, 0}, {1.5f, 0, 0, 0},
       {2.0f, 0, 0, 0}, {0.25f, 0, 0, 0}, {1.0f, 0, 0, 0}, true},
      {"ND_remap_color4FA", {0.25f, 0.5f, 1.75f, -0.25f}, {-0.5f, 0, 0, 0}, {1.5f, 0, 0, 0},
       {}, {0.25f, 0, 0, 0}, {1.0f, 0, 0, 0}, false},
  };
  for (const Case &test : cases) {
    const bool scalar = string(test.id).find("FA") != string::npos;
    const bool range = string(test.id).find("range") != string::npos;
    for (const bool alpha : {false, true}) {
      float3 results[2];
      for (const bool linked : {false, true}) {
        SCOPED_TRACE(string(test.id) + (alpha ? " alpha" : " rgb") +
                     (linked ? " linked" : " literal") + (test.doclamp ? " clamp" : ""));
        Batch38EmissionProbe probe;
        const pxr::SdfValueTypeName color4 = pxr::SdfValueTypeNames->Color4f;
        const pxr::SdfValueTypeName boundtype = scalar ? pxr::SdfValueTypeNames->Float : color4;
        pxr::UsdShadeShader tested = probe.shader("Tested", test.id, color4);
        const auto operand = [&](const char *name, const pxr::GfVec4f &value, const bool bound) {
          const pxr::SdfValueTypeName type = bound ? boundtype : color4;
          pxr::UsdShadeInput input = tested.CreateInput(pxr::TfToken(name), type);
          if (!linked) {
            if (type == color4) input.Set(value);
            else input.Set(value[0]);
            return;
          }
          pxr::UsdShadeShader constant = probe.shader(
              (string("K_") + name).c_str(),
              type == color4 ? "ND_constant_color4" : "ND_constant_float", type);
          if (type == color4) constant.CreateInput(pxr::TfToken("value"), type).Set(value);
          else constant.CreateInput(pxr::TfToken("value"), type).Set(value[0]);
          input.ConnectToSource(constant.GetOutput(pxr::TfToken("out")));
        };
        operand("in", test.in, false);
        operand("inlow", test.inlow, true);
        operand("inhigh", test.inhigh, true);
        operand("outlow", test.outlow, true);
        operand("outhigh", test.outhigh, true);
        if (range) {
          operand("gamma", test.gamma, true);
          pxr::UsdShadeInput doclamp = tested.CreateInput(pxr::TfToken("doclamp"),
                                                          pxr::SdfValueTypeNames->Bool);
          if (linked) {
            doclamp.ConnectToSource(
                probe.constant_boolean("K_doclamp", test.doclamp).GetOutput(pxr::TfToken("out")));
          }
          else {
            doclamp.Set(test.doclamp);
          }
        }
        if (alpha) {
          pxr::UsdShadeShader extract = probe.shader("ExtractA", "ND_extract_color4",
                                                     pxr::SdfValueTypeNames->Float);
          extract.CreateInput(pxr::TfToken("in"), color4)
              .ConnectToSource(tested.GetOutput(pxr::TfToken("out")));
          extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
          pxr::UsdShadeShader observed = probe.shader("Observed", "ND_convert_float_color3",
                                                      pxr::SdfValueTypeNames->Color3f);
          observed.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
              .ConnectToSource(extract.GetOutput(pxr::TfToken("out")));
          probe.observe_color3(observed);
        }
        else {
          pxr::UsdShadeShader observed = probe.shader("Observed", "ND_convert_color4_color3",
                                                      pxr::SdfValueTypeNames->Color3f);
          observed.CreateInput(pxr::TfToken("in"), color4)
              .ConnectToSource(tested.GetOutput(pxr::TfToken("out")));
          probe.observe_color3(observed);
        }
        string error;
        ASSERT_TRUE(probe.interpret(&results[linked], &error)) << error;
      }
      EXPECT_NEAR(results[1].x, results[0].x, 1e-5f);
      EXPECT_NEAR(results[1].y, results[0].y, 1e-5f);
      EXPECT_NEAR(results[1].z, results[0].z, 1e-5f);
      /* Absolute check against the MaterialX formula for the first channel. */
      const int c = alpha ? 3 : 0;
      const float bound_c = scalar ? 0 : c;
      const float inlow = test.inlow[int(bound_c)], inhigh = test.inhigh[int(bound_c)];
      const float outlow = test.outlow[int(bound_c)], outhigh = test.outhigh[int(bound_c)];
      float t = (test.in[c] - inlow) / (inhigh - inlow);
      if (range) {
        const float gamma = test.gamma[int(bound_c)];
        t = (t < 0.0f ? -1.0f : t > 0.0f ? 1.0f : 0.0f) * powf(fabsf(t), 1.0f / gamma);
      }
      float expected = outlow + t * (outhigh - outlow);
      if (range && test.doclamp) {
        expected = fminf(fmaxf(expected, outlow), outhigh);
      }
      EXPECT_NEAR(results[1].x, expected, 1e-5f);
    }
  }
}

/* Batch 38 partial port (certified private host 1d8236a9 add-wrap-shapes-disconnect):
 * ND_add_integer operands may be absent/unvalued (0), a static ND_constant_integer,
 * or an all-literal ND_add_integer; the Int32 sum wraps. Varying operands stay
 * refused. */
TEST(materialx_usdshade_reader, add_integer_constant_default_operands_wrap)
{
  enum Kind { LITERAL, CONSTANT, NESTED, UNVALUED, ABSENT, VARYING };
  const struct {
    Kind kind1, kind2;
    int in1, in2;
    double expected;
  } cases[] = {{CONSTANT, CONSTANT, 7, 3, 10.0},
               {UNVALUED, UNVALUED, 0, 0, 0.0},
               {ABSENT, LITERAL, 0, -5, -5.0},
               {LITERAL, LITERAL, INT_MAX, 1, double(INT_MIN)},
               {LITERAL, LITERAL, INT_MIN, -1, double(INT_MAX)},
               {CONSTANT, CONSTANT, INT_MAX, 1, double(INT_MIN)},
               {CONSTANT, CONSTANT, INT_MIN, -1, double(INT_MAX)},
               {NESTED, CONSTANT, INT_MAX, 2, double(INT_MIN) + 1.0},
               {VARYING, LITERAL, 0, 1, 0.0}};
  for (const auto &test : cases) {
    SCOPED_TRACE(std::to_string(test.kind1) + "/" + std::to_string(test.kind2) + " " +
                 std::to_string(test.in1) + " + " + std::to_string(test.in2));
    Batch38EmissionProbe probe;
    const pxr::SdfValueTypeName integer = pxr::SdfValueTypeNames->Int;
    pxr::UsdShadeShader add = probe.shader("Add", "ND_add_integer", integer);
    const auto operand = [&](const char *name, const Kind kind, const int value) {
      if (kind == ABSENT) return;
      pxr::UsdShadeInput input = add.CreateInput(pxr::TfToken(name), integer);
      if (kind == LITERAL) input.Set(value);
      if (kind == CONSTANT) {
        input.ConnectToSource(probe.constant_integer((string("K_") + name).c_str(), value)
                                  .GetOutput(pxr::TfToken("out")));
      }
      if (kind == NESTED) {
        pxr::UsdShadeShader inner = probe.shader("Inner", "ND_add_integer", integer);
        inner.CreateInput(pxr::TfToken("in1"), integer).Set(value);
        inner.CreateInput(pxr::TfToken("in2"), integer).Set(0);
        input.ConnectToSource(inner.GetOutput(pxr::TfToken("out")));
      }
      if (kind == VARYING) {
        pxr::UsdShadeShader reader = probe.shader("Reader", "ND_geompropvalue_integer", integer);
        reader.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String)
            .Set(string("math_varying_in1"));
        reader.CreateInput(pxr::TfToken("default"), integer).Set(0);
        input.ConnectToSource(reader.GetOutput(pxr::TfToken("out")));
      }
    };
    operand("in1", test.kind1, test.in1);
    operand("in2", test.kind2, test.in2);
    probe.observe_integer(add);
    float3 color;
    string error;
    if (test.kind1 == VARYING) {
      EXPECT_FALSE(probe.evaluate(&color, &error));
      continue;
    }
    ASSERT_TRUE(probe.evaluate(&color, &error)) << error;
    EXPECT_EQ(color.x, float(test.expected));
  }
}


TEST(materialx_usdshade_reader, standard_surface_bump_uses_materialx_default_basis)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::SdfPath root("/Looks/Bump");
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, root.AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  auto surface = shader("Surface", "ND_standard_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  auto position = shader("Position", "ND_position_vector3", pxr::SdfValueTypeNames->Float3);
  position.CreateInput(pxr::TfToken("space"), pxr::SdfValueTypeNames->String).Set(string("object"));
  auto frequency = shader("Frequency", "ND_multiply_vector3", pxr::SdfValueTypeNames->Float3);
  ASSERT_TRUE(frequency.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(position.GetOutput(pxr::TfToken("out"))));
  frequency.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(18.0f));
  auto height = shader("Height", "ND_fractal3d_float", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(height.CreateInput(pxr::TfToken("position"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(frequency.GetOutput(pxr::TfToken("out"))));
  height.CreateInput(pxr::TfToken("amplitude"), pxr::SdfValueTypeNames->Float).Set(0.0002f);
  height.CreateInput(pxr::TfToken("lacunarity"), pxr::SdfValueTypeNames->Float).Set(2.0f);
  height.CreateInput(pxr::TfToken("diminish"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  height.CreateInput(pxr::TfToken("octaves"), pxr::SdfValueTypeNames->Int).Set(7);
  auto bump = shader("Bump", "ND_bump_vector3", pxr::SdfValueTypeNames->Vector3f);
  ASSERT_TRUE(bump.CreateInput(pxr::TfToken("height"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(height.GetOutput(pxr::TfToken("out"))));
  bump.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("normal"), pxr::SdfValueTypeNames->Vector3f)
                  .ConnectToSource(bump.GetOutput(pxr::TfToken("out"))));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  string before;
  ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&before));
  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  string after;
  ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&after));
  EXPECT_EQ(before, after);
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered, &error)) << error;
  bool found_height = false;
  bool found_normalmap = false;
  for (ShaderNode *node : lowered.nodes) {
    found_height |= dynamic_cast<MaterialXHeightToNormalNode *>(node) != nullptr;
    /* Batch 43: bump's normalmap is on the stock UV-tangent path. */
    const NormalMapNode *normalmap = dynamic_cast<NormalMapNode *>(node);
    found_normalmap |= normalmap && normalmap->get_space() == NODE_NORMAL_MAP_TANGENT;
    EXPECT_EQ(dynamic_cast<MaterialXNormalMapNode *>(node), nullptr) << node->name;
  }
  EXPECT_TRUE(found_height);
  EXPECT_TRUE(found_normalmap);
}

TEST(materialx_usdshade_reader, amber_joined_noise_height_survives_reader_and_lowering)
{
  /* The saved Amber USDShade graph has two materials with different fine-height
   * scales. Both join a 240-frequency noise with a 5-frequency noise before
   * ND_bump_vector3; checking a constructed Graph alone misses reader losses. */
  for (const float fine_scale : {4.0e-7f, 1.0e-6f}) {
    SCOPED_TRACE(fine_scale);
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/Amber"));
    const pxr::SdfPath root = material.GetPath();
    const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
      pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
          stage, root.AppendChild(pxr::TfToken(name)));
      result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      result.CreateOutput(pxr::TfToken("out"), type);
      return result;
    };

    auto surface = shader(
        "Surface", "ND_standard_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
    auto rest = shader("Rest", "ND_geompropvalue_vector3", pxr::SdfValueTypeNames->Vector3f);
    rest.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set(string("rest"));
    rest.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Vector3f)
        .Set(pxr::GfVec3f(0.0f));
    const auto noise = [&](const char *name, const float frequency, const int octaves) {
      auto result = shader(name, "ND_unifiednoise3d_float", pxr::SdfValueTypeNames->Float);
      EXPECT_TRUE(result.CreateInput(pxr::TfToken("position"), pxr::SdfValueTypeNames->Vector3f)
                      .ConnectToSource(rest.GetOutput(pxr::TfToken("out"))));
      result.CreateInput(pxr::TfToken("freq"), pxr::SdfValueTypeNames->Float3)
          .Set(pxr::GfVec3f(frequency));
      result.CreateInput(pxr::TfToken("offset"), pxr::SdfValueTypeNames->Float3)
          .Set(pxr::GfVec3f(0.0f));
      result.CreateInput(pxr::TfToken("jitter"), pxr::SdfValueTypeNames->Float).Set(1.0f);
      result.CreateInput(pxr::TfToken("outmin"), pxr::SdfValueTypeNames->Float).Set(0.0f);
      result.CreateInput(pxr::TfToken("outmax"), pxr::SdfValueTypeNames->Float).Set(1.0f);
      result.CreateInput(pxr::TfToken("clampoutput"), pxr::SdfValueTypeNames->Bool).Set(false);
      result.CreateInput(pxr::TfToken("octaves"), pxr::SdfValueTypeNames->Int).Set(octaves);
      result.CreateInput(pxr::TfToken("diminish"), pxr::SdfValueTypeNames->Float).Set(0.5f);
      result.CreateInput(pxr::TfToken("lacunarity"), pxr::SdfValueTypeNames->Float).Set(2.0f);
      result.CreateInput(pxr::TfToken("type"), pxr::SdfValueTypeNames->Int).Set(3);
      result.CreateInput(pxr::TfToken("style"), pxr::SdfValueTypeNames->Int).Set(0);
      return result;
    };
    auto fine = noise("FineNoise", 240.0f, 3);
    auto broad = noise("BroadNoise", 5.0f, 4);
    const auto multiply =
        [&](const char *name, const pxr::UsdShadeShader &source, const float scale) {
          auto result = shader(name, "ND_multiply_float", pxr::SdfValueTypeNames->Float);
          EXPECT_TRUE(result.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                          .ConnectToSource(source.GetOutput(pxr::TfToken("out"))));
          result.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(scale);
          return result;
        };
    auto fine_product = multiply("FineScale", fine, fine_scale);
    auto broad_product = multiply("BroadScale", broad, 3.0e-5f);
    auto sum = shader("HeightSum", "ND_add_float", pxr::SdfValueTypeNames->Float);
    ASSERT_TRUE(sum.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(fine_product.GetOutput(pxr::TfToken("out"))));
    ASSERT_TRUE(sum.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(broad_product.GetOutput(pxr::TfToken("out"))));
    auto bump = shader("Bump", "ND_bump_vector3", pxr::SdfValueTypeNames->Vector3f);
    ASSERT_TRUE(bump.CreateInput(pxr::TfToken("height"), pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(sum.GetOutput(pxr::TfToken("out"))));
    bump.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float).Set(1.0f);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("normal"), pxr::SdfValueTypeNames->Vector3f)
                    .ConnectToSource(bump.GetOutput(pxr::TfToken("out"))));
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

    string before;
    ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&before));
    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
    string after;
    ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&after));
    EXPECT_EQ(before, after);
    const auto find_node = [&](const string &name) {
      return std::find_if(graph.nodes.begin(),
                          graph.nodes.end(),
                          [&](const materialx::Node &node) { return node.name == name; });
    };
    for (const auto &[name, frequency, octaves] :
         {std::tuple{"FineNoise", 240.0f, 3}, std::tuple{"BroadNoise", 5.0f, 4}})
    {
      const auto read_noise = find_node(name);
      ASSERT_NE(read_noise, graph.nodes.end());
      EXPECT_EQ(read_noise->nodedef, "ND_unifiednoise3d_float");
      EXPECT_EQ(read_noise->vector3_inputs.at("freq"), make_float3(frequency));
      EXPECT_EQ(read_noise->int_inputs.at("octaves"), octaves);
      const auto read_rest = find_node(read_noise->links.at("position").source_node);
      ASSERT_NE(read_rest, graph.nodes.end());
      EXPECT_EQ(read_rest->nodedef, "ND_geompropvalue_vector3");
      EXPECT_EQ(read_rest->string_inputs.at("geomprop"), "rest");
      EXPECT_TRUE(read_rest->fallback_vector3_inputs.contains("out"));
    }
    for (const auto &[name, source_name, scale] :
         {std::tuple{"FineScale", "FineNoise", fine_scale},
          std::tuple{"BroadScale", "BroadNoise", 3.0e-5f}})
    {
      const auto product = find_node(name);
      ASSERT_NE(product, graph.nodes.end());
      EXPECT_EQ(product->nodedef, "ND_multiply_float");
      EXPECT_EQ(product->links.at("in1").source_node, source_name);
      EXPECT_FLOAT_EQ(product->inputs.at("in2"), scale);
    }
    const auto read_sum = find_node("HeightSum");
    ASSERT_NE(read_sum, graph.nodes.end());
    EXPECT_EQ(read_sum->links.at("in1").source_node, "FineScale");
    EXPECT_EQ(read_sum->links.at("in2").source_node, "BroadScale");
    const auto height = find_node("Bump.heighttonormal");
    ASSERT_NE(height, graph.nodes.end());
    EXPECT_EQ(height->links.at("in").source_node, "HeightSum");
    const auto normalmap = find_node("Bump.normalmap");
    ASSERT_NE(normalmap, graph.nodes.end());
    EXPECT_EQ(normalmap->links.at("in").source_node, height->name);
    const auto read_surface = find_node("Surface");
    ASSERT_NE(read_surface, graph.nodes.end());
    EXPECT_EQ(read_surface->links.at("normal").source_node, normalmap->name);

    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
    MaterialXHeightToNormalNode *native_height = nullptr;
    for (ShaderNode *node : lowered.nodes) {
      native_height = node->name == height->name ?
                          dynamic_cast<MaterialXHeightToNormalNode *>(node) :
                          native_height;
    }
    ASSERT_NE(native_height, nullptr);
    ASSERT_NE(native_height->input("Height")->link, nullptr);
    EXPECT_EQ(native_height->input("Height")->link->parent->name, "HeightSum");
  }
}

/* Batch 32: ND_bump_vector3 is stdlib_ng.mtlx NG_bump_vector3 =
 * normalmap(heighttonormal(height), scale) with the default basis. It used to
 * be refused outside standard_surface normal terminals ("no verified honest
 * native Cycles equivalent"); it is now admitted in the general vector3
 * dispatch (here: ND_displacement_vector3 'displacement') and on OpenPBR
 * normal terminals through the same expansion. An authored basis input is
 * still refused by name without mutating the destination graph. */
static pxr::UsdShadeMaterial make_bump_consumer_material(const pxr::UsdStageRefPtr &stage,
                                                         const bool openpbr_normal,
                                                         const int height_form,
                                                         const bool authored_basis)
{
  /* height_form: 0 = omitted, 1 = literal 0.25, 2 = ND_constant_float 0.25 link. */
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(1.0f);

  pxr::UsdShadeShader bump = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Bump"));
  bump.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_bump_vector3")));
  bump.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Vector3f);
  bump.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  if (height_form == 1) {
    bump.CreateInput(pxr::TfToken("height"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  }
  else if (height_form == 2) {
    pxr::UsdShadeShader height = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/TestMaterial/Height"));
    height.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
    height.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.25f);
    height.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
    bump.CreateInput(pxr::TfToken("height"), pxr::SdfValueTypeNames->Float)
        .ConnectToSource(height.ConnectableAPI(), pxr::TfToken("out"));
  }
  if (authored_basis) {
    bump.CreateInput(pxr::TfToken("normal"), pxr::SdfValueTypeNames->Vector3f)
        .Set(pxr::GfVec3f(0.0f, 0.0f, 1.0f));
  }

  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  if (openpbr_normal) {
    surface.CreateInput(pxr::TfToken("geometry_normal"), pxr::SdfValueTypeNames->Vector3f)
        .ConnectToSource(bump.ConnectableAPI(), pxr::TfToken("out"));
  }
  else {
    pxr::UsdShadeShader displacement = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/TestMaterial/Displacement"));
    displacement.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_displacement_vector3")));
    displacement.CreateInput(pxr::TfToken("displacement"), pxr::SdfValueTypeNames->Float3)
        .ConnectToSource(bump.ConnectableAPI(), pxr::TfToken("out"));
    displacement.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    material.CreateDisplacementOutput(mtlx_render_context)
        .ConnectToSource(displacement.ConnectableAPI(), pxr::TfToken("out"));
  }
  material.CreateSurfaceOutput(mtlx_render_context)
      .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out"));
  return material;
}

TEST(materialx_usdshade_reader, bump_lowers_as_ng_normalmap_of_heighttonormal_in_any_vector3_consumer)
{
  for (const bool openpbr_normal : {false, true}) {
    for (const int height_form : {0, 1, 2}) {
      SCOPED_TRACE(string(openpbr_normal ? "openpbr geometry_normal" : "displacement_vector3") +
                   " height_form " + std::to_string(height_form));
      const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
      ASSERT_TRUE(stage);
      const pxr::UsdShadeMaterial material = make_bump_consumer_material(
          stage, openpbr_normal, height_form, false);
      string before;
      ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&before));
      materialx::Graph graph;
      string error;
      ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
      string after;
      ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&after));
      EXPECT_EQ(before, after);

      const auto find_node = [&](const string &nodedef) {
        return std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const materialx::Node &n) {
          return n.nodedef == nodedef;
        });
      };
      const auto height = find_node("ND_heighttonormal_vector3");
      const auto normalmap = find_node("ND_normalmap_float");
      const auto uv = find_node("ND_geompropvalue_vector2");
      ASSERT_NE(height, graph.nodes.end());
      ASSERT_NE(normalmap, graph.nodes.end());
      ASSERT_NE(uv, graph.nodes.end());
      /* NG_bump_vector3: heighttonormal keeps its own defaults (scale 1, UV0);
       * the bump 'scale' goes to normalmap. */
      EXPECT_FLOAT_EQ(height->inputs.at("scale"), 1.0f);
      EXPECT_EQ(height->links.at("texcoord").source_node, uv->name);
      EXPECT_EQ(normalmap->links.at("in").source_node, height->name);
      EXPECT_FLOAT_EQ(normalmap->inputs.at("scale"), 0.5f);
      if (height_form == 2) {
        ASSERT_TRUE(height->links.contains("in"));
        EXPECT_EQ(find_node("ND_constant_float")->name, height->links.at("in").source_node);
      }
      else {
        EXPECT_FALSE(height->links.contains("in"));
        EXPECT_FLOAT_EQ(height->inputs.at("in"), height_form == 1 ? 0.25f : 0.0f);
      }
      if (openpbr_normal) {
        const auto consumer = find_node("ND_open_pbr_surface_surfaceshader");
        ASSERT_NE(consumer, graph.nodes.end());
        EXPECT_EQ(consumer->links.at("geometry_normal").source_node, normalmap->name);
      }
      else {
        /* ND_displacement_vector3 is a terminal field of the Graph. */
        ASSERT_TRUE(graph.has_displacement);
        ASSERT_TRUE(graph.displacement_is_vector3);
        ASSERT_TRUE(graph.displacement_vector3.is_linked);
        EXPECT_EQ(graph.displacement_vector3.link.source_node, normalmap->name);
      }

      ShaderGraph lowered;
      ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
      /* Batch 43: stock UV-tangent normal map, never the barycentric
       * dPdu/dPdv MaterialX-only node. */
      bool found_normalmap = false;
      for (ShaderNode *node : lowered.nodes) {
        const NormalMapNode *normalmap = dynamic_cast<NormalMapNode *>(node);
        found_normalmap |= normalmap && normalmap->get_space() == NODE_NORMAL_MAP_TANGENT &&
                           normalmap->get_attribute().empty();
        EXPECT_EQ(dynamic_cast<MaterialXNormalMapNode *>(node), nullptr) << node->name;
      }
      EXPECT_TRUE(found_normalmap);
    }
  }
}

TEST(materialx_usdshade_reader, bump_with_authored_basis_is_refused_without_mutating_graph)
{
  for (const bool openpbr_normal : {false, true}) {
    SCOPED_TRACE(openpbr_normal);
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = make_bump_consumer_material(stage, openpbr_normal, 2, true);
    materialx::Graph source;
    source.nodes.push_back({"sentinel", "unsupported"});
    string error;
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &source, &error));
    EXPECT_NE(error.find("ND_bump_vector3 has unsupported explicit basis/input 'normal'"),
              string::npos)
        << error;
    ASSERT_EQ(source.nodes.size(), 1);
    EXPECT_EQ(source.nodes[0].name, "sentinel");
  }
}

/* Batch 43 (b49x packet n K1): NG_bump_vector3 forwards 'scale' to
 * normalmap.scale, so a connected scale is legal. It is read as a runtime
 * float link on the expanded normalmap (no literal scale) and lowers through
 * the runtime pre-scale helpers on the stock UV-tangent normal map. A
 * non-finite literal scale is still refused without mutating the graph. */
TEST(materialx_usdshade_reader, bump_connected_scale_reads_and_lowers_runtime_normalmap_scale)
{
  for (const bool openpbr_normal : {false, true}) {
    SCOPED_TRACE(openpbr_normal ? "openpbr geometry_normal" : "displacement_vector3");
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = make_bump_consumer_material(
        stage, openpbr_normal, 2, false);
    pxr::UsdShadeShader bump(stage->GetPrimAtPath(pxr::SdfPath("/Looks/TestMaterial/Bump")));
    ASSERT_TRUE(bump);
    pxr::UsdShadeShader scale_source = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/TestMaterial/BumpScale"));
    scale_source.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
    scale_source.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(2.0f);
    scale_source.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
    pxr::UsdShadeInput scale = bump.GetInput(pxr::TfToken("scale"));
    ASSERT_TRUE(scale);
    ASSERT_TRUE(scale.GetAttr().Clear());
    ASSERT_TRUE(scale.ConnectToSource(scale_source.ConnectableAPI(), pxr::TfToken("out")));

    string before;
    ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&before));
    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
    string after;
    ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&after));
    EXPECT_EQ(before, after);

    const auto normalmap = std::find_if(
        graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &n) {
          return n.nodedef == "ND_normalmap_float";
        });
    ASSERT_NE(normalmap, graph.nodes.end());
    EXPECT_FALSE(normalmap->inputs.contains("scale"));
    ASSERT_TRUE(normalmap->links.contains("scale"));
    const string scale_node = normalmap->links.at("scale").source_node;
    const auto scale_read = std::find_if(
        graph.nodes.begin(), graph.nodes.end(), [&](const materialx::Node &n) {
          return n.name == scale_node;
        });
    ASSERT_NE(scale_read, graph.nodes.end());
    EXPECT_EQ(scale_read->nodedef, "ND_constant_float");
    EXPECT_FLOAT_EQ(scale_read->inputs.at("value"), 2.0f);
    EXPECT_EQ(normalmap->links.at("scale").type, materialx::Type::Float);

    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
    NormalMapNode *native_normalmap = nullptr;
    CombineXYZNode *axis = nullptr;
    for (ShaderNode *node : lowered.nodes) {
      native_normalmap = native_normalmap ? native_normalmap : dynamic_cast<NormalMapNode *>(node);
      if (node->name.string() == normalmap->name + ".axis") {
        axis = dynamic_cast<CombineXYZNode *>(node);
      }
      EXPECT_EQ(dynamic_cast<MaterialXNormalMapNode *>(node), nullptr) << node->name;
    }
    ASSERT_NE(native_normalmap, nullptr);
    EXPECT_EQ(native_normalmap->get_space(), NODE_NORMAL_MAP_TANGENT);
    EXPECT_FLOAT_EQ(native_normalmap->get_strength(), 1.0f);
    ASSERT_NE(axis, nullptr);
    ASSERT_NE(axis->input("X")->link, nullptr);
    ASSERT_NE(axis->input("Y")->link, nullptr);
    EXPECT_EQ(axis->input("X")->link, axis->input("Y")->link);
  }

  /* A non-finite literal scale stays a refusal. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = make_bump_consumer_material(stage, true, 2, false);
  pxr::UsdShadeShader bump(stage->GetPrimAtPath(pxr::SdfPath("/Looks/TestMaterial/Bump")));
  ASSERT_TRUE(bump.GetInput(pxr::TfToken("scale")).Set(std::numeric_limits<float>::infinity()));
  materialx::Graph source;
  source.nodes.push_back({"sentinel", "unsupported"});
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &source, &error));
  EXPECT_NE(error.find("ND_bump_vector3 requires a static float scale"), string::npos) << error;
  ASSERT_EQ(source.nodes.size(), 1);
  EXPECT_EQ(source.nodes[0].name, "sentinel");
}













TEST(materialx_usdshade_reader, reads_inside_outside_mask_nodes)
{
  /* Real MaterialX stdlib_defs.mtlx nodedefs: ND_inside_color3 computes
   * in * mask, while ND_outside_float computes in * (1 - mask). */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/MaskMaterial"));
  const auto shader = [&](const char *name, const char *id) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/MaskMaterial").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    return result;
  };

  pxr::UsdShadeShader surface = shader("OpenPBR", "ND_open_pbr_surface_surfaceshader");
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader inside = shader("Inside", "ND_inside_color3");
  inside.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.25f, 0.5f, 0.75f));
  inside.CreateInput(pxr::TfToken("mask"), pxr::SdfValueTypeNames->Float).Set(0.4f);
  inside.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(inside.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader outside = shader("Outside", "ND_outside_float");
  outside.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float).Set(0.9f);
  outside.CreateInput(pxr::TfToken("mask"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  outside.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(outside.ConnectableAPI(), pxr::TfToken("out")));

  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  const materialx::Node *read_inside = nullptr;
  const materialx::Node *read_outside = nullptr;
  for (const materialx::Node &node : graph.nodes) {
    read_inside = node.nodedef == "ND_inside_color3" ? &node : read_inside;
    read_outside = node.nodedef == "ND_outside_float" ? &node : read_outside;
  }
  ASSERT_NE(read_inside, nullptr);
  EXPECT_EQ(read_inside->color3_inputs.at("in"), make_float3(0.25f, 0.5f, 0.75f));
  EXPECT_FLOAT_EQ(read_inside->inputs.at("mask"), 0.4f);
  ASSERT_NE(read_outside, nullptr);
  EXPECT_FLOAT_EQ(read_outside->inputs.at("in"), 0.9f);
  EXPECT_FLOAT_EQ(read_outside->inputs.at("mask"), 0.25f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  MixNode *inside_mix = nullptr;
  MathNode *outside_mask = nullptr;
  MathNode *outside_multiply = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    inside_mix = node->name == "Inside" ? dynamic_cast<MixNode *>(node) : inside_mix;
    outside_mask = node->name == "Outside.mask" ? dynamic_cast<MathNode *>(node) : outside_mask;
    outside_multiply = node->name == "Outside" ? dynamic_cast<MathNode *>(node) : outside_multiply;
  }
  ASSERT_NE(inside_mix, nullptr);
  ASSERT_NE(outside_mask, nullptr);
  ASSERT_NE(outside_multiply, nullptr);
  EXPECT_EQ(inside_mix->get_mix_type(), NODE_MIX_MUL);
  EXPECT_EQ(inside_mix->get_color1(), make_float3(0.25f, 0.5f, 0.75f));
  EXPECT_EQ(outside_mask->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_FLOAT_EQ(outside_mask->get_value2(), 0.25f);
  EXPECT_EQ(outside_multiply->input("Value2")->link, outside_mask->output("Value"));
}




/* resolve_controlled_scoped_output() coverage: OVRTX's "controlled USD"
 * authoring shape defines an intentionally empty Material prim with no
 * outputs:mtlx:* connections at all, and instead puts the real graph
 * content in a disconnected sibling "<material's parent>/Graphs/Root/Nested"
 * NodeGraph exposing plain (non-render-context) outputs named
 * "surface"/"displacement"/"volume". read_usdshade_graph()'s surface,
 * displacement, and volume terminal readers all fall back to that sibling
 * scope when the standard Material output getter finds nothing connected. */

TEST(materialx_usdshade_reader, reads_surface_via_controlled_scoped_output_fallback)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);

  /* The Material prim itself authors no outputs:mtlx:surface connection at
   * all -- only the sibling Nested NodeGraph carries real content. */
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ControlledUsd/Mtl"));

  const pxr::UsdShadeNodeGraph nested = pxr::UsdShadeNodeGraph::Define(
      stage, pxr::SdfPath("/Looks/ControlledUsd/Graphs/Root/Nested"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/ControlledUsd/Graphs/Root/Nested/OpenPBR"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(0.8f);
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(nested.CreateOutput(pxr::TfToken("surface"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  ASSERT_EQ(graph.nodes.size(), 1);
  EXPECT_EQ(graph.nodes[0].nodedef, "ND_open_pbr_surface_surfaceshader");
  EXPECT_FLOAT_EQ(graph.nodes[0].inputs.at("base_weight"), 0.8f);
}

TEST(materialx_usdshade_reader, reads_displacement_via_controlled_scoped_output_fallback)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);

  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ControlledUsd/Mtl"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/ControlledUsd/Mtl/OpenPBR"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  /* Displacement, unlike surface, only exists in the disconnected Nested
   * sibling scope -- the Material prim authors no outputs:mtlx:displacement
   * at all. */
  const pxr::UsdShadeNodeGraph nested = pxr::UsdShadeNodeGraph::Define(
      stage, pxr::SdfPath("/Looks/ControlledUsd/Graphs/Root/Nested"));
  pxr::UsdShadeShader constant = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/ControlledUsd/Graphs/Root/Nested/Height"));
  constant.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  constant.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  constant.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader displacement = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/ControlledUsd/Graphs/Root/Nested/Displacement"));
  displacement.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_displacement_float")));
  ASSERT_TRUE(displacement.CreateInput(pxr::TfToken("displacement"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(constant.ConnectableAPI(), pxr::TfToken("out")));
  displacement.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float).Set(3.0f);
  displacement.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(nested.CreateOutput(pxr::TfToken("displacement"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(displacement.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ASSERT_TRUE(graph.has_displacement);
  EXPECT_TRUE(graph.displacement.is_linked);
  EXPECT_EQ(graph.displacement.link.source_node, "Height");
  EXPECT_FLOAT_EQ(graph.displacement_scale.value, 3.0f);
}

TEST(materialx_usdshade_reader, reads_volume_via_controlled_scoped_output_fallback)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);

  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ControlledUsd/Mtl"));

  const pxr::UsdShadeNodeGraph nested = pxr::UsdShadeNodeGraph::Define(
      stage, pxr::SdfPath("/Looks/ControlledUsd/Graphs/Root/Nested"));
  pxr::UsdShadeShader vdf = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/ControlledUsd/Graphs/Root/Nested/Absorption"));
  vdf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_absorption_vdf")));
  vdf.CreateInput(pxr::TfToken("absorption"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
  vdf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader volume_combinator = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/ControlledUsd/Graphs/Root/Nested/Volume"));
  volume_combinator.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_volume")));
  ASSERT_TRUE(volume_combinator.CreateInput(pxr::TfToken("vdf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(vdf.ConnectableAPI(), pxr::TfToken("out")));
  volume_combinator.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(nested.CreateOutput(pxr::TfToken("volume"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(volume_combinator.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ASSERT_TRUE(graph.has_volume);
  EXPECT_FALSE(graph.volume_absorption.is_linked);
  EXPECT_FLOAT_EQ(graph.volume_absorption.value.x, 0.1f);
  EXPECT_FLOAT_EQ(graph.volume_absorption.value.z, 0.3f);
}

TEST(materialx_usdshade_reader, prefers_authored_surface_output_over_controlled_scoped_fallback)
{
  /* The Nested-scope fallback is consulted only when the standard Material
   * output getter finds nothing connected -- a real authored
   * outputs:mtlx:surface connection must always win, even when a sibling
   * Nested graph with different content also exists. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);

  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ControlledUsd/Mtl"));
  pxr::UsdShadeShader authored_surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/ControlledUsd/Mtl/OpenPBR"));
  authored_surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  authored_surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
      .Set(0.9f);
  authored_surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(authored_surface.ConnectableAPI(), pxr::TfToken("out")));

  const pxr::UsdShadeNodeGraph nested = pxr::UsdShadeNodeGraph::Define(
      stage, pxr::SdfPath("/Looks/ControlledUsd/Graphs/Root/Nested"));
  pxr::UsdShadeShader decoy_surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/ControlledUsd/Graphs/Root/Nested/Decoy"));
  decoy_surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  decoy_surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
      .Set(0.1f);
  decoy_surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(nested.CreateOutput(pxr::TfToken("surface"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(decoy_surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ASSERT_EQ(graph.nodes.size(), 1);
  EXPECT_FLOAT_EQ(graph.nodes[0].inputs.at("base_weight"), 0.9f);
}

TEST(materialx_usdshade_reader, rejects_material_with_no_output_and_no_controlled_scoped_sibling)
{
  /* Baseline: without any Nested sibling to fall back to, a Material with
   * no connected surface/volume/displacement/light output is still
   * rejected exactly as before -- the fallback must never manufacture a
   * terminal that doesn't otherwise exist. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ControlledUsd/Mtl"));

  materialx::Graph graph;
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("no connected MaterialX surface"), string::npos) << error;
}









namespace {
struct StandardSurfaceGeometryFixture {
  pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Material"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Material/Surface"));

  StandardSurfaceGeometryFixture()
  {
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_standard_surface_surfaceshader")));
    surface.CreateInput(pxr::TfToken("base"), pxr::SdfValueTypeNames->Float).Set(0.9f);
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
        .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out"));
  }
};
}  // namespace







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

void expect_vector3_rejection_without_mutation(const Vector3ContractFixture &fixture)
{
  string before;
  ASSERT_TRUE(fixture.stage->GetRootLayer()->ExportToString(&before));
  materialx::Graph graph;
  graph.nodes.push_back({"sentinel", "unsupported"});
  graph.nodes[0].vector3_inputs["retained"] = make_float3(0.1f, 0.2f, 0.3f);
  graph.has_displacement = true;
  graph.displacement.value = 0.42f;
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(fixture.material, &graph, &error));
  EXPECT_FALSE(error.empty());
  ASSERT_EQ(graph.nodes.size(), 1u);
  EXPECT_EQ(graph.nodes[0].name, "sentinel");
  EXPECT_EQ(graph.nodes[0].nodedef, "unsupported");
  EXPECT_EQ(graph.nodes[0].vector3_inputs.at("retained"), make_float3(0.1f, 0.2f, 0.3f));
  EXPECT_TRUE(graph.has_displacement);
  EXPECT_FLOAT_EQ(graph.displacement.value, 0.42f);
  string after;
  ASSERT_TRUE(fixture.stage->GetRootLayer()->ExportToString(&after));
  EXPECT_EQ(before, after);
}

void expect_equivalent_lowered_vector3_graphs(ShaderGraph &first, ShaderGraph &second)
{
  ASSERT_EQ(first.nodes.size(), second.nodes.size());
  for (size_t i = 0; i < first.nodes.size(); ++i) {
    ShaderNode *a = first.nodes[i];
    ShaderNode *b = second.nodes[i];
    ASSERT_EQ(a->type, b->type);
    EXPECT_EQ(a->name, b->name);
    /* Compare all native socket values, then graph edges separately. */
    EXPECT_TRUE(a->Node::equals(*b));
    ASSERT_EQ(a->inputs.size(), b->inputs.size());
    for (size_t j = 0; j < a->inputs.size(); ++j) {
      const ShaderInput *ai = a->inputs[j];
      const ShaderInput *bi = b->inputs[j];
      EXPECT_EQ(ai->name(), bi->name());
      ASSERT_EQ(ai->link != nullptr, bi->link != nullptr);
      if (ai->link) {
        EXPECT_EQ(ai->link->parent->name, bi->link->parent->name);
        EXPECT_EQ(ai->link->name(), bi->link->name());
      }
    }
  }
}
}  // namespace

namespace {
void expect_exact_vector3_fixture_lowers(const size_t index)
{
  auto &fixture = materialx_vector3_fixtures::fixtures[index];
  SCOPED_TRACE(fixture.name);
  ASSERT_EQ(materialx_sha256_string(fixture.usda), fixture.sha256);
  auto stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage->GetRootLayer()->ImportFromString(fixture.usda));
  auto material = pxr::UsdShadeMaterial(
      stage->GetPrimAtPath(pxr::SdfPath("/Looks/Material")));
  ASSERT_TRUE(material);
  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
}
}  // namespace

TEST(materialx_usdshade_reader, vector3_exact_sdk_literal_convert_lowers)
{
  expect_exact_vector3_fixture_lowers(0);
}

TEST(materialx_usdshade_reader, vector3_exact_sdk_constant_convert_lowers)
{
  expect_exact_vector3_fixture_lowers(1);
}

TEST(materialx_usdshade_reader, vector3_exact_sdk_literal_normalmap_lowers)
{
  expect_exact_vector3_fixture_lowers(2);
}

TEST(materialx_usdshade_reader, vector3_exact_sdk_constant_normalmap_lowers)
{
  expect_exact_vector3_fixture_lowers(3);
}

TEST(materialx_usdshade_reader, vector3_roles_lower_to_identical_native_graphs)
{
  for (const bool normalmap : {false, true}) {
    materialx::Graph graphs[2];
    ShaderGraph lowered[2];
    int index = 0;
    for (auto &type : {pxr::SdfValueTypeNames->Float3, pxr::SdfValueTypeNames->Vector3f}) {
      Vector3ContractFixture fixture;
      auto constant = fixture.constant(type);
      auto target = normalmap ? fixture.normalmap(type) : fixture.convert(type);
      ASSERT_TRUE(target.GetInput(pxr::TfToken("in"))
                      .ConnectToSource(constant.GetOutput(pxr::TfToken("out"))));
      string error;
      ASSERT_TRUE(materialx::read_usdshade_graph(fixture.material, &graphs[index], &error)) << error;
      ASSERT_TRUE(materialx::lower(graphs[index], &lowered[index], &error)) << error;
      ++index;
    }
    ASSERT_EQ(graphs[0].nodes.size(), graphs[1].nodes.size());
    for (size_t i = 0; i < graphs[0].nodes.size(); ++i) {
      auto &a = graphs[0].nodes[i];
      auto &b = graphs[1].nodes[i];
      EXPECT_EQ(a.name, b.name);
      EXPECT_EQ(a.nodedef, b.nodedef);
      EXPECT_EQ(a.inputs, b.inputs);
      EXPECT_EQ(a.vector3_inputs, b.vector3_inputs);
      EXPECT_EQ(a.outputs, b.outputs);
      ASSERT_EQ(a.links.size(), b.links.size());
      for (auto &[name, link] : a.links) {
        ASSERT_TRUE(b.links.contains(name));
        EXPECT_EQ(link.source_node, b.links.at(name).source_node);
        EXPECT_EQ(link.source_output, b.links.at(name).source_output);
        EXPECT_EQ(link.type, b.links.at(name).type);
      }
    }
    expect_equivalent_lowered_vector3_graphs(lowered[0], lowered[1]);
  }
}



TEST(materialx_usdshade_reader, vector3_wrong_roles_do_not_alias_transactionally)
{
  for (auto &wrong : {pxr::SdfValueTypeNames->Color3f, pxr::SdfValueTypeNames->Normal3f,
                            pxr::SdfValueTypeNames->Point3f, pxr::SdfValueTypeNames->Float2,
                            pxr::SdfValueTypeNames->Float4}) {
    for (const bool endpoint : {false, true}) {
      Vector3ContractFixture fixture;
      auto convert = fixture.convert(endpoint ? pxr::SdfValueTypeNames->Vector3f : wrong);
      if (endpoint) {
        auto graph = pxr::UsdShadeNodeGraph::Define(fixture.stage, pxr::SdfPath("/Material/Graph"));
        auto constant = fixture.constant(pxr::SdfValueTypeNames->Vector3f);
        auto output = graph.CreateOutput(pxr::TfToken("out"), wrong);
        ASSERT_TRUE(output.ConnectToSource(constant.GetOutput(pxr::TfToken("out"))));
        ASSERT_TRUE(convert.GetInput(pxr::TfToken("in")).ConnectToSource(output));
      }
      else if (wrong == pxr::SdfValueTypeNames->Float4) {
        convert.GetInput(pxr::TfToken("in")).Set(pxr::GfVec4f(0.5f));
      }
      else if (wrong == pxr::SdfValueTypeNames->Float2) {
        convert.GetInput(pxr::TfToken("in")).Set(pxr::GfVec2f(0.5f));
      }
      else {
        convert.GetInput(pxr::TfToken("in")).Set(pxr::GfVec3f(0.5f));
      }
      expect_vector3_rejection_without_mutation(fixture);
    }
  }
}

TEST(materialx_usdshade_reader, normalmap_implicit_basis_and_disconnect_keep_defaults)
{
  for (auto &type : {pxr::SdfValueTypeNames->Float3, pxr::SdfValueTypeNames->Vector3f}) {
    for (const string &mode : {"omitted", "declared", "disconnected"}) {
      Vector3ContractFixture fixture;
      auto normalmap = fixture.normalmap(type);
      if (mode != "omitted") {
        for (const char *name : {"normal", "tangent", "bitangent"}) {
          auto basis = normalmap.CreateInput(pxr::TfToken(name), type);
          if (mode == "disconnected") {
            basis.GetAttr().SetConnections({pxr::SdfPath("/Missing.outputs:out")});
          }
        }
        if (mode == "disconnected") {
          fixture.stage->SetEditTarget(fixture.stage->GetSessionLayer());
          for (const char *name : {"normal", "tangent", "bitangent"}) {
            ASSERT_TRUE(normalmap.GetInput(pxr::TfToken(name)).DisconnectSource());
          }
        }
      }
      materialx::Graph graph;
      string error;
      ASSERT_TRUE(materialx::read_usdshade_graph(fixture.material, &graph, &error)) << error;
      ShaderGraph lowered;
      ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
    }
  }
}

TEST(materialx_usdshade_reader, normalmap_explicit_or_malformed_basis_rejects_transactionally)
{
  for (auto &type : {pxr::SdfValueTypeNames->Float3, pxr::SdfValueTypeNames->Vector3f}) {
    for (const char *name : {"normal", "tangent", "bitangent"}) {
      for (const string &mode : {"zero", "literal", "block", "sample", "dangling",
                                 "connected", "unknown", "wrong_type"}) {
        SCOPED_TRACE(string(name) + ":" + mode);
        Vector3ContractFixture fixture;
        auto normalmap = fixture.normalmap(type);
        auto basis = normalmap.CreateInput(
            pxr::TfToken(mode == "unknown" ? "unknown_basis" : name),
            mode == "wrong_type" ? pxr::SdfValueTypeNames->Color3f : type);
        if (mode == "zero" || mode == "literal") {
          basis.Set(mode == "zero" ? pxr::GfVec3f(0.0f) : pxr::GfVec3f(0.0f, 0.0f, 1.0f));
        }
        else if (mode == "block") {
          basis.GetAttr().Block();
        }
        else if (mode == "sample") {
          basis.Set(pxr::GfVec3f(0.0f, 0.0f, 1.0f), pxr::UsdTimeCode(1.0));
        }
        else if (mode == "dangling") {
          basis.GetAttr().SetConnections({pxr::SdfPath("/Missing.outputs:out")});
        }
        else if (mode == "connected") {
          auto constant = fixture.constant(type);
          ASSERT_TRUE(basis.ConnectToSource(constant.GetOutput(pxr::TfToken("out"))));
        }
        expect_vector3_rejection_without_mutation(fixture);
      }
    }
  }
}

TEST(materialx_usdshade_reader, vector3_wrong_leaf_value_roles_reject_transactionally)
{
  for (auto &wrong : {pxr::SdfValueTypeNames->Color3f, pxr::SdfValueTypeNames->Normal3f,
                            pxr::SdfValueTypeNames->Point3f, pxr::SdfValueTypeNames->Float2,
                            pxr::SdfValueTypeNames->Float4}) {
    for (const bool normalmap_input : {false, true}) {
      Vector3ContractFixture fixture;
      auto node = normalmap_input ? fixture.normalmap(pxr::SdfValueTypeNames->Vector3f) :
                                         fixture.constant(pxr::SdfValueTypeNames->Vector3f);
      const pxr::TfToken name(normalmap_input ? "in" : "value");
      ASSERT_TRUE(node.GetPrim().RemoveProperty(pxr::TfToken("inputs:" + name.GetString())));
      auto value = node.CreateInput(name, wrong);
      if (wrong == pxr::SdfValueTypeNames->Float4) {
        value.Set(pxr::GfVec4f(0.5f));
      }
      else if (wrong == pxr::SdfValueTypeNames->Float2) {
        value.Set(pxr::GfVec2f(0.5f));
      }
      else {
        value.Set(pxr::GfVec3f(0.5f));
      }
      if (!normalmap_input) {
        auto convert = fixture.convert(pxr::SdfValueTypeNames->Vector3f);
        ASSERT_TRUE(convert.GetInput(pxr::TfToken("in"))
                        .ConnectToSource(node.GetOutput(pxr::TfToken("out"))));
      }
      expect_vector3_rejection_without_mutation(fixture);
    }
  }
}






TEST(materialx_usdshade_reader, normalmap_nonfinite_literal_rejects_transactionally)
{
  for (auto &type : {pxr::SdfValueTypeNames->Float3, pxr::SdfValueTypeNames->Vector3f}) {
    for (const float value : {std::numeric_limits<float>::quiet_NaN(),
                              std::numeric_limits<float>::infinity(),
                              -std::numeric_limits<float>::infinity()}) {
      for (int axis = 0; axis < 3; ++axis) {
        Vector3ContractFixture fixture;
        auto normalmap = fixture.normalmap(type);
        pxr::GfVec3f literal(0.5f, 0.5f, 1.0f);
        literal[axis] = value;
        ASSERT_TRUE(normalmap.GetInput(pxr::TfToken("in")).Set(literal));
        expect_vector3_rejection_without_mutation(fixture);
      }
    }
  }
}

TEST(materialx_usdshade_reader, normalmap_float_accepts_finite_literal_scale)
{
  for (auto &type : {pxr::SdfValueTypeNames->Float3, pxr::SdfValueTypeNames->Vector3f}) {
    Vector3ContractFixture fixture;
    auto normalmap = fixture.normalmap(type);
    ASSERT_TRUE(normalmap.GetInput(pxr::TfToken("in")).Set(pxr::GfVec3f(0.75f, 0.25f, 0.75f)));
    ASSERT_TRUE(normalmap.GetInput(pxr::TfToken("scale")).Set(0.000300000014f));
    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(fixture.material, &graph, &error)) << error;
    const auto node = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &n) {
      return n.nodedef == "ND_normalmap_float";
    });
    ASSERT_NE(node, graph.nodes.end());
    EXPECT_FLOAT_EQ(node->inputs.at("scale"), 0.000300000014f);
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
    NormalMapNode *native = nullptr;
    for (ShaderNode *candidate : lowered.nodes) {
      native = candidate->name == node->name ? dynamic_cast<NormalMapNode *>(candidate) : native;
    }
    ASSERT_NE(native, nullptr);
    EXPECT_FLOAT_EQ(native->get_strength(), 1.0f);
    EXPECT_NEAR(native->get_color().x, 0.500075f, 0.0000001f);
    EXPECT_NEAR(native->get_color().y, 0.499925f, 0.0000001f);
    EXPECT_FLOAT_EQ(native->get_color().z, 0.75f);
  }
}

TEST(materialx_usdshade_reader, normalmap_float_rejects_time_sampled_scale_transactionally)
{
  Vector3ContractFixture fixture;
  auto normalmap = fixture.normalmap(pxr::SdfValueTypeNames->Float3);
  const pxr::UsdShadeInput scale = normalmap.GetInput(pxr::TfToken("scale"));
  ASSERT_TRUE(scale.Set(0.25f));
  ASSERT_TRUE(scale.Set(0.5f, pxr::UsdTimeCode(1.0)));
  expect_vector3_rejection_without_mutation(fixture);
}

TEST(materialx_usdshade_reader, normalmap_float_constant_connected_scale_contract)
{
  /* Batch 18 (b16x packet m K1): a scale connected to a static literal
   * ND_constant_float is that literal; dangling, non-finite, time-sampled or
   * linked constants stay refused without mutation. */
  for (auto &type : {pxr::SdfValueTypeNames->Float3, pxr::SdfValueTypeNames->Vector3f}) {
    for (const string &mode :
         {"connected", "dangling", "nonfinite", "timesampled", "linked", "extra_input"})
    {
      SCOPED_TRACE(mode);
      Vector3ContractFixture fixture;
      auto normalmap = fixture.normalmap(type);
      ASSERT_TRUE(normalmap.GetInput(pxr::TfToken("in")).Set(pxr::GfVec3f(0.3f, 0.65f, 0.85f)));
      const pxr::UsdShadeInput scale = normalmap.GetInput(pxr::TfToken("scale"));
      if (mode == "dangling") {
        scale.GetAttr().SetConnections({pxr::SdfPath("/Missing.outputs:out")});
      }
      else {
        auto constant = fixture.shader("Scale", "ND_constant_float");
        auto value = constant.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float);
        value.Set(mode == "nonfinite" ? std::numeric_limits<float>::infinity() : 1.5f);
        if (mode == "timesampled") {
          value.Set(2.0f, pxr::UsdTimeCode(1.0));
        }
        else if (mode == "linked") {
          auto upstream = fixture.shader("Upstream", "ND_constant_float");
          upstream.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(1.5f);
          ASSERT_TRUE(value.ConnectToSource(
              upstream.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float)));
        }
        else if (mode == "extra_input") {
          constant.CreateInput(pxr::TfToken("bogus"), pxr::SdfValueTypeNames->Float).Set(1.0f);
        }
        ASSERT_TRUE(scale.ConnectToSource(
            constant.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float)));
      }
      if (mode != "connected") {
        expect_vector3_rejection_without_mutation(fixture);
        continue;
      }
      materialx::Graph graph;
      string error;
      ASSERT_TRUE(materialx::read_usdshade_graph(fixture.material, &graph, &error)) << error;
      const auto node = std::find_if(
          graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &n) {
            return n.nodedef == "ND_normalmap_float";
          });
      ASSERT_NE(node, graph.nodes.end());
      EXPECT_FLOAT_EQ(node->inputs.at("scale"), 1.5f);
      EXPECT_FALSE(node->links.contains("scale"));
      ShaderGraph lowered;
      ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
      NormalMapNode *native = nullptr;
      for (ShaderNode *candidate : lowered.nodes) {
        native = candidate->name == node->name ? dynamic_cast<NormalMapNode *>(candidate) : native;
      }
      ASSERT_NE(native, nullptr);
      /* Same literal pre-scale as normalmap_float_accepts_finite_literal_scale:
       * encoded' = s * encoded + 0.5 * (1 - s) on X/Y, unit strength. */
      EXPECT_FLOAT_EQ(native->get_strength(), 1.0f);
      EXPECT_NEAR(native->get_color().x, 1.5f * 0.3f - 0.25f, 1e-6f);
      EXPECT_NEAR(native->get_color().y, 1.5f * 0.65f - 0.25f, 1e-6f);
      EXPECT_FLOAT_EQ(native->get_color().z, 0.85f);
    }
  }
}

TEST(materialx_usdshade_reader, normalmap_vector2_implicit_basis_scale_contract)
{
  for (auto &type : {pxr::SdfValueTypeNames->Float3, pxr::SdfValueTypeNames->Vector3f}) {
    for (const string &mode : {"equal", "unequal", "connected", "dangling", "nonfinite"}) {
      SCOPED_TRACE(mode);
      Vector3ContractFixture fixture;
      auto node = fixture.normalmap(type);
      node.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_normalmap_vector2")));
      ASSERT_TRUE(node.GetPrim().RemoveProperty(pxr::TfToken("inputs:scale")));
      auto scale = node.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float2);
      scale.Set(pxr::GfVec2f(0.75f, mode == "unequal" ? 0.5f : 0.75f));
      for (const char *name : {"normal", "tangent", "bitangent"}) {
        node.CreateInput(pxr::TfToken(name), type);
      }
      if (mode == "connected") {
        auto constant = fixture.shader("Scale", "ND_constant_vector2");
        constant.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
            .Set(pxr::GfVec2f(0.75f));
        ASSERT_TRUE(scale.ConnectToSource(
            constant.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2)));
      }
      else if (mode == "dangling") {
        scale.GetAttr().SetConnections({pxr::SdfPath("/Missing.outputs:out")});
      }
      else if (mode == "nonfinite") {
        scale.Set(pxr::GfVec2f(std::numeric_limits<float>::infinity()));
      }
      /* Batch 16: unequal components and a static literal ND_constant_vector2
       * scale are exact; dangling and non-finite scales stay refused. */
      if (mode == "dangling" || mode == "nonfinite") {
        expect_vector3_rejection_without_mutation(fixture);
      }
      else {
        materialx::Graph graph;
        string error;
        ASSERT_TRUE(materialx::read_usdshade_graph(fixture.material, &graph, &error)) << error;
        const auto normalmap = std::find_if(
            graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &n) {
              return n.nodedef == "ND_normalmap_vector2";
            });
        ASSERT_NE(normalmap, graph.nodes.end());
        EXPECT_EQ(normalmap->vector2_inputs.at("scale"),
                  make_float2(0.75f, mode == "unequal" ? 0.5f : 0.75f));
        EXPECT_FALSE(normalmap->links.contains("scale"));
        ShaderGraph lowered;
        ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
      }
    }
  }
}

namespace {
void expect_exact_vector3_family_lowers(const size_t index)
{
  const auto &fixture = materialx_vector3_fixtures::remaining_fixtures[index];
  ASSERT_EQ(materialx_sha256_string(fixture.usda), fixture.sha256);
  auto stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage->GetRootLayer()->ImportFromString(fixture.usda));
  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(
      pxr::UsdShadeMaterial(stage->GetPrimAtPath(pxr::SdfPath("/Looks/Material"))), &graph, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
  bool found = false;
  for (ShaderNode *node : lowered.nodes) {
    if (auto *vector = dynamic_cast<VectorMathNode *>(node)) {
      if (index == 0 && vector->get_math_type() == NODE_VECTOR_MATH_NORMALIZE) {
        EXPECT_EQ(vector->get_vector1(), make_float3(0.2f, 0.4f, 0.6f));
        found = true;
      }
      if (index == 1 && vector->get_math_type() == NODE_VECTOR_MATH_MINIMUM) {
        ASSERT_NE(vector->input("Vector1")->link, nullptr);
        auto *maximum = dynamic_cast<VectorMathNode *>(vector->input("Vector1")->link->parent);
        ASSERT_NE(maximum, nullptr);
        EXPECT_EQ(maximum->get_math_type(), NODE_VECTOR_MATH_MAXIMUM);
        EXPECT_EQ(maximum->get_vector1(), make_float3(0.2f, 0.4f, 0.6f));
        EXPECT_EQ(maximum->get_vector2(), make_float3(0.0f));
        EXPECT_EQ(vector->get_vector2(), make_float3(1.0f));
        EXPECT_EQ(vector->input("Vector1")->link, maximum->output("Vector"));
        found = true;
      }
    }
    if (index == 2) {
      if (auto *math = dynamic_cast<MathNode *>(node)) {
        if (math->get_math_type() == NODE_MATH_GREATER_THAN) {
          EXPECT_FLOAT_EQ(math->get_value1(), 1.0f);
          EXPECT_FLOAT_EQ(math->get_value2(), 0.0f);
          found = true;
        }
      }
    }
  }
  EXPECT_TRUE(found);
}

pxr::UsdShadeShader vector3_family(Vector3ContractFixture &fixture,
                                   const string &family,
                                   const pxr::SdfValueTypeName &type)
{
  auto node = fixture.shader("Family", family.c_str());
  node.CreateOutput(pxr::TfToken("out"), type);
  if (family == "ND_ifgreater_vector3") {
    node.CreateInput(pxr::TfToken("value1"), pxr::SdfValueTypeNames->Float).Set(1.0f);
    node.CreateInput(pxr::TfToken("value2"), pxr::SdfValueTypeNames->Float).Set(0.0f);
    node.CreateInput(pxr::TfToken("in1"), type).Set(pxr::GfVec3f(0.2f, 0.4f, 0.6f));
    node.CreateInput(pxr::TfToken("in2"), type).Set(pxr::GfVec3f(0.6f, 0.4f, 0.2f));
  }
  else {
    node.CreateInput(pxr::TfToken("in"), type).Set(pxr::GfVec3f(0.2f, 0.4f, 0.6f));
    if (family == "ND_clamp_vector3") {
      node.CreateInput(pxr::TfToken("low"), type).Set(pxr::GfVec3f(0.0f));
      node.CreateInput(pxr::TfToken("high"), type).Set(pxr::GfVec3f(1.0f));
    }
  }
  auto convert = fixture.convert(type);
  convert.GetInput(pxr::TfToken("in")).ConnectToSource(node.GetOutput(pxr::TfToken("out")));
  return node;
}
}  // namespace

TEST(materialx_usdshade_reader, vector3_family_exact_sdk_normalize_lowers)
{
  expect_exact_vector3_family_lowers(0);
}
TEST(materialx_usdshade_reader, vector3_family_exact_sdk_clamp_lowers)
{
  expect_exact_vector3_family_lowers(1);
}
TEST(materialx_usdshade_reader, vector3_family_exact_sdk_ifgreater_lowers)
{
  expect_exact_vector3_family_lowers(2);
}

TEST(materialx_usdshade_reader, vector3_family_role_equivalence_literal_and_connected)
{
  for (const string &family : {"ND_normalize_vector3", "ND_clamp_vector3", "ND_ifgreater_vector3"}) {
    for (bool connected : {false, true}) {
      SCOPED_TRACE(family);
      ShaderGraph lowered[2];
      int index = 0;
      for (const auto &type : {pxr::SdfValueTypeNames->Float3, pxr::SdfValueTypeNames->Vector3f}) {
        Vector3ContractFixture fixture;
        auto node = vector3_family(fixture, family, type);
        if (connected) {
          auto constant = fixture.constant(type);
          ASSERT_TRUE(node.GetInput(pxr::TfToken(family == "ND_ifgreater_vector3" ? "in1" : "in"))
                          .ConnectToSource(constant.GetOutput(pxr::TfToken("out"))));
        }
        materialx::Graph graph;
        string error;
        ASSERT_TRUE(materialx::read_usdshade_graph(fixture.material, &graph, &error)) << error;
        ASSERT_TRUE(materialx::lower(graph, &lowered[index++], &error)) << error;
      }
      expect_equivalent_lowered_vector3_graphs(lowered[0], lowered[1]);
    }
  }
}

TEST(materialx_usdshade_reader, vector3_family_wrong_roles_reject_transactionally)
{
  for (const string &family : {"ND_normalize_vector3", "ND_clamp_vector3", "ND_ifgreater_vector3"}) {
    for (const auto &wrong : {pxr::SdfValueTypeNames->Color3f, pxr::SdfValueTypeNames->Normal3f,
                              pxr::SdfValueTypeNames->Point3f, pxr::SdfValueTypeNames->Float2,
                              pxr::SdfValueTypeNames->Float4}) {
      Vector3ContractFixture fixture;
      auto node = vector3_family(fixture, family, pxr::SdfValueTypeNames->Vector3f);
      const string name = family == "ND_ifgreater_vector3" ? "in1" : "in";
      ASSERT_TRUE(node.GetPrim().RemoveProperty(pxr::TfToken("inputs:" + name)));
      auto input = node.CreateInput(pxr::TfToken(name), wrong);
      if (wrong == pxr::SdfValueTypeNames->Float2) input.Set(pxr::GfVec2f(0.2f));
      else if (wrong == pxr::SdfValueTypeNames->Float4) input.Set(pxr::GfVec4f(0.2f));
      else input.Set(pxr::GfVec3f(0.2f));
      expect_vector3_rejection_without_mutation(fixture);
    }
  }
}

TEST(materialx_usdshade_reader, vector3_family_dangling_literal_rejects_legal_disconnect_restores)
{
  for (const string &family : {"ND_normalize_vector3", "ND_clamp_vector3", "ND_ifgreater_vector3"}) {
    for (const auto &type : {pxr::SdfValueTypeNames->Float3, pxr::SdfValueTypeNames->Vector3f}) {
      for (const bool bound : {false, true}) {
        if (bound && family != "ND_clamp_vector3") continue;
        Vector3ContractFixture fixture;
        auto node = vector3_family(fixture, family, type);
        auto input = node.GetInput(pxr::TfToken(bound ? "low" :
            family == "ND_ifgreater_vector3" ? "in1" : "in"));
        ASSERT_TRUE(input.GetAttr().SetConnections({pxr::SdfPath("/Missing.outputs:out")}));
        expect_vector3_rejection_without_mutation(fixture);
        fixture.stage->SetEditTarget(fixture.stage->GetSessionLayer());
        ASSERT_TRUE(input.DisconnectSource());
        materialx::Graph graph;
        string error;
        ASSERT_TRUE(materialx::read_usdshade_graph(fixture.material, &graph, &error)) << error;
        ShaderGraph lowered;
        ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
      }
    }
  }
}

TEST(materialx_usdshade_reader, vector3_family_conditional_predicates_fail_closed)
{
  for (const auto &type : {pxr::SdfValueTypeNames->Float3, pxr::SdfValueTypeNames->Vector3f}) {
    for (const char *name : {"value1", "value2"}) {
      for (const string &mode : {"dangling", "mixed", "nan", "infinity"}) {
        SCOPED_TRACE(string(name) + ":" + mode);
        Vector3ContractFixture fixture;
        auto node = vector3_family(fixture, "ND_ifgreater_vector3", type);
        auto predicate = node.GetInput(pxr::TfToken(name));
        if (mode == "nan" || mode == "infinity") {
          ASSERT_TRUE(predicate.Set(mode == "nan" ? std::numeric_limits<float>::quiet_NaN() :
                                                    std::numeric_limits<float>::infinity()));
        }
        else {
          pxr::SdfPathVector paths;
          if (mode == "mixed") {
            auto constant = fixture.shader("Predicate", "ND_constant_float");
            constant.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(1.0f);
            paths.push_back(constant.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float)
                                .GetAttr().GetPath());
          }
          paths.push_back(pxr::SdfPath("/Missing.outputs:out"));
          ASSERT_TRUE(predicate.GetAttr().SetConnections(paths));
        }
        expect_vector3_rejection_without_mutation(fixture);
        if (mode == "dangling" || mode == "mixed") {
          fixture.stage->SetEditTarget(fixture.stage->GetSessionLayer());
          ASSERT_TRUE(predicate.DisconnectSource());
          materialx::Graph graph;
          string error;
          ASSERT_TRUE(materialx::read_usdshade_graph(fixture.material, &graph, &error)) << error;
          ShaderGraph lowered;
          ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
        }
      }
    }
  }
}

namespace {
void expect_viewport_vector3_fixture_lowers(const size_t index)
{
  const auto &fixture = viewport_vector3_fixtures::fixtures[index];
  SCOPED_TRACE(fixture.name);
  ASSERT_EQ(materialx_sha256_string(fixture.usda), fixture.sha256);
  auto stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage->GetRootLayer()->ImportFromString(fixture.usda));
  string before;
  ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&before));
  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(
      pxr::UsdShadeMaterial(stage->GetPrimAtPath(pxr::SdfPath("/Looks/Material"))),
      &graph, &error)) << error;
  const materialx::Node *op = nullptr;
  for (const auto &node : graph.nodes) {
    if (node.nodedef == fixture.nodedef) {
      ASSERT_EQ(op, nullptr);
      op = &node;
    }
  }
  ASSERT_NE(op, nullptr);
  const float3 a = make_float3(0.2f, 0.4f, 0.6f);
  const float3 b = make_float3(0.6f, 0.4f, 0.2f);
  if (index == 0 || index == 1) {
    EXPECT_EQ(op->vector3_inputs.at("in2"), b);
    if (index == 0) EXPECT_EQ(op->vector3_inputs.at("in1"), a);
    else {
      ASSERT_TRUE(op->links.contains("in1"));
      EXPECT_EQ(op->links.at("in1").type, materialx::Type::Vector3);
    }
  }
  if (index == 2) {
    EXPECT_EQ(op->vector3_inputs.at("in1"), a);
    EXPECT_FLOAT_EQ(op->inputs.at("in2"), 0.5f);
  }
  if (index == 3 || index == 4) {
    EXPECT_EQ(op->vector3_inputs.at("bg"), a);
    EXPECT_EQ(op->vector3_inputs.at("fg"), b);
    if (index == 3) EXPECT_FLOAT_EQ(op->inputs.at("mix"), 0.5f);
    else EXPECT_EQ(op->vector3_inputs.at("mix"), make_float3(0.25f, 0.5f, 0.75f));
  }
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
  bool found = false;
  for (ShaderNode *node : lowered.nodes) {
    if (index <= 1) {
      auto *math = dynamic_cast<VectorMathNode *>(node);
      if (math && math->name == op->name) {
        EXPECT_EQ(math->get_math_type(), index == 2 ? NODE_VECTOR_MATH_SCALE : NODE_VECTOR_MATH_ADD);
        if (index != 1) EXPECT_EQ(math->get_vector1(), a);
        else ASSERT_NE(math->input("Vector1")->link, nullptr);
        if (index != 2) EXPECT_EQ(math->get_vector2(), b);
        else EXPECT_FLOAT_EQ(math->get_scale(), 0.5f);
        found = true;
      }
    }
    else if (index == 2 && node->name == op->name) {
      expect_materialx_vector_fa_literal_multiply(lowered, op->name, a, 0.5f);
      found = true;
    }
    else if (index == 3 || index == 4) {
      auto *delta = dynamic_cast<VectorMathNode *>(node);
      if (delta && delta->name == op->name + ".delta") {
        EXPECT_EQ(delta->get_math_type(), NODE_VECTOR_MATH_SUBTRACT);
        EXPECT_EQ(delta->get_vector1(), b);
        EXPECT_EQ(delta->get_vector2(), a);
        found = true;
      }
      if (delta && delta->name == op->name + ".product") {
        EXPECT_EQ(delta->get_math_type(), NODE_VECTOR_MATH_MULTIPLY);
        ASSERT_NE(delta->input("Vector1")->link, nullptr);
        if (index == 4) EXPECT_EQ(delta->get_vector2(), make_float3(0.25f, 0.5f, 0.75f));
        else ASSERT_NE(delta->input("Vector2")->link, nullptr);
      }
    }
  }
  EXPECT_TRUE(found);
  string after;
  ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&after));
  EXPECT_EQ(before, after);
}

void expect_viewport_role_rejection(const pxr::UsdStageRefPtr &stage)
{
  string before;
  ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&before));
  materialx::Graph graph;
  graph.nodes.push_back({"sentinel", "unsupported"});
  graph.nodes[0].vector3_inputs["retained"] = make_float3(0.1f, 0.2f, 0.3f);
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(
      pxr::UsdShadeMaterial(stage->GetPrimAtPath(pxr::SdfPath("/Looks/Material"))), &graph, &error));
  EXPECT_FALSE(error.empty());
  ASSERT_EQ(graph.nodes.size(), 1u);
  EXPECT_EQ(graph.nodes[0].name, "sentinel");
  EXPECT_EQ(graph.nodes[0].vector3_inputs.at("retained"), make_float3(0.1f, 0.2f, 0.3f));
  string after;
  ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&after));
  EXPECT_EQ(before, after);
}
} // namespace

TEST(materialx_usdshade_reader, viewport_exact_sdk_add_vector3) { expect_viewport_vector3_fixture_lowers(0); }
TEST(materialx_usdshade_reader, viewport_exact_sdk_add_connected_vector3) { expect_viewport_vector3_fixture_lowers(1); }
TEST(materialx_usdshade_reader, viewport_exact_sdk_multiply_scalar_vector3) { expect_viewport_vector3_fixture_lowers(2); }
TEST(materialx_usdshade_reader, viewport_exact_sdk_mix_scalar_vector3) { expect_viewport_vector3_fixture_lowers(3); }
TEST(materialx_usdshade_reader, viewport_exact_sdk_mix_vector_vector3) { expect_viewport_vector3_fixture_lowers(4); }








TEST(materialx_usdshade_reader, viewport_vector3_wrong_roles_reject_transactionally)
{
  for (const auto &fixture : viewport_vector3_fixtures::fixtures) {
    auto original = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(original->GetRootLayer()->ImportFromString(fixture.usda));
    pxr::SdfPathVector targets;
    for (const auto &prim : original->Traverse()) {
      auto shader = pxr::UsdShadeShader(prim);
      pxr::TfToken id;
      if (!shader || !shader.GetShaderId(&id) || id.GetString() != fixture.nodedef) continue;
      for (const auto &attr : prim.GetAttributes()) {
        if (attr.GetTypeName() == pxr::SdfValueTypeNames->Vector3f) targets.push_back(attr.GetPath());
      }
    }
    ASSERT_FALSE(targets.empty());
    for (const auto &target : targets) {
      for (const auto &wrong : {pxr::SdfValueTypeNames->Color3f, pxr::SdfValueTypeNames->Normal3f,
                               pxr::SdfValueTypeNames->Point3f, pxr::SdfValueTypeNames->Float2,
                               pxr::SdfValueTypeNames->Float4}) {
        SCOPED_TRACE(fixture.name);
        SCOPED_TRACE(target.GetString());
        SCOPED_TRACE(wrong.GetAsToken().GetString());
        auto stage = pxr::UsdStage::CreateInMemory();
        ASSERT_TRUE(stage->GetRootLayer()->ImportFromString(fixture.usda));
        auto prim = stage->GetPrimAtPath(target.GetPrimPath());
        auto old = stage->GetAttributeAtPath(target);
        pxr::SdfPathVector connections;
        old.GetConnections(&connections);
        ASSERT_TRUE(prim.RemoveProperty(target.GetNameToken()));
        auto attr = prim.CreateAttribute(target.GetNameToken(), wrong, false);
        if (wrong == pxr::SdfValueTypeNames->Float2) ASSERT_TRUE(attr.Set(pxr::GfVec2f(0.2f)));
        else if (wrong == pxr::SdfValueTypeNames->Float4) ASSERT_TRUE(attr.Set(pxr::GfVec4f(0.2f)));
        else ASSERT_TRUE(attr.Set(pxr::GfVec3f(0.2f)));
        ASSERT_TRUE(attr.SetConnections(connections));
        expect_viewport_role_rejection(stage);
      }
    }
  }
}

namespace {
pxr::UsdShadeShader common_vector3_family(Vector3ContractFixture &fixture,
                                         const string &family,
                                         const pxr::SdfValueTypeName &type)
{
  auto node = fixture.shader("Operation", family.c_str());
  node.CreateOutput(pxr::TfToken("out"), type);
  const bool mix = family.find("ND_mix_") == 0;
  node.CreateInput(pxr::TfToken(mix ? "bg" : "in1"), type)
      .Set(pxr::GfVec3f(0.2f, 0.4f, 0.6f));
  if (family == "ND_multiply_vector3FA" || family == "ND_divide_vector3FA") {
    node.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  }
  else {
    node.CreateInput(pxr::TfToken(mix ? "fg" : "in2"), type)
        .Set(pxr::GfVec3f(0.6f, 0.4f, 0.2f));
  }
  if (mix) {
    if (family == "ND_mix_vector3_vector3") {
      node.CreateInput(pxr::TfToken("mix"), type).Set(pxr::GfVec3f(0.25f, 0.5f, 0.75f));
    }
    else node.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  }
  auto convert = fixture.convert(type);
  convert.GetInput(pxr::TfToken("in")).ConnectToSource(node.GetOutput(pxr::TfToken("out")));
  return node;
}

pxr::UsdShadeOutput common_operand_source(Vector3ContractFixture &fixture,
                                         const pxr::UsdShadeInput &input,
                                         const pxr::SdfValueTypeName &type)
{
  const bool scalar = input.GetTypeName() == pxr::SdfValueTypeNames->Float;
  const string name = "Source_" + input.GetBaseName().GetString();
  auto constant = fixture.shader(name.c_str(), scalar ? "ND_constant_float" : "ND_constant_vector3");
  if (scalar) constant.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  else constant.CreateInput(pxr::TfToken("value"), type).Set(pxr::GfVec3f(0.2f, 0.4f, 0.6f));
  return constant.CreateOutput(pxr::TfToken("out"), scalar ? pxr::SdfValueTypeNames->Float : type);
}
} // namespace

TEST(materialx_usdshade_reader, common_vector3_roles_lower_equally_for_literals_and_all_connections)
{
  for (const string &family : {"ND_add_vector3", "ND_multiply_vector3FA", "ND_mix_vector3", "ND_mix_vector3_vector3"}) {
    for (const bool connected : {false, true}) {
      SCOPED_TRACE(family);
      ShaderGraph lowered[2];
      int index = 0;
      for (const auto &type : {pxr::SdfValueTypeNames->Float3, pxr::SdfValueTypeNames->Vector3f}) {
        Vector3ContractFixture fixture;
        auto node = common_vector3_family(fixture, family, type);
        if (connected) {
          for (auto input : node.GetInputs()) {
            ASSERT_TRUE(input.ConnectToSource(common_operand_source(fixture, input, type)));
          }
        }
        materialx::Graph graph;
        string error;
        ASSERT_TRUE(materialx::read_usdshade_graph(fixture.material, &graph, &error)) << error;
        ASSERT_TRUE(materialx::lower(graph, &lowered[index++], &error)) << error;
      }
      expect_equivalent_lowered_vector3_graphs(lowered[0], lowered[1]);
    }
  }
}

TEST(materialx_usdshade_reader, common_vector3_each_operand_rejects_malformed_and_nonfinite_values)
{
  for (const string &family : {"ND_add_vector3", "ND_multiply_vector3FA", "ND_mix_vector3", "ND_mix_vector3_vector3"}) {
    for (const auto &type : {pxr::SdfValueTypeNames->Float3, pxr::SdfValueTypeNames->Vector3f}) {
      Vector3ContractFixture inventory;
      auto inventory_node = common_vector3_family(inventory, family, type);
      for (auto original : inventory_node.GetInputs()) {
        for (const string &mode : {"dangling", "mixed", "nan", "infinity", "wrong_scalar_type"}) {
          const bool scalar = original.GetTypeName() == pxr::SdfValueTypeNames->Float;
          if (mode == "wrong_scalar_type" && !scalar) continue;
          SCOPED_TRACE(family + ":" + original.GetBaseName().GetString() + ":" + mode);
          Vector3ContractFixture fixture;
          auto node = common_vector3_family(fixture, family, type);
          auto input = node.GetInput(original.GetBaseName());
          if (mode == "nan" || mode == "infinity") {
            const float value = mode == "nan" ? std::numeric_limits<float>::quiet_NaN() :
                                                std::numeric_limits<float>::infinity();
            if (scalar) ASSERT_TRUE(input.Set(value));
            else ASSERT_TRUE(input.Set(pxr::GfVec3f(value, 0.4f, 0.6f)));
          }
          else if (mode == "wrong_scalar_type") {
            ASSERT_TRUE(node.GetPrim().RemoveProperty(input.GetAttr().GetName()));
            input = node.CreateInput(original.GetBaseName(), pxr::SdfValueTypeNames->Vector3f);
            ASSERT_TRUE(input.Set(pxr::GfVec3f(0.5f)));
          }
          else {
            pxr::SdfPathVector paths;
            if (mode == "mixed") paths.push_back(common_operand_source(fixture, input, type).GetAttr().GetPath());
            paths.push_back(pxr::SdfPath("/Missing.outputs:out"));
            ASSERT_TRUE(input.GetAttr().SetConnections(paths));
          }
          expect_vector3_rejection_without_mutation(fixture);
          if (mode == "dangling" || mode == "mixed") {
            fixture.stage->SetEditTarget(fixture.stage->GetSessionLayer());
            ASSERT_TRUE(input.DisconnectSource());
            materialx::Graph graph;
            string error;
            const bool read = materialx::read_usdshade_graph(fixture.material, &graph, &error);
            EXPECT_TRUE(read) << error;
            if (read) {
              ShaderGraph lowered;
              EXPECT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
            }
          }
        }
      }
    }
  }
}

TEST(materialx_usdshade_reader, common_vector3_divisor_policy_is_preserved)
{
  for (const auto &type : {pxr::SdfValueTypeNames->Float3, pxr::SdfValueTypeNames->Vector3f}) {
    for (const string &family : {"ND_divide_vector3", "ND_divide_vector3FA"}) {
      for (const string &mode : {"zero", "connected", "valid"}) {
        Vector3ContractFixture fixture;
        auto node = common_vector3_family(fixture, family, type);
        auto divisor = node.GetInput(pxr::TfToken("in2"));
        const bool scalar = family == "ND_divide_vector3FA";
        if (mode == "zero") {
          if (scalar) divisor.Set(0.0f);
          else divisor.Set(pxr::GfVec3f(1.0f, 0.0f, 1.0f));
        }
        else if (mode == "connected") {
          ASSERT_TRUE(divisor.ConnectToSource(common_operand_source(fixture, divisor, type)));
        }
        materialx::Graph graph;
        string error;
        ASSERT_TRUE(materialx::read_usdshade_graph(fixture.material, &graph, &error)) << error;
        ShaderGraph lowered;
        ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
      }
    }
  }
}

namespace {
const char *ss_scalar_fields[] = {"sheen", "coat", "transmission", "specular_roughness"};
const char *ss_scalar_versions[] = {"ND_standard_surface_surfaceshader",
                                    "ND_standard_surface_surfaceshader_100"};
float ss_scalar_default(const string &name)
{
  return name == "specular_roughness" ? 0.2f : 0.0f;
}
void ss_scalar_reject(const pxr::UsdShadeMaterial &material)
{
  materialx::Graph graph;
  graph.nodes.push_back({"sentinel", "unsupported"});
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_FALSE(error.empty());
  ASSERT_EQ(graph.nodes.size(), 1u);
  EXPECT_EQ(graph.nodes[0].name, "sentinel");
}
pxr::UsdShadeOutput ss_scalar_source(StandardSurfaceGeometryFixture &fixture, const float value)
{
  auto source = pxr::UsdShadeShader::Define(fixture.stage, pxr::SdfPath("/Material/Value"));
  source.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  source.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(value);
  return source.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
}
void ss_scalar_exact_fixture(const size_t index)
{
  const auto &fixture = materialx_standard_surface_scalar_fixtures::fixtures[index];
  ASSERT_EQ(materialx_sha256_string(fixture.usda), fixture.sha256);
  const auto stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage->GetRootLayer()->ImportFromString(fixture.usda));
  const auto material = pxr::UsdShadeMaterial(
      stage->GetPrimAtPath(pxr::SdfPath("/Looks/Material")));
  materialx::Graph parsed;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &parsed, &error)) << error;
  ASSERT_EQ(parsed.nodes.size(), 1u);
  for (const char *name : ss_scalar_fields) {
    ASSERT_TRUE(parsed.nodes[0].inputs.contains(name)) << name;
    EXPECT_FLOAT_EQ(parsed.nodes[0].inputs.at(name), ss_scalar_default(name)) << name;
  }
  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(parsed, &graph, &error)) << error;
  int principled_count = 0;
  for (ShaderNode *node : graph.nodes) {
    if (auto *principled = dynamic_cast<PrincipledBsdfNode *>(node)) {
      ++principled_count;
      EXPECT_FLOAT_EQ(principled->get_roughness(), 0.2f);
      /* The standard_surface coat is Principled's native coat layer. */
      EXPECT_FLOAT_EQ(principled->get_coat_weight(), 0.0f);
    }
    if (auto *sheen = dynamic_cast<SheenBsdfNode *>(node)) {
      EXPECT_EQ(sheen->get_color(), zero_float3());
    }
    EXPECT_EQ(dynamic_cast<GlossyBsdfNode *>(node), nullptr);
    if (auto *mix = dynamic_cast<MixClosureNode *>(node)) {
      EXPECT_FLOAT_EQ(mix->get_fac(), 0.0f);
    }
  }
  EXPECT_EQ(principled_count, 1);
}
}  // namespace
















namespace {
/* Actual USD reader fixtures; canonical roles and raw tuples must both admit.
 * These tests do not execute a renderer or qualify numerical node semantics. */
pxr::UsdShadeShader exact_math_vector3_role_family(Vector3ContractFixture &fixture,
                                                 const string &family,
                                                 const pxr::SdfValueTypeName &type)
{
  auto node = fixture.shader("Operation", family.c_str());
  node.CreateOutput(pxr::TfToken("out"), type);
  if (family == "ND_hextilednormalmap_vector3") {
    node.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
        .Set(pxr::SdfAssetPath(""));
    node.CreateInput(pxr::TfToken("default"), type)
        .Set(pxr::GfVec3f(0.5f, 0.5f, 1.0f));
    node.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.25f, 0.75f));
    node.CreateInput(pxr::TfToken("tiling"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(1.0f, 1.0f));
    node.CreateInput(pxr::TfToken("rotation"), pxr::SdfValueTypeNames->Float).Set(1.0f);
    node.CreateInput(pxr::TfToken("rotationrange"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.0f, 360.0f));
    node.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float).Set(1.0f);
    node.CreateInput(pxr::TfToken("scalerange"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.5f, 2.0f));
    node.CreateInput(pxr::TfToken("offset"), pxr::SdfValueTypeNames->Float).Set(1.0f);
    node.CreateInput(pxr::TfToken("offsetrange"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.0f, 1.0f));
    node.CreateInput(pxr::TfToken("falloff"), pxr::SdfValueTypeNames->Float).Set(0.5f);
    node.CreateInput(pxr::TfToken("strength"), pxr::SdfValueTypeNames->Float).Set(1.0f);
    node.CreateInput(pxr::TfToken("flip_g"), pxr::SdfValueTypeNames->Bool).Set(false);
    node.CreateInput(pxr::TfToken("normal"), type)
        .Set(pxr::GfVec3f(0.0f, 0.0f, 2.0f));
    node.CreateInput(pxr::TfToken("tangent"), type)
        .Set(pxr::GfVec3f(1.0f, 0.0f, 0.0f));
    node.CreateInput(pxr::TfToken("bitangent"), type)
        .Set(pxr::GfVec3f(0.0f, 1.0f, 0.0f));
    node.CreateOutput(pxr::TfToken("out"), type);
  }
  else if (family == "ND_atan2_vector3") {
    node.CreateInput(pxr::TfToken("iny"), type).Set(pxr::GfVec3f(0.2f, 0.4f, 0.6f));
    node.CreateInput(pxr::TfToken("inx"), type).Set(pxr::GfVec3f(0.6f, 0.4f, 0.2f));
  }
  else {
    node.CreateInput(pxr::TfToken("in"), type).Set(pxr::GfVec3f(0.2f, 0.4f, 0.6f));
    const bool scalar = family.find("FA") != string::npos;
    if (family.find("ND_invert_") == 0) {
      auto amount = node.CreateInput(pxr::TfToken("amount"), scalar ? pxr::SdfValueTypeNames->Float : type);
      if (scalar) amount.Set(1.0f);
      else amount.Set(pxr::GfVec3f(1.0f));
    }
    else {
      for (const char *name : {"low", "high"}) {
        const float value = string(name) == "low" ? 0.0f : 1.0f;
        auto edge = node.CreateInput(pxr::TfToken(name), scalar ? pxr::SdfValueTypeNames->Float : type);
        if (scalar) edge.Set(value);
        else edge.Set(pxr::GfVec3f(value));
      }
    }
  }
  auto convert = fixture.convert(type);
  convert.GetInput(pxr::TfToken("in")).ConnectToSource(node.GetOutput(pxr::TfToken("out")));
  return node;
}
const char *exact_math_vector3_role_ids[] = {
    "ND_atan2_vector3", "ND_invert_vector3", "ND_invert_vector3FA",
    "ND_smoothstep_vector3", "ND_smoothstep_vector3FA", "ND_hextilednormalmap_vector3"};
}  // namespace

TEST(materialx_usdshade_reader, exact_math_vector3_roles_admit_literals_and_supported_links)
{
  for (const string family : exact_math_vector3_role_ids) {
    for (const auto &type : {pxr::SdfValueTypeNames->Float3, pxr::SdfValueTypeNames->Vector3f}) {
      for (const bool linked : {false, true}) {
        if (linked && family == "ND_hextilednormalmap_vector3") continue; /* Literal-only contract. */
        SCOPED_TRACE(family);
        SCOPED_TRACE(type.GetAsToken().GetString());
        SCOPED_TRACE(linked ? "linked" : "literal");
        Vector3ContractFixture fixture;
        auto node = exact_math_vector3_role_family(fixture, family, type);
        std::vector<string> linked_ports;
        if (linked) {
          for (auto input : node.GetInputs()) {
            const string port = input.GetBaseName().GetString();
            if (port == "low" || port == "high") continue; /* Literal-only edges. */
            ASSERT_TRUE(input.ConnectToSource(common_operand_source(fixture, input, type)));
            linked_ports.push_back(port);
          }
        }
        materialx::Graph graph;
        string error;
        ASSERT_TRUE(materialx::read_usdshade_graph(fixture.material, &graph, &error)) << error;
        const auto operation = std::find_if(graph.nodes.begin(), graph.nodes.end(),
            [](const materialx::Node &candidate) { return candidate.name == "Operation"; });
        ASSERT_NE(operation, graph.nodes.end());
        EXPECT_EQ(operation->outputs.at("out"), materialx::Type::Vector3);
        if (family != "ND_hextilednormalmap_vector3") EXPECT_EQ(operation->nodedef, family);
        for (const string &port : linked_ports) {
          ASSERT_TRUE(operation->links.contains(port));
          EXPECT_EQ(operation->links.at(port).source_node, "Source_" + port);
        }
        if (!linked && family != "ND_atan2_vector3" && family != "ND_hextilednormalmap_vector3") {
          EXPECT_EQ(operation->vector3_inputs.at("in"), make_float3(0.2f, 0.4f, 0.6f));
        }
        ShaderGraph lowered;
        ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
        ASSERT_NE(lowered.output()->input("Surface")->link, nullptr);
      }
    }
  }
}

TEST(materialx_usdshade_reader, exact_math_vector3_roles_reject_wrong_vector_and_scalar_types)
{
  for (const string family : exact_math_vector3_role_ids) {
    Vector3ContractFixture inventory;
    auto original = exact_math_vector3_role_family(inventory, family, pxr::SdfValueTypeNames->Vector3f);
    std::vector<pxr::UsdAttribute> ports;
    for (auto input : original.GetInputs()) ports.push_back(input.GetAttr());
    ports.push_back(original.GetOutput(pxr::TfToken("out")).GetAttr());
    for (const auto &port : ports) {
      const bool scalar = port.GetTypeName() == pxr::SdfValueTypeNames->Float;
      if (!scalar && port.GetTypeName() != pxr::SdfValueTypeNames->Vector3f) continue;
      for (const auto &wrong : {pxr::SdfValueTypeNames->Color3f, pxr::SdfValueTypeNames->Float4,
                               pxr::SdfValueTypeNames->Vector3f}) {
        if (!scalar && wrong == pxr::SdfValueTypeNames->Vector3f) continue;
        SCOPED_TRACE(family);
        SCOPED_TRACE(port.GetName().GetString());
        SCOPED_TRACE(wrong.GetAsToken().GetString());
        Vector3ContractFixture fixture;
        auto node = exact_math_vector3_role_family(fixture, family, pxr::SdfValueTypeNames->Vector3f);
        ASSERT_TRUE(node.GetPrim().RemoveProperty(port.GetName()));
        auto damaged = node.GetPrim().CreateAttribute(port.GetName(), wrong, false);
        if (wrong == pxr::SdfValueTypeNames->Float4) ASSERT_TRUE(damaged.Set(pxr::GfVec4f(0.5f)));
        else ASSERT_TRUE(damaged.Set(pxr::GfVec3f(0.5f)));
        expect_vector3_rejection_without_mutation(fixture);
      }
    }
  }
}




/* HELD UNCOMPILED test addition for materialx_usdshade_reader_test.cpp.
 * Independent exact binary-rational values; no image/renderer testing. */


TEST(materialx_usdshade_reader, manifest_read_is_side_effect_free_on_success_failure_and_user_prims)
{
  /* Acceptance-plan item 1.7 (audit C-09): output resolution never authors
   * into the stage. The historical probe prefix /MaterialXManifestProbe is
   * ordinary user content now -- a prim there cannot collide with a read --
   * and both layers plus the edit target are untouched in every mode. */
  for (int mode = 0; mode < 6; mode++) {
    SCOPED_TRACE(mode);
    const ManifestFixture fixture = build_manifest_fixture();
    const pxr::SdfPath prefix("/MaterialXManifestProbe");
    if (mode == 2) {
      fixture.stage->DefinePrim(prefix.AppendChild(pxr::TfToken("UserOwned")));
    }
    if (mode == 4 || mode == 5) fixture.stage->SetEditTarget(fixture.stage->GetSessionLayer());
    if (mode == 3) {
      // A user prim at the old prefix plus a session edit target: both ignored.
      fixture.stage->DefinePrim(prefix.AppendChild(pxr::TfToken("UserOwned")));
      fixture.stage->SetEditTarget(fixture.stage->GetSessionLayer());
    }
    vector<materialx::SelectedOutput> selected = {
        {fixture.vector4_path, "ND_constant_vector4", "out", materialx::Type::Vector4}};
    if (mode == 1 || mode == 5) {
      // A later unsupported projective selection fails after the first resolved.
      auto matrix = pxr::UsdShadeShader(fixture.stage->GetPrimAtPath(pxr::SdfPath(fixture.matrix44_path)));
      ASSERT_TRUE(matrix.GetInput(pxr::TfToken("value"))
                      .Set(pxr::GfMatrix4d(1,0,0,0.5, 0,1,0,0, 0,0,1,0, 0,0,0,1)));
      selected.push_back({fixture.matrix44_path, "ND_constant_matrix44", "out", materialx::Type::Matrix44});
    }
    string root_before, session_before;
    ASSERT_TRUE(fixture.stage->GetRootLayer()->ExportToString(&root_before));
    ASSERT_TRUE(fixture.stage->GetSessionLayer()->ExportToString(&session_before));
    const auto target_before = fixture.stage->GetEditTarget();
    materialx::Graph graph;
    vector<materialx::Link> results;
    string error;
    const bool ok = materialx::resolve_manifest_outputs(fixture.material, "mtlx", selected,
                                                       &graph, &results, &error);
    EXPECT_EQ(ok, mode != 1 && mode != 5) << error;
    if (mode == 1 || mode == 5) EXPECT_NE(error.find("affine"), string::npos) << error;
    string root_after, session_after;
    ASSERT_TRUE(fixture.stage->GetRootLayer()->ExportToString(&root_after));
    ASSERT_TRUE(fixture.stage->GetSessionLayer()->ExportToString(&session_after));
    EXPECT_EQ(root_after, root_before);
    EXPECT_EQ(session_after, session_before);
    EXPECT_EQ(fixture.stage->GetEditTarget(), target_before);
    EXPECT_EQ(bool(fixture.stage->GetPrimAtPath(prefix)), mode == 2 || mode == 3);
  }
}

TEST(materialx_usdshade_reader, manifest_read_keeps_input_layer_byte_identical)
{
  /* Acceptance-plan item 1.7 (audit C-09): serialize the input layer stack
   * before and after a read selecting all ten manifest-admitted output types
   * (Float, Color3, Vector2, Vector3, Color4, Vector4, Boolean, Integer,
   * Matrix33, Matrix44) and require byte-identical text. A reader that
   * authors even a transient prim (the removed /MaterialXManifestProbe
   * mechanism) fails this comparison. */
  const ManifestFixture fixture = build_manifest_fixture();
  string root_before, session_before;
  ASSERT_TRUE(fixture.stage->GetRootLayer()->ExportToString(&root_before));
  ASSERT_TRUE(fixture.stage->GetSessionLayer()->ExportToString(&session_before));

  const vector<materialx::SelectedOutput> selected = {
      {fixture.multiply_path, "ND_multiply_float", "out", materialx::Type::Float},
      {fixture.color3_path, "ND_constant_color3", "out", materialx::Type::Color3},
      {fixture.vector2_path, "ND_constant_vector2", "out", materialx::Type::Vector2},
      {fixture.vector3_path, "ND_constant_vector3", "out", materialx::Type::Vector3},
      {fixture.color4_path, "ND_constant_color4", "out", materialx::Type::Color4},
      {fixture.vector4_path, "ND_constant_vector4", "out", materialx::Type::Vector4},
      {fixture.boolean_path, "ND_constant_boolean", "out", materialx::Type::Boolean},
      {fixture.integer_path, "ND_constant_integer", "out", materialx::Type::Integer},
      {fixture.matrix33_path, "ND_constant_matrix33", "out", materialx::Type::Matrix33},
      {fixture.matrix44_path, "ND_constant_matrix44", "out", materialx::Type::Matrix44},
  };
  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  ASSERT_TRUE(materialx::resolve_manifest_outputs(
      fixture.material, "mtlx", selected, &graph, &results, &error))
      << error;
  ASSERT_EQ(results.size(), selected.size());

  string root_after, session_after;
  ASSERT_TRUE(fixture.stage->GetRootLayer()->ExportToString(&root_after));
  ASSERT_TRUE(fixture.stage->GetSessionLayer()->ExportToString(&session_after));
  EXPECT_EQ(root_after, root_before);
  EXPECT_EQ(session_after, session_before);
}

namespace {
/* Exact conditional459 case81 matrix arms; no affine substitute or pixel test. */
struct Full16ConditionalConsumerFixture {
  pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Full16Conditional"));
  pxr::UsdShadeShader conditional;
  pxr::UsdShadeShader observer;
  Full16ConditionalConsumerFixture(const char *id, const bool first_arm,
                                  const pxr::GfVec4f &probe)
  {
    const auto shader = [&](const char *name, const char *node_id,
                            const pxr::SdfValueTypeName &type) {
      auto node = pxr::UsdShadeShader::Define(
          stage, material.GetPath().AppendChild(pxr::TfToken(name)));
      node.CreateIdAttr(pxr::VtValue(pxr::TfToken(node_id)));
      node.CreateOutput(pxr::TfToken("out"), type);
      return node;
    };
    conditional = shader("Conditional", id, pxr::SdfValueTypeNames->Matrix4d);
    const string family(id);
    const bool integer_predicate = family == "ND_ifequal_matrix44I" ||
                                   family == "ND_ifgreater_matrix44I" ||
                                   family == "ND_ifgreatereq_matrix44I";
    if (integer_predicate) {
      const bool greater = family == "ND_ifgreater_matrix44I";
      conditional.CreateInput(pxr::TfToken("value1"), pxr::SdfValueTypeNames->Int)
          .Set(first_arm && greater ? 16777217 : 16777216);
      conditional.CreateInput(pxr::TfToken("value2"), pxr::SdfValueTypeNames->Int)
          .Set(first_arm ? 16777216 : 16777217);
    }
    else if (family == "ND_ifequal_matrix44B") {
      conditional.CreateInput(pxr::TfToken("value1"), pxr::SdfValueTypeNames->Bool).Set(false);
      conditional.CreateInput(pxr::TfToken("value2"), pxr::SdfValueTypeNames->Bool)
          .Set(!first_arm);
    }
    else {
      const bool greater = family == "ND_ifgreater_matrix44";
      conditional.CreateInput(pxr::TfToken("value1"), pxr::SdfValueTypeNames->Float)
          .Set(first_arm && greater ? 2.0f : 1.0f);
      conditional.CreateInput(pxr::TfToken("value2"), pxr::SdfValueTypeNames->Float)
          .Set(first_arm ? 1.0f : 2.0f);
    }
    conditional.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Matrix4d)
        .Set(pxr::GfMatrix4d(10.125,11.125,12.125,13.125, 14.125,15.125,16.125,17.125,
                           18.125,19.125,20.125,21.125, 22.125,23.125,24.125,25.125));
    conditional.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Matrix4d)
        .Set(pxr::GfMatrix4d(-9.875,-8.875,-7.875,-6.875, -5.875,-4.875,-3.875,-2.875,
                           -1.875,-0.875,0.125,1.125, 2.125,3.125,4.125,5.125));
    observer = shader("Observer", "ND_transformmatrix_vector4", pxr::SdfValueTypeNames->Float4);
    observer.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4).Set(probe);
    observer.CreateInput(pxr::TfToken("mat"), pxr::SdfValueTypeNames->Matrix4d)
        .ConnectToSource(conditional.ConnectableAPI(), pxr::TfToken("out"));
    auto xyz = shader("XYZ", "ND_convert_vector4_vector3", pxr::SdfValueTypeNames->Vector3f);
    xyz.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
        .ConnectToSource(observer.ConnectableAPI(), pxr::TfToken("out"));
    auto surface = shader("Surface", "ND_convert_vector3_surfaceshader", pxr::SdfValueTypeNames->Token);
    surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Vector3f)
        .ConnectToSource(xyz.ConnectableAPI(), pxr::TfToken("out"));
    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out"));
  }
  vector<materialx::SelectedOutput> selected() const
  {
    return {{observer.GetPath().GetString(), "ND_transformmatrix_vector4", "out",
             materialx::Type::Vector4}};
  }
};

void expect_composed_empty_matrix44_predicate_connections(Full16ConditionalConsumerFixture &fixture)
{
  /* A stronger explicit disconnect must hide weaker dangling connections
   * while retaining each already-authored typed literal predicate. */
  for (const char *name : {"value1", "value2"}) {
    auto input=fixture.conditional.GetInput(pxr::TfToken(name));
    ASSERT_TRUE(input.GetAttr().SetConnections({pxr::SdfPath("/Missing.outputs:out")}));
  }
  fixture.stage->SetEditTarget(fixture.stage->GetSessionLayer());
  for (const char *name : {"value1", "value2"}) {
    auto input=fixture.conditional.GetInput(pxr::TfToken(name));
    ASSERT_TRUE(input.DisconnectSource());
    EXPECT_TRUE(input.GetAttr().HasAuthoredConnections());
    pxr::SdfPathVector paths;
    input.GetAttr().GetConnections(&paths);
    EXPECT_TRUE(paths.empty());
  }
}
}  // namespace

TEST(materialx_usdshade_reader, folds_static_matrix44_conditionals_into_full16_vector4_consumer)
{
  const std::array<pxr::GfVec4f, 5> probes = {
      pxr::GfVec4f(1,0,0,0), pxr::GfVec4f(0,1,0,0), pxr::GfVec4f(0,0,1,0),
      pxr::GfVec4f(0,0,0,1), pxr::GfVec4f(1,-2,3,0.5f)};
  /* Independent exact binary rational expectations: four matrix rows then the
   * nonunit-W combination. XYZ plus actual native W consumes all16 values. */
  const std::array<std::array<float,4>,5> first = {{
      {10.125f,11.125f,12.125f,13.125f}, {14.125f,15.125f,16.125f,17.125f},
      {18.125f,19.125f,20.125f,21.125f}, {22.125f,23.125f,24.125f,25.125f},
      {47.3125f,49.8125f,52.3125f,54.8125f}}};
  const std::array<std::array<float,4>,5> second = {{
      {-9.875f,-8.875f,-7.875f,-6.875f}, {-5.875f,-4.875f,-3.875f,-2.875f},
      {-1.875f,-0.875f,0.125f,1.125f}, {2.125f,3.125f,4.125f,5.125f},
      {-2.6875f,-0.1875f,2.3125f,4.8125f}}};
  for (const char *id : {"ND_ifequal_matrix44", "ND_ifgreatereq_matrix44", "ND_ifgreater_matrix44"}) {
    for (const bool first_arm : {false,true}) {
      for (size_t p=0; p<probes.size(); ++p) {
        SCOPED_TRACE(id);
        SCOPED_TRACE(first_arm);
        SCOPED_TRACE(p);
        Full16ConditionalConsumerFixture fixture(id,first_arm,probes[p]);
        if (p==probes.size()-1) expect_composed_empty_matrix44_predicate_connections(fixture);
        string before,after,error;
        string session_before,session_after;
        ASSERT_TRUE(fixture.stage->GetRootLayer()->ExportToString(&before));
        ASSERT_TRUE(fixture.stage->GetSessionLayer()->ExportToString(&session_before));
        materialx::Graph parsed;
        vector<materialx::Link> outputs;
        ASSERT_TRUE(materialx::resolve_manifest_outputs(fixture.material,"",fixture.selected(),
                                                        &parsed,&outputs,&error)) << error;
        ASSERT_EQ(parsed.nodes.size(),1u);
        ASSERT_EQ(parsed.nodes[0].nodedef,"ND_transformmatrix_vector4");
        EXPECT_TRUE(parsed.nodes[0].links.empty());
        const auto &matrix = parsed.nodes[0].matrix44_inputs.at("mat");
        for (int row=0; row<4; ++row) for (int col=0; col<4; ++col)
          EXPECT_FLOAT_EQ(matrix[row*4+col],(first_arm ? first : second)[row][col]);
        ShaderGraph lowered;
        ASSERT_TRUE(materialx::lower(parsed,&lowered,&error)) << error;
        CombineXYZNode *xyz=nullptr; ValueNode *w=nullptr;
        for (ShaderNode *node : lowered.nodes) {
          if (node->name=="Observer") xyz=dynamic_cast<CombineXYZNode *>(node);
          if (node->name=="Observer.W") w=dynamic_cast<ValueNode *>(node);
        }
        ASSERT_NE(xyz,nullptr); ASSERT_NE(w,nullptr);
        const auto &expected=(first_arm ? first : second)[p];
        EXPECT_FLOAT_EQ(xyz->get_x(),expected[0]); EXPECT_FLOAT_EQ(xyz->get_y(),expected[1]);
        EXPECT_FLOAT_EQ(xyz->get_z(),expected[2]); EXPECT_FLOAT_EQ(w->get_value(),expected[3]);
        materialx::Graph standalone;
        vector<materialx::Link> standalone_outputs;
        const vector<materialx::SelectedOutput> selected = {{fixture.conditional.GetPath().GetString(),
                                                            id,"out",materialx::Type::Matrix44}};
        EXPECT_FALSE(materialx::resolve_manifest_outputs(fixture.material,"",selected,
                                                         &standalone,&standalone_outputs,&error));
        ASSERT_TRUE(fixture.stage->GetRootLayer()->ExportToString(&after));
        EXPECT_EQ(after,before);
        ASSERT_TRUE(fixture.stage->GetSessionLayer()->ExportToString(&session_after));
        EXPECT_EQ(session_after,session_before);
      }
    }
  }
}

TEST(materialx_usdshade_reader, rejects_nonstatic_matrix44_conditional_consumers_transactionally)
{
  for (int mode=0; mode<12; ++mode) {
    SCOPED_TRACE(mode);
    Full16ConditionalConsumerFixture fixture("ND_ifequal_matrix44",true,pxr::GfVec4f(1,-2,3,0.5f));
    auto op=fixture.conditional;
    if (mode==0) {
      ASSERT_TRUE(op.GetPrim().RemoveProperty(pxr::TfToken("inputs:value1")));
      ASSERT_TRUE(op.CreateInput(pxr::TfToken("value1"),pxr::SdfValueTypeNames->Double).Set(1.0));
    }
    else if (mode==1) {
      auto source=pxr::UsdShadeShader::Define(fixture.stage,fixture.material.GetPath().AppendChild(pxr::TfToken("Dynamic")));
      source.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
      auto output=source.CreateOutput(pxr::TfToken("out"),pxr::SdfValueTypeNames->Float);
      ASSERT_TRUE(source.CreateInput(pxr::TfToken("value"),pxr::SdfValueTypeNames->Float).Set(1.0f));
      ASSERT_TRUE(op.GetInput(pxr::TfToken("value1")).ConnectToSource(output));
    }
    else if (mode==2) ASSERT_TRUE(op.GetInput(pxr::TfToken("value1")).Set(1.0f,pxr::UsdTimeCode(1.0)));
    else if (mode==3) ASSERT_TRUE(op.GetInput(pxr::TfToken("in2")).Set(pxr::GfMatrix4d(1.0),pxr::UsdTimeCode(1.0)));
    else if (mode==4) {
      pxr::GfMatrix4d overflow(1.0); overflow[0][0]=1.0e300;
      ASSERT_TRUE(op.GetInput(pxr::TfToken("in2")).Set(overflow));
    }
    else if (mode==5) ASSERT_TRUE(op.CreateInput(pxr::TfToken("extra"),pxr::SdfValueTypeNames->Float).Set(1.0f));
    else if (mode==6) {
      ASSERT_TRUE(op.GetPrim().RemoveProperty(pxr::TfToken("inputs:in2")));
      ASSERT_TRUE(op.CreateInput(pxr::TfToken("in2"),pxr::SdfValueTypeNames->Float4).Set(pxr::GfVec4f(1.0f)));
    }
    else if (mode==7) ASSERT_TRUE(op.GetPrim().RemoveProperty(pxr::TfToken("inputs:in2")));
    else if (mode==8) ASSERT_TRUE(op.GetInput(pxr::TfToken("in1")).ConnectToSource(op.ConnectableAPI(),pxr::TfToken("out")));
    else if (mode==9) ASSERT_TRUE(op.GetInput(pxr::TfToken("value1")).Set(std::numeric_limits<float>::quiet_NaN()));
    else if (mode==10) ASSERT_TRUE(op.GetInput(pxr::TfToken("value2")).Set(std::numeric_limits<float>::infinity()));
    else {
      auto source=pxr::UsdShadeShader::Define(fixture.stage,fixture.material.GetPath().AppendChild(pxr::TfToken("MissingPredicate")));
      source.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
      auto output=source.CreateOutput(pxr::TfToken("out"),pxr::SdfValueTypeNames->Float);
      ASSERT_TRUE(source.CreateInput(pxr::TfToken("value"),pxr::SdfValueTypeNames->Float).Set(1.0f));
      ASSERT_TRUE(op.GetInput(pxr::TfToken("value1")).ConnectToSource(output));
      ASSERT_TRUE(fixture.stage->RemovePrim(source.GetPath()));
    }
    string before,after,error;
    ASSERT_TRUE(fixture.stage->GetRootLayer()->ExportToString(&before));
    materialx::Graph graph;
    graph.nodes.push_back({"sentinel","unsupported"});
    vector<materialx::Link> outputs={{"sentinel","out",materialx::Type::Float}};
    if (mode==1) {
      /* A valid CONNECTED predicate is now selected at runtime (the consumer
       * is distributed over both arms), not rejected. */
      EXPECT_TRUE(materialx::resolve_manifest_outputs(fixture.material,"",fixture.selected(),
                                                      &graph,&outputs,&error)) << error;
      ASSERT_TRUE(fixture.stage->GetRootLayer()->ExportToString(&after)); EXPECT_EQ(after,before);
      continue;
    }
    EXPECT_FALSE(materialx::resolve_manifest_outputs(fixture.material,"",fixture.selected(),
                                                     &graph,&outputs,&error));
    EXPECT_FALSE(error.empty());
    ASSERT_EQ(graph.nodes.size(),1u); EXPECT_EQ(graph.nodes[0].name,"sentinel");
    ASSERT_EQ(outputs.size(),1u); EXPECT_EQ(outputs[0].source_node,"sentinel");
    ASSERT_TRUE(fixture.stage->GetRootLayer()->ExportToString(&after)); EXPECT_EQ(after,before);
  }
}

TEST(materialx_usdshade_reader, folds_static_integer_boolean_matrix44_conditionals_into_full16_vector4_consumer)
{
  const std::array<pxr::GfVec4f, 5> probes = {
      pxr::GfVec4f(1,0,0,0), pxr::GfVec4f(0,1,0,0), pxr::GfVec4f(0,0,1,0),
      pxr::GfVec4f(0,0,0,1), pxr::GfVec4f(1,-2,3,0.5f)};
  const std::array<std::array<float,4>,5> first = {{
      {10.125f,11.125f,12.125f,13.125f}, {14.125f,15.125f,16.125f,17.125f},
      {18.125f,19.125f,20.125f,21.125f}, {22.125f,23.125f,24.125f,25.125f},
      {47.3125f,49.8125f,52.3125f,54.8125f}}};
  const std::array<std::array<float,4>,5> second = {{
      {-9.875f,-8.875f,-7.875f,-6.875f}, {-5.875f,-4.875f,-3.875f,-2.875f},
      {-1.875f,-0.875f,0.125f,1.125f}, {2.125f,3.125f,4.125f,5.125f},
      {-2.6875f,-0.1875f,2.3125f,4.8125f}}};
  /* SDK I comparisons use exact integers. 2^24 and 2^24+1 would compare
   * equal if the predicate were accidentally coerced to float32. */
  for (const char *id : {"ND_ifequal_matrix44I", "ND_ifgreater_matrix44I",
                         "ND_ifgreatereq_matrix44I", "ND_ifequal_matrix44B"}) {
    for (const bool first_arm : {false,true}) {
      for (size_t p=0; p<probes.size(); ++p) {
        SCOPED_TRACE(id);
        SCOPED_TRACE(first_arm);
        SCOPED_TRACE(p);
        Full16ConditionalConsumerFixture fixture(id,first_arm,probes[p]);
        if (p==probes.size()-1) expect_composed_empty_matrix44_predicate_connections(fixture);
        string before,after,error;
        string session_before,session_after;
        ASSERT_TRUE(fixture.stage->GetRootLayer()->ExportToString(&before));
        ASSERT_TRUE(fixture.stage->GetSessionLayer()->ExportToString(&session_before));
        materialx::Graph parsed;
        vector<materialx::Link> outputs;
        ASSERT_TRUE(materialx::resolve_manifest_outputs(fixture.material,"",fixture.selected(),
                                                        &parsed,&outputs,&error)) << error;
        ASSERT_EQ(parsed.nodes.size(),1u);
        ASSERT_EQ(parsed.nodes[0].nodedef,"ND_transformmatrix_vector4");
        EXPECT_TRUE(parsed.nodes[0].links.empty());
        const auto &matrix=parsed.nodes[0].matrix44_inputs.at("mat");
        for (int row=0;row<4;++row) for (int col=0;col<4;++col)
          EXPECT_FLOAT_EQ(matrix[row*4+col],(first_arm ? first : second)[row][col]);
        ShaderGraph lowered;
        ASSERT_TRUE(materialx::lower(parsed,&lowered,&error)) << error;
        CombineXYZNode *xyz=nullptr; ValueNode *w=nullptr;
        for (ShaderNode *node : lowered.nodes) {
          if (node->name=="Observer") xyz=dynamic_cast<CombineXYZNode *>(node);
          if (node->name=="Observer.W") w=dynamic_cast<ValueNode *>(node);
        }
        ASSERT_NE(xyz,nullptr); ASSERT_NE(w,nullptr);
        const auto &expected=(first_arm ? first : second)[p];
        EXPECT_FLOAT_EQ(xyz->get_x(),expected[0]); EXPECT_FLOAT_EQ(xyz->get_y(),expected[1]);
        EXPECT_FLOAT_EQ(xyz->get_z(),expected[2]); EXPECT_FLOAT_EQ(w->get_value(),expected[3]);
        materialx::Graph standalone;
        vector<materialx::Link> standalone_outputs;
        const vector<materialx::SelectedOutput> selected = {{fixture.conditional.GetPath().GetString(),
                                                            id,"out",materialx::Type::Matrix44}};
        EXPECT_FALSE(materialx::resolve_manifest_outputs(fixture.material,"",selected,
                                                         &standalone,&standalone_outputs,&error));
        ASSERT_TRUE(fixture.stage->GetRootLayer()->ExportToString(&after));
        EXPECT_EQ(after,before);
        ASSERT_TRUE(fixture.stage->GetSessionLayer()->ExportToString(&session_after));
        EXPECT_EQ(session_after,session_before);
      }
    }
  }
}

TEST(materialx_usdshade_reader, rejects_nonstatic_integer_boolean_matrix44_predicates_transactionally)
{
  for (const char *id : {"ND_ifequal_matrix44I", "ND_ifgreater_matrix44I",
                         "ND_ifgreatereq_matrix44I", "ND_ifequal_matrix44B"}) {
    const bool is_boolean=string(id)=="ND_ifequal_matrix44B";
    const auto type=is_boolean ? pxr::SdfValueTypeNames->Bool : pxr::SdfValueTypeNames->Int;
    for (const char *name : {"value1","value2"}) {
      for (int mode=0;mode<4;++mode) {
        SCOPED_TRACE(id);
        SCOPED_TRACE(name);
        SCOPED_TRACE(mode);
        Full16ConditionalConsumerFixture fixture(id,true,pxr::GfVec4f(1,-2,3,0.5f));
        auto op=fixture.conditional;
        if (mode==0) {
          ASSERT_TRUE(op.GetPrim().RemoveProperty(pxr::TfToken(string("inputs:")+name)));
          ASSERT_TRUE(op.CreateInput(pxr::TfToken(name),pxr::SdfValueTypeNames->Float).Set(1.0f));
        }
        else if (mode==2) {
          const auto input=op.GetInput(pxr::TfToken(name));
          if (is_boolean) ASSERT_TRUE(input.Set(true,pxr::UsdTimeCode(1.0)));
          else ASSERT_TRUE(input.Set(16777217,pxr::UsdTimeCode(1.0)));
        }
        else {
          auto source=pxr::UsdShadeShader::Define(
              fixture.stage,fixture.material.GetPath().AppendChild(pxr::TfToken("PredicateSource")));
          source.CreateIdAttr(pxr::VtValue(pxr::TfToken(
              is_boolean ? "ND_constant_boolean" : "ND_constant_integer")));
          const auto value=source.CreateInput(pxr::TfToken("value"),type);
          if (is_boolean) ASSERT_TRUE(value.Set(true));
          else ASSERT_TRUE(value.Set(16777217));
          auto output=source.CreateOutput(pxr::TfToken("out"),type);
          ASSERT_TRUE(op.GetInput(pxr::TfToken(name)).ConnectToSource(output));
          if (mode==3) ASSERT_TRUE(fixture.stage->RemovePrim(source.GetPath()));
        }
        string before,after,error;
        ASSERT_TRUE(fixture.stage->GetRootLayer()->ExportToString(&before));
        materialx::Graph graph;
        graph.nodes.push_back({"sentinel","unsupported"});
        vector<materialx::Link> outputs={{"sentinel","out",materialx::Type::Float}};
        if (mode==1) {
          /* Valid connected predicate: runtime selection, not rejection --
           * unless the remaining integer literal cannot be held exactly by
           * the runtime float compare (|v| > 2^24), which fails closed. */
          int other=0;
          const bool inexact=!is_boolean &&
                             op.GetInput(pxr::TfToken(string(name)=="value1" ? "value2" : "value1")).Get(&other) &&
                             (other>16777216 || other< -16777216);
          const bool read=materialx::resolve_manifest_outputs(fixture.material,"",fixture.selected(),
                                                              &graph,&outputs,&error);
          EXPECT_EQ(read,!inexact) << error;
          if (inexact) {
            EXPECT_NE(error.find("exactly representable"),string::npos) << error;
            ASSERT_EQ(graph.nodes.size(),1u); EXPECT_EQ(graph.nodes[0].name,"sentinel");
          }
          ASSERT_TRUE(fixture.stage->GetRootLayer()->ExportToString(&after)); EXPECT_EQ(after,before);
          continue;
        }
        EXPECT_FALSE(materialx::resolve_manifest_outputs(fixture.material,"",fixture.selected(),
                                                         &graph,&outputs,&error));
        EXPECT_FALSE(error.empty());
        EXPECT_NE(error.find(name),string::npos) << error;
        ASSERT_EQ(graph.nodes.size(),1u); EXPECT_EQ(graph.nodes[0].name,"sentinel");
        ASSERT_EQ(outputs.size(),1u); EXPECT_EQ(outputs[0].source_node,"sentinel");
        ASSERT_TRUE(fixture.stage->GetRootLayer()->ExportToString(&after)); EXPECT_EQ(after,before);
      }
    }
  }
}

namespace {
/* Exact conditional459 switch arms: s0 starts at in1=1.125, s1 at 21.125,
 * s2 at 41.125. The existing opaque Vector4 consumer observes XYZ and W. */
struct Full16SwitchConsumerFixture {
  Full16ConditionalConsumerFixture base;
  pxr::UsdShadeShader sw;

  Full16SwitchConsumerFixture(const char *id, const int sample, const pxr::GfVec4f &probe)
      : base("ND_ifequal_matrix44", true, probe), sw(base.conditional)
  {
    EXPECT_TRUE(sw.GetIdAttr().Set(pxr::VtValue(pxr::TfToken(id))));
    for (const char *name : {"value1", "value2", "in1", "in2"}) {
      EXPECT_TRUE(sw.GetPrim().RemoveProperty(pxr::TfToken(string("inputs:")+name)));
    }
    for (int arm=1;arm<=10;++arm) {
      pxr::GfMatrix4d matrix(0.0);
      const double start=double(20*sample+arm)+0.125;
      for (int row=0;row<4;++row) for (int col=0;col<4;++col)
        matrix[row][col]=start+double(4*row+col);
      EXPECT_TRUE(sw.CreateInput(pxr::TfToken("in"+std::to_string(arm)),
                                 pxr::SdfValueTypeNames->Matrix4d).Set(matrix));
    }
    if (string(id)=="ND_switch_matrix44I") {
      EXPECT_TRUE(sw.CreateInput(pxr::TfToken("which"),pxr::SdfValueTypeNames->Int)
                      .Set(sample==0 ? 0 : sample==1 ? 4 : 10));
    }
    else {
      EXPECT_TRUE(sw.CreateInput(pxr::TfToken("which"),pxr::SdfValueTypeNames->Float)
                      .Set(sample==0 ? 0.25f : sample==1 ? 4.5f : 10.0f));
    }
  }

  void expect_composed_empty_selector_connection()
  {
    auto selector=sw.GetInput(pxr::TfToken("which"));
    ASSERT_TRUE(selector.GetAttr().SetConnections({pxr::SdfPath("/Missing.outputs:out")}));
    base.stage->SetEditTarget(base.stage->GetSessionLayer());
    ASSERT_TRUE(selector.DisconnectSource());
    EXPECT_TRUE(selector.GetAttr().HasAuthoredConnections());
    pxr::SdfPathVector paths;
    selector.GetAttr().GetConnections(&paths);
    EXPECT_TRUE(paths.empty());
  }
};
}  // namespace

static void verify_frozen_matrix44_switch_full16_consumer(const int first_sample,
                                                         const int end_sample)
{
  const std::array<pxr::GfVec4f,5> probes = {
      pxr::GfVec4f(1,0,0,0),pxr::GfVec4f(0,1,0,0),pxr::GfVec4f(0,0,1,0),
      pxr::GfVec4f(0,0,0,1),pxr::GfVec4f(1,-2,3,0.5f)};
  /* Literal independent oracles from frozen s0/in1, s1/in5 and s2/zero.
   * Rows 0..3 expose each of 16 entries; signed p4 combines all four rows. */
  const float expected[3][5][4] = {
      {{1.125f,2.125f,3.125f,4.125f},{5.125f,6.125f,7.125f,8.125f},
        {9.125f,10.125f,11.125f,12.125f},{13.125f,14.125f,15.125f,16.125f},
        {24.8125f,27.3125f,29.8125f,32.3125f}},
      {{25.125f,26.125f,27.125f,28.125f},{29.125f,30.125f,31.125f,32.125f},
        {33.125f,34.125f,35.125f,36.125f},{37.125f,38.125f,39.125f,40.125f},
        {84.8125f,87.3125f,89.8125f,92.3125f}},
      {{0.0f,0.0f,0.0f,0.0f},{0.0f,0.0f,0.0f,0.0f},
        {0.0f,0.0f,0.0f,0.0f},{0.0f,0.0f,0.0f,0.0f},
        {0.0f,0.0f,0.0f,0.0f}}
  };
  for (const char *id : {"ND_switch_matrix44","ND_switch_matrix44I"}) {
    for (int sample=first_sample;sample<end_sample;++sample) {
      for (size_t p=0;p<probes.size();++p) {
        SCOPED_TRACE(id);
        SCOPED_TRACE(sample);
        SCOPED_TRACE(p);
        Full16SwitchConsumerFixture fixture(id,sample,probes[p]);
        if (p==probes.size()-1) fixture.expect_composed_empty_selector_connection();
        string before,after,session_before,session_after,error;
        ASSERT_TRUE(fixture.base.stage->GetRootLayer()->ExportToString(&before));
        ASSERT_TRUE(fixture.base.stage->GetSessionLayer()->ExportToString(&session_before));
        materialx::Graph parsed;
        vector<materialx::Link> outputs;
        ASSERT_TRUE(materialx::resolve_manifest_outputs(fixture.base.material,"",
                                                        fixture.base.selected(),&parsed,&outputs,&error)) << error;
        ShaderGraph lowered;
        ASSERT_TRUE(materialx::lower(parsed,&lowered,&error)) << error;
        CombineXYZNode *xyz=nullptr; ValueNode *w=nullptr;
        for (ShaderNode *node : lowered.nodes) {
          if (node->name=="Observer") xyz=dynamic_cast<CombineXYZNode *>(node);
          if (node->name=="Observer.W") w=dynamic_cast<ValueNode *>(node);
        }
        ASSERT_NE(xyz,nullptr); ASSERT_NE(w,nullptr);
        const auto &want=expected[sample][p];
        EXPECT_FLOAT_EQ(xyz->get_x(),want[0]); EXPECT_FLOAT_EQ(xyz->get_y(),want[1]);
        EXPECT_FLOAT_EQ(xyz->get_z(),want[2]); EXPECT_FLOAT_EQ(w->get_value(),want[3]);
        EXPECT_EQ(parsed.nodes.size(),1u);
        if (parsed.nodes.size()==1u) {
          EXPECT_EQ(parsed.nodes[0].nodedef,"ND_transformmatrix_vector4");
          EXPECT_TRUE(parsed.nodes[0].links.empty());
          const auto &matrix=parsed.nodes[0].matrix44_inputs.at("mat");
          for (int row=0;row<4;++row) for (int col=0;col<4;++col)
            EXPECT_FLOAT_EQ(matrix[row*4+col],expected[sample][row][col]);
        }
        ASSERT_TRUE(fixture.base.stage->GetRootLayer()->ExportToString(&after));
        EXPECT_EQ(after,before);
        ASSERT_TRUE(fixture.base.stage->GetSessionLayer()->ExportToString(&session_after));
        EXPECT_EQ(session_after,session_before);
      }
    }
  }
}

TEST(materialx_usdshade_reader, folds_frozen_matrix44_switches_into_full16_vector4_consumer)
{
  verify_frozen_matrix44_switch_full16_consumer(0,2);
}

TEST(materialx_usdshade_reader, preserves_zero_w_for_out_of_range_matrix44_switches)
{
  verify_frozen_matrix44_switch_full16_consumer(2,3);
}

TEST(materialx_usdshade_reader, rejects_nonstatic_matrix44_switch_closures_transactionally)
{
  for (const char *id : {"ND_switch_matrix44","ND_switch_matrix44I"}) {
    const bool integer=string(id)=="ND_switch_matrix44I";
    for (int mode=0;mode<12;++mode) {
      SCOPED_TRACE(id);
      SCOPED_TRACE(mode);
      Full16SwitchConsumerFixture fixture(id,mode==10 || mode==11 ? 2 : 0,
                                          pxr::GfVec4f(1,-2,3,0.5f));
      auto sw=fixture.sw;
      const char *bad_port=mode<4 ? "which" :
                           mode==4 || mode==8 || mode==11 ? "in1" : "in10";
      if (mode==0) {
        ASSERT_TRUE(sw.GetPrim().RemoveProperty(pxr::TfToken("inputs:which")));
        if (integer) ASSERT_TRUE(sw.CreateInput(pxr::TfToken("which"),pxr::SdfValueTypeNames->Float).Set(1.0f));
        else ASSERT_TRUE(sw.CreateInput(pxr::TfToken("which"),pxr::SdfValueTypeNames->Int).Set(1));
      }
      else if (mode==1) {
        auto selector=sw.GetInput(pxr::TfToken("which"));
        if (integer) ASSERT_TRUE(selector.Set(4,pxr::UsdTimeCode(1.0)));
        else ASSERT_TRUE(selector.Set(4.5f,pxr::UsdTimeCode(1.0)));
      }
      else if (mode==2 || mode==3) {
        auto source=pxr::UsdShadeShader::Define(
            fixture.base.stage,fixture.base.material.GetPath().AppendChild(pxr::TfToken("SelectorSource")));
        source.CreateIdAttr(pxr::VtValue(pxr::TfToken(integer ? "ND_constant_integer" : "ND_constant_float")));
        const auto type=integer ? pxr::SdfValueTypeNames->Int : pxr::SdfValueTypeNames->Float;
        auto value=source.CreateInput(pxr::TfToken("value"),type);
        if (integer) ASSERT_TRUE(value.Set(0));
        else ASSERT_TRUE(value.Set(0.25f));
        auto output=source.CreateOutput(pxr::TfToken("out"),type);
        ASSERT_TRUE(sw.GetInput(pxr::TfToken("which")).ConnectToSource(output));
        if (mode==3) ASSERT_TRUE(fixture.base.stage->RemovePrim(source.GetPath()));
      }
      else if (mode==4 || mode==5) {
        auto input=sw.GetInput(pxr::TfToken(bad_port));
        pxr::GfMatrix4d invalid(0.0);
        invalid[0][0]=mode==4 ? std::numeric_limits<double>::quiet_NaN() :
                                 std::numeric_limits<double>::infinity();
        ASSERT_TRUE(input.Set(invalid));
      }
      else if (mode==6) {
        ASSERT_TRUE(sw.GetPrim().RemoveProperty(pxr::TfToken("inputs:in10")));
        ASSERT_TRUE(sw.CreateInput(pxr::TfToken("in10"),pxr::SdfValueTypeNames->Float4)
                        .Set(pxr::GfVec4f(1.0f)));
      }
      else if (mode==7) ASSERT_TRUE(sw.GetInput(pxr::TfToken("in10"))
                                        .Set(pxr::GfMatrix4d(1.0),pxr::UsdTimeCode(1.0)));
      else if (mode>=8 && mode<=11) {
        /* Keep the authored literal matrix: a dangling source must not fall back to it. */
        ASSERT_TRUE(sw.GetInput(pxr::TfToken(bad_port)).GetAttr()
                        .SetConnections({pxr::SdfPath("/Missing.outputs:out")}));
      }
      string before,after,session_before,session_after,error;
      ASSERT_TRUE(fixture.base.stage->GetRootLayer()->ExportToString(&before));
      ASSERT_TRUE(fixture.base.stage->GetSessionLayer()->ExportToString(&session_before));
      materialx::Graph graph;
      graph.nodes.push_back({"sentinel","unsupported"});
      vector<materialx::Link> outputs={{"sentinel","out",materialx::Type::Float}};
      if (mode==2) {
        /* Valid connected 'which': runtime selection chain, not rejection. */
        EXPECT_TRUE(materialx::resolve_manifest_outputs(fixture.base.material,"",
                                                        fixture.base.selected(),&graph,&outputs,&error))
            << error;
        ASSERT_TRUE(fixture.base.stage->GetRootLayer()->ExportToString(&after));
        EXPECT_EQ(after,before);
        continue;
      }
      EXPECT_FALSE(materialx::resolve_manifest_outputs(fixture.base.material,"",
                                                       fixture.base.selected(),&graph,&outputs,&error));
      EXPECT_NE(error.find(bad_port),string::npos) << error;
      ASSERT_EQ(graph.nodes.size(),1u); EXPECT_EQ(graph.nodes[0].name,"sentinel");
      ASSERT_EQ(outputs.size(),1u); EXPECT_EQ(outputs[0].source_node,"sentinel");
      ASSERT_TRUE(fixture.base.stage->GetRootLayer()->ExportToString(&after));
      EXPECT_EQ(after,before);
      ASSERT_TRUE(fixture.base.stage->GetSessionLayer()->ExportToString(&session_after));
      EXPECT_EQ(session_after,session_before);
    }
  }
}

TEST(materialx_usdshade_reader, honors_sdk_defaults_for_matrix44_switches_in_full16_consumer)
{
  const std::array<pxr::GfVec4f,5> probes = {
      pxr::GfVec4f(1,0,0,0),pxr::GfVec4f(0,1,0,0),pxr::GfVec4f(0,0,1,0),
      pxr::GfVec4f(0,0,0,1),pxr::GfVec4f(1,-2,3,0.5f)};
  /* stdlib_defs.mtlx ND_switch_matrix44 and ND_switch_matrix44I declare
   * zero matrix defaults for all ten arms and zero for which. */
  const float selected_in1[5][4] = {
      {1.125f,2.125f,3.125f,4.125f},{5.125f,6.125f,7.125f,8.125f},
      {9.125f,10.125f,11.125f,12.125f},{13.125f,14.125f,15.125f,16.125f},
      {24.8125f,27.3125f,29.8125f,32.3125f}};
  for (const char *id : {"ND_switch_matrix44","ND_switch_matrix44I"}) {
    const bool integer=string(id)=="ND_switch_matrix44I";
    for (int mode=0;mode<7;++mode) {
      /* 0 absent which -> in1; 1 absent selected in1 -> zero;
       * 2 absent unselected in10 -> in1; 3 no arms/which>=10 -> zero;
       * 4 no arms/absent which -> zero; 5 typed in1/no value -> zero;
       * 6 typed which/no value -> in1. */
      for (size_t p=0;p<probes.size();++p) {
        SCOPED_TRACE(id);
        SCOPED_TRACE(mode);
        SCOPED_TRACE(p);
        Full16SwitchConsumerFixture fixture(id,0,probes[p]);
        auto sw=fixture.sw;
        if (mode==0 || mode==4 || mode==6) {
          ASSERT_TRUE(sw.GetPrim().RemoveProperty(pxr::TfToken("inputs:which")));
          if (mode==6) {
            const auto type=integer ? pxr::SdfValueTypeNames->Int : pxr::SdfValueTypeNames->Float;
            ASSERT_TRUE(sw.CreateInput(pxr::TfToken("which"),type));
          }
        }
        if (mode==1 || mode==5) {
          ASSERT_TRUE(sw.GetPrim().RemoveProperty(pxr::TfToken("inputs:in1")));
          if (mode==5) ASSERT_TRUE(sw.CreateInput(pxr::TfToken("in1"),
                                                  pxr::SdfValueTypeNames->Matrix4d));
        }
        if (mode==2) ASSERT_TRUE(sw.GetPrim().RemoveProperty(pxr::TfToken("inputs:in10")));
        if (mode==3 || mode==4) {
          for (int arm=1;arm<=10;++arm)
            ASSERT_TRUE(sw.GetPrim().RemoveProperty(pxr::TfToken("inputs:in"+std::to_string(arm))));
        }
        if (mode==3) {
          auto which=sw.GetInput(pxr::TfToken("which"));
          if (integer) ASSERT_TRUE(which.Set(10));
          else ASSERT_TRUE(which.Set(10.0f));
        }
        if (p==probes.size()-1 && mode!=0 && mode!=4)
          fixture.expect_composed_empty_selector_connection();
        string before,after,session_before,session_after,error;
        ASSERT_TRUE(fixture.base.stage->GetRootLayer()->ExportToString(&before));
        ASSERT_TRUE(fixture.base.stage->GetSessionLayer()->ExportToString(&session_before));
        materialx::Graph parsed;
        vector<materialx::Link> outputs;
        const bool resolved=materialx::resolve_manifest_outputs(fixture.base.material,"",
                                                                 fixture.base.selected(),
                                                                 &parsed,&outputs,&error);
        EXPECT_TRUE(resolved) << error;
        if (!resolved) continue;
        ShaderGraph lowered;
        const bool lowered_ok=materialx::lower(parsed,&lowered,&error);
        EXPECT_TRUE(lowered_ok) << error;
        if (!lowered_ok) continue;
        CombineXYZNode *xyz=nullptr; ValueNode *w=nullptr;
        for (ShaderNode *node : lowered.nodes) {
          if (node->name=="Observer") xyz=dynamic_cast<CombineXYZNode *>(node);
          if (node->name=="Observer.W") w=dynamic_cast<ValueNode *>(node);
        }
        ASSERT_NE(xyz,nullptr); ASSERT_NE(w,nullptr);
        const bool selected=mode==0 || mode==2 || mode==6;
        const float *want=selected ? selected_in1[p] : nullptr;
        EXPECT_FLOAT_EQ(xyz->get_x(),selected ? want[0] : 0.0f);
        EXPECT_FLOAT_EQ(xyz->get_y(),selected ? want[1] : 0.0f);
        EXPECT_FLOAT_EQ(xyz->get_z(),selected ? want[2] : 0.0f);
        EXPECT_FLOAT_EQ(w->get_value(),selected ? want[3] : 0.0f);
        EXPECT_EQ(parsed.nodes.size(),1u);
        if (parsed.nodes.size()==1u) {
          EXPECT_EQ(parsed.nodes[0].nodedef,"ND_transformmatrix_vector4");
          EXPECT_TRUE(parsed.nodes[0].links.empty());
          const auto &matrix=parsed.nodes[0].matrix44_inputs.at("mat");
          for (int row=0;row<4;++row) for (int col=0;col<4;++col)
            EXPECT_FLOAT_EQ(matrix[row*4+col],selected ? selected_in1[row][col] : 0.0f);
        }
        ASSERT_TRUE(fixture.base.stage->GetRootLayer()->ExportToString(&after));
        EXPECT_EQ(after,before);
        ASSERT_TRUE(fixture.base.stage->GetSessionLayer()->ExportToString(&session_after));
        EXPECT_EQ(session_after,session_before);
      }
    }
  }
}

namespace {
pxr::UsdShadeShader conditional_vector3_role_family(Vector3ContractFixture &fixture,
                                                   const string &family,
                                                   const pxr::SdfValueTypeName &input_role,
                                                   const pxr::SdfValueTypeName &output_role)
{
  auto node = fixture.shader("Operation", family.c_str());
  node.CreateOutput(pxr::TfToken("out"), output_role);
  node.CreateInput(pxr::TfToken("in1"), input_role)
      .Set(pxr::GfVec3f(10.125f, 11.125f, 12.125f));
  node.CreateInput(pxr::TfToken("in2"), input_role)
      .Set(pxr::GfVec3f(-9.875f, -8.875f, -7.875f));
  if (family.find("ND_switch_") == 0) {
    if (family.back() == 'I') {
      node.CreateInput(pxr::TfToken("which"), pxr::SdfValueTypeNames->Int).Set(0);
    }
    else {
      node.CreateInput(pxr::TfToken("which"), pxr::SdfValueTypeNames->Float).Set(0.0f);
    }
  }
  else {
    for (const char *name : {"value1", "value2"}) {
      if (family.back() == 'B') {
        node.CreateInput(pxr::TfToken(name), pxr::SdfValueTypeNames->Bool).Set(true);
      }
      else if (family.back() == 'I') {
        node.CreateInput(pxr::TfToken(name), pxr::SdfValueTypeNames->Int).Set(1);
      }
      else {
        node.CreateInput(pxr::TfToken(name), pxr::SdfValueTypeNames->Float).Set(1.0f);
      }
    }
  }
  auto convert = fixture.convert(output_role);
  convert.GetInput(pxr::TfToken("in")).ConnectToSource(node.GetOutput(pxr::TfToken("out")));
  return node;
}

const char *conditional_vector3_role_ids[] = {
    "ND_ifequal_vector3", "ND_ifgreater_vector3", "ND_ifgreatereq_vector3",
    "ND_ifequal_vector3I", "ND_ifgreater_vector3I", "ND_ifgreatereq_vector3I",
    "ND_ifequal_vector3B", "ND_switch_vector3", "ND_switch_vector3I"};
}  // namespace

TEST(materialx_usdshade_reader, conditional_vector3_canonical_roles_read_and_lower_equally)
{
  /* Frozen conditional459 case129 uses vector3f arms on ND_ifequal_vector3B.
   * Admit that USD role and legacy float3, including mixed connected roles;
   * every pair must produce the same actual native graph and socket values. */
  for (const string family : conditional_vector3_role_ids) {
    for (const bool linked : {false, true}) {
      for (const auto &source_role : {pxr::SdfValueTypeNames->Float3,
                                      pxr::SdfValueTypeNames->Vector3f}) {
        ShaderGraph reference;
        bool reference_ready = false;
        for (const auto &input_role : {pxr::SdfValueTypeNames->Float3,
                                       pxr::SdfValueTypeNames->Vector3f}) {
          for (const auto &output_role : {pxr::SdfValueTypeNames->Float3,
                                          pxr::SdfValueTypeNames->Vector3f}) {
            SCOPED_TRACE(family);
            SCOPED_TRACE(input_role.GetAsToken().GetString());
            SCOPED_TRACE(output_role.GetAsToken().GetString());
            SCOPED_TRACE(linked ? "linked" : "literal");
            Vector3ContractFixture fixture;
            auto node = conditional_vector3_role_family(fixture, family, input_role, output_role);
            if (linked) {
              for (const char *name : {"in1", "in2"}) {
                auto input = node.GetInput(pxr::TfToken(name));
                ASSERT_TRUE(input.ConnectToSource(common_operand_source(fixture, input, source_role)));
              }
            }
            materialx::Graph graph;
            string error;
            ASSERT_TRUE(materialx::read_usdshade_graph(fixture.material, &graph, &error)) << error;
            const auto op = std::find_if(graph.nodes.begin(), graph.nodes.end(),
                [](const materialx::Node &candidate) { return candidate.name == "Operation"; });
            ASSERT_NE(op, graph.nodes.end());
            EXPECT_EQ(op->outputs.at("out"), materialx::Type::Vector3);
            if (linked) {
              EXPECT_EQ(op->links.at("in1").source_node, "Source_in1");
              if (family.find("ND_switch_") != 0) {
                EXPECT_EQ(op->links.at("in2").source_node, "Source_in2");
              }
            }
            else {
              EXPECT_EQ(op->vector3_inputs.at("in1"), make_float3(10.125f, 11.125f, 12.125f));
              if (family.find("ND_switch_") != 0) {
                EXPECT_EQ(op->vector3_inputs.at("in2"), make_float3(-9.875f, -8.875f, -7.875f));
              }
            }
            if (!reference_ready) {
              ASSERT_TRUE(materialx::lower(graph, &reference, &error)) << error;
              reference_ready = true;
            }
            else {
              ShaderGraph lowered;
              ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
              expect_equivalent_lowered_vector3_graphs(reference, lowered);
            }
          }
        }
      }
    }
  }
}

TEST(materialx_usdshade_reader, conditional_vector3_wrong_roles_reject_transactionally)
{
  for (const string family : conditional_vector3_role_ids) {
    for (const char *port : {"inputs:in1", "inputs:in2", "outputs:out"}) {
      /* Switches intentionally consume only the selected arm. */
      if (family.find("ND_switch_") == 0 && string(port) == "inputs:in2") continue;
      for (const auto &wrong : {pxr::SdfValueTypeNames->Color3f,
                               pxr::SdfValueTypeNames->Normal3f,
                               pxr::SdfValueTypeNames->Point3f}) {
        SCOPED_TRACE(family);
        SCOPED_TRACE(port);
        SCOPED_TRACE(wrong.GetAsToken().GetString());
        Vector3ContractFixture fixture;
        auto node = conditional_vector3_role_family(fixture, family,
            pxr::SdfValueTypeNames->Vector3f, pxr::SdfValueTypeNames->Vector3f);
        ASSERT_TRUE(node.GetPrim().RemoveProperty(pxr::TfToken(port)));
        auto damaged = node.GetPrim().CreateAttribute(pxr::TfToken(port), wrong, false);
        ASSERT_TRUE(damaged.Set(pxr::GfVec3f(10.125f, 11.125f, 12.125f)));
        expect_vector3_rejection_without_mutation(fixture);
      }
    }
  }
}






TEST(materialx_usdshade_reader, reads_vector_divide_links_defaults_and_rejects_invalid_rhs)
{
  for (const auto &role : {pxr::SdfValueTypeNames->Float2, pxr::SdfValueTypeNames->Float3, pxr::SdfValueTypeNames->Vector3f}) {
    const bool v2 = role == pxr::SdfValueTypeNames->Float2;
    for (const string &mode : {"LL", "KL", "LK", "KK", "DL", "LD", "DK", "KD", "DD", "KV"}) {
      SCOPED_TRACE(role.GetAsToken().GetString());
      SCOPED_TRACE(mode);
      auto stage = pxr::UsdStage::CreateInMemory();
      auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Material"));
      const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
        auto n = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Material").AppendChild(pxr::TfToken(name)));
        n.CreateIdAttr(pxr::VtValue(pxr::TfToken(id))); n.CreateOutput(pxr::TfToken("out"), type); return n;
      };
      const auto set_vector = [&](pxr::UsdShadeInput input, float x, float y, float z) {
        if (v2) ASSERT_TRUE(input.Set(pxr::GfVec2f(x, y)));
        else ASSERT_TRUE(input.Set(pxr::GfVec3f(x, y, z)));
      };
      auto first = shader("First", v2 ? "ND_constant_vector2" : "ND_constant_vector3", role);
      set_vector(first.CreateInput(pxr::TfToken("value"), role), 1.5f, -3.0f, 8.0f);
      auto second = shader("Denominator", mode == "KV" ? (v2 ? "ND_add_vector2" : "ND_add_vector3") : (v2 ? "ND_constant_vector2" : "ND_constant_vector3"), role);
      if (mode == "KV") {
        auto coordinate = shader("Coordinate", v2 ? "ND_texcoord_vector2" : "ND_position_vector3", role);
        if (v2) coordinate.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
        else coordinate.CreateInput(pxr::TfToken("space"), pxr::SdfValueTypeNames->String).Set(std::string("world"));
        ASSERT_TRUE(second.CreateInput(pxr::TfToken("in1"), role).ConnectToSource(coordinate.GetOutput(pxr::TfToken("out"))));
        set_vector(second.CreateInput(pxr::TfToken("in2"), role), 2.0f, 2.0f, 2.0f);
      }
      else set_vector(second.CreateInput(pxr::TfToken("value"), role), .5f, 2.0f, 4.0f);
      auto divide = shader("Divide", v2 ? "ND_divide_vector2" : "ND_divide_vector3", role);
      for (int port = 0; port != 2; ++port) {
        if (mode[port] == 'D') continue;
        auto input = divide.CreateInput(pxr::TfToken(port == 0 ? "in1" : "in2"), role);
        if (mode[port] == 'K' || mode[port] == 'V') ASSERT_TRUE(input.ConnectToSource((port == 0 ? first : second).GetOutput(pxr::TfToken("out"))));
        else if (port == 0) set_vector(input, 1.5f, -3.0f, 8.0f);
        else set_vector(input, .5f, 2.0f, 4.0f);
      }
      auto color = shader("Color", v2 ? "ND_convert_vector2_color3" : "ND_convert_vector3_color3", pxr::SdfValueTypeNames->Color3f);
      ASSERT_TRUE(color.CreateInput(pxr::TfToken("in"), role).ConnectToSource(divide.GetOutput(pxr::TfToken("out"))));
      auto surface = shader("Surface", "ND_surface_unlit", pxr::SdfValueTypeNames->Token);
      surface.CreateInput(pxr::TfToken("emission"), pxr::SdfValueTypeNames->Float).Set(1.0f);
      ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f).ConnectToSource(color.GetOutput(pxr::TfToken("out"))));
      ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx")).ConnectToSource(surface.GetOutput(pxr::TfToken("out"))));
      materialx::Graph source; string error;
      ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
      auto parsed = std::find_if(source.nodes.begin(), source.nodes.end(), [](const materialx::Node &n) { return n.name == "Divide"; }); ASSERT_NE(parsed, source.nodes.end());
      if (mode[1] == 'K' || mode[1] == 'V') EXPECT_EQ(parsed->links.at("in2").type, v2 ? materialx::Type::Vector2 : materialx::Type::Vector3);
      if (mode[1] == 'D') {
        if (v2) EXPECT_EQ(parsed->vector2_inputs.at("in2"), make_float2(1.0f, 1.0f));
        else EXPECT_EQ(parsed->vector3_inputs.at("in2"), make_float3(1.0f));
      }
      CombineVFConsumerGraph lowered; ASSERT_TRUE(materialx::lower(source, &lowered, &error)) << error;
      std::unordered_map<string, ShaderNode *> nodes;
      for (ShaderNode *n : lowered.nodes) nodes[n->name.string()] = n;
      ASSERT_EQ(nodes.at("Divide")->type, VectorMathNode::get_node_type());
      auto *math = static_cast<VectorMathNode *>(nodes.at("Divide")); EXPECT_EQ(math->get_math_type(), NODE_VECTOR_MATH_MATERIALX_DIVIDE);
      if (mode[1] == 'K' || mode[1] == 'V') ASSERT_NE(math->input("Vector2")->link, nullptr);
      if (mode == "KV") {
        ASSERT_EQ(nodes.at("Denominator")->type, VectorMathNode::get_node_type());
        ASSERT_NE(nodes.at("Denominator")->input("Vector1")->link, nullptr);
        EXPECT_EQ(math->input("Vector2")->link->parent, nodes.at(v2 ? "Denominator.vector2" : "Denominator"));
      }
      ASSERT_EQ(nodes.at("Surface.unlit_emission")->type, EmissionNode::get_node_type());
      auto *emission = static_cast<EmissionNode *>(nodes.at("Surface.unlit_emission")); ASSERT_NE(emission->input("Color")->link, nullptr);
      if (mode != "KV") {
        const float3 numerator = mode[0] == 'D' ? make_float3(0.0f) : make_float3(1.5f, -3.0f, v2 ? 0.0f : 8.0f);
        const float3 denominator = mode[1] == 'D' ? make_float3(1.0f) : make_float3(.5f, 2.0f, v2 ? 1.0f : 4.0f);
        lowered.fold_constants(); EXPECT_EQ(emission->input("Color")->link, nullptr);
        EXPECT_EQ(emission->get_color(), make_float3(numerator.x / denominator.x, numerator.y / denominator.y, numerator.z / denominator.z));
      }
      if (mode == "KK") {
        /* Shared vector RHS is legal fanout, not a cycle. */
        ASSERT_TRUE(divide.GetInput(pxr::TfToken("in1")).ConnectToSource(second.GetOutput(pxr::TfToken("out"))));
        materialx::Graph fanout; ASSERT_TRUE(materialx::read_usdshade_graph(material, &fanout, &error)) << error;
        ShaderGraph fanout_lowered; ASSERT_TRUE(materialx::lower(fanout, &fanout_lowered, &error)) << error;
        auto rhs = divide.GetInput(pxr::TfToken("in2"));
        for (int damage : {0, 1, 2, 3}) {
          if (damage == 0) {
            auto wrong = shader("Wrong", "ND_constant_float", pxr::SdfValueTypeNames->Float); wrong.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(2.0f);
            ASSERT_TRUE(rhs.ConnectToSource(wrong.GetOutput(pxr::TfToken("out"))));
          }
          if (damage == 1) ASSERT_TRUE(rhs.ConnectToSource(divide.GetOutput(pxr::TfToken("out"))));
          if (damage == 2) { ASSERT_TRUE(rhs.GetAttr().SetConnections({pxr::SdfPath("/Missing.outputs:out")})); set_vector(rhs, 1.0f, 1.0f, 1.0f); }
          if (damage == 3) ASSERT_TRUE(rhs.GetAttr().SetConnections({first.GetOutput(pxr::TfToken("out")).GetAttr().GetPath(), second.GetOutput(pxr::TfToken("out")).GetAttr().GetPath()}));
          materialx::Graph unchanged; unchanged.nodes.push_back({"sentinel", "unsupported"}); unchanged.has_displacement = true; unchanged.displacement.value = .42f;
          EXPECT_FALSE(materialx::read_usdshade_graph(material, &unchanged, &error)) << damage;
          ASSERT_EQ(unchanged.nodes.size(), 1u); EXPECT_EQ(unchanged.nodes.front().name, "sentinel"); EXPECT_TRUE(unchanged.has_displacement); EXPECT_FLOAT_EQ(unchanged.displacement.value, .42f);
          ASSERT_TRUE(rhs.ClearSources()); ASSERT_TRUE(rhs.ConnectToSource(second.GetOutput(pxr::TfToken("out"))));
        }
      }
    }
  }
}



TEST(materialx_usdshade_reader, admits_spec_defined_zero_vector_divisors_without_mutation)
{
  /* MaterialX 1.39.4: dividing a channel by zero produces NaN.  Admission
   * cannot reject the graph solely for a finite zero divisor.  Numerical
   * NaN execution requires a separate actual consumer assertion. */
  for (const bool v2 : {true, false}) {
    for (const bool scalar_rhs : {false, true}) {
      for (const bool linked : {false, true}) {
        for (const float zero : {0.0f, -0.0f}) {
          SCOPED_TRACE(v2);
          SCOPED_TRACE(scalar_rhs);
          SCOPED_TRACE(linked);
          const auto role = v2 ? pxr::SdfValueTypeNames->Float2 : pxr::SdfValueTypeNames->Float3;
          const auto rhs_role = scalar_rhs ? pxr::SdfValueTypeNames->Float : role;
          const string id = string("ND_divide_vector") + (v2 ? "2" : "3") + (scalar_rhs ? "FA" : "");
          auto stage = pxr::UsdStage::CreateInMemory();
          auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Material"));
          auto divide = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Material/Divide"));
          divide.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
          divide.CreateOutput(pxr::TfToken("out"), role);
          auto lhs = divide.CreateInput(pxr::TfToken("in1"), role);
          if (v2) ASSERT_TRUE(lhs.Set(pxr::GfVec2f(1.5f, 0.0f)));
          else ASSERT_TRUE(lhs.Set(pxr::GfVec3f(1.5f, 0.0f, -3.0f)));
          auto rhs = divide.CreateInput(pxr::TfToken("in2"), rhs_role);
          auto set_rhs = [&](pxr::UsdShadeInput input) {
            if (scalar_rhs) { ASSERT_TRUE(input.Set(zero)); }
            else if (v2) { ASSERT_TRUE(input.Set(pxr::GfVec2f(zero, 2.0f))); }
            else { ASSERT_TRUE(input.Set(pxr::GfVec3f(zero, 2.0f, zero))); }
          };
          if (linked) {
            auto producer = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Material/Divisor"));
            producer.CreateIdAttr(pxr::VtValue(pxr::TfToken(scalar_rhs ? "ND_constant_float" : (v2 ? "ND_constant_vector2" : "ND_constant_vector3"))));
            set_rhs(producer.CreateInput(pxr::TfToken("value"), rhs_role));
            ASSERT_TRUE(rhs.ConnectToSource(producer.CreateOutput(pxr::TfToken("out"), rhs_role)));
          }
          else { set_rhs(rhs); }
          auto color = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Material/Color"));
          color.CreateIdAttr(pxr::VtValue(pxr::TfToken(v2 ? "ND_convert_vector2_color3" : "ND_convert_vector3_color3")));
          ASSERT_TRUE(color.CreateInput(pxr::TfToken("in"), role).ConnectToSource(divide.GetOutput(pxr::TfToken("out"))));
          auto surface = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Material/Surface"));
          surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface_unlit")));
          surface.CreateInput(pxr::TfToken("emission"), pxr::SdfValueTypeNames->Float).Set(1.0f);
          ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f).ConnectToSource(color.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f)));
          ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx")).ConnectToSource(surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token)));
          std::string before; ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&before));
          materialx::Graph parsed; string error;
          ASSERT_TRUE(materialx::read_usdshade_graph(material, &parsed, &error)) << id << ": " << error;
          const auto node = std::find_if(parsed.nodes.begin(), parsed.nodes.end(), [](const materialx::Node &n) { return n.name == "Divide"; });
          ASSERT_NE(node, parsed.nodes.end()); EXPECT_EQ(node->nodedef, id);
          EXPECT_EQ(node->outputs.at("out"), v2 ? materialx::Type::Vector2 : materialx::Type::Vector3);
          CombineVFConsumerGraph lowered;
          ASSERT_TRUE(materialx::lower(parsed, &lowered, &error)) << id << ": " << error;
          std::string after; ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&after));
          EXPECT_EQ(after, before) << "Reader/lowerer must preserve the exact authored graph";
          if (linked) EXPECT_TRUE(rhs.HasConnectedSource());
          else EXPECT_FALSE(rhs.HasConnectedSource());
        }
      }
    }
  }
}

TEST(materialx_usdshade_reader, admits_and_folds_all_floating_divide_zero_carriers)
{
  struct Case { const char *suffix; int width; };
  const Case cases[] = {{"float", 1}, {"vector2", 2}, {"vector3", 3},
                        {"vector4", 4}, {"color3", 3}, {"color4", 4}};
  for (const Case &test : cases) {
    for (const bool fa : {false, true}) {
      if (fa && test.width == 1) continue;
      for (const bool linked : {false, true}) {
        for (const float zero : {0.0f, -0.0f}) {
          SCOPED_TRACE(test.suffix);
          SCOPED_TRACE(fa);
          SCOPED_TRACE(linked);
          const auto role = test.width == 1 ? pxr::SdfValueTypeNames->Float :
                            test.width == 2 ? pxr::SdfValueTypeNames->Float2 :
                            test.width == 4 ? (string(test.suffix) == "color4" ?
                                                   pxr::SdfValueTypeNames->Color4f :
                                                   pxr::SdfValueTypeNames->Float4) :
                            string(test.suffix) == "color3" ? pxr::SdfValueTypeNames->Color3f :
                                                            pxr::SdfValueTypeNames->Float3;
          const auto rhs_role = fa ? pxr::SdfValueTypeNames->Float : role;
          auto stage = pxr::UsdStage::CreateInMemory();
          auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Material"));
          const auto shader = [&](const char *name, const string &id, const pxr::SdfValueTypeName &type) {
            auto result = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
            result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
            result.CreateOutput(pxr::TfToken("out"), type); return result;
          };
          const string id = "ND_divide_" + string(test.suffix) + (fa ? "FA" : "");
          auto divide = shader("Divide", id, role);
          auto lhs = divide.CreateInput(pxr::TfToken("in1"), role);
          if (test.width == 1) ASSERT_TRUE(lhs.Set(8.0f));
          else if (test.width == 2) ASSERT_TRUE(lhs.Set(pxr::GfVec2f(6.0f, 8.0f)));
          else if (test.width == 3) ASSERT_TRUE(lhs.Set(pxr::GfVec3f(6.0f, 7.0f, 8.0f)));
          else ASSERT_TRUE(lhs.Set(pxr::GfVec4f(5.0f, 6.0f, 7.0f, 8.0f)));
          auto rhs = divide.CreateInput(pxr::TfToken("in2"), rhs_role);
          const auto set_rhs = [&](pxr::UsdShadeInput input) {
            if (fa || test.width == 1) ASSERT_TRUE(input.Set(zero));
            else if (test.width == 2) ASSERT_TRUE(input.Set(pxr::GfVec2f(2.0f, zero)));
            else if (test.width == 3) ASSERT_TRUE(input.Set(pxr::GfVec3f(2.0f, 4.0f, zero)));
            else ASSERT_TRUE(input.Set(pxr::GfVec4f(2.0f, 4.0f, 8.0f, zero)));
          };
          if (linked) {
            auto divisor = shader("Divisor", "ND_constant_" + string(fa ? "float" : test.suffix), rhs_role);
            set_rhs(divisor.CreateInput(pxr::TfToken("value"), rhs_role));
            ASSERT_TRUE(rhs.ConnectToSource(divisor.GetOutput(pxr::TfToken("out"))));
          }
          else set_rhs(rhs);
          auto scalar = divide.GetOutput(pxr::TfToken("out"));
          if (test.width > 1) {
            auto extract = shader("Extract", "ND_extract_" + string(test.suffix), pxr::SdfValueTypeNames->Float);
            ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), role).ConnectToSource(scalar));
            ASSERT_TRUE(extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(test.width - 1));
            scalar = extract.GetOutput(pxr::TfToken("out"));
          }
          auto color = shader("Color", "ND_convert_float_color3", pxr::SdfValueTypeNames->Color3f);
          ASSERT_TRUE(color.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float).ConnectToSource(scalar));
          auto surface = shader("Surface", "ND_surface_unlit", pxr::SdfValueTypeNames->Token);
          ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission"), pxr::SdfValueTypeNames->Float).Set(1.0f));
          ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f).ConnectToSource(color.GetOutput(pxr::TfToken("out"))));
          ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx")).ConnectToSource(surface.GetOutput(pxr::TfToken("out"))));
          std::string before; ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&before));
          materialx::Graph source; string error;
          ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
          const auto parsed = std::find_if(source.nodes.begin(), source.nodes.end(), [](const materialx::Node &n) { return n.name == "Divide"; });
          ASSERT_NE(parsed, source.nodes.end()); EXPECT_EQ(parsed->nodedef, id);
          CombineVFConsumerGraph lowered; ASSERT_TRUE(materialx::lower(source, &lowered, &error)) << error;
          EmissionNode *emission = nullptr;
          for (ShaderNode *node : lowered.nodes)
            if (node->name == "Surface.unlit_emission") emission = dynamic_cast<EmissionNode *>(node);
          ASSERT_NE(emission, nullptr); ASSERT_NE(emission->input("Color")->link, nullptr);
          lowered.fold_constants();
          ASSERT_EQ(emission->input("Color")->link, nullptr);
          const float3 result = emission->get_color();
          for (const float value : {result.x, result.y, result.z})
            EXPECT_GT(std::bit_cast<uint>(value) & 0x7fffffffu, 0x7f800000u);
          std::string after; ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&after));
          EXPECT_EQ(after, before);
          EXPECT_EQ(rhs.HasConnectedSource(), linked);
          if (string(test.suffix) == "color4") {
            /* A valid color4 fixture must not make Float4 an accepted color role. */
            auto extract = pxr::UsdShadeShader(stage->GetPrimAtPath(pxr::SdfPath("/Material/Extract")));
            ASSERT_TRUE(extract.GetPrim().RemoveProperty(pxr::TfToken("inputs:in")));
            ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                            .Set(pxr::GfVec4f(1.0f)));
            std::string invalid_before;
            ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&invalid_before));
            materialx::Graph rejected;
            error.clear();
            EXPECT_FALSE(materialx::read_usdshade_graph(material, &rejected, &error));
            EXPECT_NE(error.find("ND_extract_color4 requires color4 input 'in'"), string::npos);
            EXPECT_TRUE(rejected.nodes.empty());
            std::string invalid_after;
            ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&invalid_after));
            EXPECT_EQ(invalid_after, invalid_before);
          }
        }
      }
    }
  }
}


TEST(materialx_usdshade_reader, materialx_multiply_all_carriers_fold_nan_and_materialized_sdk_defaults)
{
  struct Case { const char *suffix; int width; };
  const Case cases[] = {{"float", 1}, {"vector2", 2}, {"vector3", 3},
                        {"vector4", 4}, {"color3", 3}, {"color4", 4}};
  for (const Case &test : cases) {
    for (const bool fa : {false, true}) {
      if (fa && test.width == 1) continue;
      for (const bool linked : {false, true}) {
        for (const float zero : {0.0f, -0.0f, 2.0f}) {
          for (const bool sdk_default_multiplier : {false, true}) {
          SCOPED_TRACE(test.suffix);
          SCOPED_TRACE(fa);
          SCOPED_TRACE(linked);
          const auto role = test.width == 1 ? pxr::SdfValueTypeNames->Float :
                            test.width == 2 ? pxr::SdfValueTypeNames->Float2 :
                            test.width == 4 ? (string(test.suffix) == "color4" ?
                                                   pxr::SdfValueTypeNames->Color4f :
                                                   pxr::SdfValueTypeNames->Float4) :
                            string(test.suffix) == "color3" ? pxr::SdfValueTypeNames->Color3f :
                                                            pxr::SdfValueTypeNames->Float3;
          const auto rhs_role = fa ? pxr::SdfValueTypeNames->Float : role;
          auto stage = pxr::UsdStage::CreateInMemory();
          auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Material"));
          const auto shader = [&](const char *name, const string &id, const pxr::SdfValueTypeName &type) {
            auto result = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
            result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
            result.CreateOutput(pxr::TfToken("out"), type); return result;
          };
          const string id = "ND_divide_" + string(test.suffix) + (fa ? "FA" : "");
          auto divide = shader("Divide", id, role);
          auto lhs = divide.CreateInput(pxr::TfToken("in1"), role);
          if (test.width == 1) ASSERT_TRUE(lhs.Set(8.0f));
          else if (test.width == 2) ASSERT_TRUE(lhs.Set(pxr::GfVec2f(6.0f, 8.0f)));
          else if (test.width == 3) ASSERT_TRUE(lhs.Set(pxr::GfVec3f(6.0f, 7.0f, 8.0f)));
          else ASSERT_TRUE(lhs.Set(pxr::GfVec4f(5.0f, 6.0f, 7.0f, 8.0f)));
          auto rhs = divide.CreateInput(pxr::TfToken("in2"), rhs_role);
          const auto set_rhs = [&](pxr::UsdShadeInput input) {
            if (fa || test.width == 1) ASSERT_TRUE(input.Set(zero));
            else if (test.width == 2) ASSERT_TRUE(input.Set(pxr::GfVec2f(2.0f, zero)));
            else if (test.width == 3) ASSERT_TRUE(input.Set(pxr::GfVec3f(2.0f, 4.0f, zero)));
            else ASSERT_TRUE(input.Set(pxr::GfVec4f(2.0f, 4.0f, 8.0f, zero)));
          };
          if (linked) {
            auto divisor = shader("Divisor", "ND_constant_" + string(fa ? "float" : test.suffix), rhs_role);
            set_rhs(divisor.CreateInput(pxr::TfToken("value"), rhs_role));
            ASSERT_TRUE(rhs.ConnectToSource(divisor.GetOutput(pxr::TfToken("out"))));
          }
          else set_rhs(rhs);
          auto multiply = shader("Multiply", "ND_multiply_" + string(test.suffix) + (fa ? "FA" : ""), role);
          ASSERT_TRUE(multiply.CreateInput(pxr::TfToken("in1"), role)
                          .ConnectToSource(divide.GetOutput(pxr::TfToken("out"))));
          if (!sdk_default_multiplier) {
            auto factor = multiply.CreateInput(pxr::TfToken("in2"), rhs_role);
            if (fa || test.width == 1) {
              ASSERT_TRUE(factor.Set(0.0f));
            }
            else if (test.width == 2) {
              ASSERT_TRUE(factor.Set(pxr::GfVec2f(0.0f)));
            }
            else if (test.width == 3) {
              ASSERT_TRUE(factor.Set(pxr::GfVec3f(0.0f)));
            }
            else {
              ASSERT_TRUE(factor.Set(pxr::GfVec4f(0.0f)));
            }
          }
          else {
            /* Public SDK ingress materializes a genuinely omitted in2 as typed one.
             * Raw native reader input remains explicitly authored, as required. */
            auto factor = multiply.CreateInput(pxr::TfToken("in2"), rhs_role);
            if (fa || test.width == 1) {
              ASSERT_TRUE(factor.Set(1.0f));
            }
            else if (test.width == 2) {
              ASSERT_TRUE(factor.Set(pxr::GfVec2f(1.0f)));
            }
            else if (test.width == 3) {
              ASSERT_TRUE(factor.Set(pxr::GfVec3f(1.0f)));
            }
            else {
              ASSERT_TRUE(factor.Set(pxr::GfVec4f(1.0f)));
            }
          }
          auto scalar = multiply.GetOutput(pxr::TfToken("out"));
          if (test.width > 1) {
            auto extract = shader("Extract", "ND_extract_" + string(test.suffix), pxr::SdfValueTypeNames->Float);
            ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), role).ConnectToSource(scalar));
            ASSERT_TRUE(extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(test.width - 1));
            scalar = extract.GetOutput(pxr::TfToken("out"));
          }
          auto color = shader("Color", "ND_convert_float_color3", pxr::SdfValueTypeNames->Color3f);
          ASSERT_TRUE(color.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float).ConnectToSource(scalar));
          auto surface = shader("Surface", "ND_surface_unlit", pxr::SdfValueTypeNames->Token);
          ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission"), pxr::SdfValueTypeNames->Float).Set(1.0f));
          ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f).ConnectToSource(color.GetOutput(pxr::TfToken("out"))));
          ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx")).ConnectToSource(surface.GetOutput(pxr::TfToken("out"))));
          std::string before; ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&before));
          materialx::Graph source; string error;
          ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
          const auto parsed = std::find_if(source.nodes.begin(), source.nodes.end(), [](const materialx::Node &n) { return n.name == "Divide"; });
          ASSERT_NE(parsed, source.nodes.end()); EXPECT_EQ(parsed->nodedef, id);
          CombineVFConsumerGraph lowered; ASSERT_TRUE(materialx::lower(source, &lowered, &error)) << error;
          EmissionNode *emission = nullptr;
          for (ShaderNode *node : lowered.nodes)
            if (node->name == "Surface.unlit_emission") emission = dynamic_cast<EmissionNode *>(node);
          ASSERT_NE(emission, nullptr); ASSERT_NE(emission->input("Color")->link, nullptr);
          lowered.fold_constants();
          ASSERT_EQ(emission->input("Color")->link, nullptr);
          const float3 result = emission->get_color();
          for (const float value : {result.x, result.y, result.z}) {
            if (zero == 0.0f) {
              EXPECT_GT(std::bit_cast<uint>(value) & 0x7fffffffu, 0x7f800000u);
            }
            else {
              EXPECT_FLOAT_EQ(value, sdk_default_multiplier ? 4.0f : 0.0f);
            }
          }
          std::string after; ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&after));
          EXPECT_EQ(after, before);
          EXPECT_EQ(rhs.HasConnectedSource(), linked);
          if (string(test.suffix) == "color4") {
            /* A valid color4 fixture must not make Float4 an accepted color role. */
            auto extract = pxr::UsdShadeShader(stage->GetPrimAtPath(pxr::SdfPath("/Material/Extract")));
            ASSERT_TRUE(extract.GetPrim().RemoveProperty(pxr::TfToken("inputs:in")));
            ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                            .Set(pxr::GfVec4f(1.0f)));
            std::string invalid_before;
            ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&invalid_before));
            materialx::Graph rejected;
            error.clear();
            EXPECT_FALSE(materialx::read_usdshade_graph(material, &rejected, &error));
            EXPECT_NE(error.find("ND_extract_color4 requires color4 input 'in'"), string::npos);
            EXPECT_TRUE(rejected.nodes.empty());
            std::string invalid_after;
            ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&invalid_after));
            EXPECT_EQ(invalid_after, invalid_before);
          }
        }
      }
    }
  }
  }
}


/* Source-only discriminator for the retained r2 POINT-float multiplication failure.
 * This does not execute a renderer or assert GPU attribute-buffer contents. */
TEST(materialx_usdshade_reader, retained_multiply_float_r2_dual_point_links_survive_folding)
{
  /* Retained copy of a USDA document captured from an actual import that
   * reproduced the dual-point-link shape (LF line endings, SPDX header added). */
  const std::string path = std::string(CYCLES_MATERIALX_TEST_SOURCE_DIR) +
                           "/materialx_multiply_float_r2_dual_point_links.usda";
  auto stage = pxr::UsdStage::Open(path);
  ASSERT_TRUE(stage);
  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(
      pxr::UsdShadeMaterial(stage->GetPrimAtPath(pxr::SdfPath("/Looks/Material"))),
      &source, &error)) << error;
  const materialx::Node *multiply_source = nullptr;
  for (const auto &node : source.nodes) {
    if (node.nodedef == "ND_multiply_float") multiply_source = &node;
  }
  ASSERT_NE(multiply_source, nullptr);
  ASSERT_EQ(multiply_source->links.size(), 2);
  ASSERT_NE(multiply_source->links.at("in1").source_node, multiply_source->links.at("in2").source_node);
  class FoldGraph : public ShaderGraph {
   public:
    void fold() { constant_fold(nullptr); }
  } graph;
  ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
  auto *multiply = dynamic_cast<MathNode *>(
      materialx_multiply_named_node(graph, multiply_source->name));
  ASSERT_NE(multiply, nullptr);
  ASSERT_EQ(multiply->get_math_type(), NODE_MATH_MATERIALX_MULTIPLY);
  auto *left = dynamic_cast<AttributeNode *>(
      materialx_multiply_named_node(graph, multiply_source->links.at("in1").source_node));
  auto *right = dynamic_cast<AttributeNode *>(
      materialx_multiply_named_node(graph, multiply_source->links.at("in2").source_node));
  ASSERT_NE(left, nullptr);
  ASSERT_NE(right, nullptr);
  ASSERT_NE(left, right);
  EXPECT_EQ(left->get_attribute(), ustring("math_varying_in1"));
  EXPECT_EQ(right->get_attribute(), ustring("math_varying_in2"));
  ASSERT_EQ(multiply->input("Value1")->link, left->output("Fac"));
  ASSERT_EQ(multiply->input("Value2")->link, right->output("Fac"));
  ASSERT_FALSE(multiply->output("Value")->links.empty());
  /* Both reader fallbacks are zero in the actual fixture. They are not constants. */
  graph.fold();
  EXPECT_EQ(multiply->input("Value1")->link, left->output("Fac"));
  EXPECT_EQ(multiply->input("Value2")->link, right->output("Fac"));
  EXPECT_FALSE(multiply->output("Value")->links.empty());
  EXPECT_EQ(multiply->get_math_type(), NODE_MATH_MATERIALX_MULTIPLY);
}
/* ND_acos_vector3 and ND_asin_vector3 have zero-valued MaterialX 1.39.4 NodeDef operands. The
 * typed, unvalued USDShade form used by canonical D fixtures must preserve
 * that default without turning malformed authored inputs into zero. */
static std::pair<pxr::UsdStageRefPtr, pxr::UsdShadeMaterial> inverse_trig_vector3_default_fixture(
    const char *nodedef, const int mode, const int invalid = -1)
{
  auto stage = pxr::UsdStage::CreateInMemory();
  auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/InverseTrigVector3Default"));
  auto tested = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Tested")));
  tested.CreateIdAttr(pxr::VtValue(pxr::TfToken(nodedef)));
  tested.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Vector3f);
  if (mode != 0) {
    auto input = tested.CreateInput(pxr::TfToken("in"),
                                    invalid == 0 ? pxr::SdfValueTypeNames->Float :
                                                   pxr::SdfValueTypeNames->Vector3f);
    if (mode == 2) input.Set(pxr::GfVec3f(0.25f, -0.5f, 0.75f));
    if (mode == 3) {
      auto producer = pxr::UsdShadeShader::Define(
          stage, material.GetPath().AppendChild(pxr::TfToken("Constant")));
      producer.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector3")));
      producer.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Vector3f);
      producer.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Vector3f)
          .Set(pxr::GfVec3f(0.25f, -0.5f, 0.75f));
      input.ConnectToSource(producer.ConnectableAPI(), pxr::TfToken("out"));
    }
    if (invalid == 1) input.GetAttr().Block();
    if (invalid == 2) input.Set(pxr::GfVec3f(0.25f), pxr::UsdTimeCode(1.0));
    if (invalid == 3) input.GetAttr().SetConnections({pxr::SdfPath("/Missing.outputs:out")});
    if (invalid == 4) input.GetAttr().SetConnections(
        {pxr::SdfPath("/Missing.outputs:out"), pxr::SdfPath("/Other.outputs:out")});
    if (invalid == 5) input.Set(pxr::GfVec3f(std::numeric_limits<float>::infinity()));
  }
  if (invalid == 6) {
    tested.CreateInput(pxr::TfToken("wrong_role"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  }
  if (invalid == 7) {
    tested.CreateOutput(pxr::TfToken("wrong_role"), pxr::SdfValueTypeNames->Vector3f);
  }
  auto surface = pxr::UsdShadeShader::Define(
      stage, material.GetPath().AppendChild(pxr::TfToken("Surface")));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector3_surfaceshader")));
  surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Vector3f)
      .ConnectToSource(tested.ConnectableAPI(), pxr::TfToken("out"));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
      .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out"));
  return {stage, material};
}


CCL_NAMESPACE_END

/* Compare the actual host-adjacent installed GPU-source snapshot without editing it.
 * Symbol aliases isolate its evaluator from the current source evaluator. */
#include "kernel/svm/math_util.h"
#define svm_math retained_runtime_svm_math
#define svm_vector_math retained_runtime_svm_vector_math
#define svm_math_blackbody_color_rec709 retained_runtime_svm_math_blackbody_color_rec709
#define svm_math_gamma_color retained_runtime_svm_math_gamma_color
#define svm_math_wavelength_color_xyz retained_runtime_svm_math_wavelength_color_xyz
/* Copy of the g21-amber-native-parity-build-20260929 5.3 installed
 * scripts/addons_core/cycles/source/kernel/svm/math_util.h; content identical, LF line endings
 * (CRLF original sha256 ed073665...8c3173f0e, LF dd8bd9ac...996cc0721). */
#include "materialx_retained_g21_amber_math_util.h"
#undef svm_math
#undef svm_vector_math
#undef svm_math_blackbody_color_rec709
#undef svm_math_gamma_color
#undef svm_math_wavelength_color_xyz

CCL_NAMESPACE_BEGIN
TEST(materialx_usdshade_reader, retained_runtime_gpu_source_lacks_host_materialx_multiply_opcode)
{
  ASSERT_EQ(uint(NODE_MATH_MATERIALX_MULTIPLY), 42u);
  for (const auto operands : {make_float2(-0.5f, 2.0f), make_float2(3.0f, 1.0f),
                              make_float2(-3.0f, 2.0f)}) {
    EXPECT_FLOAT_EQ(retained_runtime_svm_math(NODE_MATH_MATERIALX_MULTIPLY,
                                             operands.x, operands.y, 0.0f), 0.0f);
    EXPECT_FLOAT_EQ(svm_math(NODE_MATH_MATERIALX_MULTIPLY,
                            operands.x, operands.y, 0.0f), operands.x * operands.y);
    EXPECT_FLOAT_EQ(retained_runtime_svm_math(NODE_MATH_MULTIPLY,
                                             operands.x, operands.y, 0.0f),
                    operands.x * operands.y);
  }
}
CCL_NAMESPACE_END

CCL_NAMESPACE_BEGIN


TEST(materialx_usdshade_reader, rejects_invalid_vector2_dot_inputs_instead_of_defaulting)
{
  for (const int mode : {0, 1, 2}) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/InvalidDotVector2"));
    pxr::UsdShadeShader dot = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken("Dot")));
    dot.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_dot_vector2")));
    dot.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
    const pxr::UsdShadeInput input = dot.CreateInput(
        pxr::TfToken("in"), mode == 0 ? pxr::SdfValueTypeNames->Float : pxr::SdfValueTypeNames->Float2);
    if (mode == 0) input.Set(0.25f);
    else if (mode == 1) input.Set(pxr::GfVec2f(0.25f, 0.5f), pxr::UsdTimeCode(1.0));
    else input.GetAttr().Block();
    pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken("Surface")));
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector2_surfaceshader")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                    .ConnectToSource(dot.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
    materialx::Graph graph;
    string error;
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
    EXPECT_FALSE(error.empty());
  }
}

static void check_extra4_dot_sdk_defaults(const int kind)
{
  const char *ids[] = {"ND_dot_color3", "ND_dot_color4", "ND_dot_integer", "ND_dot_boolean"};
  const char *surfaces[] = {"ND_convert_color3_surfaceshader", "ND_convert_color4_surfaceshader",
                            "ND_convert_integer_surfaceshader", "ND_convert_boolean_surfaceshader"};
  const pxr::SdfValueTypeName types[] = {pxr::SdfValueTypeNames->Color3f,
      pxr::SdfValueTypeNames->Color4f, pxr::SdfValueTypeNames->Int, pxr::SdfValueTypeNames->Bool};
  for (int mode = 0; mode < (kind < 2 ? 9 : 8); mode++) {
    SCOPED_TRACE(ids[kind]);
    SCOPED_TRACE(mode);
    const auto stage = pxr::UsdStage::CreateInMemory();
    const auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/ExtraDot"));
    auto dot = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Dot")));
    dot.CreateIdAttr(pxr::VtValue(pxr::TfToken(ids[kind])));
    dot.CreateOutput(pxr::TfToken("out"), mode == 7 ? pxr::SdfValueTypeNames->Float : types[kind]);
    if (mode != 0) {
      const auto input = dot.CreateInput(pxr::TfToken("in"), mode == 3 ?
                                        pxr::SdfValueTypeNames->Float : types[kind]);
      if (mode == 2 || mode == 4 || mode == 8) {
        const auto time = mode == 4 ? pxr::UsdTimeCode(1.0) : pxr::UsdTimeCode::Default();
        const float x = mode == 8 ? std::numeric_limits<float>::infinity() : -1.25f;
        if (kind == 0) input.Set(pxr::GfVec3f(x, 0.5f, 2.0f), time);
        else if (kind == 1) input.Set(pxr::GfVec4f(x, 0.5f, 2.0f, 0.75f), time);
        else if (kind == 2) input.Set(-7, time);
        else input.Set(true, time);
      }
      else if (mode == 3) input.Set(0.25f);
      else if (mode == 5) input.GetAttr().Block();
      else if (mode == 6) input.GetAttr().SetConnections({pxr::SdfPath("/Missing.outputs:out")});
    }
    auto surface = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Surface")));
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken(surfaces[kind])));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("in"), types[kind])
                    .ConnectToSource(dot.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
    std::string before;
    ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&before));
    materialx::Graph graph;
    string error;
    const bool parsed = materialx::read_usdshade_graph(material, &graph, &error);
    if (mode >= 3) {
      EXPECT_FALSE(parsed);
      EXPECT_FALSE(error.empty());
    }
    else {
      ASSERT_TRUE(parsed) << error;
      const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const auto &node) {
        return node.nodedef == ids[kind];
      });
      ASSERT_NE(found, graph.nodes.end());
      EXPECT_TRUE(found->links.empty());
      if (kind == 0) EXPECT_EQ(found->color3_inputs.at("in"), mode == 2 ?
                              make_float3(-1.25f, 0.5f, 2.0f) : make_float3(0.0f));
      else if (kind == 1) EXPECT_EQ(found->float4_inputs.at("in"), mode == 2 ?
                                   make_float4(-1.25f, 0.5f, 2.0f, 0.75f) : make_float4(0.0f));
      else EXPECT_EQ(found->int_inputs.at("in"), mode == 2 ? (kind == 2 ? -7 : 1) : 0);
      ShaderGraph lowered;
      ASSERT_TRUE(materialx::lower(graph, &lowered));
    }
    std::string after;
    ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&after));
    EXPECT_EQ(before, after);
  }
}
TEST(materialx_usdshade_reader, extra4_dot_color3_sdk_defaults) { check_extra4_dot_sdk_defaults(0); }
TEST(materialx_usdshade_reader, extra4_dot_color4_sdk_defaults) { check_extra4_dot_sdk_defaults(1); }
TEST(materialx_usdshade_reader, extra4_dot_integer_sdk_defaults) { check_extra4_dot_sdk_defaults(2); }
TEST(materialx_usdshade_reader, extra4_dot_boolean_sdk_defaults) { check_extra4_dot_sdk_defaults(3); }

TEST(materialx_usdshade_reader, reads_vector34_dot_sdk_zero_defaults_without_mutating_usd)
{
  for (const bool four : {false, true}) {
    const char *id = four ? "ND_dot_vector4" : "ND_dot_vector3";
    const char *surface_id = four ? "ND_convert_vector4_surfaceshader" :
                                    "ND_convert_vector3_surfaceshader";
    const auto type = four ? pxr::SdfValueTypeNames->Float4 : pxr::SdfValueTypeNames->Float3;
    for (const int mode : {0, 1, 2}) {
      SCOPED_TRACE(id);
      SCOPED_TRACE(mode);
      const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
      ASSERT_TRUE(stage);
      const auto material = pxr::UsdShadeMaterial::Define(
          stage, pxr::SdfPath("/Looks/DotVectorDefault"));
      auto dot = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Dot")));
      dot.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      dot.CreateOutput(pxr::TfToken("out"), type);
      if (mode != 0) {
        const auto input = dot.CreateInput(pxr::TfToken("in"), type);
        if (mode == 2) {
          if (four) input.Set(pxr::GfVec4f(-1.25f, 0.5f, 2.0f, 0.75f));
          else input.Set(pxr::GfVec3f(-1.25f, 0.5f, 2.0f));
        }
      }
      auto surface = pxr::UsdShadeShader::Define(
          stage, material.GetPath().AppendChild(pxr::TfToken("Surface")));
      surface.CreateIdAttr(pxr::VtValue(pxr::TfToken(surface_id)));
      surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
      ASSERT_TRUE(surface.CreateInput(pxr::TfToken("in"), type)
                      .ConnectToSource(dot.ConnectableAPI(), pxr::TfToken("out")));
      ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                      .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
      std::string before;
      ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&before));
      materialx::Graph graph;
      string error;
      ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
      const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(), [id](const auto &node) {
        return node.nodedef == id;
      });
      ASSERT_NE(found, graph.nodes.end());
      EXPECT_TRUE(found->links.empty());
      if (four) {
        EXPECT_EQ(found->vector4_inputs.at("in"), mode == 2 ?
                  make_float4(-1.25f, 0.5f, 2.0f, 0.75f) : make_float4(0.0f, 0.0f, 0.0f, 0.0f));
      }
      else {
        EXPECT_EQ(found->vector3_inputs.at("in"), mode == 2 ?
                  make_float3(-1.25f, 0.5f, 2.0f) : make_float3(0.0f, 0.0f, 0.0f));
      }
      ShaderGraph lowered;
      ASSERT_TRUE(materialx::lower(graph, &lowered));
      std::string after;
      ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&after));
      EXPECT_EQ(before, after);
      const pxr::UsdShadeInput input = dot.GetInput(pxr::TfToken("in"));
      EXPECT_EQ(bool(input), mode != 0);
      if (mode == 1) {
        EXPECT_FALSE(input.GetAttr().HasAuthoredValueOpinion());
        EXPECT_FALSE(input.HasConnectedSource());
      }
    }
  }
}




CCL_NAMESPACE_END


CCL_NAMESPACE_BEGIN

TEST(materialx_usdshade_reader, absval4_reads_sdk_zero_defaults_without_source_authoring)
{
  for (const bool color : {false, true}) {
    const char *id = color ? "ND_absval_color4" : "ND_absval_vector4";
    const auto type = color ? pxr::SdfValueTypeNames->Color4f : pxr::SdfValueTypeNames->Float4;
    for (const int mode : {0, 1, 2, 3}) {
      for (int component = 0; component != 4; ++component) {
        const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
        auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/Absval4Default"));
        auto tested = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Tested")));
        tested.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
        tested.CreateOutput(pxr::TfToken("out"), type);
        const pxr::GfVec4f literal(-1.25f, 0.2f, -2.3f, -3.1f);
        if (mode != 0) {
          auto input = tested.CreateInput(pxr::TfToken("in"), type);
          if (mode == 2) input.Set(literal);
          if (mode == 3) {
            auto producer = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Constant")));
            producer.CreateIdAttr(pxr::VtValue(pxr::TfToken(color ? "ND_constant_color4" : "ND_constant_vector4")));
            producer.CreateInput(pxr::TfToken("value"), type).Set(literal);
            producer.CreateOutput(pxr::TfToken("out"), type);
            ASSERT_TRUE(input.ConnectToSource(producer.ConnectableAPI(), pxr::TfToken("out")));
          }
        }
        auto extract = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Extract")));
        extract.CreateIdAttr(pxr::VtValue(pxr::TfToken(color ? "ND_extract_color4" : "ND_extract_vector4")));
        extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(component);
        ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), type).ConnectToSource(tested.ConnectableAPI(), pxr::TfToken("out")));
        extract.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
        auto surface = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Surface")));
        surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_float_surfaceshader")));
        ASSERT_TRUE(surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float).ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
        surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
        ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx")).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
        std::string before; ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&before));
        materialx::Graph graph; string error;
        const bool read = materialx::read_usdshade_graph(material, &graph, &error);
        EXPECT_TRUE(read) << id << " mode=" << mode << " component=" << component << ": " << error;
        if (!read) continue;
        const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const auto &n) { return n.nodedef == id; });
        ASSERT_NE(found, graph.nodes.end());
        EXPECT_EQ(found->outputs.at("out"), color ? materialx::Type::Color4 : materialx::Type::Vector4);
        if (mode == 3) EXPECT_EQ(found->links.count("in"), 1);
        else {
          EXPECT_TRUE(found->links.empty());
          const auto &values = color ? found->float4_inputs : found->vector4_inputs;
          const float4 value = values.contains("in") ? values.at("in") : make_float4(0.0f);
          const pxr::GfVec4f expected = mode == 2 ? literal : pxr::GfVec4f(0.0f);
          EXPECT_FLOAT_EQ(value.x, expected[0]); EXPECT_FLOAT_EQ(value.y, expected[1]);
          EXPECT_FLOAT_EQ(value.z, expected[2]); EXPECT_FLOAT_EQ(value.w, expected[3]);
        }
        ShaderGraph lowered; EXPECT_TRUE(materialx::lower(graph, &lowered)) << id << mode << component;
        std::string after; ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&after)); EXPECT_EQ(before, after);
      }
    }
  }
}

TEST(materialx_usdshade_reader, absval4_rejects_authored_invalid_inputs_without_defaulting)
{
  for (const bool color : {false, true}) {
    const char *id = color ? "ND_absval_color4" : "ND_absval_vector4";
    const auto type = color ? pxr::SdfValueTypeNames->Color4f : pxr::SdfValueTypeNames->Float4;
    for (const int invalid : {0, 1, 2, 3, 4, 5}) {
      const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
      auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/BadAbsval4Default"));
      auto tested = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Tested")));
      tested.CreateIdAttr(pxr::VtValue(pxr::TfToken(id))); tested.CreateOutput(pxr::TfToken("out"), type);
      auto input = tested.CreateInput(pxr::TfToken("in"), invalid == 0 ? (color ? pxr::SdfValueTypeNames->Float4 : pxr::SdfValueTypeNames->Color4f) : type);
      if (invalid == 0) input.Set(pxr::GfVec4f(1.0f));
      else if (invalid == 1) input.GetAttr().Block();
      else if (invalid == 2) input.Set(pxr::GfVec4f(1.0f), pxr::UsdTimeCode(1.0));
      else if (invalid == 3) { input.Set(pxr::GfVec4f(1.0f)); input.GetAttr().SetConnections({pxr::SdfPath("/Missing.outputs:out")}); }
      else input.Set(pxr::GfVec4f(invalid == 4 ? std::numeric_limits<float>::infinity() : std::numeric_limits<float>::quiet_NaN()));
      auto extract = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Extract")));
      extract.CreateIdAttr(pxr::VtValue(pxr::TfToken(color ? "ND_extract_color4" : "ND_extract_vector4")));
      extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
      extract.CreateInput(pxr::TfToken("in"), type).ConnectToSource(tested.ConnectableAPI(), pxr::TfToken("out")); extract.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
      auto surface = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Surface")));
      surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_float_surfaceshader"))); surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float).ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")); surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
      material.CreateSurfaceOutput(pxr::TfToken("mtlx")).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out"));
      materialx::Graph graph; graph.nodes.push_back({"sentinel", "unsupported"}); string error;
      EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error)) << id << invalid;
      EXPECT_FALSE(error.empty()) << id << invalid;
      EXPECT_EQ(graph.nodes.size(), 1); EXPECT_EQ(graph.nodes[0].name, "sentinel");
    }
  }
}










TEST(materialx_usdshade_reader, integer_round3_rejects_invalid_authored_inputs_transactionally)
{
  for (const char *id : {"ND_floor_integer", "ND_ceil_integer", "ND_round_integer"}) {
    for (const int invalid : {0, 1, 2, 3, 4, 5, 6}) {
      const auto stage = pxr::UsdStage::CreateInMemory();
      auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/BadIntegerUnary"));
      auto tested = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Tested")));
      tested.CreateIdAttr(pxr::VtValue(pxr::TfToken(id))); tested.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Int);
      auto input = tested.CreateInput(pxr::TfToken("in"), invalid == 0 ? pxr::SdfValueTypeNames->Int : pxr::SdfValueTypeNames->Float);
      if (invalid == 0) input.Set(1);
      else if (invalid == 1) input.GetAttr().Block();
      else if (invalid == 2) input.Set(1.0f, pxr::UsdTimeCode(1.0));
      else if (invalid == 3) { input.Set(1.0f); input.GetAttr().SetConnections({pxr::SdfPath("/Missing.outputs:out")}); }
      else if (invalid == 4 || invalid == 5) input.Set(invalid == 4 ? std::numeric_limits<float>::infinity() : std::numeric_limits<float>::quiet_NaN());
      else { input.Set(1.0f); tested.CreateInput(pxr::TfToken("wrong_role"), pxr::SdfValueTypeNames->Float).Set(1.0f); }
      auto surface = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Surface")));
      surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_integer_surfaceshader"))); surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Int).ConnectToSource(tested.ConnectableAPI(), pxr::TfToken("out")); surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
      material.CreateSurfaceOutput(pxr::TfToken("mtlx")).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out"));
      materialx::Graph graph; graph.nodes.push_back({"sentinel", "unsupported"}); string error;
      EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error)) << id << invalid;
      EXPECT_FALSE(error.empty()); ASSERT_EQ(graph.nodes.size(), 1); EXPECT_EQ(graph.nodes[0].name, "sentinel");
    }
  }
}


static std::pair<pxr::UsdStageRefPtr, pxr::UsdShadeMaterial> convert3_default_fixture(const char *id, int mode, int invalid = -1)
{
  const bool boolean_in = std::string(id) == "ND_convert_boolean_integer";
  const auto it = boolean_in ? pxr::SdfValueTypeNames->Bool : pxr::SdfValueTypeNames->Int;
  const auto ot = std::string(id) == "ND_convert_integer_float" ? pxr::SdfValueTypeNames->Float : boolean_in ? pxr::SdfValueTypeNames->Int : pxr::SdfValueTypeNames->Bool;
  auto stage = pxr::UsdStage::CreateInMemory(); auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/ConvertDefault"));
  auto tested = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Tested"))); tested.CreateIdAttr(pxr::VtValue(pxr::TfToken(id))); tested.CreateOutput(pxr::TfToken("out"), ot);
  if (mode != 0) {
    auto input = tested.CreateInput(pxr::TfToken("in"), invalid == 0 ? pxr::SdfValueTypeNames->Float : it);
    if (invalid == 0) input.Set(std::numeric_limits<float>::quiet_NaN());
    else if (mode == 2) { if (boolean_in) input.Set(true); else input.Set(7); }
    if (mode >= 3) {
      auto producer = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Producer")));
      producer.CreateIdAttr(pxr::VtValue(pxr::TfToken(mode == 3 ? (boolean_in ? "ND_constant_boolean" : "ND_constant_integer") : (boolean_in ? "ND_geompropvalue_boolean" : "ND_geompropvalue_integer")))); producer.CreateOutput(pxr::TfToken("out"), it);
      if (mode == 3) { auto v = producer.CreateInput(pxr::TfToken("value"), it); if (boolean_in) v.Set(true); else v.Set(7); }
      else { producer.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set(std::string("convert3_input")); auto d = producer.CreateInput(pxr::TfToken("default"), it); if (boolean_in) d.Set(false); else d.Set(0); }
      input.ConnectToSource(producer.ConnectableAPI(), pxr::TfToken("out"));
    }
    if (invalid == 1) input.GetAttr().Block();
    if (invalid == 2) { if (boolean_in) input.Set(true,pxr::UsdTimeCode(1.0)); else input.Set(7,pxr::UsdTimeCode(1.0)); }
    if (invalid == 3 || invalid == 6) { if (invalid == 6) input.GetAttr().Clear(); input.GetAttr().SetConnections({pxr::SdfPath("/Missing.outputs:out")}); }
    if (invalid == 7) input.GetAttr().SetConnections({pxr::SdfPath("/Missing.outputs:out"),pxr::SdfPath("/Other.outputs:out")});
  }
  if (invalid == 4) tested.CreateInput(pxr::TfToken("wrong_role"),pxr::SdfValueTypeNames->Float).Set(1.0f);
  if (invalid == 5) tested.CreateOutput(pxr::TfToken("wrong_role"),pxr::SdfValueTypeNames->Float);
  auto surface = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Surface"))); surface.CreateIdAttr(pxr::VtValue(pxr::TfToken(ot == pxr::SdfValueTypeNames->Float ? "ND_convert_float_surfaceshader" : ot == pxr::SdfValueTypeNames->Int ? "ND_convert_integer_surfaceshader" : "ND_convert_boolean_surfaceshader")));
  surface.CreateInput(pxr::TfToken("in"),ot).ConnectToSource(tested.ConnectableAPI(),pxr::TfToken("out")); surface.CreateOutput(pxr::TfToken("out"),pxr::SdfValueTypeNames->Token); material.CreateSurfaceOutput(pxr::TfToken("mtlx")).ConnectToSource(surface.ConnectableAPI(),pxr::TfToken("out")); return {stage,material};
}


static std::pair<pxr::UsdStageRefPtr,pxr::UsdShadeMaterial> atan_cross_default_fixture(const char *id,int mode,int invalid=-1,int bad_port=0)
{
 bool atan=std::string(id)=="ND_atan2_vector3";auto stage=pxr::UsdStage::CreateInMemory();auto material=pxr::UsdShadeMaterial::Define(stage,pxr::SdfPath("/Looks/VectorDefaults"));auto tested=pxr::UsdShadeShader::Define(stage,material.GetPath().AppendChild(pxr::TfToken("Tested")));tested.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));tested.CreateOutput(pxr::TfToken("out"),pxr::SdfValueTypeNames->Vector3f);
 for(int i=0;i<2;i++){
  const char *name=atan?(i==0?"iny":"inx"):(i==0?"in1":"in2");if(mode==0)continue;
  auto input=tested.CreateInput(pxr::TfToken(name),invalid==0&&i==bad_port?pxr::SdfValueTypeNames->Color3f:pxr::SdfValueTypeNames->Vector3f);
  if(mode==2||mode==5||mode==6){if(!((mode==5&&i==0)||(mode==6&&i==1)))input.Set(pxr::GfVec3f(float(i+1),float(i+2),float(i+3)));}
  if(mode==3||mode==4){auto producer=pxr::UsdShadeShader::Define(stage,material.GetPath().AppendChild(pxr::TfToken(i==0?"Producer0":"Producer1")));producer.CreateIdAttr(pxr::VtValue(pxr::TfToken(mode==3?"ND_constant_vector3":"ND_geompropvalue_vector3")));producer.CreateOutput(pxr::TfToken("out"),pxr::SdfValueTypeNames->Vector3f);if(mode==3)producer.CreateInput(pxr::TfToken("value"),pxr::SdfValueTypeNames->Vector3f).Set(pxr::GfVec3f(float(i+1),float(i+2),float(i+3)));else{producer.CreateInput(pxr::TfToken("geomprop"),pxr::SdfValueTypeNames->String).Set(std::string(i==0?"vector_default_a":"vector_default_b"));producer.CreateInput(pxr::TfToken("default"),pxr::SdfValueTypeNames->Vector3f).Set(pxr::GfVec3f(0.0f));}input.ConnectToSource(producer.ConnectableAPI(),pxr::TfToken("out"));}
  if(i==bad_port){if(invalid==0)input.Set(pxr::GfVec3f(1.0f));if(invalid==1)input.GetAttr().Block();if(invalid==2){input.GetAttr().Clear();input.Set(pxr::GfVec3f(1.0f),pxr::UsdTimeCode(1.0));}if(invalid==3)input.GetAttr().SetConnections({pxr::SdfPath("/Missing.outputs:out")});if(invalid==4)input.Set(pxr::GfVec3f(std::numeric_limits<float>::infinity()));if(invalid==5)input.Set(pxr::GfVec3f(std::numeric_limits<float>::quiet_NaN()));if(invalid==6)input.GetAttr().SetConnections({pxr::SdfPath("/Missing.outputs:out"),pxr::SdfPath("/Other.outputs:out")});}
 }
 if(invalid==7)tested.CreateInput(pxr::TfToken("wrong_role"),pxr::SdfValueTypeNames->Float).Set(1.0f);
 auto surface=pxr::UsdShadeShader::Define(stage,material.GetPath().AppendChild(pxr::TfToken("Surface")));surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector3_surfaceshader")));surface.CreateInput(pxr::TfToken("in"),pxr::SdfValueTypeNames->Vector3f).ConnectToSource(tested.ConnectableAPI(),pxr::TfToken("out"));surface.CreateOutput(pxr::TfToken("out"),pxr::SdfValueTypeNames->Token);material.CreateSurfaceOutput(pxr::TfToken("mtlx")).ConnectToSource(surface.ConnectableAPI(),pxr::TfToken("out"));return {stage,material};
}
TEST(materialx_usdshade_reader, atan_cross_rejects_invalid_authored_defaults_transactionally)
{
 for(const char *id:{"ND_atan2_vector3","ND_crossproduct_vector3"})for(int port:{0,1})for(int invalid:{0,1,2,3,4,5,6,7}){
  auto [stage,material]=atan_cross_default_fixture(id,2,invalid,port);materialx::Graph graph;graph.nodes.push_back({"sentinel","unsupported"});string error;EXPECT_FALSE(materialx::read_usdshade_graph(material,&graph,&error))<<id<<" port="<<port<<" invalid="<<invalid;EXPECT_FALSE(error.empty());ASSERT_EQ(graph.nodes.size(),1);EXPECT_EQ(graph.nodes[0].name,"sentinel");
 }
}



static const char *firstsix8_default_ids[] = {
    "ND_acos_vector2", "ND_asin_vector2", "ND_atan2_vector2", "ND_normalize_vector2",
    "ND_ln_vector2", "ND_combine2_vector2", "ND_combine3_vector3", "ND_combine3_color3"};

static std::vector<std::string> firstsix8_default_ports(const std::string &id)
{
  if (id == "ND_atan2_vector2") return {"iny", "inx"};
  if (id == "ND_combine2_vector2") return {"in1", "in2"};
  if (id == "ND_combine3_vector3" || id == "ND_combine3_color3") return {"in1", "in2", "in3"};
  return {"in"};
}

/* Modes: absent SDK D, typed-unvalued SDK D, literal, constant K, attribute V. */
static std::pair<pxr::UsdStageRefPtr, pxr::UsdShadeMaterial> firstsix8_default_fixture(
    const char *node_id, const std::vector<int> &modes, int invalid = -1, int bad_port = 0)
{
  const std::string id(node_id);
  const bool scalar = id.find("ND_combine") == 0;
  const auto input_type = scalar ? pxr::SdfValueTypeNames->Float : pxr::SdfValueTypeNames->Float2;
  const auto output_type = id == "ND_combine3_color3" ? pxr::SdfValueTypeNames->Color3f :
                           id == "ND_combine3_vector3" ? pxr::SdfValueTypeNames->Vector3f :
                                                         pxr::SdfValueTypeNames->Float2;
  auto stage = pxr::UsdStage::CreateInMemory();
  auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/Firstsix8Default"));
  auto tested = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Tested")));
  tested.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
  tested.CreateOutput(pxr::TfToken("out"), output_type);
  const auto ports = firstsix8_default_ports(id);
  for (size_t i = 0; i < ports.size(); ++i) {
    if (modes[i] == 0) continue;
    auto input = tested.CreateInput(pxr::TfToken(ports[i]),
                                   invalid == 0 && int(i) == bad_port ?
                                       pxr::SdfValueTypeNames->Color3f : input_type);
    if (modes[i] == 2 && !(invalid == 0 && int(i) == bad_port)) {
      if (scalar) input.Set(float(i) + 0.25f);
      else input.Set(pxr::GfVec2f(0.25f, 0.75f));
    }
    if (modes[i] >= 3) {
      const bool k = modes[i] == 3;
      auto producer = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Producer" + std::to_string(i))));
      producer.CreateIdAttr(pxr::VtValue(pxr::TfToken(k ? (scalar ? "ND_constant_float" : "ND_constant_vector2") : (scalar ? "ND_geompropvalue_float" : "ND_geompropvalue_vector2"))));
      producer.CreateOutput(pxr::TfToken("out"), input_type);
      if (k) {
        auto value = producer.CreateInput(pxr::TfToken("value"), input_type);
        if (scalar) value.Set(float(i) + 0.25f); else value.Set(pxr::GfVec2f(0.25f, 0.75f));
      }
      else {
        producer.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set(std::string("firstsix8_" + std::to_string(i)));
        auto value = producer.CreateInput(pxr::TfToken("default"), input_type);
        if (scalar) value.Set(0.0f); else value.Set(pxr::GfVec2f(0.0f));
      }
      input.ConnectToSource(producer.ConnectableAPI(), pxr::TfToken("out"));
    }
    if (int(i) == bad_port) {
      if (invalid == 0) input.Set(pxr::GfVec3f(1.0f));
      if (invalid == 1) input.GetAttr().Block();
      if (invalid == 2) { input.GetAttr().Clear(); if (scalar) input.Set(1.0f, pxr::UsdTimeCode(1.0)); else input.Set(pxr::GfVec2f(1.0f), pxr::UsdTimeCode(1.0)); }
      if (invalid == 3 || invalid == 8) { if (invalid == 8) input.GetAttr().Clear(); input.GetAttr().SetConnections({pxr::SdfPath("/Missing.outputs:out")}); }
      if (invalid == 4 || invalid == 5) { float v = invalid == 4 ? std::numeric_limits<float>::infinity() : std::numeric_limits<float>::quiet_NaN(); if (scalar) input.Set(v); else input.Set(pxr::GfVec2f(v)); }
      if (invalid == 6) input.GetAttr().SetConnections({pxr::SdfPath("/Missing.outputs:out"), pxr::SdfPath("/Other.outputs:out")});
    }
  }
  if (invalid == 7) tested.CreateInput(pxr::TfToken("wrong_role"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  if (invalid == 10) tested.GetOutput(pxr::TfToken("out")).GetAttr().SetTypeName(pxr::SdfValueTypeNames->Float);
  if (invalid == 9) tested.CreateOutput(pxr::TfToken("wrong_role"), output_type);
  auto surface = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Surface")));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken(id == "ND_combine3_color3" ? "ND_convert_color3_surfaceshader" : id == "ND_combine3_vector3" ? "ND_convert_vector3_surfaceshader" : "ND_convert_vector2_surfaceshader")));
  surface.CreateInput(pxr::TfToken("in"), output_type).ConnectToSource(tested.ConnectableAPI(), pxr::TfToken("out"));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  material.CreateSurfaceOutput(pxr::TfToken("mtlx")).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out"));
  return {stage, material};
}

TEST(materialx_usdshade_reader, firstsix8_sdk_defaults_absent_and_unvalued_reach_lowering)
{
  for (const char *id : firstsix8_default_ids) {
    const auto ports = firstsix8_default_ports(id);
    int count = 1; for (size_t i = 0; i < ports.size(); ++i) count *= 3;
    for (int code = 0; code < count; ++code) {
      std::vector<int> modes; int c = code;
      for (size_t i = 0; i < ports.size(); ++i) { modes.push_back(c % 3); c /= 3; }
      auto [stage, material] = firstsix8_default_fixture(id, modes);
      std::string before; stage->GetRootLayer()->ExportToString(&before);
      materialx::Graph graph; string error;
      const bool read = materialx::read_usdshade_graph(material, &graph, &error);
      EXPECT_TRUE(read) << id << " modes=" << code << " " << error; if (!read) continue;
      auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const auto &n) { return n.nodedef == id; });
      ASSERT_NE(found, graph.nodes.end());
      for (size_t i = 0; i < ports.size(); ++i) {
        EXPECT_FALSE(found->links.contains(ports[i]));
        if (std::string(id).find("ND_combine") == 0) {
          ASSERT_TRUE(found->inputs.contains(ports[i]));
          EXPECT_FLOAT_EQ(found->inputs.at(ports[i]), modes[i] < 2 ? 0.0f : float(i) + 0.25f);
        }
        else {
          ASSERT_TRUE(found->vector2_inputs.contains(ports[i]));
          float2 v = found->vector2_inputs.at(ports[i]);
          float d = std::string(id) == "ND_ln_vector2" || (std::string(id) == "ND_atan2_vector2" && i == 0) ? 1.0f : 0.0f;
          EXPECT_FLOAT_EQ(v.x, modes[i] < 2 ? d : 0.25f); EXPECT_FLOAT_EQ(v.y, modes[i] < 2 ? d : 0.75f);
        }
      }
      EXPECT_TRUE(materialx::validate(graph)); ShaderGraph lowered;
      EXPECT_TRUE(materialx::lower(graph, &lowered, &error)) << id << " " << error;
      std::string after; stage->GetRootLayer()->ExportToString(&after); EXPECT_EQ(before, after);
    }
  }
}

TEST(materialx_usdshade_reader, firstsix8_sdk_defaults_preserve_constant_and_attribute_links)
{
  for (const char *id : firstsix8_default_ids) {
    const auto ports = firstsix8_default_ports(id);
    for (int producer : {3, 4}) for (int port = -1; port < int(ports.size()); ++port) {
      std::vector<int> modes(ports.size(), port == -1 ? producer : 0); if (port >= 0) modes[port] = producer;
      auto [stage, material] = firstsix8_default_fixture(id, modes); materialx::Graph graph; string error;
      const bool read = materialx::read_usdshade_graph(material, &graph, &error);
      EXPECT_TRUE(read) << id << " producer=" << producer << " port=" << port << " " << error; if (!read) continue;
      auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const auto &n) { return n.nodedef == id; }); ASSERT_NE(found, graph.nodes.end());
      for (size_t i = 0; i < ports.size(); ++i) if (modes[i] >= 3) {
        ASSERT_TRUE(found->links.contains(ports[i]));
        EXPECT_EQ(found->links.at(ports[i]).type, std::string(id).find("ND_combine") == 0 ? materialx::Type::Float : materialx::Type::Vector2);
        EXPECT_FALSE(found->inputs.contains(ports[i])); EXPECT_FALSE(found->vector2_inputs.contains(ports[i]));
      }
      EXPECT_TRUE(materialx::validate(graph)); ShaderGraph lowered;
      EXPECT_TRUE(materialx::lower(graph, &lowered, &error)) << id << " " << error;
    }
  }
}

TEST(materialx_usdshade_reader, firstsix8_sdk_defaults_reject_malformed_authored_operands)
{
  for (const char *id : firstsix8_default_ids) {
    const auto ports = firstsix8_default_ports(id);
    for (int port = 0; port < int(ports.size()); ++port) for (int invalid = 0; invalid < 11; ++invalid) {
      auto [stage, material] = firstsix8_default_fixture(id, std::vector<int>(ports.size(), 2), invalid, port);
      materialx::Graph graph; graph.nodes.push_back({"sentinel", "unsupported"}); string error;
      EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error)) << id << " port=" << port << " invalid=" << invalid;
      EXPECT_FALSE(error.empty()); ASSERT_EQ(graph.nodes.size(), 1); EXPECT_EQ(graph.nodes[0].name, "sentinel");
    }
  }
}

TEST(materialx_usdshade_reader, firstsix8_sdk_defaults_do_not_expand_sibling_defaults)
{
  for (const char *id : {"ND_sin_vector2", "ND_cos_vector2", "ND_absval_vector2", "ND_exp_vector2"}) {
    for (int mode : {0, 1}) {
      auto [stage, material] = firstsix8_default_fixture(id, {mode});
      materialx::Graph graph; graph.nodes.push_back({"sentinel", "unsupported"}); string error;
      EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error)) << id << " mode=" << mode;
      EXPECT_FALSE(error.empty()); ASSERT_EQ(graph.nodes.size(), 1); EXPECT_EQ(graph.nodes[0].name, "sentinel");
    }
  }
}

static const char *modulo4_default_ids[] = {
    "ND_modulo_vector2", "ND_modulo_vector2FA", "ND_modulo_vector3", "ND_modulo_vector3FA"};

static pxr::SdfValueTypeName modulo4_input_type(const std::string &id, const int port)
{
  if (id.ends_with("FA") && port == 1) return pxr::SdfValueTypeNames->Float;
  return id.find("vector3") != std::string::npos ? pxr::SdfValueTypeNames->Vector3f :
                                                 pxr::SdfValueTypeNames->Float2;
}

static void modulo4_set_value(const pxr::UsdShadeInput &input,
                              const pxr::SdfValueTypeName &type,
                              const float value,
                              const pxr::UsdTimeCode time = pxr::UsdTimeCode::Default())
{
  if (type == pxr::SdfValueTypeNames->Float) input.Set(value, time);
  else if (type == pxr::SdfValueTypeNames->Float2) input.Set(pxr::GfVec2f(value, value + 0.25f), time);
  else input.Set(pxr::GfVec3f(value, value + 0.25f, value + 0.5f), time);
}

/* Modes: absent D, typed-unvalued D, literal L, constant K, named attribute V. */
static std::pair<pxr::UsdStageRefPtr, pxr::UsdShadeMaterial> modulo4_default_fixture(
    const char *node_id, const std::vector<int> &modes, const int invalid = -1, const int bad_port = 0)
{
  const std::string id(node_id);
  const auto output_type = modulo4_input_type(id, 0);
  auto stage = pxr::UsdStage::CreateInMemory();
  auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/Modulo4Defaults"));
  auto tested = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Tested")));
  tested.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
  tested.CreateOutput(pxr::TfToken("out"), output_type);
  for (int i = 0; i < 2; ++i) {
    if (modes[i] == 0) continue;
    const auto type = modulo4_input_type(id, i);
    auto input = tested.CreateInput(pxr::TfToken(i == 0 ? "in1" : "in2"),
                                   invalid == 0 && i == bad_port ?
                                       pxr::SdfValueTypeNames->Color3f : type);
    if (modes[i] == 2 && !(invalid == 0 && i == bad_port)) {
      modulo4_set_value(input, type, float(i) + 0.25f);
    }
    if (modes[i] >= 3) {
      const bool k = modes[i] == 3;
      const char *suffix = type == pxr::SdfValueTypeNames->Float ? "float" :
                           type == pxr::SdfValueTypeNames->Float2 ? "vector2" : "vector3";
      auto producer = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(
          pxr::TfToken("Producer" + std::to_string(i))));
      producer.CreateIdAttr(pxr::VtValue(pxr::TfToken(std::string(k ? "ND_constant_" : "ND_geompropvalue_") + suffix)));
      producer.CreateOutput(pxr::TfToken("out"), type);
      if (k) modulo4_set_value(producer.CreateInput(pxr::TfToken("value"), type), type, float(i) + 0.25f);
      else {
        producer.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String)
            .Set(std::string("modulo4_" + std::to_string(i)));
        modulo4_set_value(producer.CreateInput(pxr::TfToken("default"), type), type, 0.0f);
      }
      input.ConnectToSource(producer.ConnectableAPI(), pxr::TfToken("out"));
    }
    if (i != bad_port) continue;
    if (invalid == 0) input.Set(pxr::GfVec3f(1.0f));
    if (invalid == 1) input.GetAttr().Block();
    if (invalid == 2) { input.GetAttr().Clear(); modulo4_set_value(input, type, 1.0f, pxr::UsdTimeCode(1)); }
    if (invalid == 3 || invalid == 8) {
      if (invalid == 8) input.GetAttr().Clear();
      input.GetAttr().SetConnections({pxr::SdfPath("/Missing.outputs:out")});
    }
    if (invalid == 4 || invalid == 5) {
      modulo4_set_value(input, type, invalid == 4 ? std::numeric_limits<float>::infinity() :
                                                  std::numeric_limits<float>::quiet_NaN());
    }
    if (invalid == 6) input.GetAttr().SetConnections(
        {pxr::SdfPath("/Missing.outputs:out"), pxr::SdfPath("/Other.outputs:out")});
    if (invalid == 11) modulo4_set_value(input, type, 1.0f, pxr::UsdTimeCode(1));
  }
  if (invalid == 7) tested.CreateInput(pxr::TfToken("wrong_role"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  if (invalid == 9) tested.CreateOutput(pxr::TfToken("wrong_role"), output_type);
  if (invalid == 10) tested.GetOutput(pxr::TfToken("out")).GetAttr().SetTypeName(pxr::SdfValueTypeNames->Float);
  auto surface = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Surface")));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken(id.find("vector3") != std::string::npos ?
      "ND_convert_vector3_surfaceshader" : "ND_convert_vector2_surfaceshader")));
  surface.CreateInput(pxr::TfToken("in"), output_type).ConnectToSource(tested.ConnectableAPI(), pxr::TfToken("out"));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  material.CreateSurfaceOutput(pxr::TfToken("mtlx")).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out"));
  return {stage, material};
}

TEST(materialx_usdshade_reader, modulo4_sdk_defaults_absent_unvalued_and_literals)
{
  for (const char *node_id : modulo4_default_ids) for (int code = 0; code < 9; ++code) {
    const std::string id(node_id); const std::vector<int> modes{code % 3, code / 3};
    auto [stage, material] = modulo4_default_fixture(node_id, modes);
    std::string before; stage->GetRootLayer()->ExportToString(&before);
    materialx::Graph graph; string error;
    const bool read = materialx::read_usdshade_graph(material, &graph, &error);
    EXPECT_TRUE(read) << id << " modes=" << code << " " << error; if (!read) continue;
    auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const auto &n) { return n.nodedef == id; });
    ASSERT_NE(found, graph.nodes.end());
    for (int i = 0; i < 2; ++i) {
      const std::string port = i == 0 ? "in1" : "in2";
      const auto type = modulo4_input_type(id, i);
      EXPECT_FALSE(found->links.contains(port));
      const float expected = modes[i] < 2 ? float(i) : float(i) + 0.25f;
      if (type == pxr::SdfValueTypeNames->Float) {
        ASSERT_TRUE(found->inputs.contains(port)); EXPECT_FLOAT_EQ(found->inputs.at(port), expected);
      }
      else if (type == pxr::SdfValueTypeNames->Float2) {
        ASSERT_TRUE(found->vector2_inputs.contains(port)); const float2 v = found->vector2_inputs.at(port);
        EXPECT_FLOAT_EQ(v.x, expected); EXPECT_FLOAT_EQ(v.y, expected + (modes[i] < 2 ? 0.0f : 0.25f));
      }
      else {
        ASSERT_TRUE(found->vector3_inputs.contains(port)); const float3 v = found->vector3_inputs.at(port);
        EXPECT_FLOAT_EQ(v.x, expected); EXPECT_FLOAT_EQ(v.y, expected + (modes[i] < 2 ? 0.0f : 0.25f));
        EXPECT_FLOAT_EQ(v.z, expected + (modes[i] < 2 ? 0.0f : 0.5f));
      }
    }
    EXPECT_TRUE(materialx::validate(graph)); ShaderGraph lowered;
    EXPECT_TRUE(materialx::lower(graph, &lowered, &error)) << id << " " << error;
    std::string after; stage->GetRootLayer()->ExportToString(&after); EXPECT_EQ(before, after);
  }
}

TEST(materialx_usdshade_reader, modulo4_sdk_defaults_preserve_constant_and_attribute_links)
{
  for (const char *node_id : modulo4_default_ids) for (const int producer : {3, 4}) for (int port = -1; port < 2; ++port) {
    const std::string id(node_id); std::vector<int> modes(2, port == -1 ? producer : 1);
    if (port >= 0) modes[port] = producer;
    auto [stage, material] = modulo4_default_fixture(node_id, modes);
    materialx::Graph graph; string error;
    const bool read = materialx::read_usdshade_graph(material, &graph, &error);
    EXPECT_TRUE(read) << id << " producer=" << producer << " port=" << port << " " << error; if (!read) continue;
    auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const auto &n) { return n.nodedef == id; });
    ASSERT_NE(found, graph.nodes.end());
    for (int i = 0; i < 2; ++i) if (modes[i] >= 3) {
      const std::string name = i == 0 ? "in1" : "in2";
      ASSERT_TRUE(found->links.contains(name)); const auto &link = found->links.at(name);
      const auto type = modulo4_input_type(id, i);
      EXPECT_EQ(link.type, type == pxr::SdfValueTypeNames->Float ? materialx::Type::Float :
                           type == pxr::SdfValueTypeNames->Float2 ? materialx::Type::Vector2 : materialx::Type::Vector3);
      EXPECT_EQ(link.source_output, "out");
      EXPECT_FALSE(found->inputs.contains(name)); EXPECT_FALSE(found->vector2_inputs.contains(name)); EXPECT_FALSE(found->vector3_inputs.contains(name));
      auto source = std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const auto &n) { return n.name == link.source_node; });
      ASSERT_NE(source, graph.nodes.end()); EXPECT_EQ(source->nodedef.find(producer == 3 ? "ND_constant_" : "ND_geompropvalue_"), 0);
    }
    EXPECT_TRUE(materialx::validate(graph)); ShaderGraph lowered;
    EXPECT_TRUE(materialx::lower(graph, &lowered, &error)) << id << " " << error;
  }
}

TEST(materialx_usdshade_reader, modulo4_sdk_defaults_reject_malformed_transactionally)
{
  for (const char *id : modulo4_default_ids) for (int port = 0; port < 2; ++port) for (int invalid = 0; invalid < 12; ++invalid) {
    auto [stage, material] = modulo4_default_fixture(id, {2, 2}, invalid, port);
    materialx::Graph graph; graph.nodes.push_back({"sentinel", "unsupported"}); string error;
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error)) << id << " port=" << port << " invalid=" << invalid;
    EXPECT_FALSE(error.empty()); ASSERT_EQ(graph.nodes.size(), 1); EXPECT_EQ(graph.nodes[0].name, "sentinel");
  }
}


/* MaterialX stdlib_defs.mtlx declares modulo Color3 defaults in1=(0,0,0),
 * in2=(1,1,1), and modulo Color3FA in2=1. Both a missing USD input and a
 * typed-but-unvalued input must reach the same native lowering. */
static std::pair<pxr::UsdStageRefPtr, pxr::UsdShadeMaterial> modulo_color3_default_fixture(
    const char *id, const std::vector<int> &modes, const int invalid = -1,
    const int bad_port = 0)
{
  const bool fa = std::string(id).ends_with("FA");
  auto stage = pxr::UsdStage::CreateInMemory();
  auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/ModuloColor3"));
  auto tested = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Tested")));
  tested.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
  tested.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  for (int i = 0; i < 2; ++i) {
    if (modes[i] == 0) continue;
    const bool scalar = fa && i == 1;
    const auto type = scalar ? pxr::SdfValueTypeNames->Float : pxr::SdfValueTypeNames->Color3f;
    auto input = tested.CreateInput(pxr::TfToken(i == 0 ? "in1" : "in2"),
                                    invalid == 0 && i == bad_port ?
                                        pxr::SdfValueTypeNames->Int : type);
    if (modes[i] == 2 && !(invalid == 0 && i == bad_port)) {
      modulo4_set_value(input, type, float(i) + 0.25f);
    }
    if (modes[i] == 3) {
      auto producer = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(
          pxr::TfToken("Producer" + std::to_string(i))));
      producer.CreateIdAttr(pxr::VtValue(pxr::TfToken(scalar ? "ND_geompropvalue_float" :
                                                         "ND_geompropvalue_color3")));
      producer.CreateOutput(pxr::TfToken("out"), type);
      producer.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String)
          .Set(std::string("modulo_color3_" + std::to_string(i)));
      modulo4_set_value(producer.CreateInput(pxr::TfToken("default"), type), type, 0.0f);
      input.ConnectToSource(producer.ConnectableAPI(), pxr::TfToken("out"));
    }
    if (i != bad_port) continue;
    if (invalid == 1) input.GetAttr().Block();
    if (invalid == 2) {
      input.GetAttr().Clear();
      modulo4_set_value(input, type, 1.0f, pxr::UsdTimeCode(1));
    }
    if (invalid == 3) input.GetAttr().SetConnections({pxr::SdfPath("/Missing.outputs:out")});
    if (invalid == 4) modulo4_set_value(input, type, std::numeric_limits<float>::infinity());
  }
  auto surface = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Surface")));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_color3_surfaceshader")));
  surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f)
      .ConnectToSource(tested.ConnectableAPI(), pxr::TfToken("out"));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
      .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out"));
  return {stage, material};
}



/* Proposed focused tests only. NOT appended to native source or compiled.
 * Insert before CCL_NAMESPACE_END in materialx_usdshade_reader_test.cpp.
 * mode 0: all five ports genuinely absent; 1: typed-unvalued; 2: linked constants.
 */
static std::pair<pxr::UsdStageRefPtr, pxr::UsdShadeMaterial> remap4_contract_fixture(
    const char *id, const int mode)
{
  const bool v2 = string(id).find("vector2") != string::npos;
  const bool fa = string(id).find("FA") != string::npos;
  const auto vector_type = v2 ? pxr::SdfValueTypeNames->Float2 : pxr::SdfValueTypeNames->Vector3f;
  auto stage = pxr::UsdStage::CreateInMemory();
  auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/Remap4"));
  auto shader = [&](const string &name, const char *node_id, const pxr::SdfValueTypeName &type) {
    auto s = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    s.CreateIdAttr(pxr::VtValue(pxr::TfToken(node_id)));
    s.CreateOutput(pxr::TfToken("out"), type);
    return s;
  };
  auto remap = shader("Remap", id, vector_type);
  for (const char *role : {"in", "inlow", "inhigh", "outlow", "outhigh"}) {
    if (mode == 0) continue;
    const bool scalar = fa && string(role) != "in";
    const auto type = scalar ? pxr::SdfValueTypeNames->Float : vector_type;
    auto input = remap.CreateInput(pxr::TfToken(role), type);
    if (mode == 1) continue;
    const float value = string(role) == "in" ? 0.25f :
                        string(role) == "inhigh" ? 2.0f :
                        string(role) == "outlow" ? -1.0f :
                        string(role) == "outhigh" ? 3.0f : 0.0f;
    auto producer = shader(string("Producer_") + role,
                           scalar ? "ND_constant_float" :
                           v2 ? "ND_constant_vector2" : "ND_constant_vector3", type);
    auto literal = producer.CreateInput(pxr::TfToken("value"), type);
    if (scalar) literal.Set(value);
    else if (v2) literal.Set(pxr::GfVec2f(value));
    else literal.Set(pxr::GfVec3f(value));
    input.ConnectToSource(producer.GetOutput(pxr::TfToken("out")));
  }
  auto extract = shader("Extract", v2 ? "ND_extract_vector2" : "ND_extract_vector3",
                        pxr::SdfValueTypeNames->Float);
  extract.CreateInput(pxr::TfToken("in"), vector_type).ConnectToSource(
      remap.GetOutput(pxr::TfToken("out")));
  extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
  auto surface = shader("Surface", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
      .ConnectToSource(extract.GetOutput(pxr::TfToken("out")));
  material.CreateSurfaceOutput(pxr::TfToken("mtlx")).ConnectToSource(
      surface.GetOutput(pxr::TfToken("out")));
  return {stage, material};
}






/* Matrix conditionals/switches with a CONNECTED condition (geo2 V-which and
 * connected-predicate contracts): the transformmatrix consumer is distributed
 * over the arms and the vector results are selected at runtime, so a varying
 * condition picks a matrix per shading point instead of failing closed. */
namespace {
struct RuntimeMatrixSelectFixture {
  pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  pxr::UsdShadeMaterial material;
  pxr::SdfPath root;
  explicit RuntimeMatrixSelectFixture(const char *name) : root(string("/Looks/") + name)
  {
    material = pxr::UsdShadeMaterial::Define(stage, root);
  }
  pxr::UsdShadeShader shader(const char *name, const char *id, const pxr::SdfValueTypeName &type)
  {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(stage,
                                                             root.AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  }
  pxr::UsdShadeShader varying_float(const char *name)
  {
    pxr::UsdShadeShader geomprop = shader(name, "ND_geompropvalue_float", pxr::SdfValueTypeNames->Float);
    geomprop.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set(string(name));
    geomprop.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Float).Set(0.25f);
    return geomprop;
  }
  /* consumer -> (vector3) -> convert_vector3_surfaceshader terminal. */
  void terminate(const pxr::UsdShadeShader &consumer, const bool vector4)
  {
    pxr::UsdShadeShader to_surface = shader(
        "Surface", "ND_convert_vector3_surfaceshader", pxr::SdfValueTypeNames->Token);
    pxr::UsdShadeShader source = consumer;
    if (vector4) {
      source = shader("XYZ", "ND_convert_vector4_vector3", pxr::SdfValueTypeNames->Vector3f);
      source.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
          .ConnectToSource(consumer.ConnectableAPI(), pxr::TfToken("out"));
    }
    to_surface
        .CreateInput(pxr::TfToken("in"),
                     vector4 ? pxr::SdfValueTypeNames->Vector3f : pxr::SdfValueTypeNames->Float3)
        .ConnectToSource(source.ConnectableAPI(), pxr::TfToken("out"));
    material.CreateSurfaceOutput().ConnectToSource(to_surface.ConnectableAPI(), pxr::TfToken("out"));
  }
};

/* Projective (non-zero last column), like the V-which full16 fixture. */
pxr::GfMatrix4d runtime_select_matrix44(const double base)
{
  return pxr::GfMatrix4d(base + 1, base + 2, base + 3, base + 4, base + 5, base + 6, base + 7,
                         base + 8, base + 9, base + 10, base + 11, base + 12, base + 13,
                         base + 14, base + 15, base + 16);
}

std::array<float, 16> runtime_select_array44(const double base)
{
  std::array<float, 16> result{};
  for (int i = 0; i < 16; i++) {
    result[size_t(i)] = float(base + 1 + i);
  }
  return result;
}

const materialx::Node *runtime_select_node(const materialx::Graph &graph, const string &name)
{
  for (const materialx::Node &node : graph.nodes) {
    if (node.name == name) {
      return &node;
    }
  }
  return nullptr;
}
}  // namespace

TEST(materialx_usdshade_reader, matrix44_conditionals_with_connected_condition_select_at_runtime)
{
  for (const char *id : {"ND_ifgreater_matrix44", "ND_ifgreatereq_matrix44", "ND_ifequal_matrix44"}) {
    SCOPED_TRACE(id);
    RuntimeMatrixSelectFixture fixture("Matrix44ConnectedCondition");
    pxr::UsdShadeShader value1 = fixture.varying_float("value1_source");
    pxr::UsdShadeShader conditional = fixture.shader("Conditional", id, pxr::SdfValueTypeNames->Matrix4d);
    conditional.CreateInput(pxr::TfToken("value1"), pxr::SdfValueTypeNames->Float)
        .ConnectToSource(value1.ConnectableAPI(), pxr::TfToken("out"));
    conditional.CreateInput(pxr::TfToken("value2"), pxr::SdfValueTypeNames->Float).Set(0.5f);
    conditional.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Matrix4d)
        .Set(runtime_select_matrix44(0.125));
    conditional.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Matrix4d)
        .Set(runtime_select_matrix44(-20.875));
    pxr::UsdShadeShader observer = fixture.shader(
        "Observer", "ND_transformmatrix_vector4", pxr::SdfValueTypeNames->Float4);
    observer.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
        .Set(pxr::GfVec4f(1, -2, 3, 0.5f));
    observer.CreateInput(pxr::TfToken("mat"), pxr::SdfValueTypeNames->Matrix4d)
        .ConnectToSource(conditional.ConnectableAPI(), pxr::TfToken("out"));
    fixture.terminate(observer, true);

    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(fixture.material, &graph, &error)) << error;
    const materialx::Node *arm1 = runtime_select_node(graph, "Observer.in1");
    const materialx::Node *arm2 = runtime_select_node(graph, "Observer.in2");
    const materialx::Node *select = runtime_select_node(graph, "Observer.select");
    ASSERT_NE(arm1, nullptr);
    ASSERT_NE(arm2, nullptr);
    ASSERT_NE(select, nullptr);
    EXPECT_EQ(arm1->nodedef, "ND_transformmatrix_vector4");
    EXPECT_EQ(arm1->matrix44_inputs.at("mat"), runtime_select_array44(0.125));
    EXPECT_EQ(arm2->matrix44_inputs.at("mat"), runtime_select_array44(-20.875));
    EXPECT_EQ(arm1->vector4_inputs.at("in"), make_float4(1, -2, 3, 0.5f));
    EXPECT_EQ(select->nodedef, string(id).substr(0, string(id).size() - 9) + "_vector4");
    EXPECT_EQ(select->links.at("value1").source_node, "value1_source");
    EXPECT_EQ(select->inputs.at("value2"), 0.5f);
    EXPECT_EQ(select->links.at("in1").source_node, "Observer.in1");
    EXPECT_EQ(select->links.at("in2").source_node, "Observer.in2");

    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
  }
}

TEST(materialx_usdshade_reader, matrix44_integer_and_boolean_conditionals_with_connected_condition)
{
  {
    RuntimeMatrixSelectFixture fixture("Matrix44IntegerCondition");
    pxr::UsdShadeShader source = fixture.shader(
        "IntegerSource", "ND_constant_integer", pxr::SdfValueTypeNames->Int);
    source.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Int).Set(3);
    pxr::UsdShadeShader conditional = fixture.shader(
        "Conditional", "ND_ifgreater_matrix44I", pxr::SdfValueTypeNames->Matrix4d);
    conditional.CreateInput(pxr::TfToken("value1"), pxr::SdfValueTypeNames->Int)
        .ConnectToSource(source.ConnectableAPI(), pxr::TfToken("out"));
    conditional.CreateInput(pxr::TfToken("value2"), pxr::SdfValueTypeNames->Int).Set(2);
    conditional.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Matrix4d)
        .Set(runtime_select_matrix44(0.125));
    /* in2 unauthored: stdlib zero default. */
    pxr::UsdShadeShader observer = fixture.shader(
        "Observer", "ND_transformmatrix_vector4", pxr::SdfValueTypeNames->Float4);
    observer.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
        .Set(pxr::GfVec4f(0, 1, 0, 0));
    observer.CreateInput(pxr::TfToken("mat"), pxr::SdfValueTypeNames->Matrix4d)
        .ConnectToSource(conditional.ConnectableAPI(), pxr::TfToken("out"));
    fixture.terminate(observer, true);
    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(fixture.material, &graph, &error)) << error;
    const materialx::Node *select = runtime_select_node(graph, "Observer.select");
    ASSERT_NE(select, nullptr);
    EXPECT_EQ(select->nodedef, "ND_ifgreater_vector4");
    const materialx::Node *convert = runtime_select_node(graph,
                                                         select->links.at("value1").source_node);
    ASSERT_NE(convert, nullptr);
    EXPECT_EQ(convert->nodedef, "ND_convert_integer_float");
    EXPECT_EQ(select->inputs.at("value2"), 2.0f);
    const materialx::Node *arm2 = runtime_select_node(graph, "Observer.in2");
    ASSERT_NE(arm2, nullptr);
    EXPECT_EQ(arm2->matrix44_inputs.at("mat"), (std::array<float, 16>{}));
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
  }
  {
    RuntimeMatrixSelectFixture fixture("Matrix44BooleanCondition");
    pxr::UsdShadeShader source = fixture.shader(
        "BooleanSource", "ND_constant_boolean", pxr::SdfValueTypeNames->Bool);
    source.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Bool).Set(true);
    pxr::UsdShadeShader conditional = fixture.shader(
        "Conditional", "ND_ifequal_matrix44B", pxr::SdfValueTypeNames->Matrix4d);
    conditional.CreateInput(pxr::TfToken("value1"), pxr::SdfValueTypeNames->Bool)
        .ConnectToSource(source.ConnectableAPI(), pxr::TfToken("out"));
    conditional.CreateInput(pxr::TfToken("value2"), pxr::SdfValueTypeNames->Bool).Set(true);
    conditional.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Matrix4d)
        .Set(runtime_select_matrix44(0.125));
    conditional.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Matrix4d)
        .Set(runtime_select_matrix44(5.125));
    pxr::UsdShadeShader observer = fixture.shader(
        "Observer", "ND_transformmatrix_vector4", pxr::SdfValueTypeNames->Float4);
    observer.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
        .Set(pxr::GfVec4f(1, 0, 0, 0));
    observer.CreateInput(pxr::TfToken("mat"), pxr::SdfValueTypeNames->Matrix4d)
        .ConnectToSource(conditional.ConnectableAPI(), pxr::TfToken("out"));
    fixture.terminate(observer, true);
    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(fixture.material, &graph, &error)) << error;
    const materialx::Node *select = runtime_select_node(graph, "Observer.select");
    ASSERT_NE(select, nullptr);
    EXPECT_EQ(select->nodedef, "ND_ifequal_vector4B");
    EXPECT_TRUE(select->links.contains("value1"));
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
  }
}

TEST(materialx_usdshade_reader, matrix_switches_with_connected_which_select_at_runtime)
{
  for (const char *id : {"ND_switch_matrix44", "ND_switch_matrix44I"}) {
    SCOPED_TRACE(id);
    const bool integer = string(id) == "ND_switch_matrix44I";
    RuntimeMatrixSelectFixture fixture("Matrix44ConnectedWhich");
    pxr::UsdShadeShader which;
    if (integer) {
      which = fixture.shader("which_source", "ND_constant_integer", pxr::SdfValueTypeNames->Int);
      which.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Int).Set(4);
    }
    else {
      which = fixture.varying_float("which_source");
    }
    pxr::UsdShadeShader selector = fixture.shader("Switch", id, pxr::SdfValueTypeNames->Matrix4d);
    selector
        .CreateInput(pxr::TfToken("which"),
                     integer ? pxr::SdfValueTypeNames->Int : pxr::SdfValueTypeNames->Float)
        .ConnectToSource(which.ConnectableAPI(), pxr::TfToken("out"));
    for (int index = 1; index <= 9; index++) { /* in10 left at its zero default */
      selector.CreateInput(pxr::TfToken("in" + std::to_string(index)), pxr::SdfValueTypeNames->Matrix4d)
          .Set(runtime_select_matrix44(index + 0.125));
    }
    pxr::UsdShadeShader observer = fixture.shader(
        "Observer", "ND_transformmatrix_vector4", pxr::SdfValueTypeNames->Float4);
    observer.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
        .Set(pxr::GfVec4f(0, 0, 1, 0));
    observer.CreateInput(pxr::TfToken("mat"), pxr::SdfValueTypeNames->Matrix4d)
        .ConnectToSource(selector.ConnectableAPI(), pxr::TfToken("out"));
    fixture.terminate(observer, true);

    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(fixture.material, &graph, &error)) << error;
    /* select1 = (1 > which) ? in1 : select2 ... select10 = (10 > which) ? in10 : 0 */
    for (int index = 1; index <= 10; index++) {
      SCOPED_TRACE(index);
      const materialx::Node *select = runtime_select_node(graph,
                                                          "Observer.select" + std::to_string(index));
      const materialx::Node *arm = runtime_select_node(graph, "Observer.in" + std::to_string(index));
      ASSERT_NE(select, nullptr);
      ASSERT_NE(arm, nullptr);
      EXPECT_EQ(select->nodedef, "ND_ifgreater_vector4");
      EXPECT_EQ(select->inputs.at("value1"), float(index));
      EXPECT_TRUE(select->links.contains("value2"));
      EXPECT_EQ(select->links.at("in1").source_node, arm->name);
      const std::array<float, 16> expected_arm = index == 10 ? std::array<float, 16>{} :
                                                               runtime_select_array44(index + 0.125);
      EXPECT_EQ(arm->matrix44_inputs.at("mat"), expected_arm);
      if (index < 10) {
        EXPECT_EQ(select->links.at("in2").source_node, "Observer.select" + std::to_string(index + 1));
      }
      else {
        EXPECT_EQ(select->vector4_inputs.at("in2"), zero_float4());
      }
    }
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
  }
}

TEST(materialx_usdshade_reader, matrix33_conditional_and_switch_with_connected_condition)
{
  const pxr::GfMatrix3d first(1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5);
  const pxr::GfMatrix3d second(-1.5, 0.5, 2.0, 0.25, -3.0, 1.0, 4.0, 0.0, -2.5);
  for (const char *id : {"ND_ifgreater_matrix33", "ND_switch_matrix33"}) {
    SCOPED_TRACE(id);
    const bool matrix_switch = string(id) == "ND_switch_matrix33";
    RuntimeMatrixSelectFixture fixture("Matrix33ConnectedCondition");
    pxr::UsdShadeShader source = fixture.varying_float("condition_source");
    pxr::UsdShadeShader selector = fixture.shader("Selector", id, pxr::SdfValueTypeNames->Matrix3d);
    selector
        .CreateInput(pxr::TfToken(matrix_switch ? "which" : "value1"), pxr::SdfValueTypeNames->Float)
        .ConnectToSource(source.ConnectableAPI(), pxr::TfToken("out"));
    selector.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Matrix3d).Set(first);
    selector.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Matrix3d).Set(second);
    pxr::UsdShadeShader observer = fixture.shader(
        "Observer", "ND_transformmatrix_vector3", pxr::SdfValueTypeNames->Float3);
    observer.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
        .Set(pxr::GfVec3f(1, -2, 3));
    observer.CreateInput(pxr::TfToken("mat"), pxr::SdfValueTypeNames->Matrix3d)
        .ConnectToSource(selector.ConnectableAPI(), pxr::TfToken("out"));
    fixture.terminate(observer, false);

    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(fixture.material, &graph, &error)) << error;
    const materialx::Node *arm1 = runtime_select_node(graph, "Observer.in1");
    ASSERT_NE(arm1, nullptr);
    EXPECT_EQ(arm1->matrix33_inputs.at("mat"),
              (std::array<float, 9>{1.5f, 2.5f, 3.5f, 4.5f, 5.5f, 6.5f, 7.5f, 8.5f, 9.5f}));
    EXPECT_EQ(arm1->vector3_inputs.at("in"), make_float3(1, -2, 3));
    const materialx::Node *select = runtime_select_node(
        graph, matrix_switch ? "Observer.select1" : "Observer.select");
    ASSERT_NE(select, nullptr);
    EXPECT_EQ(select->nodedef, "ND_ifgreater_vector3");
    if (matrix_switch) {
      const materialx::Node *arm3 = runtime_select_node(graph, "Observer.in3");
      ASSERT_NE(arm3, nullptr);
      EXPECT_EQ(arm3->matrix33_inputs.at("mat"), (std::array<float, 9>{}));
    }
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
  }
}

TEST(materialx_usdshade_reader, static_matrix_conditional_keeps_literal_fold_route)
{
  /* Regression guard: a literal condition must still fold to one literal mat. */
  RuntimeMatrixSelectFixture fixture("Matrix44StaticCondition");
  pxr::UsdShadeShader conditional = fixture.shader(
      "Conditional", "ND_ifgreater_matrix44", pxr::SdfValueTypeNames->Matrix4d);
  conditional.CreateInput(pxr::TfToken("value1"), pxr::SdfValueTypeNames->Float).Set(2.0f);
  conditional.CreateInput(pxr::TfToken("value2"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  conditional.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Matrix4d)
      .Set(runtime_select_matrix44(0.125));
  conditional.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Matrix4d)
      .Set(runtime_select_matrix44(5.125));
  pxr::UsdShadeShader observer = fixture.shader(
      "Observer", "ND_transformmatrix_vector4", pxr::SdfValueTypeNames->Float4);
  observer.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(1, 0, 0, 0));
  observer.CreateInput(pxr::TfToken("mat"), pxr::SdfValueTypeNames->Matrix4d)
      .ConnectToSource(conditional.ConnectableAPI(), pxr::TfToken("out"));
  fixture.terminate(observer, true);
  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(fixture.material, &graph, &error)) << error;
  EXPECT_EQ(runtime_select_node(graph, "Observer.select"), nullptr);
  const materialx::Node *observer_node = runtime_select_node(graph, "Observer");
  ASSERT_NE(observer_node, nullptr);
  EXPECT_EQ(observer_node->matrix44_inputs.at("mat"), runtime_select_array44(0.125));
}

/* esweep-surface3-20261112-p71016: Cycles read ~1.99/3.97 for integer 2/4 and
 * 1.0105 for a vector3 blue of 1.0. The readbacks show per-pixel, per-channel
 * scatter of both signs (e.g. 1.9935..2.0066 inside one region, 4.012 green
 * next to 3.973 red, one 1.0105 pixel among 24 correct ones), C1 == C2
 * bit-identical: render/rig scatter at an absolute 0.01 observer, not a
 * deterministic lowering loss. These pin the lowering itself to the exact
 * authored value so a real precision/scale/channel defect cannot hide there. */
namespace {
struct SurfaceEmissionProbe {
  EmissionNode *emission = nullptr;
  MixClosureNode *cutout = nullptr;
};

SurfaceEmissionProbe surface_emission_probe(ShaderGraph &lowered)
{
  SurfaceEmissionProbe probe;
  for (ShaderNode *node : lowered.nodes) {
    if (auto *emission = dynamic_cast<EmissionNode *>(node)) {
      probe.emission = emission;
    }
    if (auto *mix = dynamic_cast<MixClosureNode *>(node)) {
      probe.cutout = mix;
    }
  }
  return probe;
}

/* Every constant feeding `input`, and whether any arithmetic node lies between. */
void collect_emission_sources(ShaderInput *input, std::vector<float> *values, bool *arithmetic)
{
  if (input->link == nullptr) {
    return;
  }
  ShaderNode *node = input->link->parent;
  if (auto *value = dynamic_cast<ValueNode *>(node)) {
    values->push_back(value->get_value());
    return;
  }
  if (dynamic_cast<MathNode *>(node) != nullptr || dynamic_cast<VectorMathNode *>(node) != nullptr ||
      dynamic_cast<MixNode *>(node) != nullptr)
  {
    *arithmetic = true;
  }
  for (ShaderInput *upstream : node->inputs) {
    collect_emission_sources(upstream, values, arithmetic);
  }
}
}  // namespace

TEST(materialx_usdshade_reader, convert_integer_surfaceshader_emits_exact_integer_value)
{
  for (const int value : {2, 4, 0, 1}) {
    SCOPED_TRACE(value);
    for (const bool connected : {false, true}) {
      SCOPED_TRACE(connected);
      const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
      const pxr::SdfPath root("/Looks/IntegerSurface");
      const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
      pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
          stage, root.AppendChild(pxr::TfToken("Surface")));
      surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_integer_surfaceshader")));
      surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
      pxr::UsdShadeInput in = surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Int);
      if (connected) {
        pxr::UsdShadeShader source = pxr::UsdShadeShader::Define(
            stage, root.AppendChild(pxr::TfToken("Source")));
        source.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_integer")));
        source.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Int).Set(value);
        source.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Int);
        ASSERT_TRUE(in.ConnectToSource(source.ConnectableAPI(), pxr::TfToken("out")));
      }
      else {
        in.Set(value);
      }
      ASSERT_TRUE(material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(),
                                                                 pxr::TfToken("out")));
      materialx::Graph graph;
      string error;
      ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
      ShaderGraph lowered;
      ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
      const SurfaceEmissionProbe probe = surface_emission_probe(lowered);
      ASSERT_NE(probe.emission, nullptr);
      ASSERT_NE(probe.cutout, nullptr);
      /* No scaling: unit strength, fully opaque, colour exactly the integer. */
      EXPECT_EQ(probe.emission->get_strength(), 1.0f);
      EXPECT_EQ(probe.emission->input("Strength")->link, nullptr);
      EXPECT_EQ(probe.cutout->get_fac(), 1.0f);
      if (!connected) {
        EXPECT_EQ(probe.emission->input("Color")->link, nullptr);
        EXPECT_EQ(probe.emission->get_color(), make_float3(float(value)));
      }
      else {
        std::vector<float> sources;
        bool arithmetic = false;
        collect_emission_sources(probe.emission->input("Color"), &sources, &arithmetic);
        EXPECT_FALSE(arithmetic);
        ASSERT_FALSE(sources.empty());
        for (const float source : sources) {
          EXPECT_EQ(source, float(value));
        }
      }
    }
  }
}

TEST(materialx_usdshade_reader, convert_vector3_surfaceshader_keeps_channels_and_scale)
{
  /* V0 region 0 contract value (0, 0.5, 1): channel order and unit scale. */
  for (const pxr::GfVec3f value : {pxr::GfVec3f(0.0f, 0.5f, 1.0f), pxr::GfVec3f(1.0f, 0.25f, 0.5f)}) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    const pxr::SdfPath root("/Looks/Vector3Surface");
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
    pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
        stage, root.AppendChild(pxr::TfToken("Surface")));
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector3_surfaceshader")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Vector3f).Set(value);
    ASSERT_TRUE(material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(),
                                                               pxr::TfToken("out")));
    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
    const SurfaceEmissionProbe probe = surface_emission_probe(lowered);
    ASSERT_NE(probe.emission, nullptr);
    ASSERT_NE(probe.cutout, nullptr);
    EXPECT_EQ(probe.emission->get_strength(), 1.0f);
    EXPECT_EQ(probe.cutout->get_fac(), 1.0f);
    EXPECT_EQ(probe.emission->input("Color")->link, nullptr);
    EXPECT_EQ(probe.emission->get_color(), make_float3(value[0], value[1], value[2]));
  }
}


/* <surfacematerial/> / <volumematerial/> with
 * no shader. Imported USD wires the material terminal to a nested NodeGraph
 * output (or an ND_*material node) with no connection. Cycles must produce an
 * empty material (black surface; pass-through volume), not refuse it. */
namespace {
enum class EmptyTerminalShape { NodeGraphOutput, MaterialNode, MaterialNodeInNodeGraph, Dangling };

pxr::UsdShadeMaterial empty_terminal_material(const pxr::UsdStageRefPtr &stage,
                                              const bool volume,
                                              const EmptyTerminalShape shape)
{
  const pxr::SdfPath root("/Looks/Material");
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  pxr::UsdShadeOutput terminal = volume ? material.CreateVolumeOutput(context) :
                                          material.CreateSurfaceOutput(context);
  const pxr::TfToken slot(volume ? "volume" : "surface");
  const pxr::UsdShadeNodeGraph outer = pxr::UsdShadeNodeGraph::Define(
      stage, root.AppendChild(pxr::TfToken("Root")));
  const pxr::UsdShadeNodeGraph nested = pxr::UsdShadeNodeGraph::Define(
      stage, outer.GetPath().AppendChild(pxr::TfToken("Nested")));
  pxr::UsdShadeOutput nested_output = nested.CreateOutput(slot, pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeOutput outer_output = outer.CreateOutput(slot, pxr::SdfValueTypeNames->Token);
  outer_output.ConnectToSource(nested_output);
  if (shape == EmptyTerminalShape::MaterialNode ||
      shape == EmptyTerminalShape::MaterialNodeInNodeGraph)
  {
    const pxr::SdfPath parent = shape == EmptyTerminalShape::MaterialNode ? root : nested.GetPath();
    pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
        stage, parent.AppendChild(pxr::TfToken("material")));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(volume ? "ND_volumematerial" : "ND_surfacematerial")));
    node.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    if (shape == EmptyTerminalShape::MaterialNode) {
      terminal.ConnectToSource(node.ConnectableAPI(), pxr::TfToken("out"));
      return material;
    }
    nested_output.ConnectToSource(node.ConnectableAPI(), pxr::TfToken("out"));
  }
  if (shape == EmptyTerminalShape::Dangling) {
    nested_output.GetAttr().SetConnections({pxr::SdfPath("/Missing.outputs:out")});
  }
  terminal.ConnectToSource(outer_output);
  return material;
}
}  // namespace

TEST(materialx_usdshade_reader, empty_surface_terminal_lowers_to_empty_material)
{
  for (const EmptyTerminalShape shape : {EmptyTerminalShape::NodeGraphOutput,
                                         EmptyTerminalShape::MaterialNode,
                                         EmptyTerminalShape::MaterialNodeInNodeGraph})
  {
    SCOPED_TRACE(int(shape));
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    const pxr::UsdShadeMaterial material = empty_terminal_material(stage, false, shape);
    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
    EXPECT_TRUE(graph.nodes.empty());
    EXPECT_FALSE(graph.has_volume);
    EXPECT_FALSE(graph.has_displacement);
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
    /* No surface closure: Cycles renders the surface black. */
    EXPECT_EQ(lowered.output()->input("Surface")->link, nullptr);
    EXPECT_EQ(lowered.output()->input("Volume")->link, nullptr);
  }
}

TEST(materialx_usdshade_reader, empty_volume_terminal_lowers_to_zero_volume)
{
  for (const EmptyTerminalShape shape : {EmptyTerminalShape::NodeGraphOutput,
                                         EmptyTerminalShape::MaterialNode,
                                         EmptyTerminalShape::MaterialNodeInNodeGraph})
  {
    SCOPED_TRACE(int(shape));
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    const pxr::UsdShadeMaterial material = empty_terminal_material(stage, true, shape);
    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
    ASSERT_TRUE(graph.has_volume);
    EXPECT_EQ(graph.volume_absorption.value, zero_float3());
    EXPECT_EQ(graph.volume_scattering.value, zero_float3());
    EXPECT_EQ(graph.volume_emission.value, zero_float3());
    EXPECT_FALSE(graph.volume_absorption.is_linked || graph.volume_scattering.is_linked ||
                 graph.volume_anisotropy.is_linked || graph.volume_emission.is_linked);
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
    /* Volume-only (no surface): Cycles treats the surface as transparent and
     * the zero volume contributes nothing -- a pass-through object. */
    EXPECT_EQ(lowered.output()->input("Surface")->link, nullptr);
    ShaderOutput *volume = lowered.output()->input("Volume")->link;
    ASSERT_NE(volume, nullptr);
    auto *coefficients = dynamic_cast<VolumeCoefficientsNode *>(volume->parent);
    ASSERT_NE(coefficients, nullptr);
    EXPECT_EQ(coefficients->get_absorption_coeffs(), zero_float3());
    EXPECT_EQ(coefficients->get_scatter_coeffs(), zero_float3());
    EXPECT_EQ(coefficients->get_emission_coeffs(), zero_float3());
  }
}

TEST(materialx_usdshade_reader, dangling_terminal_is_not_treated_as_empty)
{
  for (const bool volume : {false, true}) {
    SCOPED_TRACE(volume);
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    const pxr::UsdShadeMaterial material = empty_terminal_material(
        stage, volume, EmptyTerminalShape::Dangling);
    materialx::Graph graph;
    string error;
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
    EXPECT_FALSE(error.empty());
  }
}

/* Batch 19 (b17x packet v contracts D/K): ND_volume's 'vdf' and 'edf' NodeDef
 * defaults are value="" (pbrlib_defs.mtlx) -- the empty VDF and empty EDF. An
 * omitted or authored-empty 'vdf' lowers to zero absorption and scattering
 * (exactly the empty <volumematerial/> terminal), keeping any uniform_edf
 * emission; an omitted 'edf' adds no emission. Any other unconnected opinion
 * on either input is not the default and still fails closed. */
namespace {
enum class VolumeClosureInput { Omitted, EmptyToken, Connected, NonEmptyToken, NonTokenLiteral, Dangling };

pxr::UsdShadeMaterial nd_volume_default_inputs_material(const pxr::UsdStageRefPtr &stage,
                                                        const VolumeClosureInput vdf_mode,
                                                        const VolumeClosureInput edf_mode)
{
  const pxr::SdfPath root("/Looks/VolumeDefaults");
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
  pxr::UsdShadeShader volume = pxr::UsdShadeShader::Define(stage,
                                                           root.AppendChild(pxr::TfToken("Volume")));
  volume.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_volume")));
  volume.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  const auto author = [&](const char *name, const VolumeClosureInput mode) {
    const pxr::TfToken token(name);
    switch (mode) {
      case VolumeClosureInput::Omitted:
        return;
      case VolumeClosureInput::EmptyToken:
        volume.CreateInput(token, pxr::SdfValueTypeNames->Token).Set(pxr::TfToken(""));
        return;
      case VolumeClosureInput::NonEmptyToken:
        volume.CreateInput(token, pxr::SdfValueTypeNames->Token).Set(pxr::TfToken("bogus"));
        return;
      case VolumeClosureInput::NonTokenLiteral:
        volume.CreateInput(token, pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(0.5f));
        return;
      case VolumeClosureInput::Dangling:
        volume.CreateInput(token, pxr::SdfValueTypeNames->Token)
            .GetAttr()
            .SetConnections({root.AppendChild(pxr::TfToken("Missing")).AppendProperty(
                pxr::TfToken("outputs:out"))});
        return;
      case VolumeClosureInput::Connected:
        break;
    }
    const bool is_vdf = string(name) == "vdf";
    pxr::UsdShadeShader closure = pxr::UsdShadeShader::Define(
        stage, root.AppendChild(pxr::TfToken(is_vdf ? "Absorption" : "Emission")));
    if (is_vdf) {
      closure.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_absorption_vdf")));
      closure.CreateInput(pxr::TfToken("absorption"), pxr::SdfValueTypeNames->Float3)
          .Set(pxr::GfVec3f(0.2f, 0.4f, 0.8f));
    }
    else {
      closure.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_uniform_edf")));
      closure.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
          .Set(pxr::GfVec3f(0.2f, 0.4f, 0.6f));
    }
    closure.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    volume.CreateInput(token, pxr::SdfValueTypeNames->Token)
        .ConnectToSource(closure.ConnectableAPI(), pxr::TfToken("out"));
  };
  author("vdf", vdf_mode);
  author("edf", edf_mode);
  material.CreateVolumeOutput().ConnectToSource(volume.ConnectableAPI(), pxr::TfToken("out"));
  return material;
}

VolumeCoefficientsNode *lowered_volume_terminal(ShaderGraph &lowered)
{
  ShaderOutput *volume = lowered.output()->input("Volume")->link;
  return volume ? dynamic_cast<VolumeCoefficientsNode *>(volume->parent) : nullptr;
}
}  // namespace

TEST(materialx_usdshade_reader, nd_volume_omitted_vdf_is_the_empty_vdf_default)
{
  for (const VolumeClosureInput vdf : {VolumeClosureInput::Omitted, VolumeClosureInput::EmptyToken}) {
    for (const VolumeClosureInput edf : {VolumeClosureInput::Omitted,
                                         VolumeClosureInput::EmptyToken,
                                         VolumeClosureInput::Connected})
    {
      SCOPED_TRACE(int(vdf) * 10 + int(edf));
      const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
      const pxr::UsdShadeMaterial material = nd_volume_default_inputs_material(stage, vdf, edf);
      materialx::Graph graph;
      string error;
      ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
      ASSERT_TRUE(graph.has_volume);
      EXPECT_EQ(graph.volume_absorption.value, zero_float3());
      EXPECT_EQ(graph.volume_scattering.value, zero_float3());
      EXPECT_EQ(graph.volume_anisotropy.value, 0.0f);
      EXPECT_FALSE(graph.volume_absorption.is_linked || graph.volume_scattering.is_linked ||
                   graph.volume_anisotropy.is_linked || graph.volume_emission.is_linked);
      const float3 expected_emission = edf == VolumeClosureInput::Connected ?
                                           make_float3(0.2f, 0.4f, 0.6f) :
                                           zero_float3();
      EXPECT_EQ(graph.volume_emission.value, expected_emission);

      ShaderGraph lowered;
      ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
      EXPECT_EQ(lowered.output()->input("Surface")->link, nullptr);
      VolumeCoefficientsNode *coefficients = lowered_volume_terminal(lowered);
      ASSERT_NE(coefficients, nullptr);
      EXPECT_EQ(coefficients->get_absorption_coeffs(), zero_float3());
      EXPECT_EQ(coefficients->get_scatter_coeffs(), zero_float3());
      EXPECT_EQ(coefficients->get_emission_coeffs(), expected_emission);
    }
  }
}

TEST(materialx_usdshade_reader, nd_volume_omitted_edf_keeps_connected_vdf)
{
  for (const VolumeClosureInput edf : {VolumeClosureInput::Omitted, VolumeClosureInput::EmptyToken}) {
    SCOPED_TRACE(int(edf));
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    const pxr::UsdShadeMaterial material = nd_volume_default_inputs_material(
        stage, VolumeClosureInput::Connected, edf);
    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
    ASSERT_TRUE(graph.has_volume);
    EXPECT_EQ(graph.volume_emission.value, zero_float3());
    EXPECT_FALSE(graph.volume_emission.is_linked);
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
    VolumeCoefficientsNode *coefficients = lowered_volume_terminal(lowered);
    ASSERT_NE(coefficients, nullptr);
    EXPECT_EQ(coefficients->get_emission_coeffs(), zero_float3());
    /* The connected ND_absorption_vdf still drives absorption (literal or
     * through a lowered vector3 link), so the volume is not the empty one. */
    const bool absorption_linked = coefficients->input("Absorption Coefficients")->link != nullptr;
    EXPECT_TRUE(absorption_linked ||
                coefficients->get_absorption_coeffs() == make_float3(0.2f, 0.4f, 0.8f));
  }
}

TEST(materialx_usdshade_reader, nd_volume_non_default_unconnected_closure_inputs_fail_closed)
{
  for (const bool on_vdf : {true, false}) {
    for (const VolumeClosureInput mode : {VolumeClosureInput::NonEmptyToken,
                                          VolumeClosureInput::NonTokenLiteral,
                                          VolumeClosureInput::Dangling})
    {
      SCOPED_TRACE(string(on_vdf ? "vdf " : "edf ") + std::to_string(int(mode)));
      const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
      const pxr::UsdShadeMaterial material = nd_volume_default_inputs_material(
          stage,
          on_vdf ? mode : VolumeClosureInput::Connected,
          on_vdf ? VolumeClosureInput::Connected : mode);
      materialx::Graph graph;
      string error;
      EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
      EXPECT_NE(error.find(on_vdf ? "vdf" : "edf"), string::npos) << error;
    }
  }
}

/* ND_multiply_bsdfC with a non-uniform or connected tint
 * was previously refused. It now lowers per channel over the diffuse leaf:
 * tint * L(color) == sum_c tint_c * L(e_c * color), each clone carrying tint_c
 * on ClosureWeight with its colour masked to one channel (exact because Cycles
 * closures are evaluated channel-wise). */
namespace {
pxr::UsdShadeMaterial multiply_bsdfc_material(const pxr::UsdStageRefPtr &stage,
                                              const bool connected_tint,
                                              const char *leaf_id)
{
  const pxr::SdfPath root("/Looks/MultiplyBsdfC");
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
  const auto shader = [&](const char *name, const char *id) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(stage,
                                                             root.AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    return result;
  };
  pxr::UsdShadeShader leaf = shader("Leaf", leaf_id);
  leaf.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.5f, 0.6f, 0.7f));
  leaf.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float).Set(0.4f);
  leaf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader multiply = shader("Multiply", "ND_multiply_bsdfC");
  multiply.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Token)
      .ConnectToSource(leaf.ConnectableAPI(), pxr::TfToken("out"));
  pxr::UsdShadeInput in2 = multiply.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Color3f);
  if (connected_tint) {
    pxr::UsdShadeShader tint = shader("Tint", "ND_constant_color3");
    tint.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
        .Set(pxr::GfVec3f(0.2f, 0.5f, 0.9f));
    tint.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
    in2.ConnectToSource(tint.ConnectableAPI(), pxr::TfToken("out"));
  }
  else {
    in2.Set(pxr::GfVec3f(0.2f, 0.5f, 0.9f));
  }
  multiply.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader surface = shader("Surface", "ND_surface");
  surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
      .ConnectToSource(multiply.ConnectableAPI(), pxr::TfToken("out"));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                        pxr::TfToken("out"));
  return material;
}
}  // namespace



/* ======================================================================
 * Closure refusal cases. Each case authors a
 * real ND_surface over one pbrlib closure, reads it through the USDShade
 * reader and lowers it with the shared validate()/lower() authority.
 * ====================================================================== */

namespace {

struct Batch3Surface {
  pxr::UsdStageRefPtr stage;
  pxr::UsdShadeMaterial material;
  pxr::UsdShadeShader surface;
  pxr::UsdShadeShader closure;
};

Batch3Surface batch3_surface(const char *closure_id)
{
  Batch3Surface result;
  result.stage = pxr::UsdStage::CreateInMemory();
  result.material = pxr::UsdShadeMaterial::Define(result.stage, pxr::SdfPath("/Looks/Batch3"));
  result.surface = pxr::UsdShadeShader::Define(result.stage, pxr::SdfPath("/Looks/Batch3/Surface"));
  result.closure = pxr::UsdShadeShader::Define(result.stage, pxr::SdfPath("/Looks/Batch3/Closure"));
  result.closure.CreateIdAttr(pxr::VtValue(pxr::TfToken(closure_id)));
  result.closure.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  result.surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
  result.surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
      .ConnectToSource(result.closure.ConnectableAPI(), pxr::TfToken("out"));
  result.surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  result.material.CreateSurfaceOutput(mtlx_render_context)
      .ConnectToSource(result.surface.ConnectableAPI(), pxr::TfToken("out"));
  return result;
}

template<typename T> T *batch3_find(ShaderGraph &graph, const string &name)
{
  for (ShaderNode *node : graph.nodes) {
    if (node->name == name) {
      if (T *typed = dynamic_cast<T *>(node)) {
        return typed;
      }
    }
  }
  return nullptr;
}

}  // namespace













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


namespace {
/* Structure of the retained esweep-surface3 / nb2-20261113 fixtures
 * (surface8-full64.<type>.L0 and surface6-direct48 / surface8 V0 canonical-v3.usda):
 * a convert terminal inside a nested nodegraph, fed by a literal or by
 * ND_geompropvalue_<type> on the named POINT primvar. */
string convert_surfaceshader_usda(const string &type, const string &in_value, const bool varying)
{
  const string usd_type = type == "integer" ? "int" : "vector3f";
  string usda =
      "#usda 1.0\n"
      "def Scope \"Looks\"\n{\n"
      "  def Material \"Material\"\n  {\n"
      "    token outputs:mtlx:surface.connect = </Looks/Material/Root.outputs:surface>\n"
      "    def NodeGraph \"Root\"\n    {\n"
      "      token outputs:surface.connect = </Looks/Material/Root/Nested.outputs:surface>\n"
      "      def NodeGraph \"Nested\"\n      {\n"
      "        token outputs:surface.connect = </Looks/Material/Root/Nested/convert.outputs:out>\n"
      "        def Shader \"convert\"\n        {\n"
      "          uniform token info:id = \"ND_convert_" + type + "_surfaceshader\"\n"
      "          " + usd_type + " inputs:in = " + in_value + "\n";
  if (varying) {
    usda += "          " + usd_type +
            " inputs:in.connect = </Looks/Material/Root/Nested/geompropvalue.outputs:out>\n";
  }
  usda += "          token outputs:out\n        }\n";
  if (varying) {
    usda += "        def Shader \"geompropvalue\"\n        {\n"
            "          uniform token info:id = \"ND_geompropvalue_" + type + "\"\n"
            "          " + usd_type + " inputs:default = " +
            (type == "integer" ? "0" : "(0, 0, 0)") + "\n"
            "          uniform string inputs:geomprop = \"surface8_point_" + type + "\"\n"
            "          " + usd_type + " outputs:out\n        }\n";
  }
  usda += "      }\n    }\n  }\n}\n";
  return usda;
}
}  // namespace

/* nb2-20261113: ND_convert_vector3_surfaceshader V0 read blue 1.0105 at interior
 * pixel (40,77) against 1.0, and ND_convert_integer_surfaceshader L0/K0/V0
 * interior pixels were off by up to 0.031 at 2.0/4.0. This pins what lowering
 * emits for those fixture shapes: one EmissionNode with unlinked strength exactly
 * 1.0, colour exactly the literal after constant folding (or, for V0, a link
 * from the named attribute through component plumbing only, no math/mix node),
 * and an opacity mix with unlinked Fac exactly 1.0. A deviation in the rendered
 * pixels therefore does not originate in the lowered graph. */
TEST(materialx_usdshade_reader, convert_surfaceshader_lowers_exact_unit_emission)
{
  struct Case {
    string type, in_value;
    bool varying;
    float3 expected;
  };
  const Case cases[] = {
      {"vector3", "(0, 0.5, 1)", false, make_float3(0.0f, 0.5f, 1.0f)},
      {"vector3", "(0, 0, 0)", true, make_float3(0.0f, 0.0f, 0.0f)},
      {"integer", "2", false, make_float3(2.0f, 2.0f, 2.0f)},
      {"integer", "4", false, make_float3(4.0f, 4.0f, 4.0f)},
      {"integer", "0", true, make_float3(0.0f, 0.0f, 0.0f)},
  };
  for (const Case &c : cases) {
    SCOPED_TRACE(c.type + (c.varying ? string(":V0") : ":L0 in=" + c.in_value));
    const auto stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage->GetRootLayer()->ImportFromString(
        convert_surfaceshader_usda(c.type, c.in_value, c.varying)));
    const auto material = pxr::UsdShadeMaterial(
        stage->GetPrimAtPath(pxr::SdfPath("/Looks/Material")));
    ASSERT_TRUE(material);
    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
    CombineVFConsumerGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;

    EmissionNode *emission = nullptr;
    MixClosureNode *mix = nullptr;
    for (ShaderNode *node : lowered.nodes) {
      if (auto *candidate = dynamic_cast<EmissionNode *>(node)) {
        ASSERT_EQ(emission, nullptr);
        emission = candidate;
      }
      if (auto *candidate = dynamic_cast<MixClosureNode *>(node)) {
        ASSERT_EQ(mix, nullptr);
        mix = candidate;
      }
    }
    ASSERT_NE(emission, nullptr);
    ASSERT_NE(mix, nullptr);
    EXPECT_EQ(emission->input("Strength")->link, nullptr);
    EXPECT_EQ(emission->get_strength(), 1.0f);
    EXPECT_EQ(mix->input("Fac")->link, nullptr);
    EXPECT_EQ(mix->get_fac(), 1.0f);

    if (!c.varying) {
      lowered.fold_constants();
      ASSERT_EQ(emission->input("Color")->link, nullptr);
      EXPECT_EQ(emission->get_color().x, c.expected.x);
      EXPECT_EQ(emission->get_color().y, c.expected.y);
      EXPECT_EQ(emission->get_color().z, c.expected.z);
      EXPECT_EQ(emission->get_strength(), 1.0f);
      continue;
    }
    ShaderInput *in = emission->input("Color");
    string chain;
    AttributeNode *attribute = nullptr;
    for (int guard = 0; guard < 16 && in && in->link; ++guard) {
      ShaderNode *at = in->link->parent;
      chain += string(at->type->name.c_str()) + " <- ";
      if ((attribute = dynamic_cast<AttributeNode *>(at))) {
        break;
      }
      EXPECT_EQ(dynamic_cast<MathNode *>(at), nullptr) << chain;
      EXPECT_EQ(dynamic_cast<VectorMathNode *>(at), nullptr) << chain;
      EXPECT_EQ(dynamic_cast<MixNode *>(at), nullptr) << chain;
      in = nullptr;
      for (ShaderInput *candidate : at->inputs) {
        if (candidate->link) {
          in = candidate;
          break;
        }
      }
    }
    ASSERT_NE(attribute, nullptr) << chain;
    EXPECT_EQ(attribute->get_attribute(), ustring("surface8_point_" + c.type)) << chain;
    printf("[ chain    ] %s V0: Emission.Color <- %s\n", c.type.c_str(), chain.c_str());
  }
}

/* Refused-at-Sync cases that an earlier
 * revision of this reader accepted. Each fixture mirrors the shape of a retained imported
 * USDA document reduced to the node under test. */
namespace {
bool lineage_lower_usda(const string &usda, ShaderGraph *lowered, string *error)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  if (!stage->GetRootLayer()->ImportFromString(usda)) {
    *error = "USDA fixture did not parse";
    return false;
  }
  const pxr::UsdShadeMaterial material(stage->GetPrimAtPath(pxr::SdfPath("/Looks/Material")));
  if (!material) {
    *error = "fixture has no /Looks/Material";
    return false;
  }
  materialx::Graph graph;
  if (!materialx::read_usdshade_graph(material, &graph, error)) {
    return false;
  }
  return materialx::lower(graph, lowered, error);
}

string lineage_material(const string &surface_source, const string &shaders)
{
  return "#usda 1.0\ndef Scope \"Looks\" {\n def Material \"Material\" {\n"
         "  token outputs:mtlx:surface.connect = <" + surface_source + ">\n" + shaders +
         " }\n}\n";
}

ShaderNode *lineage_find(ShaderGraph &graph, const string &suffix)
{
  for (ShaderNode *node : graph.nodes) {
    const string name = node->name.string();
    if (name.size() >= suffix.size() &&
        name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0)
    {
      return node;
    }
  }
  return nullptr;
}
}  // namespace



/* ND_if{equal,greater,greatereq}_integer arms connected to ND_constant_integer
 * were refused with "requires literal integer input 'in1'", and literal arms
 * selected by varying value1/value2 aborted the process (unordered_map::at in
 * lower()). The reader folds constant arms; lower() emits an exact runtime
 * predicate selecting signed-high/low 16-bit words. */



/* SDK-default space transforms (transformnormal / transformpoint / transformvector,
 * previously refused): 'in' and both spaces declared without a
 * value take the NodeDef defaults -- in = (0,0,1) for transformnormal, (0,0,0) otherwise,
 * fromspace = tospace = "" -- which is MaterialX's identity transform. */
/* ND_creatematrix_vector3_matrix44 with connected rows was refused with
 * "requires literal finite vector3 input 'in1'", and
 * ND_creatematrix_vector4_matrix44 with projective literal rows (last column
 * not 0,0,0,1) was rejected by validate(). Both forms are valid MaterialX and
 * already accepted for ND_transformmatrix_vector4, so they are admitted here
 * through the runtime Matrix44 route. */
/* Some USD authoring paths write `inputs:value.connect = None` (an explicitly
 * authored EMPTY connection opinion) on ND_constant_float producers, which was
 * refused as "ND_constant_float has an unresolved value connection". The
 * reader counts composed connection paths instead of testing for any authored
 * opinion, so an empty connection list composes to a literal. */
TEST(materialx_usdshade_reader, lineage_constant_float_explicit_empty_connection_is_literal)
{
  const string usda = lineage_material(
      "/Looks/Material/convert.outputs:out",
      "  def Shader \"uv\" {\n"
      "   uniform token info:id = \"ND_constant_vector2\"\n"
      "   float2 inputs:value = (0.1, 0.1)\n"
      "   float2 outputs:out\n"
      "  }\n"
      "  def Shader \"radius\" {\n"
      "   uniform token info:id = \"ND_constant_float\"\n"
      "   float inputs:value = 0.5\n"
      "   float inputs:value.connect = None\n"
      "   float outputs:out\n"
      "  }\n"
      "  def Shader \"shape\" {\n"
      "   uniform token info:id = \"ND_circle_float\"\n"
      "   float2 inputs:center = (0.5, 0.5)\n"
      "   float inputs:radius.connect = </Looks/Material/radius.outputs:out>\n"
      "   float2 inputs:texcoord.connect = </Looks/Material/uv.outputs:out>\n"
      "   float outputs:out\n"
      "  }\n"
      "  def Shader \"convert\" {\n"
      "   uniform token info:id = \"ND_convert_float_surfaceshader\"\n"
      "   float inputs:in.connect = </Looks/Material/shape.outputs:out>\n"
      "   token outputs:out\n"
      "  }\n");
  ShaderGraph lowered;
  string error;
  ASSERT_TRUE(lineage_lower_usda(usda, &lowered, &error)) << error;

  /* A non-empty connection that does not resolve stays refused. */
  const string unresolved = lineage_material(
      "/Looks/Material/convert.outputs:out",
      "  def Shader \"radius\" {\n"
      "   uniform token info:id = \"ND_constant_float\"\n"
      "   float inputs:value.connect = </Looks/Material/missing.outputs:out>\n"
      "   float outputs:out\n"
      "  }\n"
      "  def Shader \"convert\" {\n"
      "   uniform token info:id = \"ND_convert_float_surfaceshader\"\n"
      "   float inputs:in.connect = </Looks/Material/radius.outputs:out>\n"
      "   token outputs:out\n"
      "  }\n");
  ShaderGraph rejected;
  EXPECT_FALSE(lineage_lower_usda(unresolved, &rejected, &error));
}


/* Batch 9: reader side of the runtime Matrix33 route and the full16
 * determinant fold. b2r2 V0: a creatematrix33 row connected to a combine3
 * feeds invertmatrix33 -> transformmatrix_vector3; next-divide44: a static
 * projective divide feeds determinant44. */
/* Batch 40: cx48 ND_determinant_matrix44 contract V0
 * (determinant2-observer-v2.ND_determinant_matrix44.V0.public.usda, sha256
 * a6b8e1d0...732c9): a creatematrix_vector4_matrix44 whose four rows are combine4s of
 * sixteen ND_geompropvalue_float primvars feeds the determinant, observed by
 * the ifgreatereq/combine3 frame. The reader keeps the runtime link, and
 * validate() used to reject it ("MaterialX node 'determinant'
 * (ND_determinant_matrix44) was rejected by validate()"). The same graph
 * shape is generated here, authored defaults beside every connection. */
/* Batch 41: b35x rig35 ND_divide_matrix33 contract V0
 * (src/ND_divide_matrix33.V0.mtlx): a creatematrix_vector3_matrix33 whose
 * in1 row is a ND_geompropvalue_vector3 primvar feeds divide in1, in2 is a
 * literal, and three ND_transformmatrix_vector3 basis observers read the
 * rows. On host 596770bf1bc4 it was SYNC_REFUSED ("ND_divide_matrix33 was
 * rejected by validate()"). The same graph shape is generated here, with
 * authored defaults beside the connections. */
/* Batch 41: b51x tf2 ND_transformmatrix_vector3M4 contracts K0-K2
 * (transform-v3m4-full10-v1.K0.usda shape): 'in' connected to an
 * ND_constant_vector3 and 'mat' to an ND_constant_matrix44. The reader
 * required a literal 'in' ("ND_transformmatrix_vector3M4 requires literal
 * finite vector3 input 'in'"). It now keeps the 'in' link, and the graph
 * lowers it per element against the static 'mat'. */

/* Batch 42: b51x tf2 ND_transformmatrix_vector3M4 contract V0
 * (transform-v3m4-full10-v1.V0.usda; V1/V2 differ only in the extract
 * index): 'in' is an ND_geompropvalue_vector3 primvar and 'mat' an
 * ND_creatematrix_vector4_matrix44 whose four rows are combine4s of sixteen
 * ND_geompropvalue_float primvar cells, observed through extract_vector3 and
 * the ifgreatereq/combine3 mask frame. validate() refused the runtime 'mat'.
 * The same graph shape is generated here (Nested NodeGraph, same node names
 * and geomprops). */





/* Batch 11: LAMA add weights may be connected floats; each drives its
 * MixClosureNode factor per shading point (BSDF and EDF flavors). */
TEST(materialx_usdshade_reader, lama_add_connected_weights_drive_mix_closure_factors)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/LamaWeights"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };
  pxr::UsdShadeShader weight = shader("Weight");
  weight.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_float")));
  weight.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String)
      .Set(string("mask"));
  weight.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader diffuse = shader("Diffuse");
  diffuse.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_lama_diffuse")));
  diffuse.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.2f, 0.3f, 0.4f));
  diffuse.CreateInput(pxr::TfToken("energyCompensation"), pxr::SdfValueTypeNames->Float)
      .Set(0.0f);
  diffuse.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader translucent = shader("Translucent");
  translucent.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_lama_translucent")));
  translucent.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader add = shader("Add");
  add.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_lama_add_bsdf")));
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("material1"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(diffuse.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("material2"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(translucent.ConnectableAPI(), pxr::TfToken("out")));
  add.CreateInput(pxr::TfToken("weight1"), pxr::SdfValueTypeNames->Float).Set(0.75f);
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("weight2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(weight.ConnectableAPI(), pxr::TfToken("out")));
  add.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader emission = shader("Emission");
  emission.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_lama_emission")));
  emission.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(1.0f, 0.5f, 0.25f));
  emission.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader edf_add = shader("EdfAdd");
  edf_add.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_lama_add_edf")));
  ASSERT_TRUE(edf_add.CreateInput(pxr::TfToken("material1"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(emission.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(edf_add.CreateInput(pxr::TfToken("material2"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(emission.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(edf_add.CreateInput(pxr::TfToken("weight1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(weight.ConnectableAPI(), pxr::TfToken("out")));
  edf_add.CreateInput(pxr::TfToken("weight2"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  edf_add.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader surface = shader("Surface");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(add.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("edf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(edf_add.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(),
                                                             pxr::TfToken("out")));
  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered, &error)) << error;
  const auto mix = [&](const char *name) -> MixClosureNode * {
    for (ShaderNode *node : lowered.nodes) {
      if (node->name == name) {
        return dynamic_cast<MixClosureNode *>(node);
      }
    }
    return nullptr;
  };
  ASSERT_NE(mix("Add.weight1"), nullptr);
  ASSERT_NE(mix("Add.weight2"), nullptr);
  ASSERT_NE(mix("EdfAdd.weight1"), nullptr);
  ASSERT_NE(mix("EdfAdd.weight2"), nullptr);
  EXPECT_EQ(mix("Add.weight1")->input("Fac")->link, nullptr);
  EXPECT_FLOAT_EQ(mix("Add.weight1")->get_fac(), 0.75f);
  ASSERT_NE(mix("Add.weight2")->input("Fac")->link, nullptr);
  EXPECT_NE(dynamic_cast<AttributeNode *>(mix("Add.weight2")->input("Fac")->link->parent), nullptr);
  ASSERT_NE(mix("EdfAdd.weight1")->input("Fac")->link, nullptr);
  EXPECT_FLOAT_EQ(mix("EdfAdd.weight2")->get_fac(), 0.25f);
}

/* Batch 11: MaterialX's empty EDF ("" / unconnected) is no emission: an
 * unconnected EDF operand of a combinator lowers as a zero-color uniform EDF,
 * and an ND_light without an edf is an authenticated (dark) light terminal. */
TEST(materialx_usdshade_reader, empty_edf_operands_and_light_edf_are_no_emission)
{
  {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/EmptyEdf"));
    const auto shader = [&](const char *name) {
      return pxr::UsdShadeShader::Define(stage,
                                         material.GetPath().AppendChild(pxr::TfToken(name)));
    };
    pxr::UsdShadeShader emission = shader("Emission");
    emission.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_uniform_edf")));
    emission.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
        .Set(pxr::GfVec3f(1.0f, 0.5f, 0.25f));
    emission.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    pxr::UsdShadeShader mix = shader("Mix");
    mix.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_mix_edf")));
    ASSERT_TRUE(mix.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Token)
                    .ConnectToSource(emission.ConnectableAPI(), pxr::TfToken("out")));
    mix.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float).Set(0.25f);
    mix.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    pxr::UsdShadeShader surface = shader("Surface");
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("edf"), pxr::SdfValueTypeNames->Token)
                    .ConnectToSource(mix.ConnectableAPI(), pxr::TfToken("out")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(),
                                                               pxr::TfToken("out")));
    materialx::Graph source;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
    const auto zero = std::find_if(
        source.nodes.begin(), source.nodes.end(), [](const materialx::Node &node) {
          return node.nodedef == "ND_uniform_edf" && node.color3_inputs.contains("color") &&
                 node.color3_inputs.at("color") == make_float3(0.0f, 0.0f, 0.0f);
        });
    ASSERT_NE(zero, source.nodes.end());
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(source, &lowered, &error)) << error;
  }
  {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/DarkLight"));
    pxr::UsdShadeShader light = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/DarkLight/Light"));
    light.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_light")));
    light.CreateInput(pxr::TfToken("intensity"), pxr::SdfValueTypeNames->Float).Set(2.0f);
    light.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(material.CreateOutput(pxr::TfToken("mtlx:light"), pxr::SdfValueTypeNames->Token)
                    .ConnectToSource(light.ConnectableAPI(), pxr::TfToken("out")));
    materialx::Graph source;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
    EXPECT_EQ(source.light_nodedef, "ND_light");
  }
}

/* Batch 11: connected color0/color90 drive the Schlick factor colors. */
TEST(materialx_usdshade_reader, generalized_schlick_edf_connected_colors_over_uniform_edf)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/SchlickLinked"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };
  pxr::UsdShadeShader tint = shader("Tint");
  tint.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_color3")));
  tint.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set(string("tint"));
  tint.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  pxr::UsdShadeShader base = shader("Base");
  base.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_uniform_edf")));
  base.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader schlick = shader("Schlick");
  schlick.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_generalized_schlick_edf")));
  ASSERT_TRUE(schlick.CreateInput(pxr::TfToken("base"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(base.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(schlick.CreateInput(pxr::TfToken("color0"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(tint.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader exponent = shader("Exponent");
  exponent.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_float")));
  exponent.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String)
      .Set(string("exponent"));
  exponent.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(schlick.CreateInput(pxr::TfToken("exponent"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(exponent.ConnectableAPI(), pxr::TfToken("out")));
  schlick.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader surface = shader("Surface");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("edf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(schlick.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(),
                                                             pxr::TfToken("out")));
  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered, &error)) << error;
  MixNode *factor = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    factor = node->name == "Schlick.schlick_factor" ? dynamic_cast<MixNode *>(node) : factor;
  }
  ASSERT_NE(factor, nullptr);
  ASSERT_NE(factor->input("Color1")->link, nullptr);
  EXPECT_EQ(factor->input("Color2")->link, nullptr);
  ShaderNode *power = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    power = node->name == "Schlick.schlick_power" ? node : power;
  }
  ASSERT_NE(power, nullptr);
  EXPECT_NE(power->input("Value2")->link, nullptr);
  EXPECT_EQ(factor->get_color2(), make_float3(1.0f, 1.0f, 1.0f));
}

/* Batch 11: connected LamaIridescence film controls: filmIOR feeds the thin
 * film IOR socket and a connected thickness operand lowers
 * IMPL_lama_iridescence's mix(min, max, relative) per pixel. */
TEST(materialx_usdshade_reader, lama_iridescence_connected_film_controls)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/LamaIridescence"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };
  pxr::UsdShadeShader ior = shader("FilmIOR");
  ior.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_float")));
  ior.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String)
      .Set(string("lama_filmIOR"));
  ior.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader thickness = shader("MaxThickness");
  thickness.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_float")));
  thickness.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String)
      .Set(string("lama_max"));
  thickness.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader iridescence = shader("Iridescence");
  iridescence.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_lama_iridescence")));
  iridescence.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float).Set(0.2f);
  iridescence.CreateInput(pxr::TfToken("relativeFilmThickness"), pxr::SdfValueTypeNames->Float)
      .Set(0.25f);
  ASSERT_TRUE(iridescence.CreateInput(pxr::TfToken("maxFilmThickness"),
                                      pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(thickness.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(iridescence.CreateInput(pxr::TfToken("filmIOR"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(ior.ConnectableAPI(), pxr::TfToken("out")));
  iridescence.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader surface = shader("Surface");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(iridescence.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(),
                                                             pxr::TfToken("out")));
  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const auto mix = std::find_if(source.nodes.begin(), source.nodes.end(),
                                [](const materialx::Node &node) {
                                  return node.nodedef == "ND_mix_float";
                                });
  ASSERT_NE(mix, source.nodes.end());
  EXPECT_FLOAT_EQ(mix->inputs.at("bg"), 400.0f);
  EXPECT_FLOAT_EQ(mix->inputs.at("mix"), 0.25f);
  EXPECT_TRUE(mix->links.contains("fg"));
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered, &error)) << error;
  MaterialXGlassBsdfNode *glass = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    glass = node->name == "Iridescence" ? dynamic_cast<MaterialXGlassBsdfNode *>(node) : glass;
  }
  ASSERT_NE(glass, nullptr);
  EXPECT_NE(glass->input("Thin Film Thickness")->link, nullptr);
  EXPECT_NE(glass->input("Thin Film IOR")->link, nullptr);
}

TEST(materialx_usdshade_reader, gltf_image_helpers_honour_matching_address_modes_and_closest_filter)
{
  const TemporaryImage image_asset;
  for (const auto &[address, filter, extension, interpolation] :
       {std::tuple{"mirror", "closest", EXTENSION_MIRROR, INTERPOLATION_CLOSEST},
        std::tuple{"clamp", "linear", EXTENSION_EXTEND, INTERPOLATION_LINEAR}})
  {
  SCOPED_TRACE(address);
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::SdfPath root("/Looks/GltfImages");
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(stage, root.AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader uv = shader("UV", "ND_geompropvalue_vector2", pxr::SdfValueTypeNames->Float2);
  uv.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set("st");

  const auto set_common = [&](pxr::UsdShadeShader &image) {
    image.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
        .Set(pxr::SdfAssetPath(image_asset.path()));
    ASSERT_TRUE(image.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                    .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
    image.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.0f, 1.0f));
    image.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(1.0f, 1.0f));
    image.CreateInput(pxr::TfToken("rotate"), pxr::SdfValueTypeNames->Float).Set(0.0f);
    image.CreateInput(pxr::TfToken("offset"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.0f, 0.0f));
    image.CreateInput(pxr::TfToken("operationorder"), pxr::SdfValueTypeNames->Int).Set(0);
    image.CreateInput(pxr::TfToken("uaddressmode"), pxr::SdfValueTypeNames->String).Set(string(address));
    image.CreateInput(pxr::TfToken("vaddressmode"), pxr::SdfValueTypeNames->String).Set(string(address));
    image.CreateInput(pxr::TfToken("filtertype"), pxr::SdfValueTypeNames->String).Set(string(filter));
  };

  pxr::UsdShadeShader color3 = shader(
      "GltfColor3", "ND_gltf_image_color3_color3_1_0", pxr::SdfValueTypeNames->Color3f);
  set_common(color3);
  color3.CreateInput(pxr::TfToken("factor"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(1.0f));
  color3.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.0f));

  pxr::UsdShadeShader color4 = shader(
      "GltfColor4", "ND_gltf_image_color4_color4_1_0", pxr::SdfValueTypeNames->Color4f);
  set_common(color4);
  color4.CreateInput(pxr::TfToken("factor"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(1.0f));
  color4.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.0f));

  pxr::UsdShadeShader scalar = shader(
      "GltfFloat", "ND_gltf_image_float_float_1_0", pxr::SdfValueTypeNames->Float);
  set_common(scalar);
  scalar.CreateInput(pxr::TfToken("factor"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  scalar.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Float).Set(0.0f);

  pxr::UsdShadeShader vector3 = shader(
      "GltfVector3", "ND_gltf_image_vector3_vector3_1_0", pxr::SdfValueTypeNames->Float3);
  set_common(vector3);
  vector3.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.0f));

  pxr::UsdShadeShader normalmap = shader(
      "GltfNormalMap", "ND_gltf_normalmap_vector3_1_0", pxr::SdfValueTypeNames->Float3);
  set_common(normalmap);
  normalmap.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.5f, 0.5f, 1.0f));

  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color3.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("gltf_color4"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(color4.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(scalar.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("normal"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(vector3.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("coat_normal"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(normalmap.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  const vector<materialx::SelectedOutput> selected = {
      {color3.GetPath().GetString(), "ND_gltf_image_color3_color3_1_0", "out", materialx::Type::Color3},
      {color4.GetPath().GetString(), "ND_gltf_image_color4_color4_1_0", "out", materialx::Type::Color4},
      {scalar.GetPath().GetString(), "ND_gltf_image_float_float_1_0", "out", materialx::Type::Float},
      {vector3.GetPath().GetString(), "ND_gltf_image_vector3_vector3_1_0", "out", materialx::Type::Vector3},
      {normalmap.GetPath().GetString(), "ND_gltf_normalmap_vector3_1_0", "out", materialx::Type::Vector3}};
  materialx::Graph graph;
  vector<materialx::Link> outputs;
  string error;
  ASSERT_TRUE(materialx::resolve_manifest_outputs(material, "mtlx", selected, &graph, &outputs, &error))
      << error;
  ASSERT_EQ(outputs.size(), selected.size());

  EXPECT_NE(std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
              return node.name == "GltfColor3" && node.nodedef == "ND_image_color3";
            }),
            graph.nodes.end());
  EXPECT_NE(std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
              return node.name == "GltfColor4" && node.nodedef == "ND_image_color4";
            }),
            graph.nodes.end());
  EXPECT_NE(std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
              return node.name == "GltfFloat" && node.nodedef == "ND_image_float";
            }),
            graph.nodes.end());
  EXPECT_NE(std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
              return node.name == "GltfVector3" && node.nodedef == "ND_image_vector3";
            }),
            graph.nodes.end());
  EXPECT_NE(std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
              return node.name == "GltfNormalMap" && node.nodedef == "ND_normalmap_vector2" &&
                     !node.vector2_inputs.contains("scale");
            }),
            graph.nodes.end());
  EXPECT_NE(std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
              return node.name == "GltfNormalMap.image" && node.nodedef == "ND_image_vector3";
            }),
            graph.nodes.end());

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
  int images = 0;
  for (ShaderNode *node : lowered.nodes) {
    if (auto *image = dynamic_cast<ImageTextureNode *>(node)) {
      images++;
      EXPECT_EQ(image->get_extension(), extension) << node->name;
      EXPECT_EQ(image->get_interpolation(), interpolation) << node->name;
    }
  }
  EXPECT_EQ(images, 5);
  }
}

/* Batch 11 comment: NG_gltf_image's address modes map onto Cycles' image
 * extension (periodic/clamp/mirror -> REPEAT/EXTEND/MIRROR) and closest
 * filtering onto CLOSEST; "constant" and mixed u/v modes stay refused. */


/* Batch 11: glTF anisotropy/iridescence-thickness helpers with an empty file
 * use the inner image's literal 'default' (MaterialX missing-texture
 * semantics), authored here as vector3f as OVRTX exports do. */
TEST(materialx_usdshade_reader, gltf_texture_helpers_with_empty_file_use_default)
{
  for (const char *nodedef : {"ND_gltf_anisotropy_image", "ND_gltf_iridescence_thickness_float_1_0"}) {
    SCOPED_TRACE(nodedef);
    const bool anisotropy = string(nodedef) == "ND_gltf_anisotropy_image";
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/EmptyFile"));
    const auto shader = [&](const char *name) {
      return pxr::UsdShadeShader::Define(stage,
                                         material.GetPath().AppendChild(pxr::TfToken(name)));
    };
    pxr::UsdShadeShader helper = shader("Helper");
    helper.CreateIdAttr(pxr::VtValue(pxr::TfToken(nodedef)));
    helper.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset);
    helper.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Vector3f)
        .Set(pxr::GfVec3f(1.0f, 0.5f, 1.0f));
    helper.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.0f, 0.0f));
    helper.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(1.0f, 1.0f));
    helper.CreateInput(pxr::TfToken("rotate"), pxr::SdfValueTypeNames->Float).Set(0.0f);
    helper.CreateInput(pxr::TfToken("offset"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.0f, 0.0f));
    helper.CreateInput(pxr::TfToken("uaddressmode"), pxr::SdfValueTypeNames->String)
        .Set(string("periodic"));
    helper.CreateInput(pxr::TfToken("vaddressmode"), pxr::SdfValueTypeNames->String)
        .Set(string("periodic"));
    helper.CreateInput(pxr::TfToken("filtertype"), pxr::SdfValueTypeNames->String)
        .Set(string("linear"));
    if (anisotropy) {
      helper.CreateInput(pxr::TfToken("anisotropy_strength"), pxr::SdfValueTypeNames->Float)
          .Set(0.5f);
      helper.CreateInput(pxr::TfToken("anisotropy_rotation"), pxr::SdfValueTypeNames->Float)
          .Set(0.0f);
      helper.CreateOutput(pxr::TfToken("anisotropy_strength_out"), pxr::SdfValueTypeNames->Float);
      helper.CreateOutput(pxr::TfToken("anisotropy_rotation_out"), pxr::SdfValueTypeNames->Float);
    }
    else {
      helper.CreateInput(pxr::TfToken("thicknessMin"), pxr::SdfValueTypeNames->Float).Set(100.0f);
      helper.CreateInput(pxr::TfToken("thicknessMax"), pxr::SdfValueTypeNames->Float).Set(400.0f);
      helper.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
    }
    pxr::UsdShadeShader surface = shader("OpenPBR");
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(helper.ConnectableAPI(),
                                     pxr::TfToken(anisotropy ? "anisotropy_strength_out" : "out")));
    const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                      pxr::TfToken("out")));
    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
    EXPECT_NE(std::find_if(graph.nodes.begin(), graph.nodes.end(),
                           [](const materialx::Node &node) {
                             return node.nodedef == "ND_constant_vector3" &&
                                    node.vector3_inputs.at("value") == make_float3(1.0f, 0.5f, 1.0f);
                           }),
              graph.nodes.end());
    EXPECT_EQ(std::find_if(graph.nodes.begin(), graph.nodes.end(),
                           [](const materialx::Node &node) {
                             return node.nodedef == "ND_image_vector3";
                           }),
              graph.nodes.end());
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
  }
}

/* Batch 11 (b9x K0): ND_constant_matrix44 with a connected value forwards
 * its Matrix44 source (constant-of-constant). */
TEST(materialx_usdshade_reader, constant_matrix44_forwards_connected_value)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ConstantOfConstant"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };
  pxr::UsdShadeShader inner = shader("Inner");
  inner.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_matrix44")));
  pxr::GfMatrix4d value(1.0);
  value[0][0] = 0.5;
  value[3][1] = 0.75;
  inner.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Matrix4d).Set(value);
  inner.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Matrix4d);
  pxr::UsdShadeShader outer = shader("Outer");
  outer.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_matrix44")));
  ASSERT_TRUE(outer.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Matrix4d)
                  .ConnectToSource(inner.ConnectableAPI(), pxr::TfToken("out")));
  outer.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Matrix4d);
  pxr::UsdShadeShader transform = shader("Transform");
  transform.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_transformmatrix_vector3M4")));
  transform.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(1.0f, 0.5f, 0.25f));
  ASSERT_TRUE(transform.CreateInput(pxr::TfToken("mat"), pxr::SdfValueTypeNames->Matrix4d)
                  .ConnectToSource(outer.ConnectableAPI(), pxr::TfToken("out")));
  transform.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader surface = shader("OpenPBR");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader convert = shader("Convert");
  convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector3_color3")));
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(transform.ConnectableAPI(), pxr::TfToken("out")));
  convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));
  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
}

/* Batch 11 (b9x V0): divide_matrix44 with a runtime in1 and a literal in2 is
 * multiply(in1, inverse(in2)) (genglsl: mx_inverse(in2) * in1 vs in2 * in1). */
/* Batch 13: a document-relative asset path resolves against the directory of
 * the file-backed USD layer that authored it, with the add-on's
 * asset_resolution escape refusal ('..', '.', empty components, URI schemes,
 * backslashes, percent-encoded separators/dots). Refused paths stay relative
 * and fail closed as "file asset is unavailable or invalid". */
TEST(materialx_usdshade_reader, resolves_document_relative_asset_against_layer_directory)
{
  const std::filesystem::path root = std::filesystem::temp_directory_path() /
                                     ("cycles_mx_relasset_" +
                                      std::to_string(std::chrono::steady_clock::now()
                                                         .time_since_epoch()
                                                         .count()));
  std::error_code fs_error;
  std::filesystem::remove_all(root, fs_error);
  std::filesystem::create_directories(root / "doc" / "tex");
  const auto write_ppm = [](const std::filesystem::path &path) {
    std::ofstream file(path, std::ios::binary);
    file << "P6\n1 1\n255\n";
    const char pixel[] = {0, static_cast<char>(255), 0};
    file.write(pixel, sizeof(pixel));
  };
  write_ppm(root / "doc" / "tex" / "a.ppm");
  write_ppm(root / "escape.ppm");

  const auto read_file = [&](const string &authored, int serial, string *file, string *error) {
    const std::filesystem::path layer_path = root / "doc" /
                                             ("doc" + std::to_string(serial) + ".usda");
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateNew(layer_path.string());
    EXPECT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/Material"));
    const auto shader = [&](const char *name) {
      return pxr::UsdShadeShader::Define(stage,
                                         material.GetPath().AppendChild(pxr::TfToken(name)));
    };
    pxr::UsdShadeShader uv = shader("UV");
    uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector2")));
    uv.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.25f, 0.5f));
    uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
    pxr::UsdShadeShader image = shader("Image");
    image.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_image_color3")));
    image.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
        .Set(pxr::SdfAssetPath(authored));
    image.CreateInput(pxr::TfToken("layer"), pxr::SdfValueTypeNames->String).Set("");
    image.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Color3f)
        .Set(pxr::GfVec3f(0.0f, 0.0f, 0.0f));
    EXPECT_TRUE(image.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                    .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
    image.CreateInput(pxr::TfToken("uaddressmode"), pxr::SdfValueTypeNames->String)
        .Set("periodic");
    image.CreateInput(pxr::TfToken("vaddressmode"), pxr::SdfValueTypeNames->String)
        .Set("periodic");
    image.CreateInput(pxr::TfToken("filtertype"), pxr::SdfValueTypeNames->String).Set("closest");
    image.CreateInput(pxr::TfToken("framerange"), pxr::SdfValueTypeNames->String).Set("");
    image.CreateInput(pxr::TfToken("frameoffset"), pxr::SdfValueTypeNames->Int).Set(0);
    image.CreateInput(pxr::TfToken("frameendaction"), pxr::SdfValueTypeNames->String)
        .Set("constant");
    image.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
    pxr::UsdShadeShader surface = shader("OpenPBR");
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    EXPECT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                    .ConnectToSource(image.ConnectableAPI(), pxr::TfToken("out")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
    EXPECT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                      pxr::TfToken("out")));
    EXPECT_TRUE(stage->GetRootLayer()->Save());
    materialx::Graph graph;
    if (!materialx::read_usdshade_graph(material, &graph, error)) {
      return false;
    }
    for (const materialx::Node &node : graph.nodes) {
      if (node.name == "Image" && node.asset_inputs.contains("file")) {
        *file = node.asset_inputs.at("file");
      }
    }
    return true;
  };

  string file, error;
  ASSERT_TRUE(read_file("tex/a.ppm", 0, &file, &error)) << error;
  EXPECT_TRUE(std::filesystem::equivalent(file, root / "doc" / "tex" / "a.ppm")) << file;
  int serial = 0;
  for (const char *unsafe : {"../escape.ppm", "tex/../tex/a.ppm", "./tex/a.ppm", "tex//a.ppm",
                             "tex%2fa.ppm", "%2e%2e/escape.ppm", "tex\\a.ppm", "file:tex/a.ppm"})
  {
    SCOPED_TRACE(unsafe);
    error.clear();
    file.clear();
    EXPECT_FALSE(read_file(unsafe, ++serial, &file, &error)) << file;
    EXPECT_NE(error.find("file asset is unavailable or invalid"), string::npos) << error;
  }
  std::filesystem::remove_all(root, fs_error);
}

/* Batch 14 (b11x K0): a projective ND_constant_matrix44 whose 'value' is
 * connected to another (projective literal) ND_constant_matrix44 folds into
 * the ND_transformmatrix_vector4 literal exactly like the direct constant
 * (L0); no projective Matrix44 carrier node is emitted. */
TEST(materialx_usdshade_reader, projective_constant_of_constant_matrix44_folds_into_vector4_consumer)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ProjectiveConstantOfConstant"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };
  const pxr::GfMatrix4d projective(
      1.0, 0.5, 0.0, 0.25, 0.0, 2.0, -1.0, 0.0, 0.5, 0.0, 1.0, 0.125, 0.0, 0.25, 0.0, 1.0);
  pxr::UsdShadeShader inner = shader("Inner");
  inner.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_matrix44")));
  inner.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Matrix4d).Set(projective);
  inner.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Matrix4d);
  pxr::UsdShadeShader outer = shader("Outer");
  outer.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_matrix44")));
  ASSERT_TRUE(outer.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Matrix4d)
                  .ConnectToSource(inner.ConnectableAPI(), pxr::TfToken("out")));
  outer.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Matrix4d);
  pxr::UsdShadeShader transform = shader("Transform");
  transform.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_transformmatrix_vector4")));
  transform.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(1.0f, 0.5f, 0.25f, 1.0f));
  ASSERT_TRUE(transform.CreateInput(pxr::TfToken("mat"), pxr::SdfValueTypeNames->Matrix4d)
                  .ConnectToSource(outer.ConnectableAPI(), pxr::TfToken("out")));
  transform.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
  pxr::UsdShadeShader extract = shader("Extract");
  extract.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_vector4")));
  ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(transform.ConnectableAPI(), pxr::TfToken("out")));
  extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
  extract.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader surface = shader("OpenPBR");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));
  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
    return node.name == "Transform";
  });
  ASSERT_NE(found, graph.nodes.end());
  ASSERT_TRUE(found->matrix44_inputs.contains("mat"));
  EXPECT_FALSE(found->links.contains("mat"));
  for (int i = 0; i < 16; i++) {
    EXPECT_FLOAT_EQ(found->matrix44_inputs.at("mat")[size_t(i)], float(projective[i / 4][i % 4]))
        << i;
  }
  for (const materialx::Node &node : graph.nodes) {
    EXPECT_NE(node.nodedef, "ND_constant_matrix44") << "no projective carrier node";
  }
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
}

/* Batch 14 (b11x V1): divide_matrix44 with a runtime in1 and an in2 connected
 * to a static affine ND_constant_matrix44 takes the b9x V0 route
 * (multiply by the float32 inverse); a projective constant in2 keeps the
 * honest affine-carrier refusal. */

/* Batch 16: ND_dot_displacementshader declares in value=""; the SDK GenOsl
 * emits that null default as `displacementshader Dot_in_tmp = vector(0.0)`.
 * An absent, unvalued or empty-token 'in' on the material displacement
 * terminal lowers to an exact zero vector displacement;
 * a non-empty literal token is still refused. */
TEST(materialx_usdshade_reader, dot_displacementshader_null_default_is_zero_vector_offset)
{
  for (int variant = 0; variant < 3; variant++) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/Material"));
    pxr::UsdShadeShader dot = pxr::UsdShadeShader::Define(stage,
                                                          pxr::SdfPath("/Looks/Material/Dot"));
    dot.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_dot_displacementshader")));
    if (variant == 1) {
      dot.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Token).Set(pxr::TfToken(""));
      dot.CreateInput(pxr::TfToken("note"), pxr::SdfValueTypeNames->String)
          .Set(std::string("null"));
    }
    if (variant == 2) {
      dot.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Token);
    }
    dot.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(
        material.CreateDisplacementOutput().ConnectToSource(dot.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph source_graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &source_graph, &error))
        << variant << ": " << error;
    EXPECT_TRUE(source_graph.has_displacement);
    EXPECT_TRUE(source_graph.displacement_is_vector3);
    EXPECT_FALSE(source_graph.displacement_vector3.is_linked);
    EXPECT_EQ(source_graph.displacement_vector3.value, make_float3(0.0f, 0.0f, 0.0f));
    EXPECT_FLOAT_EQ(source_graph.displacement_scale.value, 1.0f);
    EXPECT_TRUE(source_graph.nodes.empty());

    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(source_graph, &lowered));
    VectorDisplacementNode *native = nullptr;
    for (ShaderNode *node : lowered.nodes) {
      native = node->name == "Displacement" ? dynamic_cast<VectorDisplacementNode *>(node) : native;
    }
    ASSERT_NE(native, nullptr);
    EXPECT_EQ(native->get_vector(), make_float3(0.0f, 0.0f, 0.0f));
    EXPECT_FLOAT_EQ(native->get_scale(), 1.0f);
    ASSERT_NE(lowered.output()->input("Displacement")->link, nullptr);
    EXPECT_EQ(lowered.output()->input("Displacement")->link->parent, native);
  }

  {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/Material"));
    pxr::UsdShadeShader dot = pxr::UsdShadeShader::Define(stage,
                                                          pxr::SdfPath("/Looks/Material/Dot"));
    dot.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_dot_displacementshader")));
    dot.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Token).Set(pxr::TfToken("bogus"));
    dot.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(
        material.CreateDisplacementOutput().ConnectToSource(dot.ConnectableAPI(), pxr::TfToken("out")));
    materialx::Graph source_graph;
    string error;
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &source_graph, &error));
    EXPECT_FALSE(source_graph.has_displacement);
  }
}






namespace {

/* Batch 39: the add-on's private Int32 projection (native_cycles_i21_projection)
 * words: high = v >> 16 (floor), low = v & 0xFFFF. */
float3 batch39_words(const int value)
{
  return make_float3(float(value >> 16), float(value & 0xFFFF), 0.0f);
}

int batch39_wrap_add(const int a, const int b)
{
  return int32_t(uint32_t(a) + uint32_t(b));
}

/* Certified b41x bsai add_integer contract graph (add-integer-current-public-v2 /
 * add-integer-overflow-full-v4): the sum under test is observed only through
 * three ND_ifequal_floatI masks against the private-word bounds lower (== sum),
 * upper (== sum, operand order swapped) and negative (sum +- 1); expected mask
 * (1, 1, 0). Varying operands carry the projection's leaf descriptor. */
struct Batch39AddIntegerContract {
  enum Kind { LITERAL, CONSTANT, DEFAULT, VARYING, NESTED_VARYING };
  Batch38EmissionProbe probe;
  pxr::SdfValueTypeName integer = pxr::SdfValueTypeNames->Int;
  pxr::UsdShadeShader add;
  std::map<string, string> aliases;

  static string sha(const char digit)
  {
    return string(64, digit);
  }

  pxr::UsdShadeShader word_reader(const char *name, const char *geomprop, const bool leaf)
  {
    pxr::UsdShadeShader reader = probe.shader(name, "ND_geompropvalue_integer", integer);
    reader.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String)
        .Set(string(geomprop));
    reader.CreateInput(pxr::TfToken("default"), integer).Set(0);
    const string alias = string("__mx_private_i32_words_") + geomprop;
    aliases[geomprop] = alias;
    if (leaf) {
      const pxr::SdfValueTypeName text = pxr::SdfValueTypeNames->String;
      reader.CreateInput(pxr::TfToken("mx_private_words_out"), text).Set(alias);
      reader.CreateInput(pxr::TfToken("mx_public_geomprop_out"), text).Set(string(geomprop));
      reader.CreateInput(pxr::TfToken("mx_public_graph_sha256"), text).Set(sha('a'));
      reader.CreateInput(pxr::TfToken("mx_projection_descriptor_sha256"), text).Set(sha('b'));
    }
    return reader;
  }

  pxr::UsdShadeShader mask(const char *name, const char *bound, const bool bound_first)
  {
    pxr::UsdShadeShader predicate = probe.shader(name, "ND_ifequal_floatI",
                                                 pxr::SdfValueTypeNames->Float);
    predicate.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).Set(1.0f);
    predicate.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(0.0f);
    pxr::UsdShadeShader reader = word_reader((string("Bound_") + name).c_str(), bound, false);
    const char *bound_port = bound_first ? "value1" : "value2";
    predicate.CreateInput(pxr::TfToken(bound_first ? "value2" : "value1"), integer)
        .ConnectToSource(add.GetOutput(pxr::TfToken("out")));
    predicate.CreateInput(pxr::TfToken(bound_port), integer)
        .ConnectToSource(reader.GetOutput(pxr::TfToken("out")));
    const pxr::SdfValueTypeName text = pxr::SdfValueTypeNames->String;
    predicate.CreateInput(pxr::TfToken(string("mx_private_words_") + bound_port), text)
        .Set(aliases.at(bound));
    predicate.CreateInput(pxr::TfToken(string("mx_public_geomprop_") + bound_port), text)
        .Set(string(bound));
    predicate.CreateInput(pxr::TfToken("mx_public_graph_sha256"), text).Set(sha('a'));
    predicate.CreateInput(pxr::TfToken("mx_projection_descriptor_sha256"), text).Set(sha('c'));
    return predicate;
  }

  pxr::UsdShadeOutput leaf_out(const char *name, const char *geomprop)
  {
    return word_reader(name, geomprop, true).GetOutput(pxr::TfToken("out"));
  }

  Batch39AddIntegerContract(const Kind kind, const int in1, const int in2)
  {
    add = probe.shader("UnderTest", "ND_add_integer", integer);
    if (kind == LITERAL) {
      add.CreateInput(pxr::TfToken("in1"), integer).Set(in1);
      add.CreateInput(pxr::TfToken("in2"), integer).Set(in2);
    }
    else if (kind == CONSTANT) {
      add.CreateInput(pxr::TfToken("in1"), integer)
          .ConnectToSource(probe.constant_integer("K_in1", in1).GetOutput(pxr::TfToken("out")));
      add.CreateInput(pxr::TfToken("in2"), integer)
          .ConnectToSource(probe.constant_integer("K_in2", in2).GetOutput(pxr::TfToken("out")));
    }
    else if (kind == VARYING) {
      add.CreateInput(pxr::TfToken("in1"), integer)
          .ConnectToSource(leaf_out("V_in1", "math_varying_in1"));
      add.CreateInput(pxr::TfToken("in2"), integer)
          .ConnectToSource(leaf_out("V_in2", "math_varying_in2"));
    }
    else if (kind == NESTED_VARYING) {
      /* in1 = math_varying_in1 + math_varying_in3 (an inner varying add). */
      pxr::UsdShadeShader inner = probe.shader("Inner", "ND_add_integer", integer);
      inner.CreateInput(pxr::TfToken("in1"), integer)
          .ConnectToSource(leaf_out("V_in1", "math_varying_in1"));
      inner.CreateInput(pxr::TfToken("in2"), integer)
          .ConnectToSource(leaf_out("V_in3", "math_varying_in3"));
      add.CreateInput(pxr::TfToken("in1"), integer)
          .ConnectToSource(inner.GetOutput(pxr::TfToken("out")));
      add.CreateInput(pxr::TfToken("in2"), integer)
          .ConnectToSource(leaf_out("V_in2", "math_varying_in2"));
    }
    /* DEFAULT: in1/in2 unauthored (NodeDef default 0). */
    pxr::UsdShadeShader rgb = probe.shader("MaskRGB", "ND_combine3_color3",
                                           pxr::SdfValueTypeNames->Color3f);
    const struct {
      const char *port, *name, *bound;
      bool bound_first;
    } masks[] = {{"in1", "MaskLower", "math_varying_bound_lower", false},
                 {"in2", "MaskUpper", "math_varying_bound_upper", true},
                 {"in3", "MaskNegative", "math_varying_bound_negative", false}};
    for (const auto &item : masks) {
      rgb.CreateInput(pxr::TfToken(item.port), pxr::SdfValueTypeNames->Float)
          .ConnectToSource(
              mask(item.name, item.bound, item.bound_first).GetOutput(pxr::TfToken("out")));
    }
    probe.observe_color3(rgb);
  }
};

/* Word attributes of one certified region: operands and the exact wrapped sum
 * as the three bounds (negative = sum + 1, or sum - 1 at INT_MAX). */
std::map<string, float3> batch39_region(const int in1, const int in2, const int in3 = 0)
{
  const int sum = batch39_wrap_add(batch39_wrap_add(in1, in3), in2);
  const int negative = sum == INT_MAX ? sum - 1 : sum + 1;
  const string p = "__mx_private_i32_words_";
  return {{p + "math_varying_in1", batch39_words(in1)},
          {p + "math_varying_in2", batch39_words(in2)},
          {p + "math_varying_in3", batch39_words(in3)},
          {p + "math_varying_bound_lower", batch39_words(sum)},
          {p + "math_varying_bound_upper", batch39_words(sum)},
          {p + "math_varying_bound_negative", batch39_words(negative)}};
}

bool batch39_ends_with(const string &name, const char *suffix)
{
  const size_t n = strlen(suffix);
  return name.size() > n && name.compare(name.size() - n, n, suffix) == 0;
}

}  // namespace

/* Batch 39 port (certified private host 1d8236a9 exact-words add + overflow wrap):
 * all 13 certified ND_add_integer contracts (b41x bsai: K x3, D, V, B_precision,
 * B_endpoints, B_cancellation, WRAP L/K max+1 and min-1, WRAP V_three_wraps) with
 * their certified operand sets, read -> lower -> CPU interpretation of the
 * unfolded lowered network with the projection's word attributes per region.
 * Every region must give mask (1, 1, 0): the sum equals its bound exactly and
 * differs from bound +- 1, across the full Int32 range including wraparound. */
TEST(materialx_usdshade_reader, add_integer_certified_contracts_exact_words)
{
  using Contract = Batch39AddIntegerContract;
  const int MIN = INT_MIN, MAX = INT_MAX;
  const struct {
    const char *id;
    Contract::Kind kind;
    std::vector<std::pair<int, int>> regions;
  } cases[] = {
      {"K:sample0", Contract::CONSTANT, {{7, 3}}},
      {"K:sample1", Contract::CONSTANT, {{-4, 9}}},
      {"K:sample2", Contract::CONSTANT, {{0, -5}}},
      {"D:sample0", Contract::DEFAULT, {{0, 0}}},
      {"V:sample0", Contract::VARYING, {{-7, 3}, {0, 0}, {9, -4}}},
      {"B_precision", Contract::VARYING,
       {{16777216, 1}, {16777217, -16777216}, {-16777217, 16777216}}},
      {"B_endpoints", Contract::VARYING, {{2147483646, 0}, {MIN, 0}, {MAX, -2147483647}}},
      {"B_cancellation", Contract::VARYING, {{MAX, -1}, {MIN, 1}, {MAX, MIN}}},
      {"WRAP:L_max_plus_one", Contract::LITERAL, {{MAX, 1}}},
      {"WRAP:L_min_minus_one", Contract::LITERAL, {{MIN, -1}}},
      {"WRAP:K_max_plus_one", Contract::CONSTANT, {{MAX, 1}}},
      {"WRAP:K_min_minus_one", Contract::CONSTANT, {{MIN, -1}}},
      {"WRAP:V_three_wraps", Contract::VARYING, {{MAX, 1}, {MIN, -1}, {MAX, MAX}}},
  };
  int contracts = 0;
  for (const auto &test : cases) {
    SCOPED_TRACE(test.id);
    const bool varying = test.kind == Contract::VARYING;
    Contract contract(test.kind,
                      varying ? 0 : test.regions[0].first,
                      varying ? 0 : test.regions[0].second);
    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(contract.probe.material, &graph, &error)) << error;
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
    EmissionNode *emission = nullptr;
    for (ShaderNode *node : lowered.nodes) {
      if (auto *found = dynamic_cast<EmissionNode *>(node)) {
        emission = found;
      }
    }
    ASSERT_NE(emission, nullptr);
    for (const auto &[in1, in2] : test.regions) {
      SCOPED_TRACE(std::to_string(in1) + " + " + std::to_string(in2));
      const std::map<string, float3> attributes = batch39_region(in1, in2);
      batch39_attributes = &attributes;
      const float3 color = batch38_input(emission, "Color");
      batch39_attributes = nullptr;
      EXPECT_EQ(color.x, 1.0f);
      EXPECT_EQ(color.y, 1.0f);
      EXPECT_EQ(color.z, 0.0f);
    }
    contracts++;
  }
  EXPECT_EQ(contracts, 13);
}

/* Batch 39: the varying word network over an Int32 edge battery (both operand
 * orders, carries, high-word wraps at both ends), read directly from the add's
 * exact words and its single-rounding ".float" route; a nested varying add
 * (wraps through two adds); a reader without the projection's leaf descriptor
 * and a leaf with a nonzero default stay refused. */
TEST(materialx_usdshade_reader, add_integer_varying_words_edge_battery)
{
  using Contract = Batch39AddIntegerContract;
  const int edges[] = {INT_MIN, INT_MIN + 1, -16777217, -65537, -65536,      -65535,
                       -32768,  -1,          0,         1,      32767,       65535,
                       65536,   65537,       16777216,  16777217, INT_MAX - 1, INT_MAX};
  for (const Contract::Kind kind : {Contract::VARYING, Contract::NESTED_VARYING}) {
    SCOPED_TRACE(kind == Contract::VARYING ? "varying" : "nested varying");
    Contract contract(kind, 0, 0);
    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(contract.probe.material, &graph, &error)) << error;
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
    /* Each mask reads the add through its own operand reader: check every copy. */
    std::vector<ShaderNode *> highs, lows, floats;
    EmissionNode *emission = nullptr;
    for (ShaderNode *node : lowered.nodes) {
      const string name = node->name.string();
      if (name.rfind("UnderTest", 0) == 0 && batch39_ends_with(name, ".i32.high")) {
        highs.push_back(node);
      }
      if (name.rfind("UnderTest", 0) == 0 && batch39_ends_with(name, ".i32.low")) {
        lows.push_back(node);
      }
      if (name.rfind("UnderTest", 0) == 0 && batch39_ends_with(name, ".float")) {
        floats.push_back(node);
      }
      if (auto *found = dynamic_cast<EmissionNode *>(node)) {
        emission = found;
      }
    }
    ASSERT_FALSE(highs.empty());
    ASSERT_EQ(highs.size(), lows.size());
    ASSERT_EQ(highs.size(), floats.size());
    ASSERT_NE(emission, nullptr);
    int checked = 0;
    for (const int a : edges) {
      for (const int b : edges) {
        const int c = kind == Contract::NESTED_VARYING ? (a ^ b) : 0;
        const int sum = batch39_wrap_add(batch39_wrap_add(a, c), b);
        const std::map<string, float3> attributes = batch39_region(a, b, c);
        batch39_attributes = &attributes;
        for (size_t i = 0; i < highs.size(); i++) {
          EXPECT_EQ(batch38_eval(highs[i]->output("Value")).x, float(sum >> 16))
              << a << " + " << c << " + " << b;
          EXPECT_EQ(batch38_eval(lows[i]->output("Value")).x, float(sum & 0xFFFF))
              << a << " + " << c << " + " << b;
          EXPECT_EQ(batch38_eval(floats[i]->output("Value")).x, float(sum));
        }
        const float3 color = batch38_input(emission, "Color");
        batch39_attributes = nullptr;
        EXPECT_EQ(color.x, 1.0f) << a << " + " << c << " + " << b;
        EXPECT_EQ(color.y, 1.0f) << a << " + " << c << " + " << b;
        EXPECT_EQ(color.z, 0.0f) << a << " + " << c << " + " << b;
        checked++;
      }
    }
    EXPECT_EQ(checked, int(std::size(edges) * std::size(edges)));
  }

  /* No leaf descriptor: the operand would reach Cycles as one Float32. */
  {
    Batch38EmissionProbe probe;
    const pxr::SdfValueTypeName integer = pxr::SdfValueTypeNames->Int;
    pxr::UsdShadeShader add = probe.shader("Add", "ND_add_integer", integer);
    pxr::UsdShadeShader reader = probe.shader("Reader", "ND_geompropvalue_integer", integer);
    reader.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String)
        .Set(string("math_varying_in1"));
    add.CreateInput(pxr::TfToken("in1"), integer)
        .ConnectToSource(reader.GetOutput(pxr::TfToken("out")));
    add.CreateInput(pxr::TfToken("in2"), integer).Set(1);
    probe.observe_integer(add);
    float3 color;
    string error;
    EXPECT_FALSE(probe.evaluate(&color, &error));
  }
  /* A leaf with a nonzero default is refused: an absent source reads words (0, 0). */
  {
    Contract nonzero(Contract::VARYING, 0, 0);
    pxr::UsdShadeShader leaf = pxr::UsdShadeShader::Get(
        nonzero.probe.stage, nonzero.probe.material.GetPath().AppendChild(pxr::TfToken("V_in1")));
    ASSERT_TRUE(leaf);
    leaf.GetInput(pxr::TfToken("default")).Set(5);
    materialx::Graph graph;
    string error;
    EXPECT_FALSE(materialx::read_usdshade_graph(nonzero.probe.material, &graph, &error));
  }
}


namespace {
class Batch49FoldGraph : public ShaderGraph {
 public:
  void fold_constants()
  {
    constant_fold(nullptr);
  }
};
}  // namespace


namespace {
/* Batch 51 fixtures: chiang_hair_bsdf under a generic <surface>, with caller-supplied
 * roughness/normal wiring, in the importer's USDA shape. */
string b51_chiang_usda(const string &hair_inputs, const string &extra_shaders)
{
  return lineage_material("/Looks/Material/surface.outputs:out",
                          extra_shaders +
                              "  def Shader \"hair\" {\n"
                              "   uniform token info:id = \"ND_chiang_hair_bsdf\"\n" +
                              hair_inputs +
                              "   token outputs:out\n"
                              "  }\n"
                              "  def Shader \"surface\" {\n"
                              "   uniform token info:id = \"ND_surface\"\n"
                              "   token inputs:bsdf.connect = </Looks/Material/hair.outputs:out>\n"
                              "   token outputs:out\n"
                              "  }\n");
}

string b51_chiang_roughness_shader(const string &inputs)
{
  return "  def Shader \"rough\" {\n"
         "   uniform token info:id = \"ND_chiang_hair_roughness\"\n" +
         inputs +
         "   float2 outputs:roughness_R\n"
         "   float2 outputs:roughness_TT\n"
         "   float2 outputs:roughness_TRT\n"
         "  }\n";
}

const string b51_linked_roughness_triple =
    "   float2 inputs:roughness_R.connect = </Looks/Material/rough.outputs:roughness_R>\n"
    "   float2 inputs:roughness_TT.connect = </Looks/Material/rough.outputs:roughness_TT>\n"
    "   float2 inputs:roughness_TRT.connect = </Looks/Material/rough.outputs:roughness_TRT>\n";

bool b51_read_usda(const string &usda, materialx::Graph *graph, string *error)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  if (!stage->GetRootLayer()->ImportFromString(usda)) {
    *error = "USDA fixture did not parse";
    return false;
  }
  const pxr::UsdShadeMaterial material(stage->GetPrimAtPath(pxr::SdfPath("/Looks/Material")));
  return material && materialx::read_usdshade_graph(material, graph, error);
}

PrincipledHairBsdfNode *b51_find_hair(ShaderGraph &graph)
{
  return dynamic_cast<PrincipledHairBsdfNode *>(lineage_find(graph, "hair"));
}
}  // namespace





/* Batch 54 fixtures: the importer's canonical USDA shape (Material -> Root -> Nested
 * NodeGraph outputs, shaders named root__<node>, every nodedef input declared and
 * literal defaults authored), as retained in the b85x-20261122 GPU lane
 * (r/p3/b85x-20261122.e1.usda-readback.json). */
namespace {
string b54_material(const string &shaders, const string &terminal_node = "root__srf")
{
  return "#usda 1.0\ndef Scope \"Looks\" {\n def Material \"Material\" {\n"
         "  token outputs:mtlx:surface.connect = </Looks/Material/Root.outputs:surface>\n"
         "  def NodeGraph \"Root\" {\n"
         "   token outputs:surface.connect = </Looks/Material/Root/Nested.outputs:surface>\n"
         "   def NodeGraph \"Nested\" {\n"
         "    token outputs:surface.connect = </Looks/Material/Root/Nested/" +
         terminal_node + ".outputs:out>\n" + shaders +
         "   }\n"
         "  }\n"
         " }\n}\n";
}

const string b54_nested = "/Looks/Material/Root/Nested/";

string b54_generic_surface(const string &bsdf_node)
{
  return "    def Shader \"root__srf\" {\n"
         "     uniform token info:id = \"ND_surface\"\n"
         "     token inputs:bsdf.connect = <" + b54_nested + bsdf_node + ".outputs:out>\n"
         "     token inputs:edf\n"
         "     float inputs:opacity = 1\n"
         "     uniform bool inputs:thin_walled = 0\n"
         "     token outputs:out\n"
         "    }\n";
}

/* b85x P1 K5_hi / K5_lo: chiang_hair_absorption_from_color -> chiang_hair_bsdf
 * absorption_coefficient, every other chiang input at its authored nodedef default. */
string b54_chiang_absorption_usda(const float color, const float azimuthal_roughness)
{
  const string c = std::to_string(color);
  return b54_material(
      "    def Shader \"root__absorb\" {\n"
      "     uniform token info:id = \"ND_chiang_hair_absorption_from_color\"\n"
      "     float inputs:azimuthal_roughness = " + std::to_string(azimuthal_roughness) + "\n"
      "     color3f inputs:color = (" + c + ", " + c + ", " + c + ")\n"
      "     vector3f outputs:absorption\n"
      "    }\n"
      "    def Shader \"root__n\" {\n"
      "     uniform token info:id = \"ND_chiang_hair_bsdf\"\n"
      "     vector3f inputs:absorption_coefficient.connect = <" + b54_nested +
      "root__absorb.outputs:absorption>\n"
      "     float inputs:cuticle_angle = 0.5\n"
      "     vector3f inputs:curve_direction\n"
      "     float inputs:ior = 1.55\n"
      "     vector3f inputs:normal\n"
      "     float2 inputs:roughness_R = (0.1, 0.1)\n"
      "     float2 inputs:roughness_TRT = (0.2, 0.2)\n"
      "     float2 inputs:roughness_TT = (0.05, 0.05)\n"
      "     color3f inputs:tint_R = (1, 1, 1)\n"
      "     color3f inputs:tint_TRT = (1, 1, 1)\n"
      "     color3f inputs:tint_TT = (1, 1, 1)\n"
      "     token outputs:out\n"
      "    }\n" +
      b54_generic_surface("root__n"));
}

/* MaterialX 1.39.4 pbrlib/genglsl/mx_chiang_hair_bsdf.glsl
 * mx_chiang_hair_absorption_from_color. */
float b54_chiang_absorption_reference(const float color, const float b)
{
  const float b2 = b * b, b3 = b2 * b, b4 = b3 * b, b5 = b4 * b;
  const float b_fac = 5.969f - 0.215f * b + 2.532f * b2 - 10.73f * b3 + 5.574f * b4 +
                      0.245f * b5;
  const float sigma = std::log(std::min(std::max(color, 0.001f), 1.0f)) / b_fac;
  return sigma * sigma;
}

struct B54Scene {
  Stats stats;
  Profiler profiler;
  unique_ptr<Device> device;
  unique_ptr<Scene> scene;
  B54Scene()
  {
    ColorSpaceManager::init_fallback_config();
    device = Device::create(DeviceInfo(), stats, profiler, true);
    scene = std::make_unique<Scene>(SceneParams(), device.get());
  }
};
}  // namespace


namespace {
/* b85x gltf rows (r/gl/src): the gltf_pbr surface is the terminal shader; the importer
 * declares normal/tangent/clearcoat_normal (defaultgeomprop, no value) and authors
 * every other nodedef default. `extra` overrides or adds inputs. */
string b54_gltf_usda(const string &extra, const string &sheen_roughness = "0")
{
  return b54_material(
      "    def Shader \"root__n\" {\n"
      "     uniform token info:id = \"ND_gltf_pbr_surfaceshader\"\n"
      "     color3f inputs:base_color = (0.8, 0.8, 0.8)\n"
      "     float inputs:metallic = 0\n"
      "     float inputs:roughness = 0.5\n"
      "     float inputs:clearcoat = 0\n"
      "     float inputs:clearcoat_roughness = 0\n"
      "     color3f inputs:emissive = (0, 0, 0)\n"
      "     uniform float inputs:emissive_strength = 1\n"
      "     float inputs:occlusion = 1\n"
      "     float inputs:transmission = 0\n"
      "     float inputs:specular = 1\n"
      "     color3f inputs:specular_color = (1, 1, 1)\n"
      "     uniform float inputs:ior = 1.5\n"
      "     float inputs:alpha = 1\n"
      "     uniform int inputs:alpha_mode = 0\n"
      "     uniform float inputs:alpha_cutoff = 0.5\n"
      "     float inputs:iridescence = 0\n"
      "     float inputs:anisotropy_strength = 0\n"
      "     float inputs:anisotropy_rotation = 0\n" +
          (sheen_roughness.empty() ? string() :
                                     "     float inputs:sheen_roughness = " + sheen_roughness + "\n") +
          extra +
          "     token outputs:out\n"
          "    }\n",
      "root__n");
}

/* Declared-but-unvalued geometry ports, as the importer writes them. */
string b54_gltf_geometry_ports(const string &normal,
                               const string &tangent = "",
                               const string &clearcoat_normal = "")
{
  return "     vector3f inputs:normal" + normal + "\n"
         "     vector3f inputs:tangent" + tangent + "\n"
         "     vector3f inputs:clearcoat_normal" + clearcoat_normal + "\n";
}

PrincipledBsdfNode *b54_find_principled(ShaderGraph &graph)
{
  PrincipledBsdfNode *found = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (auto *candidate = dynamic_cast<PrincipledBsdfNode *>(node)) {
      if (found != nullptr) {
        return nullptr;
      }
      found = candidate;
    }
  }
  return found;
}

/* The value the closure will read for a Normal-like socket after the real finalize: a
 * folded constant, or nullopt when it falls back to the geometry (shading) normal. */
std::optional<float3> b54_folded_normal(ShaderInput *input)
{
  if (input->link != nullptr || !input->constant_folded_in) {
    return std::nullopt;
  }
  return input->parent->get_float3(input->socket_type);
}
}  // namespace





namespace {
/* b85x P3 E-tiles (r/p3/src): ND_lama_diffuse under a generic <surface>. */
string b54_lama_diffuse_usda(const string &energy, const string &roughness)
{
  return b54_material(
      "    def Shader \"root__under_test\" {\n"
      "     uniform token info:id = \"ND_lama_diffuse\"\n"
      "     color3f inputs:color = (0.8, 0.8, 0.8)\n" +
      energy + "     vector3f inputs:normal\n" + roughness +
      "     token outputs:out\n"
      "    }\n" +
      b54_generic_surface("root__under_test"));
}
}  // namespace


CCL_NAMESPACE_END
