/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* MATH/LOGIC family reader tests, moved verbatim from
 * materialx_usdshade_reader_test.cpp (phase3k step 11). Suite names
 * are unchanged so the fail-set names stay stable. */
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

TEST(materialx_usdshade_reader, reads_color3_scalar_math_literal_operands)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Color3ScalarMath"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader math = shader("Add");
  math.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_add_color3FA")));
  math.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.25f, 0.5f, 0.75f));
  math.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(2.0f);
  math.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  pxr::UsdShadeShader surface = shader("OpenPBR");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(math.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto read_math = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
    return node.name == "Add";
  });
  ASSERT_NE(read_math, graph.nodes.end());
  EXPECT_EQ(read_math->color3_inputs.at("in1"), make_float3(0.25f, 0.5f, 0.75f));
  EXPECT_FLOAT_EQ(read_math->inputs.at("in2"), 2.0f);
  EXPECT_TRUE(read_math->links.empty());

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_application_frame_and_time_float)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ApplicationTime"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader surface = shader("OpenPBR");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader frame = shader("Frame");
  frame.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_frame_float")));
  frame.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);

  pxr::UsdShadeShader time = shader("Time");
  time.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_time_float")));
  time.CreateInput(pxr::TfToken("fps"), pxr::SdfValueTypeNames->Float).Set(24.0f);
  time.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);

  pxr::UsdShadeShader add = shader("Add");
  add.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_add_float")));
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(frame.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(time.ConnectableAPI(), pxr::TfToken("out")));
  add.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(add.ConnectableAPI(), pxr::TfToken("out")));

  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const materialx::Node *read_frame = nullptr;
  const materialx::Node *read_time = nullptr;
  for (const materialx::Node &node : graph.nodes) {
    read_frame = node.nodedef == "ND_frame_float" ? &node : read_frame;
    read_time = node.nodedef == "ND_time_float" ? &node : read_time;
  }
  ASSERT_NE(read_frame, nullptr);
  ASSERT_NE(read_time, nullptr);
  EXPECT_EQ(read_frame->outputs.at("out"), materialx::Type::Float);
  EXPECT_FLOAT_EQ(read_time->inputs.at("fps"), 24.0f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : lowered.nodes) {
    nodes[node->name.string()] = node;
  }
  ASSERT_NE(dynamic_cast<SceneTimeNode *>(nodes["Frame"]), nullptr);
  auto *time_node = dynamic_cast<MathNode *>(nodes["Time"]);
  ASSERT_NE(dynamic_cast<SceneTimeNode *>(nodes["Time.frame"]), nullptr);
  ASSERT_NE(time_node, nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["Add"]), nullptr);
  auto *principled = dynamic_cast<PrincipledBsdfNode *>(nodes["OpenPBR"]);
  ASSERT_NE(principled, nullptr);
  EXPECT_EQ(time_node->get_math_type(), NODE_MATH_DIVIDE);
  EXPECT_FLOAT_EQ(time_node->get_value2(), 24.0f);
  EXPECT_EQ(nodes["Time"]->input("Value1")->link, nodes["Time.frame"]->output("Frame"));
  EXPECT_EQ(nodes["Add"]->input("Value1")->link, nodes["Frame"]->output("Frame"));
  EXPECT_EQ(nodes["Add"]->input("Value2")->link, nodes["Time"]->output("Value"));
  EXPECT_EQ(nodes.find("OpenPBR.base_weight_delta"), nodes.end());
  EXPECT_EQ(principled->input("Base Weight")->link, nodes["Add"]->output("Value"));
  EXPECT_EQ(principled->input("SurfaceMixWeight")->link, nullptr);
}

TEST(materialx_usdshade_reader, reads_and_lowers_color3_smoothstep_and_range_gap_forms)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Color3AdjustmentGaps"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/Color3AdjustmentGaps").AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };

  pxr::UsdShadeShader smooth = shader(
      "Smooth", "ND_smoothstep_color3", pxr::SdfValueTypeNames->Color3f);
  smooth.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.25f, 0.5f, 0.75f));
  smooth.CreateInput(pxr::TfToken("low"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.0f, 0.1f, 0.2f));
  smooth.CreateInput(pxr::TfToken("high"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.8f, 0.9f, 1.0f));

  pxr::UsdShadeShader smooth_fa = shader(
      "SmoothFA", "ND_smoothstep_color3FA", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(smooth_fa.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(smooth.ConnectableAPI(), pxr::TfToken("out")));
  smooth_fa.CreateInput(pxr::TfToken("low"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  smooth_fa.CreateInput(pxr::TfToken("high"), pxr::SdfValueTypeNames->Float).Set(1.0f);

  pxr::UsdShadeShader range = shader(
      "RangeFA", "ND_range_color3FA", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(range.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(smooth_fa.ConnectableAPI(), pxr::TfToken("out")));
  range.CreateInput(pxr::TfToken("inlow"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  range.CreateInput(pxr::TfToken("inhigh"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  range.CreateInput(pxr::TfToken("outlow"), pxr::SdfValueTypeNames->Float).Set(-1.0f);
  range.CreateInput(pxr::TfToken("outhigh"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  range.CreateInput(pxr::TfToken("gamma"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  range.CreateInput(pxr::TfToken("doclamp"), pxr::SdfValueTypeNames->Bool).Set(true);

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(range.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const auto find_node = [&](const char *name) -> const materialx::Node & {
    const auto it = std::find_if(source.nodes.begin(), source.nodes.end(),
                                 [&](const materialx::Node &node) { return node.name == name; });
    EXPECT_NE(it, source.nodes.end());
    return *it;
  };
  EXPECT_EQ(find_node("Smooth").nodedef, "ND_smoothstep_color3");
  EXPECT_EQ(find_node("Smooth").color3_inputs.at("low"), make_float3(0.0f, 0.1f, 0.2f));
  EXPECT_EQ(find_node("SmoothFA").nodedef, "ND_smoothstep_color3FA");
  EXPECT_FLOAT_EQ(find_node("SmoothFA").inputs.at("high"), 1.0f);
  EXPECT_EQ(find_node("RangeFA").nodedef, "ND_range_color3FA");
  EXPECT_EQ(find_node("RangeFA").int_inputs.at("doclamp"), 1);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  std::unordered_map<string, MapRangeNode *> ranges;
  for (ShaderNode *node : lowered.nodes) {
    if (MapRangeNode *range_node = dynamic_cast<MapRangeNode *>(node)) {
      ranges[node->name.string()] = range_node;
    }
  }
  ASSERT_NE(ranges["Smooth.Red"], nullptr);
  EXPECT_EQ(ranges["Smooth.Red"]->get_range_type(), NODE_MAP_RANGE_SMOOTHSTEP);
  ASSERT_NE(ranges["SmoothFA.Blue"], nullptr);
  EXPECT_EQ(ranges["SmoothFA.Blue"]->get_range_type(), NODE_MAP_RANGE_SMOOTHSTEP);
  ASSERT_NE(ranges["RangeFA.Green"], nullptr);
  EXPECT_EQ(ranges["RangeFA.Green"]->get_range_type(), NODE_MAP_RANGE_LINEAR);
  EXPECT_TRUE(ranges["RangeFA.Green"]->get_clamp());
}

TEST(materialx_usdshade_reader, reads_open_pbr_roughness_multiply_into_shared_graph)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);

  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  pxr::UsdShadeShader multiply = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/RoughnessMultiply"));
  pxr::UsdShadeShader first = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/First"));
  pxr::UsdShadeShader second = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Second"));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  multiply.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_multiply_float")));
  multiply.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  first.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  first.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.7f);
  first.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  second.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  second.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.2f);
  second.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);

  ASSERT_TRUE(multiply.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(first.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(multiply.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(second.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(
      surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
          .ConnectToSource(multiply.ConnectableAPI(), pxr::TfToken("out")));

  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  ASSERT_EQ(graph.nodes.size(), 2);
  EXPECT_EQ(graph.nodes[0].name, "RoughnessMultiply");
  EXPECT_EQ(graph.nodes[0].nodedef, "ND_multiply_float");
  ASSERT_EQ(graph.nodes[0].inputs.size(), 2);
  EXPECT_FLOAT_EQ(graph.nodes[0].inputs.at("in1"), 0.7f);
  EXPECT_FLOAT_EQ(graph.nodes[0].inputs.at("in2"), 0.2f);
  EXPECT_EQ(graph.nodes[0].outputs.at("out"), materialx::Type::Float);

  EXPECT_EQ(graph.nodes[1].name, "OpenPBR");
  EXPECT_EQ(graph.nodes[1].nodedef, "ND_open_pbr_surface_surfaceshader");
  EXPECT_EQ(graph.nodes[1].outputs.at("out"), materialx::Type::SurfaceShader);
  const materialx::Link &roughness = graph.nodes[1].links.at("specular_roughness");
  EXPECT_EQ(roughness.source_node, "RoughnessMultiply");
  EXPECT_EQ(roughness.source_output, "out");
  EXPECT_EQ(roughness.type, materialx::Type::Float);
}

TEST(materialx_usdshade_reader, reads_and_lowers_nested_standard_binary_float_graph)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);

  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  const pxr::UsdShadeNodeGraph scalar_graph = pxr::UsdShadeNodeGraph::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/ScalarGraph"));
  pxr::UsdShadeShader add = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/ScalarGraph/Add"));
  pxr::UsdShadeShader subtract = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/ScalarGraph/Subtract"));
  pxr::UsdShadeShader divide = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/ScalarGraph/Divide"));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  add.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_add_float")));
  add.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  add.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  add.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  subtract.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_subtract_float")));
  ASSERT_TRUE(subtract.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(add.ConnectableAPI(), pxr::TfToken("out")));
  subtract.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(0.1f);
  subtract.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  divide.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_divide_float")));
  ASSERT_TRUE(divide.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(subtract.ConnectableAPI(), pxr::TfToken("out")));
  divide.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(2.0f);
  divide.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(scalar_graph.CreateOutput(pxr::TfToken("result"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(divide.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(
      surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
          .ConnectToSource(scalar_graph.ConnectableAPI(), pxr::TfToken("result")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ASSERT_EQ(graph.nodes.size(), 4);
  EXPECT_EQ(graph.nodes[0].nodedef, "ND_add_float");
  EXPECT_EQ(graph.nodes[1].nodedef, "ND_subtract_float");
  EXPECT_EQ(graph.nodes[1].links.at("in1").source_node, "Add");
  EXPECT_EQ(graph.nodes[2].nodedef, "ND_divide_float");
  EXPECT_EQ(graph.nodes[2].links.at("in1").source_node, "Subtract");
  EXPECT_EQ(graph.nodes[3].links.at("specular_roughness").source_node, "Divide");

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  MathNode *native_add = nullptr;
  MathNode *native_subtract = nullptr;
  MathNode *native_divide = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    if (node->name == "Add") {
      native_add = dynamic_cast<MathNode *>(node);
    }
    else if (node->name == "Subtract") {
      native_subtract = dynamic_cast<MathNode *>(node);
    }
    else if (node->name == "Divide") {
      native_divide = dynamic_cast<MathNode *>(node);
    }
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(native_add, nullptr);
  ASSERT_NE(native_subtract, nullptr);
  ASSERT_NE(native_divide, nullptr);
  ASSERT_NE(principled, nullptr);
  EXPECT_EQ(native_add->get_math_type(), NODE_MATH_ADD);
  EXPECT_EQ(native_subtract->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_EQ(native_divide->get_math_type(), NODE_MATH_MATERIALX_DIVIDE);
  EXPECT_EQ(native_subtract->input("Value1")->link, native_add->output("Value"));
  EXPECT_EQ(native_divide->input("Value1")->link, native_subtract->output("Value"));
  EXPECT_EQ(principled->input("Roughness")->link, native_divide->output("Value"));
}

TEST(materialx_usdshade_reader, reads_and_lowers_trianglewave_float)
{
  /* MaterialX 1.39 libraries/stdlib/stdlib_defs.mtlx declares ND_trianglewave_float;
   * libraries/stdlib/stdlib_ng.mtlx NG_trianglewave_float defines:
   *   0.5 - abs(modulo(abs(in), 1.0) - 0.5). */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);

  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Trianglewave"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Trianglewave/OpenPBR"));
  pxr::UsdShadeShader triangle = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Trianglewave/Triangle"));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  triangle.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_trianglewave_float")));
  triangle.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float).Set(-1.25f);
  triangle.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(
      surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
          .ConnectToSource(triangle.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ASSERT_EQ(graph.nodes.size(), 2);
  EXPECT_EQ(graph.nodes[0].nodedef, "ND_trianglewave_float");
  EXPECT_FLOAT_EQ(graph.nodes[0].inputs.at("in"), -1.25f);
  EXPECT_EQ(graph.nodes[1].links.at("specular_roughness").source_node, "Triangle");

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  MathNode *native_triangle = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    if (node->name == "Triangle.result") {
      native_triangle = dynamic_cast<MathNode *>(node);
    }
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(native_triangle, nullptr);
  ASSERT_NE(principled, nullptr);
  EXPECT_EQ(native_triangle->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_EQ(principled->input("Roughness")->link, native_triangle->output("Value"));
}

TEST(materialx_usdshade_reader, rejects_invalid_divide_float_without_mutating_graph)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);

  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  pxr::UsdShadeShader divide = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Divide"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  divide.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_divide_float")));
  divide.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  divide.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(
      surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
          .ConnectToSource(divide.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  graph.nodes.push_back({"sentinel", "unsupported"});
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("in2"), string::npos) << error;
  ASSERT_EQ(graph.nodes.size(), 1);
  EXPECT_EQ(graph.nodes[0].name, "sentinel");

  divide.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Color3f).Set(pxr::GfVec3f(1.0f));
  error.clear();
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("float input 'in2'"), string::npos) << error;
  ASSERT_EQ(graph.nodes.size(), 1);
  EXPECT_EQ(graph.nodes[0].name, "sentinel");
}

TEST(materialx_usdshade_reader,
     rejects_nonfinite_vector_scalar_divisors_and_preserves_finite_linked_rhs)
{
  struct MaterialFixture {
    pxr::UsdStageRefPtr stage;
    pxr::UsdShadeMaterial material;
  };

  for (const bool vector2 : {true, false}) {
    const char *const nodedef = vector2 ? "ND_divide_vector2FA" : "ND_divide_vector3FA";
    const pxr::SdfValueTypeName vector_type = vector2 ? pxr::SdfValueTypeNames->Float2 :
                                                       pxr::SdfValueTypeNames->Float3;
    const auto make_material = [&](const char *path, const float divisor, const bool linked_rhs) {
      MaterialFixture fixture;
      fixture.stage = pxr::UsdStage::CreateInMemory();
      EXPECT_TRUE(fixture.stage);
      fixture.material = pxr::UsdShadeMaterial::Define(fixture.stage, pxr::SdfPath(path));
      const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
        pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
            fixture.stage, pxr::SdfPath(path).AppendChild(pxr::TfToken(name)));
        result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
        result.CreateOutput(pxr::TfToken("out"), type);
        return result;
      };
      pxr::UsdShadeShader surface = shader(
          "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
      pxr::UsdShadeShader input = shader(
          "Input", vector2 ? "ND_constant_vector2" : "ND_constant_vector3", vector_type);
      pxr::UsdShadeShader divide = shader("Divide", nodedef, vector_type);
      pxr::UsdShadeShader extract = shader(
          "Extract", vector2 ? "ND_extract_vector2" : "ND_extract_vector3", pxr::SdfValueTypeNames->Float);
      if (vector2) {
        input.CreateInput(pxr::TfToken("value"), vector_type).Set(pxr::GfVec2f(8.0f, 12.0f));
      }
      else {
        input.CreateInput(pxr::TfToken("value"), vector_type).Set(pxr::GfVec3f(8.0f, 12.0f, 16.0f));
      }
      EXPECT_TRUE(divide.CreateInput(pxr::TfToken("in1"), vector_type)
                      .ConnectToSource(input.ConnectableAPI(), pxr::TfToken("out")));
      if (linked_rhs) {
        pxr::UsdShadeShader rhs = shader("Rhs", "ND_constant_float", pxr::SdfValueTypeNames->Float);
        rhs.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(divisor);
        EXPECT_TRUE(divide.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                        .ConnectToSource(rhs.ConnectableAPI(), pxr::TfToken("out")));
      }
      else {
        divide.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(divisor);
      }
      extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
      EXPECT_TRUE(extract.CreateInput(pxr::TfToken("in"), vector_type)
                      .ConnectToSource(divide.ConnectableAPI(), pxr::TfToken("out")));
      EXPECT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                      .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
      const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
      EXPECT_TRUE(fixture.material.CreateSurfaceOutput(context).ConnectToSource(
          surface.ConnectableAPI(), pxr::TfToken("out")));
      return fixture;
    };

    for (const float divisor : {std::numeric_limits<float>::quiet_NaN(),
                                std::numeric_limits<float>::infinity(),
                                -std::numeric_limits<float>::infinity()})
    {
      const MaterialFixture fixture = make_material(
          vector2 ? "/Looks/Vector2NonfiniteScalarDivide" : "/Looks/Vector3NonfiniteScalarDivide",
          divisor,
          false);
      materialx::Graph graph;
      graph.nodes.push_back({"sentinel", "unsupported"});
      string error;
      EXPECT_FALSE(materialx::read_usdshade_graph(fixture.material, &graph, &error)) << nodedef;
      EXPECT_NE(error.find("in2"), string::npos) << error;
      ASSERT_EQ(graph.nodes.size(), 1) << nodedef;
      EXPECT_EQ(graph.nodes[0].name, "sentinel") << nodedef;
    }

    const MaterialFixture fixture = make_material(
        vector2 ? "/Looks/Vector2LinkedScalarDivide" : "/Looks/Vector3LinkedScalarDivide",
        2.0f,
        true);
    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(fixture.material, &graph, &error)) << error;
    const auto divide = std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const materialx::Node &node) {
      return node.nodedef == nodedef;
    });
    ASSERT_NE(divide, graph.nodes.end()) << nodedef;
    ASSERT_EQ(divide->links.count("in2"), 1) << nodedef;
    EXPECT_EQ(divide->links.at("in2").source_node, "Rhs") << nodedef;
    EXPECT_EQ(divide->links.at("in2").type, materialx::Type::Float) << nodedef;
  }
}

TEST(materialx_usdshade_reader, rejects_cyclic_divide_float_without_mutating_graph)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);

  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  pxr::UsdShadeShader divide = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Divide"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  divide.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_divide_float")));
  divide.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(divide.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(divide.ConnectableAPI(), pxr::TfToken("out")));
  divide.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(2.0f);
  ASSERT_TRUE(
      surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
          .ConnectToSource(divide.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  graph.nodes.push_back({"sentinel", "unsupported"});
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("cyclic"), string::npos) << error;
  ASSERT_EQ(graph.nodes.size(), 1);
  EXPECT_EQ(graph.nodes[0].name, "sentinel");
}

TEST(materialx_usdshade_reader, reads_shared_scalar_dag_once_and_lowers)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);

  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  pxr::UsdShadeShader multiply = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/SharedMultiply"));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  multiply.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_multiply_float")));
  multiply.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  multiply.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(0.8f);
  multiply.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(multiply.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(
      surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
          .ConnectToSource(multiply.ConnectableAPI(), pxr::TfToken("out")));

  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ASSERT_EQ(graph.nodes.size(), 2);
  EXPECT_EQ(graph.nodes[0].name, "SharedMultiply");
  EXPECT_EQ(graph.nodes[1].links.at("base_weight").source_node, "SharedMultiply");
  EXPECT_EQ(graph.nodes[1].links.at("specular_roughness").source_node, "SharedMultiply");

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  int shared_math_node_count = 0;
  for (ShaderNode *node : lowered.nodes) {
    shared_math_node_count += node->name == "SharedMultiply" &&
                              dynamic_cast<MathNode *>(node) != nullptr;
  }
  EXPECT_EQ(shared_math_node_count, 1);
}

TEST(materialx_usdshade_reader, disambiguates_same_named_scalar_nodes_in_nested_graphs)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);

  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  const pxr::UsdShadeNodeGraph first_graph = pxr::UsdShadeNodeGraph::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/FirstGraph"));
  const pxr::UsdShadeNodeGraph second_graph = pxr::UsdShadeNodeGraph::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/SecondGraph"));
  pxr::UsdShadeShader first_math = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/FirstGraph/Math"));
  pxr::UsdShadeShader second_math = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/SecondGraph/Math"));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  first_math.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_add_float")));
  first_math.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).Set(0.2f);
  first_math.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(0.3f);
  first_math.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  second_math.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_divide_float")));
  second_math.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).Set(0.8f);
  second_math.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(2.0f);
  second_math.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(first_graph.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(first_math.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(second_graph.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(second_math.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(first_graph.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(
      surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
          .ConnectToSource(second_graph.ConnectableAPI(), pxr::TfToken("out")));

  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ASSERT_EQ(graph.nodes.size(), 3);
  EXPECT_NE(graph.nodes[0].name, graph.nodes[1].name);

  ShaderGraph lowered;
  EXPECT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, disambiguates_same_named_scalar_and_color_nodes)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);

  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  pxr::UsdShadeShader scalar_math = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/FirstGraph/Math"));
  pxr::UsdShadeShader color_math = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/SecondGraph/Math"));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  scalar_math.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_divide_float")));
  scalar_math.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).Set(0.8f);
  scalar_math.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(2.0f);
  scalar_math.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  color_math.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color3")));
  color_math.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.2f, 0.4f, 0.6f));
  color_math.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(
      surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
          .ConnectToSource(scalar_math.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color_math.ConnectableAPI(), pxr::TfToken("out")));

  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ASSERT_EQ(graph.nodes.size(), 3);
  EXPECT_NE(graph.nodes[0].name, graph.nodes[1].name);

  ShaderGraph lowered;
  EXPECT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_linked_base_color_constant_into_typed_shared_graph)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);

  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  pxr::UsdShadeShader constant = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/BaseColor"));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  constant.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color3")));
  constant.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.2f, 0.4f, 0.6f));
  constant.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(constant.ConnectableAPI(), pxr::TfToken("out")));

  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  ASSERT_EQ(graph.nodes.size(), 2);
  const materialx::Node &color = graph.nodes[0];
  EXPECT_EQ(color.name, "BaseColor");
  EXPECT_EQ(color.nodedef, "ND_constant_color3");
  EXPECT_EQ(color.outputs.at("out"), materialx::Type::Color3);
  const float3 value = color.color3_inputs.at("value");
  EXPECT_FLOAT_EQ(value.x, 0.2f);
  EXPECT_FLOAT_EQ(value.y, 0.4f);
  EXPECT_FLOAT_EQ(value.z, 0.6f);

  const materialx::Node &open_pbr = graph.nodes[1];
  EXPECT_EQ(open_pbr.name, "OpenPBR");
  EXPECT_EQ(open_pbr.nodedef, "ND_open_pbr_surface_surfaceshader");
  EXPECT_EQ(open_pbr.outputs.at("out"), materialx::Type::SurfaceShader);
  const materialx::Link &base_color = open_pbr.links.at("base_color");
  EXPECT_EQ(base_color.source_node, "BaseColor");
  EXPECT_EQ(base_color.source_output, "out");
  EXPECT_EQ(base_color.type, materialx::Type::Color3);
}

TEST(materialx_usdshade_reader, reads_direct_open_pbr_coat_and_fuzz_inputs)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  pxr::UsdShadeShader fuzz_weight = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/FuzzWeight"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateInput(pxr::TfToken("coat_weight"), pxr::SdfValueTypeNames->Float).Set(0.4f);
  surface.CreateInput(pxr::TfToken("coat_color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.8f, 0.6f, 0.4f));
  surface.CreateInput(pxr::TfToken("coat_roughness"), pxr::SdfValueTypeNames->Float).Set(0.2f);
  surface.CreateInput(pxr::TfToken("coat_ior"), pxr::SdfValueTypeNames->Float).Set(1.45f);
  surface.CreateInput(pxr::TfToken("fuzz_color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.25f, 0.5f, 0.75f));
  surface.CreateInput(pxr::TfToken("fuzz_roughness"), pxr::SdfValueTypeNames->Float).Set(0.35f);
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  fuzz_weight.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  fuzz_weight.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.6f);
  fuzz_weight.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("fuzz_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(fuzz_weight.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ASSERT_EQ(graph.nodes.size(), 2);
  const materialx::Node &open_pbr = graph.nodes[1];
  EXPECT_FLOAT_EQ(open_pbr.inputs.at("coat_weight"), 0.4f);
  EXPECT_EQ(open_pbr.color3_inputs.at("coat_color"), make_float3(0.8f, 0.6f, 0.4f));
  EXPECT_FLOAT_EQ(open_pbr.inputs.at("coat_roughness"), 0.2f);
  EXPECT_FLOAT_EQ(open_pbr.inputs.at("coat_ior"), 1.45f);
  EXPECT_EQ(open_pbr.color3_inputs.at("fuzz_color"), make_float3(0.25f, 0.5f, 0.75f));
  EXPECT_FLOAT_EQ(open_pbr.inputs.at("fuzz_roughness"), 0.35f);
  EXPECT_EQ(open_pbr.links.at("fuzz_weight").source_node, graph.nodes[0].name);
}

TEST(materialx_usdshade_reader, reads_linked_opacity_and_emission_into_shared_graph)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);

  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  pxr::UsdShadeShader opacity = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Opacity"));
  pxr::UsdShadeShader emission_color = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/EmissionColor"));
  pxr::UsdShadeShader emission_strength = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/EmissionStrength"));
  pxr::UsdShadeShader first = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/First"));
  pxr::UsdShadeShader second = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Second"));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  opacity.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  opacity.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.4f);
  opacity.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  emission_color.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color3")));
  emission_color.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(1.0f, 0.5f, 0.25f));
  emission_color.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  emission_strength.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_multiply_float")));
  emission_strength.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  first.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  first.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(2.0f);
  first.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  second.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  second.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(3.0f);
  second.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(emission_strength.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(first.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(emission_strength.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(second.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("geometry_opacity"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(opacity.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(emission_color.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(
      surface.CreateInput(pxr::TfToken("emission_luminance"), pxr::SdfValueTypeNames->Float)
          .ConnectToSource(emission_strength.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  ASSERT_EQ(graph.nodes.size(), 4);
  EXPECT_EQ(graph.nodes[0].nodedef, "ND_constant_float");
  EXPECT_FLOAT_EQ(graph.nodes[0].inputs.at("value"), 0.4f);
  EXPECT_EQ(graph.nodes[1].nodedef, "ND_constant_color3");
  EXPECT_EQ(graph.nodes[2].nodedef, "ND_multiply_float");
  const materialx::Node &open_pbr = graph.nodes[3];
  EXPECT_EQ(open_pbr.links.at("geometry_opacity").source_node, "Opacity");
  EXPECT_EQ(open_pbr.links.at("geometry_opacity").type, materialx::Type::Float);
  EXPECT_EQ(open_pbr.links.at("emission_color").source_node, "EmissionColor");
  EXPECT_EQ(open_pbr.links.at("emission_color").type, materialx::Type::Color3);
  EXPECT_EQ(open_pbr.links.at("emission_luminance").source_node, "EmissionStrength");
  EXPECT_EQ(open_pbr.links.at("emission_luminance").type, materialx::Type::Float);
}

TEST(materialx_usdshade_reader, reads_linked_primary_scalars_into_shared_graph)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);

  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  const auto define_constant = [&](const char *name, const float value) {
    pxr::UsdShadeShader shader = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath(string("/Looks/TestMaterial/") + name));
    shader.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
    shader.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(value);
    shader.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
    return shader;
  };
  const auto define_multiply = [&](const char *name,
                                   const float first_value,
                                   const float second_value) {
    pxr::UsdShadeShader multiply = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath(string("/Looks/TestMaterial/") + name));
    pxr::UsdShadeShader first = define_constant((string(name) + "First").c_str(), first_value);
    pxr::UsdShadeShader second = define_constant((string(name) + "Second").c_str(), second_value);
    multiply.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_multiply_float")));
    multiply.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
    EXPECT_TRUE(multiply.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(first.ConnectableAPI(), pxr::TfToken("out")));
    EXPECT_TRUE(multiply.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(second.ConnectableAPI(), pxr::TfToken("out")));
    return multiply;
  };

  const pxr::UsdShadeShader weight = define_constant("Weight", 0.8f);
  const pxr::UsdShadeShader metalness = define_multiply("Metalness", 0.4f, 0.5f);
  const pxr::UsdShadeShader ior = define_constant("IOR", 1.45f);
  const pxr::UsdShadeShader roughness = define_multiply("Roughness", 0.7f, 0.5f);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(weight.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_metalness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(metalness.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_ior"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(ior.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(
      surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
          .ConnectToSource(roughness.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  ASSERT_EQ(graph.nodes.size(), 5);
  EXPECT_EQ(graph.nodes[0].nodedef, "ND_constant_float");
  EXPECT_EQ(graph.nodes[1].nodedef, "ND_multiply_float");
  EXPECT_EQ(graph.nodes[2].nodedef, "ND_constant_float");
  EXPECT_EQ(graph.nodes[3].nodedef, "ND_multiply_float");
  const materialx::Node &open_pbr = graph.nodes[4];
  EXPECT_EQ(open_pbr.links.at("base_weight").source_node, "Weight");
  EXPECT_EQ(open_pbr.links.at("base_metalness").source_node, "Metalness");
  EXPECT_EQ(open_pbr.links.at("specular_ior").source_node, "IOR");
  EXPECT_EQ(open_pbr.links.at("specular_roughness").source_node, "Roughness");
  EXPECT_EQ(open_pbr.links.at("base_weight").type, materialx::Type::Float);
  EXPECT_EQ(open_pbr.links.at("base_metalness").type, materialx::Type::Float);
  EXPECT_EQ(open_pbr.links.at("specular_ior").type, materialx::Type::Float);
  EXPECT_EQ(open_pbr.links.at("specular_roughness").type, materialx::Type::Float);
}

TEST(materialx_usdshade_reader, reads_standard_binary_color3_nodes_into_shared_graph)
{
  const char *nodedefs[] = {
      "ND_add_color3",
      "ND_subtract_color3",
      "ND_multiply_color3",
      "ND_divide_color3",
      "ND_min_color3",
      "ND_max_color3"};
  for (const char *nodedef : nodedefs) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/TestMaterial"));
    pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
    pxr::UsdShadeShader color_math = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/TestMaterial/ColorMath"));
    pxr::UsdShadeShader first = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/TestMaterial/First"));
    pxr::UsdShadeShader second = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/TestMaterial/Second"));

    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    color_math.CreateIdAttr(pxr::VtValue(pxr::TfToken(nodedef)));
    color_math.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
    for (pxr::UsdShadeShader *constant : {&first, &second}) {
      constant->CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color3")));
      constant->CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
          .Set(pxr::GfVec3f(0.2f, 0.4f, 0.6f));
      constant->CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
    }
    ASSERT_TRUE(color_math.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Color3f)
                    .ConnectToSource(first.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(color_math.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Color3f)
                    .ConnectToSource(second.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                    .ConnectToSource(color_math.ConnectableAPI(), pxr::TfToken("out")));
    const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error))
        << nodedef << ": " << error;

    ASSERT_EQ(graph.nodes.size(), 4);
    EXPECT_EQ(graph.nodes[0].nodedef, "ND_constant_color3");
    EXPECT_EQ(graph.nodes[1].nodedef, "ND_constant_color3");
    EXPECT_EQ(graph.nodes[2].nodedef, nodedef);
    EXPECT_EQ(graph.nodes[2].links.at("in1").source_node, "First");
    EXPECT_EQ(graph.nodes[2].links.at("in2").source_node, "Second");
    EXPECT_EQ(graph.nodes[2].links.at("in1").type, materialx::Type::Color3);
    EXPECT_EQ(graph.nodes[2].links.at("in2").type, materialx::Type::Color3);
    EXPECT_EQ(graph.nodes[2].outputs.at("out"), materialx::Type::Color3);
    EXPECT_EQ(graph.nodes[3].links.at("base_color").source_node, "ColorMath");
  }
}

TEST(materialx_usdshade_reader, reads_and_lowers_vector4_range_literal_forms)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Vector4RangeLiterals"));
  const auto shader = [&](const char *name, const char *id) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
    return result;
  };

  pxr::UsdShadeShader remap = shader("RemapVector4", "ND_remap_vector4");
  remap.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(0.15f, 0.35f, 0.55f, 0.75f));
  remap.CreateInput(pxr::TfToken("inlow"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(0.0f));
  remap.CreateInput(pxr::TfToken("inhigh"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(1.0f));
  remap.CreateInput(pxr::TfToken("outlow"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(-1.0f, -2.0f, -3.0f, -4.0f));
  remap.CreateInput(pxr::TfToken("outhigh"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(1.0f, 2.0f, 3.0f, 4.0f));

  pxr::UsdShadeShader remap_fa = shader("RemapVector4FA", "ND_remap_vector4FA");
  remap_fa.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(0.25f, 0.5f, 0.75f, 0.9f));
  remap_fa.CreateInput(pxr::TfToken("inlow"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  remap_fa.CreateInput(pxr::TfToken("inhigh"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  remap_fa.CreateInput(pxr::TfToken("outlow"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  remap_fa.CreateInput(pxr::TfToken("outhigh"), pxr::SdfValueTypeNames->Float).Set(0.75f);

  pxr::UsdShadeShader range_fa = shader("RangeVector4FA", "ND_range_vector4FA");
  range_fa.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(0.1f, 0.2f, 0.3f, 0.4f));
  range_fa.CreateInput(pxr::TfToken("inlow"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  range_fa.CreateInput(pxr::TfToken("inhigh"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  range_fa.CreateInput(pxr::TfToken("outlow"), pxr::SdfValueTypeNames->Float).Set(-1.0f);
  range_fa.CreateInput(pxr::TfToken("outhigh"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  range_fa.CreateInput(pxr::TfToken("gamma"), pxr::SdfValueTypeNames->Float).Set(2.0f);
  range_fa.CreateInput(pxr::TfToken("doclamp"), pxr::SdfValueTypeNames->Bool).Set(false);

  pxr::UsdShadeShader remap_rgb = shader("RemapRGB", "ND_convert_vector4_color3");
  ASSERT_TRUE(remap_rgb.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(remap.ConnectableAPI(), pxr::TfToken("out")));
  remap_rgb.GetOutput(pxr::TfToken("out")).GetAttr().SetTypeName(pxr::SdfValueTypeNames->Color3f);

  pxr::UsdShadeShader remap_fa_rgb = shader("RemapFARGB", "ND_convert_vector4_color3");
  ASSERT_TRUE(remap_fa_rgb.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(remap_fa.ConnectableAPI(), pxr::TfToken("out")));
  remap_fa_rgb.GetOutput(pxr::TfToken("out")).GetAttr().SetTypeName(pxr::SdfValueTypeNames->Color3f);

  pxr::UsdShadeShader range_fa_rgb = shader("RangeFARGB", "ND_convert_vector4_color3");
  ASSERT_TRUE(range_fa_rgb.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(range_fa.ConnectableAPI(), pxr::TfToken("out")));
  range_fa_rgb.GetOutput(pxr::TfToken("out")).GetAttr().SetTypeName(pxr::SdfValueTypeNames->Color3f);

  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, material.GetPath().AppendChild(pxr::TfToken("OpenPBR")));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(remap_rgb.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(remap_fa_rgb.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("coat_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(range_fa_rgb.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto find = [&](const char *nodedef) {
    return std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const materialx::Node &node) {
      return node.nodedef == nodedef;
    });
  };
  const auto remap_it = find("ND_remap_vector4");
  const auto remap_fa_it = find("ND_remap_vector4FA");
  const auto range_fa_it = find("ND_range_vector4FA");
  ASSERT_NE(remap_it, graph.nodes.end());
  ASSERT_NE(remap_fa_it, graph.nodes.end());
  ASSERT_NE(range_fa_it, graph.nodes.end());
  EXPECT_FLOAT_EQ(remap_it->vector4_inputs.at("outhigh").w, 4.0f);
  EXPECT_FLOAT_EQ(remap_fa_it->inputs.at("outlow"), 0.25f);
  EXPECT_FLOAT_EQ(range_fa_it->inputs.at("gamma"), 2.0f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_vector4_arithmetic_and_clamp)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Vector4Arithmetic"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader source = shader("Source");
  source.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector4")));
  source.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(1.0f, 2.0f, 3.0f, 4.0f));
  source.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);

  pxr::UsdShadeShader add = shader("Add");
  add.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_add_vector4")));
  add.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(source.ConnectableAPI(), pxr::TfToken("out")));
  add.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(0.5f, 1.0f, 1.5f, 2.0f));

  pxr::UsdShadeShader multiply = shader("MultiplyFA");
  multiply.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_multiply_vector4FA")));
  multiply.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
  ASSERT_TRUE(multiply.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(add.ConnectableAPI(), pxr::TfToken("out")));
  multiply.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(2.0f);

  pxr::UsdShadeShader clamp = shader("Clamp");
  clamp.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_clamp_vector4")));
  clamp.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
  ASSERT_TRUE(clamp.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(multiply.ConnectableAPI(), pxr::TfToken("out")));
  clamp.CreateInput(pxr::TfToken("low"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(0.0f));
  clamp.CreateInput(pxr::TfToken("high"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(1.0f, 3.0f, 6.0f, 9.0f));

  pxr::UsdShadeShader convert = shader("RGB");
  convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector4_color3")));
  convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(clamp.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader surface = shader("OpenPBR");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto add_node = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
    return node.nodedef == "ND_add_vector4";
  });
  ASSERT_NE(add_node, graph.nodes.end());
  EXPECT_EQ(add_node->links.at("in1").type, materialx::Type::Vector4);
  EXPECT_FLOAT_EQ(add_node->vector4_inputs.at("in2").w, 2.0f);
  const auto clamp_node = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
    return node.nodedef == "ND_clamp_vector4";
  });
  ASSERT_NE(clamp_node, graph.nodes.end());
  EXPECT_FLOAT_EQ(clamp_node->vector4_inputs.at("high").w, 9.0f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  MathNode *w_minimum = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    if (node->name == "Clamp.W.minimum") {
      w_minimum = dynamic_cast<MathNode *>(node);
    }
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(w_minimum, nullptr);
  EXPECT_EQ(w_minimum->get_math_type(), NODE_MATH_MINIMUM);
  EXPECT_FLOAT_EQ(w_minimum->get_value2(), 9.0f);
  ASSERT_NE(principled, nullptr);
  EXPECT_NE(principled->input("Base Color")->link, nullptr);
}

TEST(materialx_usdshade_reader, reads_vector4_min_max_modulo_and_power_math)
{
  /* Same real MaterialX MATH authority as graph test:
   * stdlib/genglsl/stdlib_genglsl_impl.mtlx declares Vector4 modulo/power/min/max
   * as exact component-wise operations (lines 270-281, 339-350, 417-440). */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Vector4MoreMath"));
  const auto shader = [&](const char *name, const char *id) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
    return result;
  };
  const auto connect = [](pxr::UsdShadeShader &node,
                          const char *input,
                          pxr::UsdShadeShader &source) {
    return node.CreateInput(pxr::TfToken(input), pxr::SdfValueTypeNames->Float4)
        .ConnectToSource(source.ConnectableAPI(), pxr::TfToken("out"));
  };

  pxr::UsdShadeShader input = shader("Input", "ND_constant_vector4");
  input.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(5.0f, 6.0f, 7.0f, 8.0f));
  pxr::UsdShadeShader minimum = shader("Minimum", "ND_min_vector4");
  ASSERT_TRUE(connect(minimum, "in1", input));
  minimum.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(3.0f, 7.0f, 5.0f, 9.0f));
  pxr::UsdShadeShader maximum = shader("MaximumFA", "ND_max_vector4FA");
  ASSERT_TRUE(connect(maximum, "in1", minimum));
  maximum.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(4.0f);
  pxr::UsdShadeShader modulo = shader("Modulo", "ND_modulo_vector4");
  ASSERT_TRUE(connect(modulo, "in1", maximum));
  modulo.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(2.0f, 3.0f, 4.0f, 5.0f));
  pxr::UsdShadeShader power = shader("PowerFA", "ND_power_vector4FA");
  ASSERT_TRUE(connect(power, "in1", modulo));
  power.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(2.0f);

  pxr::UsdShadeShader convert = pxr::UsdShadeShader::Define(
      stage, material.GetPath().AppendChild(pxr::TfToken("RGB")));
  convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector4_color3")));
  convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(power.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, material.GetPath().AppendChild(pxr::TfToken("OpenPBR")));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  bool found_min = false, found_max = false, found_modulo = false, found_power = false;
  for (ShaderNode *node : lowered.nodes) {
    if (const VectorMathNode *math = dynamic_cast<VectorMathNode *>(node)) {
      found_min |= math->get_math_type() == NODE_VECTOR_MATH_MINIMUM;
      found_max |= math->get_math_type() == NODE_VECTOR_MATH_MAXIMUM;
      found_power |= math->get_math_type() == NODE_VECTOR_MATH_POWER;
    }
    if (const MathNode *math = dynamic_cast<MathNode *>(node)) {
      found_modulo |= math->get_math_type() == NODE_MATH_FLOORED_MODULO;
    }
  }
  EXPECT_TRUE(found_min);
  EXPECT_TRUE(found_max);
  EXPECT_TRUE(found_modulo);
  EXPECT_TRUE(found_power);
}

TEST(materialx_usdshade_reader, reads_and_lowers_vector4_unary_math)
{
  /* MaterialX stdlib_defs.mtlx declares these as Vector4 MATH nodedefs, and
   * stdlib/genglsl/stdlib_genglsl_impl.mtlx implements them as direct
   * component-wise shader intrinsics. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Vector4UnaryMath"));
  const auto shader = [&](const char *name, const char *id) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
    return result;
  };

  pxr::UsdShadeShader current = shader("Input", "ND_constant_vector4");
  current.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(0.25f, 0.5f, 0.75f, 1.25f));

  const char *ids[] = {"ND_fract_vector4",
                       "ND_absval_vector4",
                       "ND_floor_vector4",
                       "ND_ceil_vector4",
                       "ND_round_vector4",
                       "ND_sign_vector4",
                       "ND_sin_vector4",
                       "ND_cos_vector4",
                       "ND_tan_vector4",
                       "ND_asin_vector4",
                       "ND_acos_vector4",
                       "ND_sqrt_vector4",
                       "ND_ln_vector4",
                       "ND_exp_vector4"};
  for (const char *id : ids) {
    pxr::UsdShadeShader next = shader(id + 3, id);
    ASSERT_TRUE(next.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                    .ConnectToSource(current.ConnectableAPI(), pxr::TfToken("out")));
    current = next;
  }

  pxr::UsdShadeShader convert = pxr::UsdShadeShader::Define(
      stage, material.GetPath().AppendChild(pxr::TfToken("RGB")));
  convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector4_color3")));
  convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(current.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, material.GetPath().AppendChild(pxr::TfToken("OpenPBR")));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  bool found_fraction = false, found_absolute = false, found_sine = false, found_exp = false;
  MathNode *w_exp = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    const MathNode *math = dynamic_cast<MathNode *>(node);
    if (!math) {
      continue;
    }
    found_fraction |= math->get_math_type() == NODE_MATH_FRACTION;
    found_absolute |= math->get_math_type() == NODE_MATH_ABSOLUTE;
    found_sine |= math->get_math_type() == NODE_MATH_MATERIALX_SINE;
    found_exp |= math->get_math_type() == NODE_MATH_EXPONENT;
    if (node->name == "exp_vector4.W") {
      w_exp = const_cast<MathNode *>(math);
    }
  }
  EXPECT_TRUE(found_fraction);
  EXPECT_TRUE(found_absolute);
  EXPECT_TRUE(found_sine);
  EXPECT_TRUE(found_exp);
  ASSERT_NE(w_exp, nullptr);
  EXPECT_EQ(w_exp->get_math_type(), NODE_MATH_EXPONENT);
}

TEST(materialx_usdshade_reader, reads_and_lowers_vector4_atan2_invert_and_safepower)
{
  /* stdlib_defs.mtlx declares ND_atan2_vector4 and the safepower Vector4
   * family in nodegroup="math"; genglsl/genosl implement them component-wise. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Vector4RemainderMath"));
  const auto shader = [&](const char *name, const char *id) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
    return result;
  };

  pxr::UsdShadeShader source = shader("Source", "ND_constant_vector4");
  source.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(0.25f, 0.5f, 0.75f, 1.25f));
  pxr::UsdShadeShader atan2 = shader("Atan2", "ND_atan2_vector4");
  ASSERT_TRUE(atan2.CreateInput(pxr::TfToken("iny"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(source.ConnectableAPI(), pxr::TfToken("out")));
  atan2.CreateInput(pxr::TfToken("inx"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(1.0f, 2.0f, 3.0f, 4.0f));
  pxr::UsdShadeShader invert = shader("Invert", "ND_invert_vector4FA");
  ASSERT_TRUE(invert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(atan2.ConnectableAPI(), pxr::TfToken("out")));
  invert.CreateInput(pxr::TfToken("amount"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  pxr::UsdShadeShader safepower = shader("SafePower", "ND_safepower_vector4FA");
  ASSERT_TRUE(safepower.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(invert.ConnectableAPI(), pxr::TfToken("out")));
  safepower.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(2.0f);

  pxr::UsdShadeShader convert = pxr::UsdShadeShader::Define(
      stage, material.GetPath().AppendChild(pxr::TfToken("RGB")));
  convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector4_color3")));
  convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(safepower.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, material.GetPath().AppendChild(pxr::TfToken("OpenPBR")));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  std::unordered_map<string, ShaderNode *> lowered_nodes;
  for (ShaderNode *node : lowered.nodes) {
    lowered_nodes[node->name.string()] = node;
  }
  ASSERT_NE(dynamic_cast<MathNode *>(lowered_nodes["Atan2.W"]), nullptr);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered_nodes["Atan2.W"])->get_math_type(), NODE_MATH_ARCTAN2);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered_nodes["Invert.W"]), nullptr);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered_nodes["Invert.W"])->get_math_type(), NODE_MATH_SUBTRACT);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered_nodes["SafePower.W"]), nullptr);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered_nodes["SafePower.W"])->get_math_type(),
            NODE_MATH_MULTIPLY);
}

TEST(materialx_usdshade_reader, reads_and_lowers_smoothstep_adjustment_defaults)
{
  /* Smoothstep adjustment nodes also declare literal defaults for in/low/high.
   * Omitted authored operands must become typed literals so lower() runs the
   * same non-crashing literal path as explicitly authored values. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/SmoothstepDefaults"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };

  struct SmoothCase {
    const char *name;
    const char *nodedef;
    pxr::SdfValueTypeName type;
    materialx::Type output_type;
  };
  const SmoothCase cases[] = {
      {"SmoothColor3", "ND_smoothstep_color3", pxr::SdfValueTypeNames->Color3f, materialx::Type::Color3},
      {"SmoothColor3FA", "ND_smoothstep_color3FA", pxr::SdfValueTypeNames->Color3f, materialx::Type::Color3},
      {"SmoothColor4", "ND_smoothstep_color4", pxr::SdfValueTypeNames->Color4f, materialx::Type::Color4},
      {"SmoothColor4FA", "ND_smoothstep_color4FA", pxr::SdfValueTypeNames->Color4f, materialx::Type::Color4},
      {"SmoothVector4", "ND_smoothstep_vector4", pxr::SdfValueTypeNames->Float4, materialx::Type::Vector4},
      {"SmoothVector4FA", "ND_smoothstep_vector4FA", pxr::SdfValueTypeNames->Float4, materialx::Type::Vector4}};

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  vector<materialx::SelectedOutput> selected;
  for (const SmoothCase &test_case : cases) {
    const pxr::UsdShadeShader smooth = shader(test_case.name, test_case.nodedef, test_case.type);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken(test_case.name), test_case.type)
                    .ConnectToSource(smooth.ConnectableAPI(), pxr::TfToken("out")))
        << test_case.nodedef;
    selected.push_back({smooth.GetPath().GetString(), test_case.nodedef, "out", test_case.output_type});
  }
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  vector<materialx::Link> outputs;
  string error;
  ASSERT_TRUE(materialx::resolve_manifest_outputs(material, "mtlx", selected, &source, &outputs, &error))
      << error;
  ASSERT_EQ(outputs.size(), std::size(cases));

  for (const materialx::Node &node : source.nodes) {
    if (node.nodedef == "ND_smoothstep_color3") {
      EXPECT_EQ(node.color3_inputs.at("in"), zero_float3());
      EXPECT_EQ(node.color3_inputs.at("low"), zero_float3());
      EXPECT_EQ(node.color3_inputs.at("high"), make_float3(1.0f));
    }
    else if (node.nodedef == "ND_smoothstep_color3FA") {
      EXPECT_EQ(node.color3_inputs.at("in"), zero_float3());
      EXPECT_FLOAT_EQ(node.inputs.at("low"), 0.0f);
      EXPECT_FLOAT_EQ(node.inputs.at("high"), 1.0f);
    }
    else if (node.nodedef == "ND_smoothstep_color4") {
      EXPECT_EQ(node.float4_inputs.at("in"), zero_float4());
      EXPECT_EQ(node.float4_inputs.at("low"), zero_float4());
      EXPECT_EQ(node.float4_inputs.at("high"), make_float4(1.0f));
    }
    else if (node.nodedef == "ND_smoothstep_vector4") {
      EXPECT_EQ(node.vector4_inputs.at("in"), zero_float4());
      EXPECT_EQ(node.vector4_inputs.at("low"), zero_float4());
      EXPECT_EQ(node.vector4_inputs.at("high"), make_float4(1.0f));
    }
  }

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
}

/* Batch 30 (b29x geomprop/primvar integer packets): an Integer-output integer
 * predicate whose predicate operand is a connected integer reader selects its
 * literal arms at shader evaluation on the ".float" route. */

TEST(materialx_usdshade_reader, rejects_invalid_extract_color3_without_mutating_graph)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  pxr::UsdShadeShader extract = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/InvalidChannel"));
  pxr::UsdShadeShader color = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/PackedColor"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  extract.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_color3")));
  extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
  extract.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  color.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color3")));
  color.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.2f, 0.4f, 0.6f));
  color.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(
      surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
          .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  graph.nodes.push_back({"sentinel", "unsupported"});
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_FALSE(error.empty());
  ASSERT_EQ(graph.nodes.size(), 1);
  EXPECT_EQ(graph.nodes[0].name, "sentinel");
}

TEST(materialx_usdshade_reader, reads_nested_nodegraph_interfaces_into_shared_graph)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);

  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  const pxr::UsdShadeNodeGraph outer = pxr::UsdShadeNodeGraph::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Outer"));
  const pxr::UsdShadeNodeGraph inner = pxr::UsdShadeNodeGraph::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Outer/Inner"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Outer/OpenPBR"));
  pxr::UsdShadeShader color = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Outer/Inner/BaseColor"));
  pxr::UsdShadeShader multiply = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Outer/Inner/RoughnessMultiply"));
  pxr::UsdShadeShader first = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Outer/Inner/RoughnessFirst"));
  pxr::UsdShadeShader second = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Outer/Inner/RoughnessSecond"));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  color.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color3")));
  color.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.2f, 0.4f, 0.6f));
  color.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  multiply.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_multiply_float")));
  multiply.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  first.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  first.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.8f);
  first.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  second.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  second.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  second.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);

  ASSERT_TRUE(
      inner.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
          .ConnectToSource(pxr::UsdShadeConnectionSourceInfo(
              color.ConnectableAPI(), pxr::TfToken("out"), pxr::UsdShadeAttributeType::Output)));
  ASSERT_TRUE(
      surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
          .ConnectToSource(pxr::UsdShadeConnectionSourceInfo(inner.ConnectableAPI(),
                                                             pxr::TfToken("base_color"),
                                                             pxr::UsdShadeAttributeType::Input)));
  ASSERT_TRUE(multiply.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(first.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(multiply.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(second.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(inner.CreateOutput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(multiply.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(outer.CreateOutput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(inner.ConnectableAPI(), pxr::TfToken("roughness")));
  ASSERT_TRUE(
      surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
          .ConnectToSource(outer.ConnectableAPI(), pxr::TfToken("roughness")));

  ASSERT_TRUE(inner.CreateInput(pxr::TfToken("surface"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(
      inner.CreateOutput(pxr::TfToken("surface"), pxr::SdfValueTypeNames->Token)
          .ConnectToSource(pxr::UsdShadeConnectionSourceInfo(inner.ConnectableAPI(),
                                                             pxr::TfToken("surface"),
                                                             pxr::UsdShadeAttributeType::Input)));
  ASSERT_TRUE(outer.CreateOutput(pxr::TfToken("surface"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(inner.ConnectableAPI(), pxr::TfToken("surface")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(outer.ConnectableAPI(), pxr::TfToken("surface")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  ASSERT_EQ(graph.nodes.size(), 3);
  EXPECT_EQ(graph.nodes[0].nodedef, "ND_constant_color3");
  EXPECT_EQ(graph.nodes[1].nodedef, "ND_multiply_float");
  EXPECT_EQ(graph.nodes[2].nodedef, "ND_open_pbr_surface_surfaceshader");
  EXPECT_EQ(graph.nodes[2].links.at("base_color").source_node, "BaseColor");
  EXPECT_EQ(graph.nodes[2].links.at("specular_roughness").source_node, "RoughnessMultiply");

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(principled, nullptr);
  EXPECT_NE(principled->input("Base Color")->link, nullptr);
  EXPECT_NE(principled->input("Roughness")->link, nullptr);
}

TEST(materialx_usdshade_reader, reads_float_operand_from_nodegraph_interface_literal)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  const pxr::UsdShadeNodeGraph nested = pxr::UsdShadeNodeGraph::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Nested"));
  const pxr::UsdShadeInput scale = nested.CreateInput(pxr::TfToken("densityscale"),
                                                     pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(scale.Set(0.4f));

  pxr::UsdShadeShader multiply = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Nested/Multiply"));
  multiply.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_multiply_float")));
  multiply.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  ASSERT_TRUE(multiply.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(pxr::UsdShadeConnectionSourceInfo(
                      nested.ConnectableAPI(),
                      pxr::TfToken("densityscale"),
                      pxr::UsdShadeAttributeType::Input)));
  multiply.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);

  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Surface"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"),
                                  pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(multiply.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ASSERT_EQ(graph.nodes.size(), 2u);
  EXPECT_EQ(graph.nodes[0].nodedef, "ND_multiply_float");
  EXPECT_FLOAT_EQ(graph.nodes[0].inputs.at("in2"), 0.4f);
  EXPECT_FALSE(graph.nodes[0].links.contains("in2"));

  ASSERT_TRUE(scale.Set(0.6f, pxr::UsdTimeCode(1.0)));
  materialx::Graph rejected;
  rejected.nodes.push_back({"sentinel", "unsupported"});
  error.clear();
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &rejected, &error));
  EXPECT_NE(error.find("time samples"), string::npos) << error;
  ASSERT_EQ(rejected.nodes.size(), 1u);
  EXPECT_EQ(rejected.nodes[0].name, "sentinel");
}

TEST(materialx_authority_pipeline, lowers_canonical_usdshade_through_shared_graph)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);

  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  pxr::UsdShadeShader constant = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/BaseColor"));
  pxr::UsdShadeShader multiply = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/RoughnessMultiply"));
  pxr::UsdShadeShader first = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/RoughnessFirst"));
  pxr::UsdShadeShader second = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/RoughnessSecond"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  constant.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color3")));
  constant.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.2f, 0.4f, 0.6f));
  constant.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(constant.ConnectableAPI(), pxr::TfToken("out")));
  multiply.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_multiply_float")));
  multiply.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  first.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  first.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.8f);
  first.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  second.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  second.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.9f);
  second.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(multiply.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(first.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(multiply.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(second.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(
      surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
          .ConnectToSource(multiply.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  string usda;
  ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&usda));
  const materialx::Authority authority = {
      "9c37e82e-63a1-470d-a704-e0daf9cfd814",
      materialx::usda_sha256_digest(usda),
      ".materialx_usdshade_9c37e82e-63a1-470d-a704-e0daf9cfd814",
      "/Looks/TestMaterial",
      usda,
  };

  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower_usdshade_authority(authority, &graph, &error)) << error;

  ColorNode *color = nullptr;
  MathNode *math = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    color = color ? color : dynamic_cast<ColorNode *>(node);
    math = math ? math : dynamic_cast<MathNode *>(node);
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(color, nullptr);
  ASSERT_NE(math, nullptr);
  ASSERT_NE(principled, nullptr);
  EXPECT_EQ(principled->input("Base Color")->link, color->output("Color"));
  EXPECT_EQ(principled->input("Roughness")->link, math->output("Value"));
  EXPECT_EQ(graph.output()->input("Surface")->link, principled->output("BSDF"));
}

TEST(materialx_usdshade_reader, reads_and_lowers_invert_and_clamp_utility_nodes)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Utilities"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/Utilities").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader scalar_invert =
      shader("ScalarInvert", "ND_invert_float", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader clamp = shader("Clamp", "ND_clamp_float", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader amount =
      shader("Amount", "ND_constant_float", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader input =
      shader("Input", "ND_constant_float", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader low = shader("Low", "ND_constant_float", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader high = shader("High", "ND_constant_float", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader color_invert =
      shader("ColorInvert", "ND_invert_color3", pxr::SdfValueTypeNames->Color3f);
  pxr::UsdShadeShader color_amount =
      shader("ColorAmount", "ND_constant_color3", pxr::SdfValueTypeNames->Color3f);
  pxr::UsdShadeShader color_input =
      shader("ColorInput", "ND_constant_color3", pxr::SdfValueTypeNames->Color3f);

  amount.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  input.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.8f);
  low.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.1f);
  high.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  color_amount.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(1.0f));
  color_input.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
  ASSERT_TRUE(scalar_invert.CreateInput(pxr::TfToken("amount"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(amount.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(scalar_invert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(input.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(clamp.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(scalar_invert.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(clamp.CreateInput(pxr::TfToken("low"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(low.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(clamp.CreateInput(pxr::TfToken("high"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(high.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(color_invert.CreateInput(pxr::TfToken("amount"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color_amount.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(color_invert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color_input.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(clamp.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color_invert.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  const auto scalar_source = std::find_if(source.nodes.begin(), source.nodes.end(),
      [](const materialx::Node &node) { return node.nodedef == "ND_invert_float"; });
  ASSERT_NE(scalar_source, source.nodes.end());
  auto *scalar_native = dynamic_cast<MathNode *>(
      materialx_multiply_named_node(lowered, scalar_source->name));
  ASSERT_NE(scalar_native, nullptr);
  EXPECT_EQ(scalar_native->get_math_type(), NODE_MATH_SUBTRACT);
  for (const bool amount_port : {true, false}) {
    const char *port = amount_port ? "amount" : "in";
    const char *socket = amount_port ? "Value1" : "Value2";
    const float expected = amount_port ? 1.0f : 0.8f;
    const bool linked = scalar_source->links.contains(port);
    ASSERT_NE(linked, scalar_source->inputs.contains(port));
    if (linked) {
      const auto &link = scalar_source->links.at(port);
      EXPECT_EQ(link.type, materialx::Type::Float);
      EXPECT_EQ(link.source_output, "out");
      EXPECT_EQ(link.source_node, amount_port ? "Amount" : "Input");
      const auto producer = std::find_if(source.nodes.begin(), source.nodes.end(),
          [&](const materialx::Node &node) { return node.name == link.source_node; });
      ASSERT_NE(producer, source.nodes.end());
      EXPECT_EQ(producer->nodedef, "ND_constant_float");
      ASSERT_TRUE(producer->outputs.contains("out"));
      EXPECT_EQ(producer->outputs.at("out"), materialx::Type::Float);
      ASSERT_TRUE(producer->inputs.contains("value"));
      EXPECT_FLOAT_EQ(producer->inputs.at("value"), expected);
      ShaderNode *native_producer = materialx_multiply_named_node(lowered, link.source_node);
      ASSERT_NE(native_producer, nullptr);
      EXPECT_EQ(scalar_native->input(socket)->link, native_producer->output("Value"));
    }
    else {
      EXPECT_FLOAT_EQ(scalar_source->inputs.at(port), expected);
      EXPECT_EQ(scalar_native->input(socket)->link, nullptr);
      EXPECT_FLOAT_EQ(amount_port ? scalar_native->get_value1() : scalar_native->get_value2(), expected);
    }
  }
  bool found_clamp = false;
  for (ShaderNode *node : lowered.nodes) {
    if (const auto *candidate = dynamic_cast<ClampNode *>(node)) {
      found_clamp |= candidate->get_clamp_type() == NODE_CLAMP_MINMAX;
    }
  }
  EXPECT_TRUE(found_clamp);
  ShaderNode *amount_native = materialx_multiply_named_node(lowered, "ColorAmount");
  ShaderNode *input_native = materialx_multiply_named_node(lowered, "ColorInput");
  ASSERT_NE(amount_native, nullptr);
  ASSERT_NE(input_native, nullptr);
  expect_materialx_color3_component_edge(lowered, "ColorInvert", false,
      amount_native->output("Color"), input_native->output("Color"), zero_float3(), zero_float3(),
      NODE_MATH_SUBTRACT);
}

TEST(materialx_usdshade_reader, reads_and_lowers_exact_unary_and_float_color_utilities)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ExactUtilities"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/ExactUtilities").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader input = shader("Input", "ND_constant_float", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader absolute = shader("Absolute", "ND_absval_float", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader floor = shader("Floor", "ND_floor_float", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader ceiling = shader("Ceiling", "ND_ceil_float", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader color = shader(
      "Color", "ND_convert_float_color3", pxr::SdfValueTypeNames->Color3f);
  input.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(-1.25f);
  ASSERT_TRUE(absolute.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(input.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(floor.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(absolute.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(ceiling.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(floor.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(color.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(ceiling.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(ceiling.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  bool found_absolute = false, found_floor = false, found_ceil = false, found_color = false;
  for (ShaderNode *node : lowered.nodes) {
    if (const auto *math = dynamic_cast<MathNode *>(node)) {
      found_absolute |= math->get_math_type() == NODE_MATH_ABSOLUTE;
      found_floor |= math->get_math_type() == NODE_MATH_FLOOR;
      found_ceil |= math->get_math_type() == NODE_MATH_CEIL;
    }
    found_color |= dynamic_cast<CombineColorNode *>(node) != nullptr;
  }
  EXPECT_TRUE(found_absolute);
  EXPECT_TRUE(found_floor);
  EXPECT_TRUE(found_ceil);
  EXPECT_TRUE(found_color);
}

TEST(materialx_usdshade_reader, reads_and_lowers_nested_exact_trigonometric_and_exponential_float_nodes)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ExactTrig"));
  const auto shader = [&](const char *name, const char *id) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/ExactTrig").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
    return result;
  };
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/ExactTrig/OpenPBR"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader input = shader("Input", "ND_constant_float");
  pxr::UsdShadeShader sine = shader("Sine", "ND_sin_float");
  pxr::UsdShadeShader cosine = shader("Cosine", "ND_cos_float");
  pxr::UsdShadeShader tangent = shader("Tangent", "ND_tan_float");
  pxr::UsdShadeShader exponent = shader("Exponent", "ND_exp_float");
  input.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  ASSERT_TRUE(sine.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(input.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(cosine.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(sine.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(tangent.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(cosine.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(exponent.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(tangent.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(exponent.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  bool found_sine = false, found_cosine = false, found_tangent = false, found_exponent = false;
  for (ShaderNode *node : lowered.nodes) {
    if (const auto *math = dynamic_cast<MathNode *>(node)) {
      found_sine |= math->get_math_type() == NODE_MATH_MATERIALX_SINE;
      found_cosine |= math->get_math_type() == NODE_MATH_MATERIALX_COSINE;
      found_tangent |= math->get_math_type() == NODE_MATH_TANGENT;
      found_exponent |= math->get_math_type() == NODE_MATH_EXPONENT;
    }
  }
  EXPECT_TRUE(found_sine);
  EXPECT_TRUE(found_cosine);
  EXPECT_TRUE(found_tangent);
  EXPECT_TRUE(found_exponent);
}

TEST(materialx_usdshade_reader, reads_nested_fraction_sign_minimum_and_maximum_float_nodes)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ExactScalarMath"));
  const auto shader = [&](const char *name, const char *id) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/ExactScalarMath").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
    return result;
  };
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/ExactScalarMath/OpenPBR"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader input = shader("Input", "ND_constant_float");
  pxr::UsdShadeShader limit = shader("Limit", "ND_constant_float");
  pxr::UsdShadeShader fraction = shader("Fraction", "ND_fract_float");
  pxr::UsdShadeShader sign = shader("Sign", "ND_sign_float");
  pxr::UsdShadeShader minimum = shader("Minimum", "ND_min_float");
  pxr::UsdShadeShader maximum = shader("Maximum", "ND_max_float");
  input.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(-1.25f);
  limit.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.75f);
  ASSERT_TRUE(fraction.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(input.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(sign.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(fraction.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(minimum.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(fraction.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(minimum.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(limit.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(maximum.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(minimum.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(maximum.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(sign.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(maximum.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  bool found_fraction = false, found_sign = false, found_minimum = false, found_maximum = false;
  for (ShaderNode *node : lowered.nodes) {
    if (const auto *math = dynamic_cast<MathNode *>(node)) {
      found_fraction |= math->get_math_type() == NODE_MATH_FRACTION;
      found_sign |= math->get_math_type() == NODE_MATH_SIGN;
      found_minimum |= math->get_math_type() == NODE_MATH_MINIMUM;
      found_maximum |= math->get_math_type() == NODE_MATH_MAXIMUM;
    }
  }
  EXPECT_TRUE(found_fraction);
  EXPECT_TRUE(found_sign);
  EXPECT_TRUE(found_minimum);
  EXPECT_TRUE(found_maximum);
}

TEST(materialx_usdshade_reader, reads_and_lowers_power_and_modulo_float_nodes)
{
  pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/PowerModulo"));
  const auto shader = [&](const char *name, const char *id) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/PowerModulo").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
    return result;
  };
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/PowerModulo/OpenPBR"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader base = shader("Base", "ND_constant_float");
  base.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(2.5f);
  pxr::UsdShadeShader exponent = shader("Exponent", "ND_constant_float");
  exponent.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(2.0f);
  pxr::UsdShadeShader divisor = shader("Divisor", "ND_constant_float");
  divisor.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(2.0f);
  pxr::UsdShadeShader power = shader("Power", "ND_power_float");
  pxr::UsdShadeShader modulo = shader("Modulo", "ND_modulo_float");

  power.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
      .ConnectToSource(base.ConnectableAPI(), pxr::TfToken("out"));
  power.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
      .ConnectToSource(exponent.ConnectableAPI(), pxr::TfToken("out"));
  modulo.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
      .ConnectToSource(power.ConnectableAPI(), pxr::TfToken("out"));
  modulo.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
      .ConnectToSource(divisor.ConnectableAPI(), pxr::TfToken("out"));
  surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
      .ConnectToSource(modulo.ConnectableAPI(), pxr::TfToken("out"));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  bool found_power = false, found_modulo = false;
  for (ShaderNode *node : lowered.nodes) {
    if (const auto *math = dynamic_cast<MathNode *>(node)) {
      found_power |= math->get_math_type() == NODE_MATH_POWER;
      found_modulo |= math->get_math_type() == NODE_MATH_FLOORED_MODULO;
    }
  }
  EXPECT_TRUE(found_power);
  EXPECT_TRUE(found_modulo);
}

TEST(materialx_usdshade_reader, reads_and_lowers_linked_round_float_node)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/RoundFloat"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/RoundFloat/OpenPBR"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader input = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/RoundFloat/Input"));
  input.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  input.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(1.25f);
  input.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader round = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/RoundFloat/Round"));
  round.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_round_float")));
  round.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(round.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(input.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(round.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  const materialx::Node *round_source = nullptr;
  for (const materialx::Node &node : source.nodes) {
    if (node.nodedef == "ND_round_float") {
      ASSERT_EQ(round_source, nullptr);
      round_source = &node;
    }
  }
  ASSERT_NE(round_source, nullptr);
  /* read_float_operand folds an exact finite ND_constant_float into its
   * consumer literal. The authored USD connection remains unchanged. */
  pxr::SdfPathVector authored_sources;
  ASSERT_TRUE(round.GetInput(pxr::TfToken("in")).GetAttr().GetConnections(&authored_sources));
  ASSERT_EQ(authored_sources.size(), 1);
  EXPECT_EQ(authored_sources[0], input.GetOutput(pxr::TfToken("out")).GetAttr().GetPath());
  pxr::TfToken constant_id;
  ASSERT_TRUE(input.GetShaderId(&constant_id));
  EXPECT_EQ(constant_id, pxr::TfToken("ND_constant_float"));
  const pxr::UsdShadeInput authored_value = input.GetInput(pxr::TfToken("value"));
  ASSERT_TRUE(authored_value);
  EXPECT_EQ(authored_value.GetTypeName(), pxr::SdfValueTypeNames->Float);
  EXPECT_FALSE(authored_value.HasConnectedSource());
  float original_value = 0.0f;
  ASSERT_TRUE(authored_value.Get(&original_value));
  EXPECT_FLOAT_EQ(original_value, 1.25f);
  EXPECT_TRUE(round_source->links.empty());
  ASSERT_EQ(round_source->inputs.size(), 1);
  ASSERT_TRUE(round_source->inputs.count("in"));
  EXPECT_FLOAT_EQ(round_source->inputs.at("in"), 1.25f);
  MathNode *round_result = nullptr;
  MathNode *floor = nullptr;
  MathNode *fraction = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    if (node->name == round_source->name) round_result = dynamic_cast<MathNode *>(node);
    if (node->name == round_source->name + ".nearest.floor") floor = dynamic_cast<MathNode *>(node);
    if (node->name == round_source->name + ".nearest.fraction") fraction = dynamic_cast<MathNode *>(node);
  }
  ASSERT_NE(round_result, nullptr);
  expect_accurate_materialx_round_component(round_result);
  ASSERT_NE(floor, nullptr);
  ASSERT_NE(fraction, nullptr);
  EXPECT_EQ(floor->input("Value1")->link, nullptr);
  EXPECT_EQ(fraction->input("Value1")->link, nullptr);
  EXPECT_FLOAT_EQ(floor->get_value1(), 1.25f);
  EXPECT_FLOAT_EQ(fraction->get_value1(), 1.25f);
}

TEST(materialx_usdshade_reader, reads_and_lowers_linked_sqrt_float_node)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/SqrtFloat"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/SqrtFloat/OpenPBR"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader input = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/SqrtFloat/Input"));
  input.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  input.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(2.25f);
  input.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader sqrt = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/SqrtFloat/Sqrt"));
  sqrt.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_sqrt_float")));
  sqrt.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(sqrt.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(input.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(sqrt.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  bool found_sqrt = false;
  for (ShaderNode *node : lowered.nodes) {
    if (const auto *math = dynamic_cast<MathNode *>(node)) {
      found_sqrt |= math->get_math_type() == NODE_MATH_MATERIALX_SQRT;
    }
  }
  EXPECT_TRUE(found_sqrt);
}

TEST(materialx_usdshade_reader, reads_and_lowers_float_to_vector3_broadcast)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/FloatToVector3"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/FloatToVector3").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader scalar = shader("Scalar", "ND_constant_float", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader convert = shader(
      "Broadcast", "ND_convert_float_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader magnitude = shader(
      "Magnitude", "ND_magnitude_vector3", pxr::SdfValueTypeNames->Float);
  scalar.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.75f);
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(scalar.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(magnitude.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(magnitude.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto broadcast = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
    return node.name == "Broadcast";
  });
  ASSERT_NE(broadcast, graph.nodes.end());
  EXPECT_EQ(broadcast->nodedef, "ND_convert_float_vector3");
  EXPECT_EQ(broadcast->outputs.at("out"), materialx::Type::Vector3);
  EXPECT_EQ(broadcast->links.at("in").type, materialx::Type::Float);
  EXPECT_EQ(broadcast->links.at("in").source_node, "Scalar");

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  CombineXYZNode *native_broadcast = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    native_broadcast = node->name == "Broadcast" ? dynamic_cast<CombineXYZNode *>(node) :
                                                   native_broadcast;
  }
  ASSERT_NE(native_broadcast, nullptr);
  EXPECT_EQ(native_broadcast->input("X")->link, native_broadcast->input("Y")->link);
  EXPECT_EQ(native_broadcast->input("Y")->link, native_broadcast->input("Z")->link);
}

TEST(materialx_usdshade_reader, reads_and_lowers_exact_unary_color3_nodes)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/UnaryColor"));
  const auto shader = [&](const char *name, const char *id) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/UnaryColor").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id))); result.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f); return result;
  };
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/UnaryColor/OpenPBR"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader"))); surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader input = shader("Input", "ND_constant_color3");
  input.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f).Set(pxr::GfVec3f(-1.25f, 2.75f, -0.5f));
  const char *ids[] = {"ND_absval_color3", "ND_floor_color3", "ND_ceil_color3", "ND_fract_color3", "ND_round_color3", "ND_sign_color3"};
  pxr::UsdShadeShader previous = input;
  for (int i = 0; i < 6; i++) {
    pxr::UsdShadeShader node = shader(ids[i], ids[i]);
    ASSERT_TRUE(node.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f).ConnectToSource(previous.ConnectableAPI(), pxr::TfToken("out")));
    previous = node;
  }
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f).ConnectToSource(previous.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal); ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
  materialx::Graph source; string error; ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered; ASSERT_TRUE(materialx::lower(source, &lowered));
  for (const NodeMathType type : {NODE_MATH_ABSOLUTE, NODE_MATH_FLOOR, NODE_MATH_CEIL, NODE_MATH_FRACTION, NODE_MATH_ROUND, NODE_MATH_SIGN}) {
    int count = 0; for (ShaderNode *node : lowered.nodes) if (const auto *math = dynamic_cast<MathNode *>(node)) count += math->get_math_type() == type;
    const int expected_count = type == NODE_MATH_ROUND ? 0 :
                               (type == NODE_MATH_FLOOR || type == NODE_MATH_FRACTION) ? 6 : 3;
    EXPECT_EQ(count, expected_count) << type;
  }
  int round_components_checked = 0;
  for (const materialx::Node &round_source : source.nodes) {
    if (round_source.nodedef != "ND_round_color3") continue;
    for (const char *channel : {"Red", "Green", "Blue"}) {
      MathNode *result = nullptr;
      for (ShaderNode *node : lowered.nodes) {
        if (node->name == round_source.name + "." + channel) result = dynamic_cast<MathNode *>(node);
      }
      expect_accurate_materialx_round_component(result);
      round_components_checked++;
    }
  }
  EXPECT_EQ(round_components_checked, 3);
}

TEST(materialx_usdshade_reader, reads_and_lowers_shard0_unary_color3_literal_operands)
{
  struct UnaryColorCase {
    const char *nodedef;
    NodeMathType math_type;
  };
  const UnaryColorCase cases[] = {{"ND_absval_color3", NODE_MATH_ABSOLUTE},
                                  {"ND_ceil_color3", NODE_MATH_CEIL},
                                  {"ND_fract_color3", NODE_MATH_FRACTION},
                                  {"ND_round_color3", NODE_MATH_ROUND},
                                  {"ND_sign_color3", NODE_MATH_SIGN}};

  for (const UnaryColorCase &test_case : cases) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::SdfPath root("/Looks/UnaryColorLiteral");
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
    pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
        stage, root.AppendChild(pxr::TfToken("OpenPBR")));
    pxr::UsdShadeShader unary = pxr::UsdShadeShader::Define(
        stage, root.AppendChild(pxr::TfToken("UnderTest")));

    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                    .ConnectToSource(unary.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

    unary.CreateIdAttr(pxr::VtValue(pxr::TfToken(test_case.nodedef)));
    unary.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f)
        .Set(pxr::GfVec3f(-1.25f, 2.75f, -0.5f));
    unary.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

    materialx::Graph source;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error))
        << test_case.nodedef << ": " << error;
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(source, &lowered, &error)) << test_case.nodedef << ": " << error;

    SeparateColorNode *separate = nullptr;
    int channel_math_count = 0;
    for (ShaderNode *node : lowered.nodes) {
      separate = node->name == "UnderTest.separate" ? dynamic_cast<SeparateColorNode *>(node) : separate;
      if (const MathNode *math = dynamic_cast<MathNode *>(node)) {
        channel_math_count += math->get_math_type() == test_case.math_type;
      }
    }
    ASSERT_NE(separate, nullptr) << test_case.nodedef;
    EXPECT_EQ(separate->get_color(), make_float3(-1.25f, 2.75f, -0.5f))
        << test_case.nodedef;
    EXPECT_EQ(separate->input("Color")->link, nullptr) << test_case.nodedef;
    EXPECT_EQ(channel_math_count, test_case.math_type == NODE_MATH_ROUND ? 0 : 3)
        << test_case.nodedef;
    if (test_case.math_type == NODE_MATH_ROUND) {
      for (const char *channel : {"Red", "Green", "Blue"}) {
        MathNode *result = nullptr;
        for (ShaderNode *node : lowered.nodes) {
          if (node->name == string("UnderTest.") + channel) result = dynamic_cast<MathNode *>(node);
        }
        expect_accurate_materialx_round_component(result);
        ASSERT_NE(result, nullptr);
        ASSERT_NE(result->input("Value1")->link, nullptr);
        MathNode *floor = dynamic_cast<MathNode *>(result->input("Value1")->link->parent);
        ASSERT_NE(floor, nullptr);
        ASSERT_NE(floor->input("Value1")->link, nullptr);
        EXPECT_EQ(floor->input("Value1")->link->parent, separate);
        EXPECT_EQ(floor->input("Value1")->link, separate->output(channel));
      }
    }
  }
}

/* Real-world MaterialX documents (e.g. ones exercising ND_normal_vector3, ND_texcoord_vector2,
 * ND_UsdPrimvarReader_float, ND_geomcolor_color4) author a <convert> node with no
 * explicit `nodedef=` attribute feeding standard_surface's `base_color`. The literal MaterialX
 * document tag for that node is just "convert", so a structural MaterialX-to-USD translation
 * that derives the id from the tag ("ND_" + tag when no nodedef is given)
 * authors `info:id = "ND_convert"` -- a generic, untyped id, not one of the
 * specific `ND_convert_<T>_color3` ids this reader already recognized. Real MaterialX resolves
 * this generic `<convert>` node to a concrete nodedef by the types of its connected `in` source
 * and its own declared output type; this reader must do the same at the UsdShade level using the
 * `in` input's declared USD type, then reuse the exact same verified per-type lowering the typed
 * ids already use below. */
TEST(materialx_usdshade_reader, reads_generic_convert_node_by_resolving_vector3_source_type)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/GenericConvertVector3"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/GenericConvertVector3").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id))); result.CreateOutput(pxr::TfToken("out"), type); return result;
  };
  pxr::UsdShadeShader surface = shader("Surface", "ND_standard_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader under_test = shader("under_test", "ND_constant_vector3", pxr::SdfValueTypeNames->Float3);
  under_test.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
  pxr::UsdShadeShader convert = shader("display_value", "ND_convert", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(under_test.ConnectableAPI(), pxr::TfToken("out")));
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
  EXPECT_EQ(resolved->nodedef, "ND_convert_vector3_color3");
  EXPECT_EQ(resolved->outputs.at("out"), materialx::Type::Color3);
  EXPECT_EQ(resolved->links.at("in").source_node, "under_test");

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
}

TEST(materialx_usdshade_reader, reads_generic_convert_node_by_resolving_vector2_source_type)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/GenericConvertVector2"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/GenericConvertVector2").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id))); result.CreateOutput(pxr::TfToken("out"), type); return result;
  };
  pxr::UsdShadeShader surface = shader("Surface", "ND_standard_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader under_test = shader("under_test", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
  under_test.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.75f));
  pxr::UsdShadeShader convert = shader("display_value", "ND_convert", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(under_test.ConnectableAPI(), pxr::TfToken("out")));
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
  EXPECT_EQ(resolved->nodedef, "ND_convert_vector2_color3");
  EXPECT_EQ(resolved->outputs.at("out"), materialx::Type::Color3);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
}

TEST(materialx_usdshade_reader, reads_generic_convert_node_by_resolving_float_source_type)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/GenericConvertFloat"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/GenericConvertFloat").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id))); result.CreateOutput(pxr::TfToken("out"), type); return result;
  };
  pxr::UsdShadeShader surface = shader("Surface", "ND_standard_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader scalar = shader("under_test", "ND_constant_float", pxr::SdfValueTypeNames->Float);
  scalar.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.42f);
  pxr::UsdShadeShader convert = shader("display_value", "ND_convert", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(scalar.ConnectableAPI(), pxr::TfToken("out")));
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
  EXPECT_EQ(resolved->nodedef, "ND_convert_float_color3");
  EXPECT_EQ(resolved->outputs.at("out"), materialx::Type::Color3);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  CombineColorNode *broadcast = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    broadcast = node->name == "display_value" ? dynamic_cast<CombineColorNode *>(node) : broadcast;
  }
  ASSERT_NE(broadcast, nullptr);
  EXPECT_EQ(broadcast->input("Red")->link, broadcast->input("Green")->link);
  EXPECT_EQ(broadcast->input("Green")->link, broadcast->input("Blue")->link);
}

TEST(materialx_usdshade_reader, reads_boolean_and_integer_to_numeric_vector_converts)
{
  for (const auto &[look_name, source_nodedef, convert_nodedef, source_type, expected_type, output_usd_type, output_type] :
       {std::tuple{"BooleanToFloat",
                   "ND_constant_boolean",
                   "ND_convert_boolean_float",
                   pxr::SdfValueTypeNames->Bool,
                   materialx::Type::Boolean,
                   pxr::SdfValueTypeNames->Float,
                   materialx::Type::Float},
        std::tuple{"IntegerToFloat",
                   "ND_constant_integer",
                   "ND_convert_integer_float",
                   pxr::SdfValueTypeNames->Int,
                   materialx::Type::Integer,
                   pxr::SdfValueTypeNames->Float,
                   materialx::Type::Float},
        std::tuple{"BooleanToVector2",
                   "ND_constant_boolean",
                   "ND_convert_boolean_vector2",
                   pxr::SdfValueTypeNames->Bool,
                   materialx::Type::Boolean,
                   pxr::SdfValueTypeNames->Float2,
                   materialx::Type::Vector2},
        std::tuple{"IntegerToVector2",
                   "ND_constant_integer",
                   "ND_convert_integer_vector2",
                   pxr::SdfValueTypeNames->Int,
                   materialx::Type::Integer,
                   pxr::SdfValueTypeNames->Float2,
                   materialx::Type::Vector2},
        std::tuple{"BooleanToVector3",
                   "ND_constant_boolean",
                   "ND_convert_boolean_vector3",
                   pxr::SdfValueTypeNames->Bool,
                   materialx::Type::Boolean,
                   pxr::SdfValueTypeNames->Float3,
                   materialx::Type::Vector3},
        std::tuple{"IntegerToVector3",
                   "ND_constant_integer",
                   "ND_convert_integer_vector3",
                   pxr::SdfValueTypeNames->Int,
                   materialx::Type::Integer,
                   pxr::SdfValueTypeNames->Float3,
                   materialx::Type::Vector3},
        std::tuple{"BooleanToVector4",
                   "ND_constant_boolean",
                   "ND_convert_boolean_vector4",
                   pxr::SdfValueTypeNames->Bool,
                   materialx::Type::Boolean,
                   pxr::SdfValueTypeNames->Float4,
                   materialx::Type::Vector4},
        std::tuple{"IntegerToVector4",
                   "ND_constant_integer",
                   "ND_convert_integer_vector4",
                   pxr::SdfValueTypeNames->Int,
                   materialx::Type::Integer,
                   pxr::SdfValueTypeNames->Float4,
                   materialx::Type::Vector4}})
  {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::SdfPath look_path(string("/Looks/") + look_name);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, look_path);
    pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
        stage, look_path.AppendChild(pxr::TfToken("Surface")));
    pxr::UsdShadeShader source_shader = pxr::UsdShadeShader::Define(
        stage, look_path.AppendChild(pxr::TfToken("under_test")));
    pxr::UsdShadeShader convert = pxr::UsdShadeShader::Define(
        stage, look_path.AppendChild(pxr::TfToken("display_value")));

    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_standard_surface_surfaceshader")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    source_shader.CreateIdAttr(pxr::VtValue(pxr::TfToken(source_nodedef)));
    if (expected_type == materialx::Type::Boolean) {
      source_shader.CreateInput(pxr::TfToken("value"), source_type).Set(true);
    }
    else {
      source_shader.CreateInput(pxr::TfToken("value"), source_type).Set(7);
    }
    source_shader.CreateOutput(pxr::TfToken("out"), source_type);
    convert.CreateIdAttr(pxr::VtValue(pxr::TfToken(convert_nodedef)));
    ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), source_type)
                    .ConnectToSource(source_shader.ConnectableAPI(), pxr::TfToken("out")));
    convert.CreateOutput(pxr::TfToken("out"), output_usd_type);
    if (output_type == materialx::Type::Float) {
      ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                      .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
    }
    else {
      pxr::UsdShadeShader display_rgb = pxr::UsdShadeShader::Define(
          stage, look_path.AppendChild(pxr::TfToken("display_rgb")));
      display_rgb.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert")));
      ASSERT_TRUE(display_rgb.CreateInput(pxr::TfToken("in"), output_usd_type)
                      .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
      display_rgb.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
      ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                      .ConnectToSource(display_rgb.ConnectableAPI(), pxr::TfToken("out")));
    }
    const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                      pxr::TfToken("out")));

    materialx::Graph source;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
    const auto resolved = std::find_if(source.nodes.begin(), source.nodes.end(), [](const materialx::Node &node) {
      return node.name == "display_value";
    });
    ASSERT_NE(resolved, source.nodes.end());
    EXPECT_EQ(resolved->nodedef, convert_nodedef);
    EXPECT_EQ(resolved->links.at("in").type, expected_type);
    EXPECT_EQ(resolved->outputs.at("out"), output_type);

    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(source, &lowered));
  }
}

TEST(materialx_usdshade_reader, reads_literal_integer_to_float_convert)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/LiteralIntegerToFloat"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/LiteralIntegerToFloat/Surface"));
  pxr::UsdShadeShader convert = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/LiteralIntegerToFloat/IntegerToFloat"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_standard_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_integer_float")));
  convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Int).Set(7);
  convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
    return node.name == "IntegerToFloat";
  });
  ASSERT_NE(found, graph.nodes.end());
  EXPECT_EQ(found->nodedef, "ND_convert_integer_float");
  EXPECT_EQ(found->int_inputs.at("in"), 7);
  EXPECT_FALSE(found->links.contains("in"));
  EXPECT_EQ(found->outputs.at("out"), materialx::Type::Float);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_generic_convert_from_usdprimvarreader_vector4_to_color3)
{
  expect_generic_convert_attribute_to_color3("GenericConvertUsdPrimvarVector4",
                                             "ND_UsdPrimvarReader_vector4",
                                             "ND_convert_vector4_color3",
                                             pxr::SdfValueTypeNames->Float4,
                                             materialx::Type::Vector4,
                                             "varname",
                                             "weights");
}

TEST(materialx_usdshade_reader, reads_generic_convert_from_geompropvalue_vector4_to_color3)
{
  expect_generic_convert_attribute_to_color3("GenericConvertGeompropVector4",
                                             "ND_geompropvalue_vector4",
                                             "ND_convert_vector4_color3",
                                             pxr::SdfValueTypeNames->Float4,
                                             materialx::Type::Vector4,
                                             "geomprop",
                                             "weights");
}

TEST(materialx_usdshade_reader, reads_smoothstep_float_with_nested_typed_link)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Smoothstep"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Smoothstep/OpenPBR"));
  pxr::UsdShadeShader value = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Smoothstep/Value"));
  pxr::UsdShadeShader smoothstep = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Smoothstep/Smoothstep"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  value.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_multiply_float")));
  value.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  value.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  value.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  smoothstep.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_smoothstep_float")));
  smoothstep.CreateInput(pxr::TfToken("low"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  smoothstep.CreateInput(pxr::TfToken("high"), pxr::SdfValueTypeNames->Float).Set(0.75f);
  ASSERT_TRUE(smoothstep.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(value.ConnectableAPI(), pxr::TfToken("out")));
  smoothstep.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(smoothstep.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_EQ(source.nodes.size(), 3);
  EXPECT_EQ(source.nodes[1].nodedef, "ND_smoothstep_float");
  EXPECT_EQ(source.nodes[1].links.at("in").source_node, "Value");
  EXPECT_FLOAT_EQ(source.nodes[1].inputs.at("low"), 0.25f);
  EXPECT_FLOAT_EQ(source.nodes[1].inputs.at("high"), 0.75f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  MapRangeNode *range = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    range = node->name == "Smoothstep" ? dynamic_cast<MapRangeNode *>(node) : range;
  }
  ASSERT_NE(range, nullptr);
  EXPECT_EQ(range->get_range_type(), NODE_MAP_RANGE_SMOOTHSTEP);
  EXPECT_EQ(range->input("Value")->link->parent->name, "Value");
}

TEST(materialx_usdshade_reader, reads_and_lowers_dynamic_smoothstep_float_edges)
{
  const auto stage = pxr::UsdStage::CreateInMemory();
  const auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/Material"));
  auto make_shader = [&](const char *name, const char *id) {
    auto shader = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    shader.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    shader.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
    return shader;
  };
  auto low = make_shader("Low", "ND_add_float");
  low.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).Set(0.125f);
  low.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(0.125f);
  auto high = make_shader("High", "ND_add_float");
  high.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  high.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  auto step = make_shader("Step", "ND_smoothstep_float");
  step.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  ASSERT_TRUE(step.CreateInput(pxr::TfToken("low"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(low.GetOutput(pxr::TfToken("out"))));
  ASSERT_TRUE(step.CreateInput(pxr::TfToken("high"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(high.GetOutput(pxr::TfToken("out"))));
  auto surface = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(
                                                        pxr::TfToken("Surface")));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"),
                                  pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(step.GetOutput(pxr::TfToken("out"))));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                  .ConnectToSource(surface.GetOutput(pxr::TfToken("out"))));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const auto found = std::find_if(source.nodes.begin(), source.nodes.end(),
                                  [](const materialx::Node &node) {
                                    return node.nodedef == "ND_smoothstep_float";
                                  });
  ASSERT_NE(found, source.nodes.end());
  EXPECT_EQ(found->links.at("low").source_node, "Low");
  EXPECT_EQ(found->links.at("high").source_node, "High");
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  MapRangeNode *range = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    range = node->name == "Step" ? dynamic_cast<MapRangeNode *>(node) : range;
  }
  ASSERT_NE(range, nullptr);
  ASSERT_NE(range->input("From Min")->link, nullptr);
  ASSERT_NE(range->input("From Max")->link, nullptr);
  EXPECT_EQ(range->input("From Min")->link->parent->name, "Low");
  EXPECT_EQ(range->input("From Max")->link->parent->name, "High");
}

TEST(materialx_usdshade_reader, reads_absent_modulo_and_trianglewave_float_nodedef_defaults)
{
  struct Case {
    const char *nodedef;
    const char *authored_port;
    float authored_value;
    float expected_in1;
    float expected_in2;
  };
  const Case cases[] = {
      {"ND_modulo_float", nullptr, 0.0f, 0.0f, 1.0f},
      {"ND_modulo_float", "in1", -1.25f, -1.25f, 1.0f},
      {"ND_modulo_float", "in2", 2.5f, 0.0f, 2.5f},
      {"ND_trianglewave_float", nullptr, 0.0f, 0.0f, 0.0f},
  };
  for (const Case &test : cases) {
    SCOPED_TRACE(string(test.nodedef) + "/" + (test.authored_port ? test.authored_port : "absent"));
    const auto stage = pxr::UsdStage::CreateInMemory();
    const auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/Material"));
    auto shader = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/Material/UnderTest"));
    shader.CreateIdAttr(pxr::VtValue(pxr::TfToken(test.nodedef)));
    shader.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
    if (test.authored_port) {
      shader.CreateInput(pxr::TfToken(test.authored_port), pxr::SdfValueTypeNames->Float)
          .Set(test.authored_value);
    }
    auto surface = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/Material/Surface"));
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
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
    EXPECT_FLOAT_EQ(found->inputs.at(test.nodedef == string("ND_modulo_float") ? "in1" : "in"),
                    test.expected_in1);
    if (test.nodedef == string("ND_modulo_float")) {
      EXPECT_FLOAT_EQ(found->inputs.at("in2"), test.expected_in2);
    }
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(source, &lowered));
  }
}

TEST(materialx_usdshade_reader, reads_absent_smoothstep_float_nodedef_defaults)
{
  const auto stage = pxr::UsdStage::CreateInMemory();
  const auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/Material"));
  auto step = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/Material/Step"));
  step.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_smoothstep_float")));
  step.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  auto surface = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/Material/Surface"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"),
                                  pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(step.GetOutput(pxr::TfToken("out"))));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                  .ConnectToSource(surface.GetOutput(pxr::TfToken("out"))));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const auto found = std::find_if(source.nodes.begin(), source.nodes.end(),
                                  [](const materialx::Node &node) {
                                    return node.nodedef == "ND_smoothstep_float";
                                  });
  ASSERT_NE(found, source.nodes.end());
  EXPECT_FLOAT_EQ(found->inputs.at("in"), 0.0f);
  EXPECT_FLOAT_EQ(found->inputs.at("low"), 0.0f);
  EXPECT_FLOAT_EQ(found->inputs.at("high"), 1.0f);
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
}

TEST(materialx_usdshade_reader, reads_constant_linked_smoothstep_edges)
{
  const auto stage = pxr::UsdStage::CreateInMemory();
  const auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/Material"));
  auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    auto result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  auto low = shader("Low", "ND_constant_float", pxr::SdfValueTypeNames->Float);
  auto high = shader("High", "ND_constant_float", pxr::SdfValueTypeNames->Float);
  low.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(-1.0f);
  high.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(2.0f);
  auto step = shader("Step", "ND_smoothstep_float", pxr::SdfValueTypeNames->Float);
  step.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  ASSERT_TRUE(step.CreateInput(pxr::TfToken("low"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(low.GetOutput(pxr::TfToken("out"))));
  ASSERT_TRUE(step.CreateInput(pxr::TfToken("high"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(high.GetOutput(pxr::TfToken("out"))));
  auto surface = shader("Surface", "ND_open_pbr_surface_surfaceshader",
                        pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"),
                                  pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(step.GetOutput(pxr::TfToken("out"))));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                  .ConnectToSource(surface.GetOutput(pxr::TfToken("out"))));
  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const auto found = std::find_if(source.nodes.begin(), source.nodes.end(),
                                  [](const materialx::Node &node) {
                                    return node.nodedef == "ND_smoothstep_float";
                                  });
  ASSERT_NE(found, source.nodes.end());
  EXPECT_FLOAT_EQ(found->inputs.at("low"), -1.0f);
  EXPECT_FLOAT_EQ(found->inputs.at("high"), 2.0f);
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_literal_float_remap_and_range)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Range"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Range/OpenPBR"));
  pxr::UsdShadeShader value = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Range/Value"));
  pxr::UsdShadeShader remap = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Range/Remap"));
  pxr::UsdShadeShader range = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Range/Range"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  value.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_multiply_float")));
  value.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  value.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  value.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  remap.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_remap_float")));
  ASSERT_TRUE(remap.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(value.ConnectableAPI(), pxr::TfToken("out")));
  for (const auto &[name, value] : {std::pair{"inlow", -1.0f},
                                    {"inhigh", 1.0f},
                                    {"outlow", 0.25f},
                                    {"outhigh", 0.75f}})
  {
    remap.CreateInput(pxr::TfToken(name), pxr::SdfValueTypeNames->Float).Set(value);
  }
  remap.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  range.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_range_float")));
  ASSERT_TRUE(range.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(remap.ConnectableAPI(), pxr::TfToken("out")));
  for (const auto &[name, value] : {std::pair{"inlow", 0.0f},
                                    {"inhigh", 1.0f},
                                    {"gamma", 1.0f},
                                    {"outlow", 0.2f},
                                    {"outhigh", 0.8f}})
  {
    range.CreateInput(pxr::TfToken(name), pxr::SdfValueTypeNames->Float).Set(value);
  }
  range.CreateInput(pxr::TfToken("doclamp"), pxr::SdfValueTypeNames->Bool).Set(true);
  range.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"),
                                  pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(range.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_EQ(source.nodes.size(), 4);
  EXPECT_EQ(source.nodes[1].nodedef, "ND_remap_float");
  EXPECT_EQ(source.nodes[2].nodedef, "ND_range_float");
  EXPECT_EQ(source.nodes[2].int_inputs.at("doclamp"), 1);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  MapRangeNode *remap_node = nullptr;
  MapRangeNode *range_node = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    remap_node = node->name == "Remap" ? dynamic_cast<MapRangeNode *>(node) : remap_node;
    range_node = node->name == "Range" ? dynamic_cast<MapRangeNode *>(node) : range_node;
  }
  ASSERT_NE(remap_node, nullptr);
  ASSERT_NE(range_node, nullptr);
  EXPECT_EQ(remap_node->get_range_type(), NODE_MAP_RANGE_LINEAR);
  EXPECT_FALSE(remap_node->get_clamp());
  ASSERT_NE(remap_node->input("Value")->link, nullptr);
  EXPECT_EQ(remap_node->input("Value")->link->parent->name, "Value");
  EXPECT_TRUE(range_node->get_clamp());
  ASSERT_NE(range_node->input("Value")->link, nullptr);
  EXPECT_EQ(range_node->input("Value")->link->parent->name, "Remap");
}

TEST(materialx_usdshade_reader, rejects_degenerate_or_dynamic_float_range_without_mutating_graph)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/InvalidRange"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/InvalidRange/OpenPBR"));
  pxr::UsdShadeShader range = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/InvalidRange/Range"));
  pxr::UsdShadeShader value = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/InvalidRange/Value"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  range.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_range_float")));
  range.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  range.CreateInput(pxr::TfToken("inlow"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  range.CreateInput(pxr::TfToken("inhigh"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  range.CreateInput(pxr::TfToken("gamma"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  range.CreateInput(pxr::TfToken("outlow"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  range.CreateInput(pxr::TfToken("outhigh"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  range.CreateInput(pxr::TfToken("doclamp"), pxr::SdfValueTypeNames->Bool).Set(false);
  range.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"),
                                  pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(range.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  graph.nodes.push_back({"sentinel", "unsupported"});
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("inlow != inhigh"), string::npos) << error;
  ASSERT_EQ(graph.nodes.size(), 1);
  EXPECT_EQ(graph.nodes[0].name, "sentinel");

  range.GetInput(pxr::TfToken("inhigh")).Set(1.0f);
  value.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  value.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  value.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(range.GetInput(pxr::TfToken("gamma")).ConnectToSource(
      value.ConnectableAPI(), pxr::TfToken("out")));
  error.clear();
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("finite non-zero gamma"), string::npos) << error;
  ASSERT_EQ(graph.nodes.size(), 1);
  EXPECT_EQ(graph.nodes[0].name, "sentinel");
}

TEST(materialx_usdshade_reader, reads_range_float_with_default_gamma)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/DefaultGammaRange"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/DefaultGammaRange/OpenPBR"));
  pxr::UsdShadeShader range = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/DefaultGammaRange/Range"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  range.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_range_float")));
  range.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  range.CreateInput(pxr::TfToken("inlow"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  range.CreateInput(pxr::TfToken("inhigh"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  range.CreateInput(pxr::TfToken("outlow"), pxr::SdfValueTypeNames->Float).Set(0.2f);
  range.CreateInput(pxr::TfToken("outhigh"), pxr::SdfValueTypeNames->Float).Set(0.8f);
  range.CreateInput(pxr::TfToken("doclamp"), pxr::SdfValueTypeNames->Bool).Set(true);
  range.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"),
                                  pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(range.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto node = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
    return node.nodedef == "ND_range_float";
  });
  ASSERT_NE(node, graph.nodes.end());
  EXPECT_FLOAT_EQ(node->inputs.at("gamma"), 1.0f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_exact_vector2_float_multiply)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/Vector2FloatMultiply"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/Vector2FloatMultiply").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id))); result.CreateOutput(pxr::TfToken("out"), type); return result;
  };
  pxr::UsdShadeShader surface = shader("OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader input = shader("Input", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader multiply = shader("Multiply", "ND_multiply_vector2FA", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader extract = shader("Extract", "ND_extract_vector2", pxr::SdfValueTypeNames->Float);
  input.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(1.0f, 2.0f));
  ASSERT_TRUE(multiply.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float2).ConnectToSource(input.ConnectableAPI(), pxr::TfToken("out")));
  multiply.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(2.5f);
  extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
  ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2).ConnectToSource(multiply.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float).ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
  materialx::Graph source; string error; ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered; ASSERT_TRUE(materialx::lower(source, &lowered));
  expect_materialx_vector_fa_multiply(lowered, "Multiply", "Input", 2, 2.5f);
}

TEST(materialx_usdshade_reader, reads_and_lowers_exact_vector2_float_add_and_subtract)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Vector2FloatAddSubtract"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/Vector2FloatAddSubtract").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader surface = shader("OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader input = shader("Input", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader scalar = shader("Scalar", "ND_constant_float", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader add = shader("Add", "ND_add_vector2FA", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader subtract = shader("Subtract", "ND_subtract_vector2FA", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader extract = shader("Extract", "ND_extract_vector2", pxr::SdfValueTypeNames->Float);
  input.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(1.0f, 2.0f));
  scalar.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(2.5f);
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float2).ConnectToSource(input.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).ConnectToSource(scalar.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(subtract.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float2).ConnectToSource(add.ConnectableAPI(), pxr::TfToken("out")));
  subtract.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
  ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2).ConnectToSource(subtract.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float).ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  VectorMathNode *add_math = nullptr;
  VectorMathNode *subtract_math = nullptr;
  CombineXYZNode *broadcast = nullptr;
  CombineXYZNode *subtract_repack = nullptr;
  for (ShaderNode *node : lowered.nodes) {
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

TEST(materialx_usdshade_reader, reads_and_lowers_exact_minimum_and_maximum_vector2_nodes)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory(); ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/MinMaxVector2"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) { pxr::UsdShadeShader r = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/MinMaxVector2").AppendChild(pxr::TfToken(name))); r.CreateIdAttr(pxr::VtValue(pxr::TfToken(id))); r.CreateOutput(pxr::TfToken("out"), type); return r; };
  pxr::UsdShadeShader surface = shader("OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token), a = shader("A", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2), b = shader("B", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2), minimum = shader("Min", "ND_min_vector2", pxr::SdfValueTypeNames->Float2), maximum = shader("Max", "ND_max_vector2", pxr::SdfValueTypeNames->Float2), extract = shader("Extract", "ND_extract_vector2", pxr::SdfValueTypeNames->Float);
  a.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(-1, 2)); b.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(3, 1));
  ASSERT_TRUE(minimum.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float2).ConnectToSource(a.ConnectableAPI(), pxr::TfToken("out"))); ASSERT_TRUE(minimum.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float2).ConnectToSource(b.ConnectableAPI(), pxr::TfToken("out"))); ASSERT_TRUE(maximum.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float2).ConnectToSource(minimum.ConnectableAPI(), pxr::TfToken("out"))); ASSERT_TRUE(maximum.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float2).ConnectToSource(b.ConnectableAPI(), pxr::TfToken("out")));
  extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0); ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2).ConnectToSource(maximum.ConnectableAPI(), pxr::TfToken("out"))); ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float).ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out"))); const pxr::TfToken context("mtlx", pxr::TfToken::Immortal); ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
  materialx::Graph source; string error; ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error; ShaderGraph lowered; ASSERT_TRUE(materialx::lower(source, &lowered)); bool found_min = false, found_max = false; for (ShaderNode *node : lowered.nodes) { const VectorMathNode *math = dynamic_cast<VectorMathNode *>(node); if (math) { found_min |= math->get_math_type() == NODE_VECTOR_MATH_MINIMUM; found_max |= math->get_math_type() == NODE_VECTOR_MATH_MAXIMUM; } } EXPECT_TRUE(found_min); EXPECT_TRUE(found_max);
}

TEST(materialx_usdshade_reader, reads_and_lowers_exact_unary_vector2_utilities)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory(); ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/UnaryVector2"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) { pxr::UsdShadeShader r = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/UnaryVector2").AppendChild(pxr::TfToken(name))); r.CreateIdAttr(pxr::VtValue(pxr::TfToken(id))); r.CreateOutput(pxr::TfToken("out"), type); return r; };
  pxr::UsdShadeShader surface=shader("OpenPBR","ND_open_pbr_surface_surfaceshader",pxr::SdfValueTypeNames->Token), input=shader("Input","ND_constant_vector2",pxr::SdfValueTypeNames->Float2), absval=shader("Abs","ND_absval_vector2",pxr::SdfValueTypeNames->Float2), floor=shader("Floor","ND_floor_vector2",pxr::SdfValueTypeNames->Float2), ceil=shader("Ceil","ND_ceil_vector2",pxr::SdfValueTypeNames->Float2), fract=shader("Fract","ND_fract_vector2",pxr::SdfValueTypeNames->Float2), extract=shader("Extract","ND_extract_vector2",pxr::SdfValueTypeNames->Float);
  input.CreateInput(pxr::TfToken("value"),pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(-1.25f,2.75f));
  ASSERT_TRUE(absval.CreateInput(pxr::TfToken("in"),pxr::SdfValueTypeNames->Float2).ConnectToSource(input.ConnectableAPI(),pxr::TfToken("out"))); ASSERT_TRUE(floor.CreateInput(pxr::TfToken("in"),pxr::SdfValueTypeNames->Float2).ConnectToSource(absval.ConnectableAPI(),pxr::TfToken("out"))); ASSERT_TRUE(ceil.CreateInput(pxr::TfToken("in"),pxr::SdfValueTypeNames->Float2).ConnectToSource(floor.ConnectableAPI(),pxr::TfToken("out"))); ASSERT_TRUE(fract.CreateInput(pxr::TfToken("in"),pxr::SdfValueTypeNames->Float2).ConnectToSource(ceil.ConnectableAPI(),pxr::TfToken("out")));
  extract.CreateInput(pxr::TfToken("index"),pxr::SdfValueTypeNames->Int).Set(0); ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"),pxr::SdfValueTypeNames->Float2).ConnectToSource(fract.ConnectableAPI(),pxr::TfToken("out"))); ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"),pxr::SdfValueTypeNames->Float).ConnectToSource(extract.ConnectableAPI(),pxr::TfToken("out"))); const pxr::TfToken context("mtlx",pxr::TfToken::Immortal); ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),pxr::TfToken("out")));
  materialx::Graph source; string error; ASSERT_TRUE(materialx::read_usdshade_graph(material,&source,&error))<<error; ShaderGraph lowered; ASSERT_TRUE(materialx::lower(source,&lowered)); bool a=false,f=false,c=false,r=false; for(ShaderNode *node:lowered.nodes){const VectorMathNode *m=dynamic_cast<VectorMathNode *>(node);if(m){a|=m->get_math_type()==NODE_VECTOR_MATH_ABSOLUTE;f|=m->get_math_type()==NODE_VECTOR_MATH_FLOOR;c|=m->get_math_type()==NODE_VECTOR_MATH_CEIL;r|=m->get_math_type()==NODE_VECTOR_MATH_FRACTION;}} EXPECT_TRUE(a);EXPECT_TRUE(f);EXPECT_TRUE(c);EXPECT_TRUE(r);
}

TEST(materialx_usdshade_reader, reads_and_lowers_exact_trigonometric_and_sign_vector2_nodes)
{
  const pxr::UsdStageRefPtr stage=pxr::UsdStage::CreateInMemory(); ASSERT_TRUE(stage); const pxr::UsdShadeMaterial material=pxr::UsdShadeMaterial::Define(stage,pxr::SdfPath("/Looks/TrigSignVector2"));
  const auto shader=[&](const char*n,const char*i,const pxr::SdfValueTypeName&t){pxr::UsdShadeShader r=pxr::UsdShadeShader::Define(stage,pxr::SdfPath("/Looks/TrigSignVector2").AppendChild(pxr::TfToken(n)));r.CreateIdAttr(pxr::VtValue(pxr::TfToken(i)));r.CreateOutput(pxr::TfToken("out"),t);return r;};
  auto surface=shader("OpenPBR","ND_open_pbr_surface_surfaceshader",pxr::SdfValueTypeNames->Token);auto input=shader("Input","ND_constant_vector2",pxr::SdfValueTypeNames->Float2);auto sine=shader("Sine","ND_sin_vector2",pxr::SdfValueTypeNames->Float2);auto cosine=shader("Cosine","ND_cos_vector2",pxr::SdfValueTypeNames->Float2);auto tangent=shader("Tangent","ND_tan_vector2",pxr::SdfValueTypeNames->Float2);auto sign=shader("Sign","ND_sign_vector2",pxr::SdfValueTypeNames->Float2);auto extract=shader("Extract","ND_extract_vector2",pxr::SdfValueTypeNames->Float);
  input.CreateInput(pxr::TfToken("value"),pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(0.25f,-0.5f)); ASSERT_TRUE(sine.CreateInput(pxr::TfToken("in"),pxr::SdfValueTypeNames->Float2).ConnectToSource(input.ConnectableAPI(),pxr::TfToken("out")));ASSERT_TRUE(cosine.CreateInput(pxr::TfToken("in"),pxr::SdfValueTypeNames->Float2).ConnectToSource(sine.ConnectableAPI(),pxr::TfToken("out")));ASSERT_TRUE(tangent.CreateInput(pxr::TfToken("in"),pxr::SdfValueTypeNames->Float2).ConnectToSource(cosine.ConnectableAPI(),pxr::TfToken("out")));ASSERT_TRUE(sign.CreateInput(pxr::TfToken("in"),pxr::SdfValueTypeNames->Float2).ConnectToSource(tangent.ConnectableAPI(),pxr::TfToken("out")));extract.CreateInput(pxr::TfToken("index"),pxr::SdfValueTypeNames->Int).Set(0);ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"),pxr::SdfValueTypeNames->Float2).ConnectToSource(sign.ConnectableAPI(),pxr::TfToken("out")));ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"),pxr::SdfValueTypeNames->Float).ConnectToSource(extract.ConnectableAPI(),pxr::TfToken("out")));const pxr::TfToken context("mtlx",pxr::TfToken::Immortal);ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),pxr::TfToken("out")));
  materialx::Graph source;string error;ASSERT_TRUE(materialx::read_usdshade_graph(material,&source,&error))<<error;ShaderGraph lowered;ASSERT_TRUE(materialx::lower(source,&lowered));bool s=false,c=false,t=false,g=false;for(ShaderNode*n:lowered.nodes){const VectorMathNode*m=dynamic_cast<VectorMathNode*>(n);if(m){s|=m->get_math_type()==NODE_VECTOR_MATH_MATERIALX_SINE;c|=m->get_math_type()==NODE_VECTOR_MATH_MATERIALX_COSINE;t|=m->get_math_type()==NODE_VECTOR_MATH_TANGENT;g|=m->get_math_type()==NODE_VECTOR_MATH_SIGN;}}EXPECT_TRUE(s);EXPECT_TRUE(c);EXPECT_TRUE(t);EXPECT_TRUE(g);
}

TEST(materialx_usdshade_reader, reads_and_lowers_exact_domain_math_vector2_nodes)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Vector2DomainMath"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/Vector2DomainMath").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader input = shader("Input", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader acos = shader("Acos", "ND_acos_vector2", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader asin = shader("Asin", "ND_asin_vector2", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader exponent = shader("Exp", "ND_exp_vector2", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader logarithm = shader("Ln", "ND_ln_vector2", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader square_root = shader("Sqrt", "ND_sqrt_vector2", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader round = shader("Round", "ND_round_vector2", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader acos_extract = shader("AcosExtract", "ND_extract_vector2", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader sqrt_extract = shader("SqrtExtract", "ND_extract_vector2", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader sum = shader("Sum", "ND_add_float", pxr::SdfValueTypeNames->Float);
  input.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(0.25f, 0.5f));
  ASSERT_TRUE(acos.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2).ConnectToSource(input.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(asin.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2).ConnectToSource(input.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(exponent.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2).ConnectToSource(asin.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(logarithm.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2).ConnectToSource(exponent.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(square_root.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2).ConnectToSource(logarithm.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(round.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2).ConnectToSource(square_root.ConnectableAPI(), pxr::TfToken("out")));
  acos_extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
  sqrt_extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(1);
  ASSERT_TRUE(acos_extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2).ConnectToSource(acos.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(sqrt_extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2).ConnectToSource(round.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(sum.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).ConnectToSource(acos_extract.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(sum.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).ConnectToSource(sqrt_extract.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float).ConnectToSource(sum.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  bool found_acos = false, found_asin = false, found_exp = false, found_ln = false,
       found_ln_base_e = false, found_sqrt = false;
  for (ShaderNode *node : lowered.nodes) {
    const MathNode *math = dynamic_cast<MathNode *>(node);
    if (!math) continue;
    found_acos |= math->get_math_type() == NODE_MATH_ARCCOSINE;
    found_asin |= math->get_math_type() == NODE_MATH_ARCSINE;
    found_exp |= math->get_math_type() == NODE_MATH_EXPONENT;
    found_ln |= math->get_math_type() == NODE_MATH_LOGARITHM;
    found_ln_base_e |= math->get_math_type() == NODE_MATH_LOGARITHM &&
                       std::abs(math->get_value2() - float(M_E)) < 1e-6f;
    found_sqrt |= math->get_math_type() == NODE_MATH_MATERIALX_SQRT;
  }
  EXPECT_TRUE(found_acos);
  EXPECT_TRUE(found_asin);
  EXPECT_TRUE(found_exp);
  EXPECT_TRUE(found_ln);
  EXPECT_TRUE(found_ln_base_e);
  EXPECT_TRUE(found_sqrt);
}

TEST(materialx_usdshade_reader, reads_and_lowers_modulo_and_power_vector2_component_forms)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/Vector2ComponentMath"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/Vector2ComponentMath").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id))); result.CreateOutput(pxr::TfToken("out"), type); return result;
  };
  const auto connect = [](pxr::UsdShadeShader &node, const char *name, pxr::UsdShadeShader &source, const pxr::SdfValueTypeName &type) {
    return node.CreateInput(pxr::TfToken(name), type).ConnectToSource(source.ConnectableAPI(), pxr::TfToken("out"));
  };
  pxr::UsdShadeShader surface=shader("OpenPBR","ND_open_pbr_surface_surfaceshader",pxr::SdfValueTypeNames->Token), input=shader("Input","ND_constant_vector2",pxr::SdfValueTypeNames->Float2), modulo=shader("Modulo","ND_modulo_vector2",pxr::SdfValueTypeNames->Float2), modulo_fa=shader("ModuloFA","ND_modulo_vector2FA",pxr::SdfValueTypeNames->Float2), power=shader("Power","ND_power_vector2",pxr::SdfValueTypeNames->Float2), power_fa=shader("PowerFA","ND_power_vector2FA",pxr::SdfValueTypeNames->Float2), extract=shader("Extract","ND_extract_vector2",pxr::SdfValueTypeNames->Float);
  input.CreateInput(pxr::TfToken("value"),pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(5,7));
  ASSERT_TRUE(connect(modulo,"in1",input,pxr::SdfValueTypeNames->Float2)); modulo.CreateInput(pxr::TfToken("in2"),pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(2,3));
  ASSERT_TRUE(connect(modulo_fa,"in1",modulo,pxr::SdfValueTypeNames->Float2)); modulo_fa.CreateInput(pxr::TfToken("in2"),pxr::SdfValueTypeNames->Float).Set(2.0f);
  ASSERT_TRUE(connect(power,"in1",modulo_fa,pxr::SdfValueTypeNames->Float2)); power.CreateInput(pxr::TfToken("in2"),pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(2,3));
  ASSERT_TRUE(connect(power_fa,"in1",power,pxr::SdfValueTypeNames->Float2)); power_fa.CreateInput(pxr::TfToken("in2"),pxr::SdfValueTypeNames->Float).Set(2.0f);
  extract.CreateInput(pxr::TfToken("index"),pxr::SdfValueTypeNames->Int).Set(0); ASSERT_TRUE(connect(extract,"in",power_fa,pxr::SdfValueTypeNames->Float2)); ASSERT_TRUE(connect(surface,"specular_roughness",extract,pxr::SdfValueTypeNames->Float)); const pxr::TfToken context("mtlx",pxr::TfToken::Immortal); ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),pxr::TfToken("out")));
  materialx::Graph source; string error; ASSERT_TRUE(materialx::read_usdshade_graph(material,&source,&error))<<error; ShaderGraph lowered; ASSERT_TRUE(materialx::lower(source,&lowered)); int modulo_count=0,power_count=0; for(ShaderNode *node:lowered.nodes) if(const MathNode *math=dynamic_cast<MathNode *>(node)){modulo_count+=math->get_math_type()==NODE_MATH_FLOORED_MODULO;power_count+=math->get_math_type()==NODE_MATH_POWER;} EXPECT_EQ(modulo_count,4); EXPECT_EQ(power_count,4);
}

TEST(materialx_usdshade_reader, reads_and_lowers_modulo_and_power_vector3_component_forms)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory(); ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/Vector3ComponentMath"));
  const auto shader=[&](const char *name,const char *id,const pxr::SdfValueTypeName &type){pxr::UsdShadeShader result=pxr::UsdShadeShader::Define(stage,pxr::SdfPath("/Looks/Vector3ComponentMath").AppendChild(pxr::TfToken(name)));result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));result.CreateOutput(pxr::TfToken("out"),type);return result;};
  const auto connect=[](pxr::UsdShadeShader &node,const char *name,pxr::UsdShadeShader &source,const pxr::SdfValueTypeName &type){return node.CreateInput(pxr::TfToken(name),type).ConnectToSource(source.ConnectableAPI(),pxr::TfToken("out"));};
  pxr::UsdShadeShader surface=shader("OpenPBR","ND_open_pbr_surface_surfaceshader",pxr::SdfValueTypeNames->Token),input=shader("Input","ND_constant_vector3",pxr::SdfValueTypeNames->Float3),modulo=shader("Modulo","ND_modulo_vector3",pxr::SdfValueTypeNames->Float3),modulo_fa=shader("ModuloFA","ND_modulo_vector3FA",pxr::SdfValueTypeNames->Float3),power=shader("Power","ND_power_vector3",pxr::SdfValueTypeNames->Float3),power_fa=shader("PowerFA","ND_power_vector3FA",pxr::SdfValueTypeNames->Float3),extract=shader("Extract","ND_extract_vector3",pxr::SdfValueTypeNames->Float);
  input.CreateInput(pxr::TfToken("value"),pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(5,7,11)); ASSERT_TRUE(connect(modulo,"in1",input,pxr::SdfValueTypeNames->Float3)); modulo.CreateInput(pxr::TfToken("in2"),pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(2,3,4)); ASSERT_TRUE(connect(modulo_fa,"in1",modulo,pxr::SdfValueTypeNames->Float3)); modulo_fa.CreateInput(pxr::TfToken("in2"),pxr::SdfValueTypeNames->Float).Set(2.0f); ASSERT_TRUE(connect(power,"in1",modulo_fa,pxr::SdfValueTypeNames->Float3)); power.CreateInput(pxr::TfToken("in2"),pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(2,3,4)); ASSERT_TRUE(connect(power_fa,"in1",power,pxr::SdfValueTypeNames->Float3)); power_fa.CreateInput(pxr::TfToken("in2"),pxr::SdfValueTypeNames->Float).Set(2.0f); extract.CreateInput(pxr::TfToken("index"),pxr::SdfValueTypeNames->Int).Set(0); ASSERT_TRUE(connect(extract,"in",power_fa,pxr::SdfValueTypeNames->Float3)); ASSERT_TRUE(connect(surface,"specular_roughness",extract,pxr::SdfValueTypeNames->Float)); const pxr::TfToken context("mtlx",pxr::TfToken::Immortal); ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),pxr::TfToken("out")));
  materialx::Graph source; string error; ASSERT_TRUE(materialx::read_usdshade_graph(material,&source,&error))<<error; ShaderGraph lowered; ASSERT_TRUE(materialx::lower(source,&lowered)); int modulo_count=0,power_count=0; for(ShaderNode *node:lowered.nodes)if(const MathNode *math=dynamic_cast<MathNode *>(node)){modulo_count+=math->get_math_type()==NODE_MATH_FLOORED_MODULO;power_count+=math->get_math_type()==NODE_MATH_POWER;} EXPECT_EQ(modulo_count,6);EXPECT_EQ(power_count,6);
}

TEST(materialx_usdshade_reader, reads_and_lowers_vector3_clamp_and_scalar_bound_broadcast)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory(); ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/Vector3Clamp"));
  const auto shader=[&](const char *name,const char *id,const pxr::SdfValueTypeName &type){pxr::UsdShadeShader result=pxr::UsdShadeShader::Define(stage,pxr::SdfPath("/Looks/Vector3Clamp").AppendChild(pxr::TfToken(name)));result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));result.CreateOutput(pxr::TfToken("out"),type);return result;};
  pxr::UsdShadeShader surface=shader("OpenPBR","ND_open_pbr_surface_surfaceshader",pxr::SdfValueTypeNames->Token),input=shader("Input","ND_constant_vector3",pxr::SdfValueTypeNames->Float3),clamp=shader("Clamp","ND_clamp_vector3",pxr::SdfValueTypeNames->Float3),clamp_fa=shader("ClampFA","ND_clamp_vector3FA",pxr::SdfValueTypeNames->Float3),extract=shader("Extract","ND_extract_vector3",pxr::SdfValueTypeNames->Float);
  input.CreateInput(pxr::TfToken("value"),pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(-1,0.5f,4)); ASSERT_TRUE(clamp.CreateInput(pxr::TfToken("in"),pxr::SdfValueTypeNames->Float3).ConnectToSource(input.ConnectableAPI(),pxr::TfToken("out"))); clamp.CreateInput(pxr::TfToken("low"),pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(0,0.25f,1)); clamp.CreateInput(pxr::TfToken("high"),pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(1,0.75f,3)); ASSERT_TRUE(clamp_fa.CreateInput(pxr::TfToken("in"),pxr::SdfValueTypeNames->Float3).ConnectToSource(clamp.ConnectableAPI(),pxr::TfToken("out"))); clamp_fa.CreateInput(pxr::TfToken("low"),pxr::SdfValueTypeNames->Float).Set(0.0f); clamp_fa.CreateInput(pxr::TfToken("high"),pxr::SdfValueTypeNames->Float).Set(2.0f); extract.CreateInput(pxr::TfToken("index"),pxr::SdfValueTypeNames->Int).Set(0); ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"),pxr::SdfValueTypeNames->Float3).ConnectToSource(clamp_fa.ConnectableAPI(),pxr::TfToken("out"))); ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"),pxr::SdfValueTypeNames->Float).ConnectToSource(extract.ConnectableAPI(),pxr::TfToken("out"))); const pxr::TfToken context("mtlx",pxr::TfToken::Immortal); ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),pxr::TfToken("out")));
  materialx::Graph source;string error;ASSERT_TRUE(materialx::read_usdshade_graph(material,&source,&error))<<error;ShaderGraph lowered;ASSERT_TRUE(materialx::lower(source,&lowered));int minimum=0,maximum=0;for(ShaderNode *node:lowered.nodes)if(const VectorMathNode *math=dynamic_cast<VectorMathNode *>(node)){minimum+=math->get_math_type()==NODE_VECTOR_MATH_MINIMUM;maximum+=math->get_math_type()==NODE_VECTOR_MATH_MAXIMUM;}EXPECT_EQ(minimum,2);EXPECT_EQ(maximum,2);
}

TEST(materialx_usdshade_reader, reads_and_lowers_vector2_scalar_broadcast_min_max_divide_and_clamp)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory(); ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/Vector2FABatch"));
  const auto shader=[&](const char *name,const char *id,const pxr::SdfValueTypeName &type){pxr::UsdShadeShader result=pxr::UsdShadeShader::Define(stage,pxr::SdfPath("/Looks/Vector2FABatch").AppendChild(pxr::TfToken(name)));result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));result.CreateOutput(pxr::TfToken("out"),type);return result;};
  const auto connect=[](pxr::UsdShadeShader &node,const char *name,pxr::UsdShadeShader &source,const pxr::SdfValueTypeName &type){return node.CreateInput(pxr::TfToken(name),type).ConnectToSource(source.ConnectableAPI(),pxr::TfToken("out"));};
  pxr::UsdShadeShader surface=shader("OpenPBR","ND_open_pbr_surface_surfaceshader",pxr::SdfValueTypeNames->Token),input=shader("Input","ND_constant_vector2",pxr::SdfValueTypeNames->Float2),clamp=shader("Clamp","ND_clamp_vector2FA",pxr::SdfValueTypeNames->Float2),minimum=shader("Minimum","ND_min_vector2FA",pxr::SdfValueTypeNames->Float2),maximum=shader("Maximum","ND_max_vector2FA",pxr::SdfValueTypeNames->Float2),divide=shader("Divide","ND_divide_vector2FA",pxr::SdfValueTypeNames->Float2),extract=shader("Extract","ND_extract_vector2",pxr::SdfValueTypeNames->Float);
  input.CreateInput(pxr::TfToken("value"),pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(-1,4)); ASSERT_TRUE(connect(clamp,"in",input,pxr::SdfValueTypeNames->Float2)); clamp.CreateInput(pxr::TfToken("low"),pxr::SdfValueTypeNames->Float).Set(0.0f); clamp.CreateInput(pxr::TfToken("high"),pxr::SdfValueTypeNames->Float).Set(3.0f); ASSERT_TRUE(connect(minimum,"in1",clamp,pxr::SdfValueTypeNames->Float2)); minimum.CreateInput(pxr::TfToken("in2"),pxr::SdfValueTypeNames->Float).Set(2.0f); ASSERT_TRUE(connect(maximum,"in1",minimum,pxr::SdfValueTypeNames->Float2)); maximum.CreateInput(pxr::TfToken("in2"),pxr::SdfValueTypeNames->Float).Set(1.0f); ASSERT_TRUE(connect(divide,"in1",maximum,pxr::SdfValueTypeNames->Float2)); divide.CreateInput(pxr::TfToken("in2"),pxr::SdfValueTypeNames->Float).Set(2.0f); extract.CreateInput(pxr::TfToken("index"),pxr::SdfValueTypeNames->Int).Set(0); ASSERT_TRUE(connect(extract,"in",divide,pxr::SdfValueTypeNames->Float2)); ASSERT_TRUE(connect(surface,"specular_roughness",extract,pxr::SdfValueTypeNames->Float)); const pxr::TfToken context("mtlx",pxr::TfToken::Immortal); ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),pxr::TfToken("out")));
  materialx::Graph source; string error; ASSERT_TRUE(materialx::read_usdshade_graph(material,&source,&error))<<error; ShaderGraph lowered; ASSERT_TRUE(materialx::lower(source,&lowered)); int min_count=0,max_count=0,divide_count=0; for(ShaderNode *node:lowered.nodes)if(const MathNode *math=dynamic_cast<MathNode *>(node)){min_count+=math->get_math_type()==NODE_MATH_MINIMUM;max_count+=math->get_math_type()==NODE_MATH_MAXIMUM;divide_count+=math->get_math_type()==NODE_MATH_MATERIALX_DIVIDE;} EXPECT_EQ(min_count,2); EXPECT_EQ(max_count,2); EXPECT_EQ(divide_count,2);
}

TEST(materialx_usdshade_reader, reads_and_lowers_vector3_scalar_broadcast_min_max_and_divide)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory(); ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/Vector3FABatch"));
  const auto shader=[&](const char *name,const char *id,const pxr::SdfValueTypeName &type){pxr::UsdShadeShader result=pxr::UsdShadeShader::Define(stage,pxr::SdfPath("/Looks/Vector3FABatch").AppendChild(pxr::TfToken(name)));result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));result.CreateOutput(pxr::TfToken("out"),type);return result;};
  const auto connect=[](pxr::UsdShadeShader &node,const char *name,pxr::UsdShadeShader &source,const pxr::SdfValueTypeName &type){return node.CreateInput(pxr::TfToken(name),type).ConnectToSource(source.ConnectableAPI(),pxr::TfToken("out"));};
  pxr::UsdShadeShader surface=shader("OpenPBR","ND_open_pbr_surface_surfaceshader",pxr::SdfValueTypeNames->Token),input=shader("Input","ND_constant_vector3",pxr::SdfValueTypeNames->Float3),minimum=shader("Minimum","ND_min_vector3FA",pxr::SdfValueTypeNames->Float3),maximum=shader("Maximum","ND_max_vector3FA",pxr::SdfValueTypeNames->Float3),divide=shader("Divide","ND_divide_vector3FA",pxr::SdfValueTypeNames->Float3),extract=shader("Extract","ND_extract_vector3",pxr::SdfValueTypeNames->Float);
  input.CreateInput(pxr::TfToken("value"),pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(4,6,8)); ASSERT_TRUE(connect(minimum,"in1",input,pxr::SdfValueTypeNames->Float3)); minimum.CreateInput(pxr::TfToken("in2"),pxr::SdfValueTypeNames->Float).Set(5.0f); ASSERT_TRUE(connect(maximum,"in1",minimum,pxr::SdfValueTypeNames->Float3)); maximum.CreateInput(pxr::TfToken("in2"),pxr::SdfValueTypeNames->Float).Set(2.0f); ASSERT_TRUE(connect(divide,"in1",maximum,pxr::SdfValueTypeNames->Float3)); divide.CreateInput(pxr::TfToken("in2"),pxr::SdfValueTypeNames->Float).Set(2.0f); extract.CreateInput(pxr::TfToken("index"),pxr::SdfValueTypeNames->Int).Set(0); ASSERT_TRUE(connect(extract,"in",divide,pxr::SdfValueTypeNames->Float3)); ASSERT_TRUE(connect(surface,"specular_roughness",extract,pxr::SdfValueTypeNames->Float)); const pxr::TfToken context("mtlx",pxr::TfToken::Immortal); ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),pxr::TfToken("out")));
  materialx::Graph source; string error; ASSERT_TRUE(materialx::read_usdshade_graph(material,&source,&error))<<error; ShaderGraph lowered; ASSERT_TRUE(materialx::lower(source,&lowered)); int min_count=0,max_count=0,divide_count=0; for(ShaderNode *node:lowered.nodes)if(const MathNode *math=dynamic_cast<MathNode *>(node)){min_count+=math->get_math_type()==NODE_MATH_MINIMUM;max_count+=math->get_math_type()==NODE_MATH_MAXIMUM;divide_count+=math->get_math_type()==NODE_MATH_MATERIALX_DIVIDE;} EXPECT_EQ(min_count,3); EXPECT_EQ(max_count,3); EXPECT_EQ(divide_count,3);
}

TEST(materialx_usdshade_reader, reads_and_lowers_vector2_color3_conversion_adapters)
{
  const pxr::UsdStageRefPtr stage=pxr::UsdStage::CreateInMemory(); ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material=pxr::UsdShadeMaterial::Define(stage,pxr::SdfPath("/Looks/ConversionAdapters"));
  const auto shader=[&](const char *name,const char *id,const pxr::SdfValueTypeName &type){pxr::UsdShadeShader result=pxr::UsdShadeShader::Define(stage,pxr::SdfPath("/Looks/ConversionAdapters").AppendChild(pxr::TfToken(name)));result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));result.CreateOutput(pxr::TfToken("out"),type);return result;};
  const auto connect=[](pxr::UsdShadeShader &node,const char *name,pxr::UsdShadeShader &source,const pxr::SdfValueTypeName &type){return node.CreateInput(pxr::TfToken(name),type).ConnectToSource(source.ConnectableAPI(),pxr::TfToken("out"));};
  pxr::UsdShadeShader surface=shader("OpenPBR","ND_open_pbr_surface_surfaceshader",pxr::SdfValueTypeNames->Token),scalar=shader("Scalar","ND_constant_float",pxr::SdfValueTypeNames->Float),float_to_v2=shader("FloatToV2","ND_convert_float_vector2",pxr::SdfValueTypeNames->Float2),v2_to_v3=shader("V2ToV3","ND_convert_vector2_vector3",pxr::SdfValueTypeNames->Float3),v3_to_color=shader("V3ToColor","ND_convert_vector3_color3",pxr::SdfValueTypeNames->Color3f),color_to_v2=shader("ColorToV2","ND_convert_color3_vector2",pxr::SdfValueTypeNames->Float2),extract=shader("Extract","ND_extract_vector2",pxr::SdfValueTypeNames->Float);
  scalar.CreateInput(pxr::TfToken("value"),pxr::SdfValueTypeNames->Float).Set(0.25f); ASSERT_TRUE(connect(float_to_v2,"in",scalar,pxr::SdfValueTypeNames->Float)); ASSERT_TRUE(connect(v2_to_v3,"in",float_to_v2,pxr::SdfValueTypeNames->Float2)); ASSERT_TRUE(connect(v3_to_color,"in",v2_to_v3,pxr::SdfValueTypeNames->Float3)); ASSERT_TRUE(connect(color_to_v2,"in",v3_to_color,pxr::SdfValueTypeNames->Color3f)); extract.CreateInput(pxr::TfToken("index"),pxr::SdfValueTypeNames->Int).Set(0); ASSERT_TRUE(connect(extract,"in",color_to_v2,pxr::SdfValueTypeNames->Float2)); ASSERT_TRUE(connect(surface,"specular_roughness",extract,pxr::SdfValueTypeNames->Float)); const pxr::TfToken context("mtlx",pxr::TfToken::Immortal); ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),pxr::TfToken("out")));
  materialx::Graph source; string error; ASSERT_TRUE(materialx::read_usdshade_graph(material,&source,&error))<<error; ShaderGraph lowered; ASSERT_TRUE(materialx::lower(source,&lowered)); bool found_float_to_v2=false,found_v2_to_v3=false,found_v3_to_color=false,found_color_to_v2=false; for(ShaderNode *node:lowered.nodes){found_float_to_v2|=node->name=="FloatToV2";found_v2_to_v3|=node->name=="V2ToV3";found_v3_to_color|=node->name=="V3ToColor";found_color_to_v2|=node->name=="ColorToV2";} EXPECT_TRUE(found_float_to_v2);EXPECT_TRUE(found_v2_to_v3);EXPECT_TRUE(found_v3_to_color);EXPECT_TRUE(found_color_to_v2);
}

TEST(materialx_usdshade_reader, reads_and_lowers_color3_clamp_and_scalar_component_math)
{
  const pxr::UsdStageRefPtr stage=pxr::UsdStage::CreateInMemory(); ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material=pxr::UsdShadeMaterial::Define(stage,pxr::SdfPath("/Looks/Color3Batch"));
  const auto shader=[&](const char *name,const char *id,const pxr::SdfValueTypeName &type){pxr::UsdShadeShader result=pxr::UsdShadeShader::Define(stage,pxr::SdfPath("/Looks/Color3Batch").AppendChild(pxr::TfToken(name)));result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));result.CreateOutput(pxr::TfToken("out"),type);return result;};
  const auto connect=[](pxr::UsdShadeShader &node,const char *name,pxr::UsdShadeShader &source,const pxr::SdfValueTypeName &type){return node.CreateInput(pxr::TfToken(name),type).ConnectToSource(source.ConnectableAPI(),pxr::TfToken("out"));};
  pxr::UsdShadeShader surface=shader("OpenPBR","ND_open_pbr_surface_surfaceshader",pxr::SdfValueTypeNames->Token),color=shader("Color","ND_constant_color3",pxr::SdfValueTypeNames->Color3f),scalar=shader("Scalar","ND_constant_float",pxr::SdfValueTypeNames->Float),clamp=shader("Clamp","ND_clamp_color3",pxr::SdfValueTypeNames->Color3f),clamp_fa=shader("ClampFA","ND_clamp_color3FA",pxr::SdfValueTypeNames->Color3f),modulo=shader("Modulo","ND_modulo_color3FA",pxr::SdfValueTypeNames->Color3f),power=shader("Power","ND_power_color3FA",pxr::SdfValueTypeNames->Color3f);
  color.CreateInput(pxr::TfToken("value"),pxr::SdfValueTypeNames->Color3f).Set(pxr::GfVec3f(-1,0.5f,4)); scalar.CreateInput(pxr::TfToken("value"),pxr::SdfValueTypeNames->Float).Set(2.0f); ASSERT_TRUE(connect(clamp,"in",color,pxr::SdfValueTypeNames->Color3f)); clamp.CreateInput(pxr::TfToken("low"),pxr::SdfValueTypeNames->Color3f).Set(pxr::GfVec3f(0,0.25f,1)); clamp.CreateInput(pxr::TfToken("high"),pxr::SdfValueTypeNames->Color3f).Set(pxr::GfVec3f(1,0.75f,3)); ASSERT_TRUE(connect(clamp_fa,"in",clamp,pxr::SdfValueTypeNames->Color3f)); clamp_fa.CreateInput(pxr::TfToken("low"),pxr::SdfValueTypeNames->Float).Set(0.0f); clamp_fa.CreateInput(pxr::TfToken("high"),pxr::SdfValueTypeNames->Float).Set(2.0f); ASSERT_TRUE(connect(modulo,"in1",clamp_fa,pxr::SdfValueTypeNames->Color3f)); ASSERT_TRUE(connect(modulo,"in2",scalar,pxr::SdfValueTypeNames->Float)); ASSERT_TRUE(connect(power,"in1",modulo,pxr::SdfValueTypeNames->Color3f)); ASSERT_TRUE(connect(power,"in2",scalar,pxr::SdfValueTypeNames->Float)); ASSERT_TRUE(connect(surface,"base_color",power,pxr::SdfValueTypeNames->Color3f)); const pxr::TfToken context("mtlx",pxr::TfToken::Immortal); ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),pxr::TfToken("out")));
  materialx::Graph source; string error; ASSERT_TRUE(materialx::read_usdshade_graph(material,&source,&error))<<error; ShaderGraph lowered; ASSERT_TRUE(materialx::lower(source,&lowered)); int minimum=0,maximum=0,modulo_count=0,power_count=0;for(ShaderNode *node:lowered.nodes)if(const MathNode *math=dynamic_cast<MathNode *>(node)){minimum+=math->get_math_type()==NODE_MATH_MINIMUM;maximum+=math->get_math_type()==NODE_MATH_MAXIMUM;modulo_count+=math->get_math_type()==NODE_MATH_FLOORED_MODULO;power_count+=math->get_math_type()==NODE_MATH_POWER;} EXPECT_EQ(minimum,6);EXPECT_EQ(maximum,6);EXPECT_EQ(modulo_count,3);EXPECT_EQ(power_count,3);
}

TEST(materialx_usdshade_reader, reads_and_lowers_color3_clamp_literal_input_operand)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Color3ClampLiteral"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/Color3ClampLiteral").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader clamp = shader(
      "Clamp", "ND_clamp_color3", pxr::SdfValueTypeNames->Color3f);
  clamp.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(-1.0f, 0.5f, 4.0f));
  clamp.CreateInput(pxr::TfToken("low"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.0f, 0.25f, 1.0f));
  clamp.CreateInput(pxr::TfToken("high"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(1.0f, 0.75f, 3.0f));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(clamp.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));

  SeparateColorNode *native_input = nullptr;
  CombineColorNode *native_clamp = nullptr;
  MathNode *red_minimum = nullptr;
  MathNode *green_minimum = nullptr;
  MathNode *blue_minimum = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    native_input = node->name == "Clamp.input" ? dynamic_cast<SeparateColorNode *>(node) : native_input;
    native_clamp = node->name == "Clamp" ? dynamic_cast<CombineColorNode *>(node) : native_clamp;
    red_minimum = node->name == "Clamp.Red.minimum" ? dynamic_cast<MathNode *>(node) : red_minimum;
    green_minimum = node->name == "Clamp.Green.minimum" ? dynamic_cast<MathNode *>(node) : green_minimum;
    blue_minimum = node->name == "Clamp.Blue.minimum" ? dynamic_cast<MathNode *>(node) : blue_minimum;
  }
  ASSERT_NE(native_input, nullptr);
  EXPECT_EQ(native_input->get_color(), make_float3(-1.0f, 0.5f, 4.0f));
  ASSERT_NE(native_clamp, nullptr);
  ASSERT_NE(red_minimum, nullptr);
  ASSERT_NE(green_minimum, nullptr);
  ASSERT_NE(blue_minimum, nullptr);
  EXPECT_FLOAT_EQ(red_minimum->get_value2(), 1.0f);
  EXPECT_FLOAT_EQ(green_minimum->get_value2(), 0.75f);
  EXPECT_FLOAT_EQ(blue_minimum->get_value2(), 3.0f);
}

TEST(materialx_usdshade_reader, reads_and_lowers_exact_domain_math_vector3_nodes)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Vector3DomainMath"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/Vector3DomainMath").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader input = shader("Input", "ND_constant_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader acos = shader("Acos", "ND_acos_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader asin = shader("Asin", "ND_asin_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader exponent = shader("Exp", "ND_exp_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader logarithm = shader("Ln", "ND_ln_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader square_root = shader("Sqrt", "ND_sqrt_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader round = shader("Round", "ND_round_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader acos_extract = shader("AcosExtract", "ND_extract_vector3", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader sqrt_extract = shader("SqrtExtract", "ND_extract_vector3", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader sum = shader("Sum", "ND_add_float", pxr::SdfValueTypeNames->Float);
  input.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(0.25f, 0.5f, 0.75f));
  ASSERT_TRUE(acos.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3).ConnectToSource(input.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(asin.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3).ConnectToSource(input.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(exponent.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3).ConnectToSource(asin.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(logarithm.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3).ConnectToSource(exponent.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(square_root.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3).ConnectToSource(logarithm.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(round.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3).ConnectToSource(square_root.ConnectableAPI(), pxr::TfToken("out")));
  acos_extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
  sqrt_extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(2);
  ASSERT_TRUE(acos_extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3).ConnectToSource(acos.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(sqrt_extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3).ConnectToSource(round.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(sum.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).ConnectToSource(acos_extract.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(sum.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).ConnectToSource(sqrt_extract.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float).ConnectToSource(sum.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  bool found_acos = false, found_asin = false, found_exp = false, found_ln = false,
       found_ln_base_e = false, found_sqrt = false;
  for (ShaderNode *node : lowered.nodes) {
    const MathNode *math = dynamic_cast<MathNode *>(node);
    if (!math) continue;
    found_acos |= math->get_math_type() == NODE_MATH_ARCCOSINE;
    found_asin |= math->get_math_type() == NODE_MATH_ARCSINE;
    found_exp |= math->get_math_type() == NODE_MATH_EXPONENT;
    found_ln |= math->get_math_type() == NODE_MATH_LOGARITHM;
    found_ln_base_e |= math->get_math_type() == NODE_MATH_LOGARITHM &&
                       std::abs(math->get_value2() - float(M_E)) < 1e-6f;
    found_sqrt |= math->get_math_type() == NODE_MATH_MATERIALX_SQRT;
  }
  EXPECT_TRUE(found_acos);
  EXPECT_TRUE(found_asin);
  EXPECT_TRUE(found_exp);
  EXPECT_TRUE(found_ln);
  EXPECT_TRUE(found_ln_base_e);
  EXPECT_TRUE(found_sqrt);
}

TEST(materialx_usdshade_reader, reads_and_lowers_atan2_vector2_and_vector3_nodes)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Atan2Vectors"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/Atan2Vectors").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader vector2_y = shader("Vector2Y", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader vector2_x = shader("Vector2X", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader atan2_vector2 = shader("Atan2Vector2", "ND_atan2_vector2", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader vector3_y = shader("Vector3Y", "ND_constant_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader vector3_x = shader("Vector3X", "ND_constant_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader atan2_vector3 = shader("Atan2Vector3", "ND_atan2_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader extract2 = shader("Extract2", "ND_extract_vector2", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader extract3 = shader("Extract3", "ND_extract_vector3", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader sum = shader("Sum", "ND_add_float", pxr::SdfValueTypeNames->Float);
  vector2_y.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(4.0f, 5.0f));
  vector2_x.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(3.0f, 2.0f));
  vector3_y.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(4.0f, 5.0f, 6.0f));
  vector3_x.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(3.0f, 2.0f, 1.0f));
  ASSERT_TRUE(atan2_vector2.CreateInput(pxr::TfToken("iny"), pxr::SdfValueTypeNames->Float2).ConnectToSource(vector2_y.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(atan2_vector2.CreateInput(pxr::TfToken("inx"), pxr::SdfValueTypeNames->Float2).ConnectToSource(vector2_x.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(atan2_vector3.CreateInput(pxr::TfToken("iny"), pxr::SdfValueTypeNames->Float3).ConnectToSource(vector3_y.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(atan2_vector3.CreateInput(pxr::TfToken("inx"), pxr::SdfValueTypeNames->Float3).ConnectToSource(vector3_x.ConnectableAPI(), pxr::TfToken("out")));
  extract2.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(1);
  extract3.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(2);
  ASSERT_TRUE(extract2.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2).ConnectToSource(atan2_vector2.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(extract3.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3).ConnectToSource(atan2_vector3.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(sum.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).ConnectToSource(extract2.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(sum.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).ConnectToSource(extract3.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float).ConnectToSource(sum.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  int atan2_count = 0;
  for (ShaderNode *node : lowered.nodes) {
    const MathNode *math = dynamic_cast<MathNode *>(node);
    atan2_count += math != nullptr && math->get_math_type() == NODE_MATH_ARCTAN2;
  }
  EXPECT_EQ(atan2_count, 5);
}

TEST(materialx_usdshade_reader, reads_and_lowers_invert_vector2_and_vector3_with_literal_and_linked_amounts)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/InvertVectors"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/InvertVectors").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader surface = shader("OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader constant2 = shader("Constant2", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader constant3 = shader("Constant3", "ND_constant_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader constant_amount = shader("Amount", "ND_constant_float", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader invert2 = shader("Invert2", "ND_invert_vector2", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader invert2fa = shader("Invert2FA", "ND_invert_vector2FA", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader invert3 = shader("Invert3", "ND_invert_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader invert3fa = shader("Invert3FA", "ND_invert_vector3FA", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader extract2 = shader("Extract2", "ND_extract_vector2", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader extract2fa = shader("Extract2FA", "ND_extract_vector2", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader extract3 = shader("Extract3", "ND_extract_vector3", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader extract3fa = shader("Extract3FA", "ND_extract_vector3", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader sum1 = shader("Sum1", "ND_add_float", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader sum2 = shader("Sum2", "ND_add_float", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader sum3 = shader("Sum3", "ND_add_float", pxr::SdfValueTypeNames->Float);
  constant2.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(0.2f, 0.8f));
  constant3.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(0.2f, 0.5f, 0.8f));
  constant_amount.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  invert2.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(0.2f, 0.8f));
  invert2.CreateInput(pxr::TfToken("amount"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(0.0f, 0.5f));
  ASSERT_TRUE(invert2fa.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2).ConnectToSource(constant2.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(invert2fa.CreateInput(pxr::TfToken("amount"), pxr::SdfValueTypeNames->Float).ConnectToSource(constant_amount.ConnectableAPI(), pxr::TfToken("out")));
  invert3.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(0.2f, 0.5f, 0.8f));
  invert3.CreateInput(pxr::TfToken("amount"), pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(0.0f, 0.5f, 1.0f));
  ASSERT_TRUE(invert3fa.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3).ConnectToSource(constant3.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(invert3fa.CreateInput(pxr::TfToken("amount"), pxr::SdfValueTypeNames->Float).ConnectToSource(constant_amount.ConnectableAPI(), pxr::TfToken("out")));
  extract2.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
  extract2fa.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(1);
  extract3.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(1);
  extract3fa.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(2);
  ASSERT_TRUE(extract2.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2).ConnectToSource(invert2.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(extract2fa.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2).ConnectToSource(invert2fa.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(extract3.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3).ConnectToSource(invert3.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(extract3fa.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3).ConnectToSource(invert3fa.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(sum1.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).ConnectToSource(extract2.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(sum1.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).ConnectToSource(extract2fa.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(sum2.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).ConnectToSource(sum1.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(sum2.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).ConnectToSource(extract3.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(sum3.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).ConnectToSource(sum2.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(sum3.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).ConnectToSource(extract3fa.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float).ConnectToSource(sum3.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  int subtracts = 0;
  for (ShaderNode *node : lowered.nodes) {
    const MathNode *math = dynamic_cast<MathNode *>(node);
    subtracts += math != nullptr && math->get_math_type() == NODE_MATH_SUBTRACT;
  }
  EXPECT_GE(subtracts, 10);
}

TEST(materialx_usdshade_reader, reads_and_lowers_smoothstep_vector2_and_vector3_forms)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory(); ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/SmoothVectors"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/SmoothVectors").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id))); result.CreateOutput(pxr::TfToken("out"), type); return result;
  };
  pxr::UsdShadeShader surface = shader("OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader v2 = shader("V2", "ND_smoothstep_vector2", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader v2fa = shader("V2FA", "ND_smoothstep_vector2FA", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader v3 = shader("V3", "ND_smoothstep_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader v3fa = shader("V3FA", "ND_smoothstep_vector3FA", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader e2 = shader("E2", "ND_extract_vector2", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader e2fa = shader("E2FA", "ND_extract_vector2", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader e3 = shader("E3", "ND_extract_vector3", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader e3fa = shader("E3FA", "ND_extract_vector3", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader sum1 = shader("Sum1", "ND_add_float", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader sum2 = shader("Sum2", "ND_add_float", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader sum3 = shader("Sum3", "ND_add_float", pxr::SdfValueTypeNames->Float);
  v2.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(.25f, .75f));
  v2.CreateInput(pxr::TfToken("low"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(0.0f, .25f));
  v2.CreateInput(pxr::TfToken("high"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(1.0f, 1.25f));
  v2fa.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(.25f, .75f));
  v2fa.CreateInput(pxr::TfToken("low"), pxr::SdfValueTypeNames->Float).Set(0.0f); v2fa.CreateInput(pxr::TfToken("high"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  v3.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(.25f, .5f, .75f));
  v3.CreateInput(pxr::TfToken("low"), pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(0.0f, .25f, .5f));
  v3.CreateInput(pxr::TfToken("high"), pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(1.0f, 1.25f, 1.5f));
  v3fa.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(.25f, .5f, .75f));
  v3fa.CreateInput(pxr::TfToken("low"), pxr::SdfValueTypeNames->Float).Set(0.0f); v3fa.CreateInput(pxr::TfToken("high"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  e2.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0); e2fa.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(1); e3.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(1); e3fa.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(2);
  ASSERT_TRUE(e2.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2).ConnectToSource(v2.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(e2fa.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2).ConnectToSource(v2fa.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(e3.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3).ConnectToSource(v3.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(e3fa.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3).ConnectToSource(v3fa.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(sum1.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).ConnectToSource(e2.ConnectableAPI(), pxr::TfToken("out"))); ASSERT_TRUE(sum1.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).ConnectToSource(e2fa.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(sum2.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).ConnectToSource(sum1.ConnectableAPI(), pxr::TfToken("out"))); ASSERT_TRUE(sum2.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).ConnectToSource(e3.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(sum3.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).ConnectToSource(sum2.ConnectableAPI(), pxr::TfToken("out"))); ASSERT_TRUE(sum3.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).ConnectToSource(e3fa.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float).ConnectToSource(sum3.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal); ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
  materialx::Graph source; string error; ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered; ASSERT_TRUE(materialx::lower(source, &lowered));
  int divides = 0, results = 0; for (ShaderNode *node : lowered.nodes) { const MathNode *math = dynamic_cast<MathNode *>(node); divides += math && math->get_math_type() == NODE_MATH_DIVIDE; results += math && math->get_math_type() == NODE_MATH_MULTIPLY; }
  EXPECT_GE(divides, 10); EXPECT_GE(results, 20);
}

TEST(materialx_usdshade_reader, keeps_vector2_cosine_z_zero_before_magnitude)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Vector2CosineMagnitude"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/Vector2CosineMagnitude").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader surface = shader("OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader input = shader("Input", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader cosine = shader("Cosine", "ND_cos_vector2", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader magnitude = shader("Magnitude", "ND_magnitude_vector2", pxr::SdfValueTypeNames->Float);
  input.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(0.0f, 0.0f));
  ASSERT_TRUE(cosine.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2).ConnectToSource(input.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(magnitude.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2).ConnectToSource(cosine.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float).ConnectToSource(magnitude.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  CombineXYZNode *mask = nullptr;
  VectorMathNode *magnitude_math = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    mask = node->name == "Cosine.vector2" ? dynamic_cast<CombineXYZNode *>(node) : mask;
    magnitude_math = node->name == "Magnitude" ? dynamic_cast<VectorMathNode *>(node) : magnitude_math;
  }
  ASSERT_NE(mask, nullptr);
  ASSERT_NE(magnitude_math, nullptr);
  ASSERT_NE(magnitude_math->input("Vector1")->link, nullptr);
  EXPECT_EQ(magnitude_math->input("Vector1")->link->parent, mask);
}

TEST(materialx_usdshade_reader, reads_and_lowers_chained_color3_scalar_math)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Color3ScalarMath"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/Color3ScalarMath").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader color = shader("Color", "ND_constant_color3", pxr::SdfValueTypeNames->Color3f);
  color.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f).Set(
      pxr::GfVec3f(0.2f, 0.4f, 0.6f));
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
  std::vector<pxr::UsdShadeShader> math;
  math.reserve(std::size(cases));
  for (size_t index = 0; index < std::size(cases); index++) {
    pxr::UsdShadeShader scalar = shader((string(cases[index].name) + "Scalar").c_str(),
                                        "ND_constant_float",
                                        pxr::SdfValueTypeNames->Float);
    scalar.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(
        0.25f + float(index) * 0.1f);
    pxr::UsdShadeShader current = shader(cases[index].name, cases[index].nodedef, pxr::SdfValueTypeNames->Color3f);
    ASSERT_TRUE(current.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Color3f)
                    .ConnectToSource((index == 0 ? color : math.back()).ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(current.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(scalar.ConnectableAPI(), pxr::TfToken("out")));
    math.push_back(current);
  }
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(math.back().ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  for (const MathCase &test_case : cases) {
    const auto it = std::find_if(source.nodes.begin(), source.nodes.end(), [&](const materialx::Node &node) {
      return node.nodedef == test_case.nodedef;
    });
    ASSERT_NE(it, source.nodes.end()) << test_case.nodedef;
    EXPECT_TRUE(it->links.contains("in1") || it->color3_inputs.contains("in1"));
    if (it->links.contains("in1")) {
      EXPECT_EQ(it->links.at("in1").type, materialx::Type::Color3);
    }
    EXPECT_TRUE(it->links.contains("in2") || it->inputs.contains("in2"));
    if (it->links.contains("in2")) {
      EXPECT_EQ(it->links.at("in2").type, materialx::Type::Float);
    }
  }
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  std::unordered_set<NodeMix> actual_types;
  for (ShaderNode *node : lowered.nodes) {
    if (const auto *mix = dynamic_cast<MixNode *>(node)) actual_types.insert(mix->get_mix_type());
  }
  int divide_components = 0;
  for (ShaderNode *node : lowered.nodes) {
    if (auto *component = dynamic_cast<MathNode *>(node))
      divide_components += component->get_math_type() == NODE_MATH_MATERIALX_DIVIDE;
  }
  for (const MathCase &test_case : cases) {
    if (string(test_case.nodedef) == "ND_divide_color3FA") EXPECT_EQ(divide_components, 3);
    else if (string(test_case.nodedef) == "ND_multiply_color3FA") {
      const auto operation = std::find_if(source.nodes.begin(), source.nodes.end(),
          [&](const materialx::Node &node) { return node.nodedef == test_case.nodedef; });
      ASSERT_NE(operation, source.nodes.end());
      ASSERT_TRUE(operation->links.contains("in1"));
      const bool linked_scalar = operation->links.contains("in2");
      ASSERT_NE(linked_scalar, operation->inputs.contains("in2"));
      const float scalar_factor = 0.25f + 2.0f * 0.1f;
      ShaderNode *left = materialx_multiply_named_node(lowered, operation->links.at("in1").source_node);
      ShaderOutput *second = nullptr;
      ASSERT_NE(left, nullptr);
      if (linked_scalar) {
        const auto &link = operation->links.at("in2");
        EXPECT_EQ(link.type, materialx::Type::Float);
        EXPECT_EQ(link.source_output, "out");
        EXPECT_EQ(link.source_node, math[2].GetPath().GetString() + "Scalar");
        const auto scalar_source = std::find_if(source.nodes.begin(), source.nodes.end(),
            [&](const materialx::Node &node) { return node.name == link.source_node; });
        ASSERT_NE(scalar_source, source.nodes.end());
        EXPECT_EQ(scalar_source->nodedef, "ND_constant_float");
        ASSERT_TRUE(scalar_source->outputs.contains("out"));
        EXPECT_EQ(scalar_source->outputs.at("out"), materialx::Type::Float);
        ShaderNode *right = materialx_multiply_named_node(lowered, link.source_node);
        ASSERT_NE(right, nullptr);
        second = right->output("Value");
        ASSERT_NE(second, nullptr);
      }
      else {
        EXPECT_FLOAT_EQ(operation->inputs.at("in2"), scalar_factor);
      }
      expect_materialx_color3_multiply(lowered, operation->name, true,
          left->output("Color"), second, zero_float3(),
          make_float3(scalar_factor, scalar_factor, scalar_factor));
      int private_multiply_components = 0;
      for (ShaderNode *node : lowered.nodes) {
        if (auto *component = dynamic_cast<MathNode *>(node))
          private_multiply_components += component->get_math_type() == NODE_MATH_MATERIALX_MULTIPLY;
      }
      EXPECT_EQ(private_multiply_components, 3);
    }
    else if (string(test_case.nodedef) == "ND_min_color3FA" ||
             string(test_case.nodedef) == "ND_max_color3FA") {
      const auto operation = std::find_if(source.nodes.begin(), source.nodes.end(),
          [&](const materialx::Node &node) { return node.nodedef == test_case.nodedef; });
      ASSERT_NE(operation, source.nodes.end());
      ASSERT_TRUE(operation->links.contains("in1"));
      EXPECT_EQ(operation->links.at("in1").type, materialx::Type::Color3);
      EXPECT_EQ(operation->links.at("in1").source_output, "out");
      const bool linked_scalar = operation->links.contains("in2");
      ASSERT_NE(linked_scalar, operation->inputs.contains("in2"));
      const bool minimum = string(test_case.nodedef) == "ND_min_color3FA";
      const size_t case_index = minimum ? 4 : 5;
      EXPECT_STREQ(cases[case_index].nodedef, test_case.nodedef);
      const float scalar_factor = 0.25f + float(case_index) * 0.1f;
      ShaderNode *left = materialx_multiply_named_node(lowered, operation->links.at("in1").source_node);
      ASSERT_NE(left, nullptr);
      ShaderOutput *second = nullptr;
      if (linked_scalar) {
        const auto &link = operation->links.at("in2");
        EXPECT_EQ(link.type, materialx::Type::Float);
        EXPECT_EQ(link.source_output, "out");
        EXPECT_EQ(link.source_node, string(test_case.name) + "Scalar");
        const auto scalar_source = std::find_if(source.nodes.begin(), source.nodes.end(),
            [&](const materialx::Node &node) { return node.name == link.source_node; });
        ASSERT_NE(scalar_source, source.nodes.end());
        EXPECT_EQ(scalar_source->nodedef, "ND_constant_float");
        ASSERT_TRUE(scalar_source->outputs.contains("out"));
        EXPECT_EQ(scalar_source->outputs.at("out"), materialx::Type::Float);
        ASSERT_TRUE(scalar_source->inputs.contains("value"));
        EXPECT_FLOAT_EQ(scalar_source->inputs.at("value"), scalar_factor);
        ShaderNode *right = materialx_multiply_named_node(lowered, link.source_node);
        ASSERT_NE(right, nullptr);
        second = right->output("Value");
        ASSERT_NE(second, nullptr);
      }
      else {
        EXPECT_FLOAT_EQ(operation->inputs.at("in2"), scalar_factor);
      }
      expect_materialx_color3_component_edge(lowered, operation->name, true,
          left->output("Color"), second, zero_float3(), make_float3(scalar_factor),
          minimum ? NODE_MATH_MINIMUM : NODE_MATH_MAXIMUM);
    }
    else EXPECT_TRUE(actual_types.contains(test_case.mix_type));
  }
}

TEST(materialx_usdshade_reader, reads_and_lowers_chained_color3_modulo_and_power)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory(); ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/Color3ComponentMath"));
  const auto shader = [&](const char *name, const char *id) { pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/Color3ComponentMath").AppendChild(pxr::TfToken(name))); result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id))); result.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f); return result; };
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/Color3ComponentMath/OpenPBR")); surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader"))); surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader first = shader("First", "ND_constant_color3"); first.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f).Set(pxr::GfVec3f(5.5f, 6.5f, 7.5f));
  pxr::UsdShadeShader second = shader("Second", "ND_constant_color3"); second.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f).Set(pxr::GfVec3f(2.0f, 3.0f, 4.0f));
  pxr::UsdShadeShader modulo = shader("Modulo", "ND_modulo_color3"); pxr::UsdShadeShader power = shader("Power", "ND_power_color3");
  ASSERT_TRUE(modulo.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Color3f).ConnectToSource(first.ConnectableAPI(), pxr::TfToken("out"))); ASSERT_TRUE(modulo.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Color3f).ConnectToSource(second.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(power.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Color3f).ConnectToSource(modulo.ConnectableAPI(), pxr::TfToken("out"))); ASSERT_TRUE(power.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Color3f).ConnectToSource(second.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f).ConnectToSource(power.ConnectableAPI(), pxr::TfToken("out"))); const pxr::TfToken context("mtlx", pxr::TfToken::Immortal); ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
  materialx::Graph graph; string error; ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error; ShaderGraph lowered; ASSERT_TRUE(materialx::lower(graph, &lowered));
  int modulo_count = 0, power_count = 0; for (ShaderNode *node : lowered.nodes) if (const auto *math = dynamic_cast<MathNode *>(node)) { modulo_count += math->get_math_type() == NODE_MATH_FLOORED_MODULO; power_count += math->get_math_type() == NODE_MATH_POWER; } EXPECT_EQ(modulo_count, 3); EXPECT_EQ(power_count, 3);
}

TEST(materialx_usdshade_reader, reads_and_lowers_color3_safepower_with_negative_channel)
{
  const pxr::UsdStageRefPtr stage=pxr::UsdStage::CreateInMemory(); ASSERT_TRUE(stage); const pxr::UsdShadeMaterial material=pxr::UsdShadeMaterial::Define(stage,pxr::SdfPath("/Looks/SafePower"));
  const auto shader=[&](const char *name,const char *id){ pxr::UsdShadeShader s=pxr::UsdShadeShader::Define(stage,pxr::SdfPath("/Looks/SafePower").AppendChild(pxr::TfToken(name))); s.CreateIdAttr(pxr::VtValue(pxr::TfToken(id))); s.CreateOutput(pxr::TfToken("out"),pxr::SdfValueTypeNames->Color3f); return s; };
  pxr::UsdShadeShader surface=pxr::UsdShadeShader::Define(stage,pxr::SdfPath("/Looks/SafePower/OpenPBR")); surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader"))); surface.CreateOutput(pxr::TfToken("out"),pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader value=shader("Value","ND_constant_color3"); value.CreateInput(pxr::TfToken("value"),pxr::SdfValueTypeNames->Color3f).Set(pxr::GfVec3f(-2.0f,3.0f,4.0f)); pxr::UsdShadeShader exponent=shader("Exponent","ND_constant_color3"); exponent.CreateInput(pxr::TfToken("value"),pxr::SdfValueTypeNames->Color3f).Set(pxr::GfVec3f(2.0f,2.0f,2.0f)); pxr::UsdShadeShader safe=shader("Safe","ND_safepower_color3");
  ASSERT_TRUE(safe.CreateInput(pxr::TfToken("in1"),pxr::SdfValueTypeNames->Color3f).ConnectToSource(value.ConnectableAPI(),pxr::TfToken("out"))); ASSERT_TRUE(safe.CreateInput(pxr::TfToken("in2"),pxr::SdfValueTypeNames->Color3f).ConnectToSource(exponent.ConnectableAPI(),pxr::TfToken("out"))); ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"),pxr::SdfValueTypeNames->Color3f).ConnectToSource(safe.ConnectableAPI(),pxr::TfToken("out"))); const pxr::TfToken context("mtlx",pxr::TfToken::Immortal); ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),pxr::TfToken("out")));
  materialx::Graph graph; string error; ASSERT_TRUE(materialx::read_usdshade_graph(material,&graph,&error)) << error; const auto it=std::find_if(graph.nodes.begin(),graph.nodes.end(),[](const materialx::Node &n){return n.nodedef=="ND_safepower_color3";}); ASSERT_NE(it,graph.nodes.end()); EXPECT_EQ(it->links.at("in1").type,materialx::Type::Color3); EXPECT_EQ(it->links.at("in2").type,materialx::Type::Color3);
  ShaderGraph lowered; ASSERT_TRUE(materialx::lower(graph,&lowered)); int abs=0,sign=0,power=0,multiply=0; for(ShaderNode *n:lowered.nodes) if(const auto *m=dynamic_cast<MathNode *>(n)){abs+=m->get_math_type()==NODE_MATH_ABSOLUTE;sign+=m->get_math_type()==NODE_MATH_SIGN;power+=m->get_math_type()==NODE_MATH_POWER;multiply+=m->get_math_type()==NODE_MATH_MULTIPLY;} EXPECT_EQ(abs,3); EXPECT_EQ(sign,3); EXPECT_EQ(power,3); EXPECT_EQ(multiply,3);
}

TEST(materialx_usdshade_reader, reads_and_lowers_scalar_domain_and_safepower_batch)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::SdfPath root("/Looks/ScalarDomainSafePower");
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
  const auto shader = [&](const char *name, const char *id) {
    pxr::UsdShadeShader shader = pxr::UsdShadeShader::Define(stage, root.AppendChild(pxr::TfToken(name)));
    shader.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    shader.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
    return shader;
  };

  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(stage, root.AppendChild(pxr::TfToken("OpenPBR")));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader acos = shader("Acos", "ND_acos_float");
  acos.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  pxr::UsdShadeShader asin = shader("Asin", "ND_asin_float");
  ASSERT_TRUE(asin.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float).ConnectToSource(acos.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader atan2 = shader("Atan2", "ND_atan2_float");
  ASSERT_TRUE(atan2.CreateInput(pxr::TfToken("iny"), pxr::SdfValueTypeNames->Float).ConnectToSource(asin.ConnectableAPI(), pxr::TfToken("out")));
  atan2.CreateInput(pxr::TfToken("inx"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  pxr::UsdShadeShader ln = shader("Ln", "ND_ln_float");
  ASSERT_TRUE(ln.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float).ConnectToSource(atan2.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader safepower = shader("SafePower", "ND_safepower_float");
  ASSERT_TRUE(safepower.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).ConnectToSource(ln.ConnectableAPI(), pxr::TfToken("out")));
  safepower.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(2.0f);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float).ConnectToSource(safepower.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  for (const char *nodedef : {"ND_acos_float", "ND_asin_float", "ND_atan2_float", "ND_ln_float", "ND_safepower_float"}) {
    EXPECT_NE(std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const materialx::Node &node) { return node.nodedef == nodedef; }), graph.nodes.end()) << nodedef;
  }
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  int acos_count = 0, asin_count = 0, atan2_count = 0, logarithm_count = 0, power_count = 0;
  for (ShaderNode *node : lowered.nodes) {
    if (const auto *math = dynamic_cast<MathNode *>(node)) {
      acos_count += math->get_math_type() == NODE_MATH_ARCCOSINE;
      asin_count += math->get_math_type() == NODE_MATH_ARCSINE;
      atan2_count += math->get_math_type() == NODE_MATH_ARCTAN2;
      logarithm_count += math->get_math_type() == NODE_MATH_LOGARITHM;
      power_count += math->get_math_type() == NODE_MATH_POWER;
    }
  }
  EXPECT_EQ(acos_count, 1);
  EXPECT_EQ(asin_count, 1);
  EXPECT_EQ(atan2_count, 1);
  EXPECT_EQ(logarithm_count, 1);
  EXPECT_GE(power_count, 1);
}

TEST(materialx_usdshade_reader, reads_and_lowers_vector_safepower_batch)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::SdfPath root("/Looks/VectorSafePower");
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader shader = pxr::UsdShadeShader::Define(stage, root.AppendChild(pxr::TfToken(name)));
    shader.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    shader.CreateOutput(pxr::TfToken("out"), type);
    return shader;
  };

  pxr::UsdShadeShader surface = shader("OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader v2_input = shader("Vector2Input", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
  v2_input.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(-2.0f, 3.0f));
  pxr::UsdShadeShader v2_exp = shader("Vector2Exponent", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
  v2_exp.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(2.0f, 3.0f));
  pxr::UsdShadeShader v2 = shader("SafeVector2", "ND_safepower_vector2", pxr::SdfValueTypeNames->Float2);
  ASSERT_TRUE(v2.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float2).ConnectToSource(v2_input.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(v2.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float2).ConnectToSource(v2_exp.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader v2fa = shader("SafeVector2FA", "ND_safepower_vector2FA", pxr::SdfValueTypeNames->Float2);
  ASSERT_TRUE(v2fa.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float2).ConnectToSource(v2.ConnectableAPI(), pxr::TfToken("out")));
  v2fa.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(2.0f);
  pxr::UsdShadeShader v2_extract = shader("ExtractVector2", "ND_extract_vector2", pxr::SdfValueTypeNames->Float);
  v2_extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
  ASSERT_TRUE(v2_extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2).ConnectToSource(v2fa.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader v3_input = shader("Vector3Input", "ND_constant_vector3", pxr::SdfValueTypeNames->Float3);
  v3_input.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(-2.0f, 3.0f, -4.0f));
  pxr::UsdShadeShader v3_exp = shader("Vector3Exponent", "ND_constant_vector3", pxr::SdfValueTypeNames->Float3);
  v3_exp.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(2.0f, 3.0f, 0.5f));
  pxr::UsdShadeShader v3 = shader("SafeVector3", "ND_safepower_vector3", pxr::SdfValueTypeNames->Float3);
  ASSERT_TRUE(v3.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float3).ConnectToSource(v3_input.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(v3.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float3).ConnectToSource(v3_exp.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader v3fa = shader("SafeVector3FA", "ND_safepower_vector3FA", pxr::SdfValueTypeNames->Float3);
  ASSERT_TRUE(v3fa.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float3).ConnectToSource(v3.ConnectableAPI(), pxr::TfToken("out")));
  v3fa.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(2.0f);
  pxr::UsdShadeShader v3_extract = shader("ExtractVector3", "ND_extract_vector3", pxr::SdfValueTypeNames->Float);
  v3_extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
  ASSERT_TRUE(v3_extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3).ConnectToSource(v3fa.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader add = shader("Add", "ND_add_float", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).ConnectToSource(v2_extract.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).ConnectToSource(v3_extract.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float).ConnectToSource(add.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  for (const char *nodedef : {"ND_safepower_vector2", "ND_safepower_vector2FA", "ND_safepower_vector3", "ND_safepower_vector3FA"}) {
    EXPECT_NE(std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const materialx::Node &node) { return node.nodedef == nodedef; }), graph.nodes.end()) << nodedef;
  }
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  int power_count = 0, sign_count = 0;
  for (ShaderNode *node : lowered.nodes) {
    if (const auto *math = dynamic_cast<MathNode *>(node)) {
      power_count += math->get_math_type() == NODE_MATH_POWER;
      sign_count += math->get_math_type() == NODE_MATH_SIGN;
    }
  }
  EXPECT_EQ(power_count, 10);
  EXPECT_EQ(sign_count, 10);
}

TEST(materialx_usdshade_reader, reads_color3fa_invert_and_safepower_literal_scalars)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::SdfPath root("/Looks/Color3FA");
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
  const auto shader = [&](const char *name,
                          const char *id,
                          const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, root.AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader color = shader(
      "Color", "ND_constant_color3", pxr::SdfValueTypeNames->Color3f);
  color.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(-2.0f, 3.0f, -4.0f));
  pxr::UsdShadeShader invert = shader(
      "Invert", "ND_invert_color3FA", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(invert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color.ConnectableAPI(), pxr::TfToken("out")));
  invert.CreateInput(pxr::TfToken("amount"), pxr::SdfValueTypeNames->Float).Set(0.625f);
  pxr::UsdShadeShader safe = shader(
      "Safe", "ND_safepower_color3FA", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(safe.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(invert.ConnectableAPI(), pxr::TfToken("out")));
  safe.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(2.25f);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(safe.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto invert_node = std::find_if(
      graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
        return node.nodedef == "ND_invert_color3FA";
      });
  const auto safe_node = std::find_if(
      graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
        return node.nodedef == "ND_safepower_color3FA";
      });
  ASSERT_NE(invert_node, graph.nodes.end());
  ASSERT_NE(safe_node, graph.nodes.end());
  EXPECT_FLOAT_EQ(invert_node->inputs.at("amount"), 0.625f);
  EXPECT_FLOAT_EQ(safe_node->inputs.at("in2"), 2.25f);
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, rejects_nonfinite_color3fa_scalar_operands_without_mutation)
{
  for (const auto &[nodedef, scalar_input, connected, invalid] :
       {std::tuple{"ND_invert_color3FA",
                   "amount",
                   false,
                   std::numeric_limits<float>::infinity()},
        std::tuple{"ND_invert_color3FA",
                   "amount",
                   true,
                   std::numeric_limits<float>::quiet_NaN()},
        std::tuple{"ND_safepower_color3FA",
                   "in2",
                   false,
                   std::numeric_limits<float>::quiet_NaN()},
        std::tuple{"ND_safepower_color3FA",
                   "in2",
                   true,
                   std::numeric_limits<float>::infinity()}})
  {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::SdfPath root("/Looks/InvalidColor3FAScalar");
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
    const auto shader = [&](const char *name,
                            const char *id,
                            const pxr::SdfValueTypeName &type) {
      pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
          stage, root.AppendChild(pxr::TfToken(name)));
      result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      result.CreateOutput(pxr::TfToken("out"), type);
      return result;
    };
    pxr::UsdShadeShader surface = shader(
        "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
    pxr::UsdShadeShader node = shader(
        "Invalid", nodedef, pxr::SdfValueTypeNames->Color3f);
    pxr::UsdShadeShader color = shader(
        "Color", "ND_constant_color3", pxr::SdfValueTypeNames->Color3f);
    color.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
        .Set(pxr::GfVec3f(-2.0f, 3.0f, -4.0f));
    const char *color_input = string(nodedef) == "ND_invert_color3FA" ? "in" : "in1";
    ASSERT_TRUE(node.CreateInput(pxr::TfToken(color_input), pxr::SdfValueTypeNames->Color3f)
                    .ConnectToSource(color.ConnectableAPI(), pxr::TfToken("out")));
    pxr::UsdShadeInput scalar =
        node.CreateInput(pxr::TfToken(scalar_input), pxr::SdfValueTypeNames->Float);
    if (connected) {
      pxr::UsdShadeShader constant = shader(
          "InvalidScalar", "ND_constant_float", pxr::SdfValueTypeNames->Float);
      constant.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(invalid);
      ASSERT_TRUE(
          scalar.ConnectToSource(constant.ConnectableAPI(), pxr::TfToken("out")));
    }
    else {
      scalar.Set(invalid);
    }
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"),
                                   pxr::SdfValueTypeNames->Color3f)
                    .ConnectToSource(node.ConnectableAPI(), pxr::TfToken("out")));
    const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
        surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph graph;
    graph.nodes.push_back({"sentinel", "unsupported"});
    string error;
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error))
        << nodedef << (connected ? " connected" : " literal");
    EXPECT_NE(error.find("finite"), string::npos)
        << nodedef << (connected ? " connected" : " literal") << ": " << error;
    ASSERT_EQ(graph.nodes.size(), 1);
    EXPECT_EQ(graph.nodes.front().name, "sentinel");
  }
}

TEST(materialx_usdshade_reader, rejects_nonfinite_vector_safepower_literals_without_mutation)
{
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float infinity = std::numeric_limits<float>::infinity();
  for (const auto &[nodedef, vector3, scalar_exponent, invalid_first] :
       {std::tuple{"ND_safepower_vector2", false, false, true},
        std::tuple{"ND_safepower_vector3", true, false, false},
        std::tuple{"ND_safepower_vector2FA", false, true, false},
        std::tuple{"ND_safepower_vector3FA", true, true, false}})
  {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::SdfPath root("/Looks/InvalidVectorSafePower");
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
    const pxr::SdfValueTypeName vector_type =
        vector3 ? pxr::SdfValueTypeNames->Float3 : pxr::SdfValueTypeNames->Float2;
    pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
        stage, root.AppendChild(pxr::TfToken("OpenPBR")));
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    pxr::UsdShadeShader power = pxr::UsdShadeShader::Define(
        stage, root.AppendChild(pxr::TfToken("SafePower")));
    power.CreateIdAttr(pxr::VtValue(pxr::TfToken(nodedef)));
    power.CreateOutput(pxr::TfToken("out"), vector_type);
    if (vector3) {
      power.CreateInput(pxr::TfToken("in1"), vector_type)
          .Set(pxr::GfVec3f(invalid_first ? nan : -2.0f, 3.0f, 4.0f));
      if (!scalar_exponent) {
        power.CreateInput(pxr::TfToken("in2"), vector_type)
            .Set(pxr::GfVec3f(2.0f, 3.0f, invalid_first ? 0.5f : infinity));
      }
    }
    else {
      power.CreateInput(pxr::TfToken("in1"), vector_type)
          .Set(pxr::GfVec2f(invalid_first ? nan : -2.0f, 3.0f));
      if (!scalar_exponent) {
        power.CreateInput(pxr::TfToken("in2"), vector_type).Set(pxr::GfVec2f(2.0f, 3.0f));
      }
    }
    if (scalar_exponent) {
      power.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
          .Set(vector3 ? infinity : nan);
    }
    pxr::UsdShadeShader extract = pxr::UsdShadeShader::Define(
        stage, root.AppendChild(pxr::TfToken("Extract")));
    extract.CreateIdAttr(pxr::VtValue(pxr::TfToken(
        vector3 ? "ND_extract_vector3" : "ND_extract_vector2")));
    extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
    ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), vector_type)
                    .ConnectToSource(power.ConnectableAPI(), pxr::TfToken("out")));
    extract.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"),
                                   pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
    const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
        surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph graph;
    graph.nodes.push_back({"sentinel", "unsupported"});
    string error;
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error)) << nodedef;
    ASSERT_EQ(graph.nodes.size(), 1) << nodedef;
    EXPECT_EQ(graph.nodes.front().name, "sentinel") << nodedef;
  }
}

TEST(materialx_usdshade_reader, reads_and_lowers_vector2_scalar_remap)
{
  const pxr::UsdStageRefPtr stage=pxr::UsdStage::CreateInMemory(); ASSERT_TRUE(stage); const pxr::UsdShadeMaterial material=pxr::UsdShadeMaterial::Define(stage,pxr::SdfPath("/Looks/Vector2RemapFA")); const auto shader=[&](const char *name,const char *id,const pxr::SdfValueTypeName &type){pxr::UsdShadeShader s=pxr::UsdShadeShader::Define(stage,pxr::SdfPath("/Looks/Vector2RemapFA").AppendChild(pxr::TfToken(name)));s.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));s.CreateOutput(pxr::TfToken("out"),type);return s;}; pxr::UsdShadeShader surface=shader("OpenPBR","ND_open_pbr_surface_surfaceshader",pxr::SdfValueTypeNames->Token),input=shader("Input","ND_constant_vector2",pxr::SdfValueTypeNames->Float2),remap=shader("Remap","ND_remap_vector2FA",pxr::SdfValueTypeNames->Float2),extract=shader("Extract","ND_extract_vector2",pxr::SdfValueTypeNames->Float); input.CreateInput(pxr::TfToken("value"),pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(.25f,.75f)); ASSERT_TRUE(remap.CreateInput(pxr::TfToken("in"),pxr::SdfValueTypeNames->Float2).ConnectToSource(input.ConnectableAPI(),pxr::TfToken("out"))); for(const auto &[name,value]:{std::pair{"inlow",0.0f},{"inhigh",1.0f},{"outlow",-1.0f},{"outhigh",1.0f}})remap.CreateInput(pxr::TfToken(name),pxr::SdfValueTypeNames->Float).Set(value); extract.CreateInput(pxr::TfToken("index"),pxr::SdfValueTypeNames->Int).Set(0); ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"),pxr::SdfValueTypeNames->Float2).ConnectToSource(remap.ConnectableAPI(),pxr::TfToken("out"))); ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"),pxr::SdfValueTypeNames->Float).ConnectToSource(extract.ConnectableAPI(),pxr::TfToken("out"))); const pxr::TfToken context("mtlx",pxr::TfToken::Immortal); ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),pxr::TfToken("out"))); materialx::Graph source;string error;ASSERT_TRUE(materialx::read_usdshade_graph(material,&source,&error))<<error;ShaderGraph lowered;ASSERT_TRUE(materialx::lower(source,&lowered));int ranges=0;for(ShaderNode *node:lowered.nodes)if(const VectorMapRangeNode *range=dynamic_cast<VectorMapRangeNode *>(node)){++ranges;EXPECT_FALSE(range->get_use_clamp());}EXPECT_EQ(ranges,1);
}

TEST(materialx_usdshade_reader, reads_and_lowers_vector3_remap_and_scalar_remap)
{
  const pxr::UsdStageRefPtr stage=pxr::UsdStage::CreateInMemory(); ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material=pxr::UsdShadeMaterial::Define(stage,pxr::SdfPath("/Looks/Vector3Remap"));
  const auto shader=[&](const char *name,const char *id,const pxr::SdfValueTypeName &type){pxr::UsdShadeShader s=pxr::UsdShadeShader::Define(stage,pxr::SdfPath("/Looks/Vector3Remap").AppendChild(pxr::TfToken(name)));s.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));s.CreateOutput(pxr::TfToken("out"),type);return s;};
  pxr::UsdShadeShader surface=shader("OpenPBR","ND_open_pbr_surface_surfaceshader",pxr::SdfValueTypeNames->Token),input=shader("Input","ND_constant_vector3",pxr::SdfValueTypeNames->Float3),remap=shader("Remap","ND_remap_vector3",pxr::SdfValueTypeNames->Float3),remap_fa=shader("RemapFA","ND_remap_vector3FA",pxr::SdfValueTypeNames->Float3),extract=shader("Extract","ND_extract_vector3",pxr::SdfValueTypeNames->Float);
  input.CreateInput(pxr::TfToken("value"),pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(.25f,.5f,.75f));
  ASSERT_TRUE(remap.CreateInput(pxr::TfToken("in"),pxr::SdfValueTypeNames->Float3).ConnectToSource(input.ConnectableAPI(),pxr::TfToken("out")));
  for(const auto &[name,value]:{std::pair{"inlow",pxr::GfVec3f(0)}, {"inhigh",pxr::GfVec3f(1)}, {"outlow",pxr::GfVec3f(-1)}, {"outhigh",pxr::GfVec3f(1)}}) remap.CreateInput(pxr::TfToken(name),pxr::SdfValueTypeNames->Float3).Set(value);
  ASSERT_TRUE(remap_fa.CreateInput(pxr::TfToken("in"),pxr::SdfValueTypeNames->Float3).ConnectToSource(remap.ConnectableAPI(),pxr::TfToken("out")));
  for(const auto &[name,value]:{std::pair{"inlow",0.0f}, {"inhigh",1.0f}, {"outlow",-1.0f}, {"outhigh",1.0f}}) remap_fa.CreateInput(pxr::TfToken(name),pxr::SdfValueTypeNames->Float).Set(value);
  extract.CreateInput(pxr::TfToken("index"),pxr::SdfValueTypeNames->Int).Set(0); ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"),pxr::SdfValueTypeNames->Float3).ConnectToSource(remap_fa.ConnectableAPI(),pxr::TfToken("out"))); ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"),pxr::SdfValueTypeNames->Float).ConnectToSource(extract.ConnectableAPI(),pxr::TfToken("out"))); const pxr::TfToken context("mtlx",pxr::TfToken::Immortal); ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),pxr::TfToken("out")));
  materialx::Graph source; string error; ASSERT_TRUE(materialx::read_usdshade_graph(material,&source,&error))<<error; ShaderGraph lowered; ASSERT_TRUE(materialx::lower(source,&lowered)); int ranges=0; for(ShaderNode *node:lowered.nodes) if(const VectorMapRangeNode *range=dynamic_cast<VectorMapRangeNode *>(node)){++ranges; EXPECT_EQ(range->get_range_type(),NODE_MAP_RANGE_LINEAR); EXPECT_FALSE(range->get_use_clamp());} EXPECT_EQ(ranges,2);
}

TEST(materialx_usdshade_reader, accepts_vector3f_bounds_on_vector3_remap_transactionally)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Vector3fRemap"));
  const auto shader = [&](const char *name,
                          const char *id,
                          const pxr::SdfValueTypeName &output_type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath(string("/Looks/Vector3fRemap/") + name));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), output_type);
    return result;
  };
  pxr::UsdShadeShader input = shader(
      "Input", "ND_constant_vector3", pxr::SdfValueTypeNames->Vector3f);
  input.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Vector3f)
      .Set(pxr::GfVec3f(0.25f, 0.5f, 0.75f));
  pxr::UsdShadeShader remap = shader(
      "Remap", "ND_remap_vector3", pxr::SdfValueTypeNames->Vector3f);
  const pxr::UsdShadeInput in = remap.CreateInput(
      pxr::TfToken("in"), pxr::SdfValueTypeNames->Vector3f);
  ASSERT_TRUE(in.ConnectToSource(input.ConnectableAPI(), pxr::TfToken("out")));
  for (const auto &[name, value] : {std::pair{"inlow", pxr::GfVec3f(-1.0f)},
                                    {"inhigh", pxr::GfVec3f(1.0f)},
                                    {"outlow", pxr::GfVec3f(6.0f)},
                                    {"outhigh", pxr::GfVec3f(20.0f)}})
  {
    remap.CreateInput(pxr::TfToken(name), pxr::SdfValueTypeNames->Vector3f).Set(value);
  }
  pxr::UsdShadeShader magnitude = shader(
      "Magnitude", "ND_magnitude_vector3", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(magnitude.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Vector3f)
                  .ConnectToSource(remap.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader surface = shader(
      "Surface", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"),
                                  pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(magnitude.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const auto remap_node = std::find_if(source.nodes.begin(), source.nodes.end(), [](const auto &node) {
    return node.nodedef == "ND_remap_vector3";
  });
  ASSERT_NE(remap_node, source.nodes.end());
  EXPECT_EQ(remap_node->links.at("in").source_node, "Input");
  EXPECT_FLOAT_EQ(remap_node->vector3_inputs.at("inlow").x, -1.0f);
  EXPECT_FLOAT_EQ(remap_node->vector3_inputs.at("inhigh").x, 1.0f);
  EXPECT_FLOAT_EQ(remap_node->vector3_inputs.at("outlow").x, 6.0f);
  EXPECT_FLOAT_EQ(remap_node->vector3_inputs.at("outhigh").x, 20.0f);
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered, &error)) << error;
  EXPECT_EQ(std::count_if(lowered.nodes.begin(), lowered.nodes.end(), [](const ShaderNode *node) {
              return dynamic_cast<const VectorMapRangeNode *>(node) != nullptr;
            }),
            1);

  ASSERT_TRUE(remap.GetInput(pxr::TfToken("inlow"))
                  .GetAttr().SetTypeName(pxr::SdfValueTypeNames->Color3f));
  materialx::Graph rejected;
  rejected.nodes.push_back({"sentinel", "unsupported"});
  error.clear();
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &rejected, &error));
  EXPECT_NE(error.find("ND_remap_vector3 requires finite vector3 bounds"), string::npos) << error;
  ASSERT_EQ(rejected.nodes.size(), 1u);
  EXPECT_EQ(rejected.nodes.front().name, "sentinel");
}

TEST(materialx_usdshade_reader, reads_and_lowers_linear_vector2_range_and_clamp)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/VectorAdjustment"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/VectorAdjustment/OpenPBR"));
  pxr::UsdShadeShader uv = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/VectorAdjustment/UV"));
  pxr::UsdShadeShader remap = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/VectorAdjustment/Remap"));
  pxr::UsdShadeShader range = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/VectorAdjustment/Range"));
  pxr::UsdShadeShader clamp = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/VectorAdjustment/Clamp"));
  pxr::UsdShadeShader magnitude = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/VectorAdjustment/Magnitude"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_vector2")));
  uv.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set("st");
  uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);

  remap.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_remap_vector2")));
  ASSERT_TRUE(remap.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  for (const auto &[name, value] : {std::pair{"inlow", pxr::GfVec2f(0.0f, 0.0f)},
                                    {"inhigh", pxr::GfVec2f(1.0f, 1.0f)},
                                    {"outlow", pxr::GfVec2f(-1.0f, -0.5f)},
                                    {"outhigh", pxr::GfVec2f(1.0f, 0.5f)}})
  {
    remap.CreateInput(pxr::TfToken(name), pxr::SdfValueTypeNames->Float2).Set(value);
  }
  remap.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);

  range.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_range_vector2")));
  ASSERT_TRUE(range.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(remap.ConnectableAPI(), pxr::TfToken("out")));
  for (const auto &[name, value] : {std::pair{"inlow", pxr::GfVec2f(-1.0f, -0.5f)},
                                    {"inhigh", pxr::GfVec2f(1.0f, 0.5f)},
                                    {"gamma", pxr::GfVec2f(1.0f, 1.0f)},
                                    {"outlow", pxr::GfVec2f(0.0f, 0.0f)},
                                    {"outhigh", pxr::GfVec2f(1.0f, 1.0f)}})
  {
    range.CreateInput(pxr::TfToken(name), pxr::SdfValueTypeNames->Float2).Set(value);
  }
  range.CreateInput(pxr::TfToken("doclamp"), pxr::SdfValueTypeNames->Bool).Set(true);
  range.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);

  clamp.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_clamp_vector2")));
  ASSERT_TRUE(clamp.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(range.ConnectableAPI(), pxr::TfToken("out")));
  clamp.CreateInput(pxr::TfToken("low"), pxr::SdfValueTypeNames->Float2).Set(
      pxr::GfVec2f(0.1f, 0.2f));
  clamp.CreateInput(pxr::TfToken("high"), pxr::SdfValueTypeNames->Float2).Set(
      pxr::GfVec2f(0.9f, 0.8f));
  clamp.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  magnitude.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_magnitude_vector2")));
  ASSERT_TRUE(magnitude.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(clamp.ConnectableAPI(), pxr::TfToken("out")));
  magnitude.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(magnitude.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  int ranges = 0;
  int clamps = 0;
  VectorMathNode *clamp_maximum = nullptr;
  VectorMathNode *clamp_minimum = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    if (const VectorMapRangeNode *range_node = dynamic_cast<VectorMapRangeNode *>(node)) {
      ++ranges;
      if (node->name == "Range") {
        EXPECT_TRUE(range_node->get_use_clamp());
      }
    }
    if (VectorMathNode *clamp_node = dynamic_cast<VectorMathNode *>(node)) {
      if (node->name == "Clamp.maximum") {
        EXPECT_EQ(clamp_node->get_math_type(), NODE_VECTOR_MATH_MAXIMUM);
        clamp_maximum = clamp_node;
        ++clamps;
      }
      else if (node->name == "Clamp") {
        EXPECT_EQ(clamp_node->get_math_type(), NODE_VECTOR_MATH_MINIMUM);
        clamp_minimum = clamp_node;
        ++clamps;
      }
    }
  }
  EXPECT_EQ(ranges, 2);
  EXPECT_EQ(clamps, 2);
  ASSERT_NE(clamp_maximum, nullptr);
  ASSERT_NE(clamp_minimum, nullptr);
  EXPECT_EQ(clamp_maximum->get_vector2(), make_float3(0.1f, 0.2f, 0.0f));
  EXPECT_EQ(clamp_minimum->get_vector2(), make_float3(0.9f, 0.8f, 0.0f));
  ASSERT_NE(clamp_maximum->input("Vector1")->link, nullptr);
  EXPECT_EQ(clamp_maximum->input("Vector1")->link->parent->name, "Range");
  EXPECT_EQ(clamp_minimum->input("Vector1")->link, clamp_maximum->output("Vector"));
}

TEST(materialx_usdshade_reader, rejects_inexact_vector2_range_inputs_without_mutation)
{
  for (const int rejection : {0, 1, 2, 3, 4}) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::SdfPath root("/Looks/InvalidVector2Range");
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
    const auto shader = [&](const char *name,
                            const char *id,
                            const pxr::SdfValueTypeName &type) {
      pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
          stage, root.AppendChild(pxr::TfToken(name)));
      result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      result.CreateOutput(pxr::TfToken("out"), type);
      return result;
    };
    pxr::UsdShadeShader surface = shader(
        "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
    pxr::UsdShadeShader input = shader(
        "Input", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
    input.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.25f, 0.75f));
    pxr::UsdShadeShader range = shader(
        "Range", "ND_range_vector2", pxr::SdfValueTypeNames->Float2);
    ASSERT_TRUE(range.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                    .ConnectToSource(input.ConnectableAPI(), pxr::TfToken("out")));
    const float nan = std::numeric_limits<float>::quiet_NaN();
    range.CreateInput(pxr::TfToken("inlow"), pxr::SdfValueTypeNames->Float2)
        .Set(rejection == 2 ? pxr::GfVec2f(nan, 0.0f) : pxr::GfVec2f(0.0f, 0.0f));
    range.CreateInput(pxr::TfToken("inhigh"), pxr::SdfValueTypeNames->Float2)
        .Set(rejection == 3 ? pxr::GfVec2f(0.0f, 1.0f) : pxr::GfVec2f(1.0f, 1.0f));
    range.CreateInput(pxr::TfToken("gamma"), pxr::SdfValueTypeNames->Float2)
        .Set(rejection == 0 ? pxr::GfVec2f(0.0f, 1.0f) : pxr::GfVec2f(1.0f, 1.0f));
    range.CreateInput(pxr::TfToken("outlow"), pxr::SdfValueTypeNames->Float2)
        .Set(rejection == 4 ? pxr::GfVec2f(2.0f, 0.0f) : pxr::GfVec2f(0.0f, 0.0f));
    range.CreateInput(pxr::TfToken("outhigh"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(1.0f, 1.0f));
    if (rejection == 1) {
      range.CreateInput(pxr::TfToken("doclamp"), pxr::SdfValueTypeNames->Float).Set(1.0f);
    }
    else {
      range.CreateInput(pxr::TfToken("doclamp"), pxr::SdfValueTypeNames->Bool).Set(true);
    }
    pxr::UsdShadeShader extract = shader(
        "Extract", "ND_extract_vector2", pxr::SdfValueTypeNames->Float);
    extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
    ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                    .ConnectToSource(range.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"),
                                   pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
    const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
        surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph graph;
    graph.nodes.push_back({"sentinel", "unsupported"});
    string error;
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error)) << rejection;
    ASSERT_EQ(graph.nodes.size(), 1) << rejection;
    EXPECT_EQ(graph.nodes.front().name, "sentinel") << rejection;
  }
}

TEST(materialx_usdshade_reader, reads_vector4_to_vector3_convert_and_extract_w)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Vector4Extract"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Vector4Extract/OpenPBR"));
  pxr::UsdShadeShader source = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Vector4Extract/Source"));
  pxr::UsdShadeShader convert = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Vector4Extract/Convert"));
  pxr::UsdShadeShader extract = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Vector4Extract/ExtractW"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  source.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector4")));
  source.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(0.1f, 0.2f, 0.3f, 0.4f));
  source.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
  convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector4_vector3")));
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(source.ConnectableAPI(), pxr::TfToken("out")));
  convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  extract.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_vector4")));
  ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(source.ConnectableAPI(), pxr::TfToken("out")));
  extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
  extract.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_vector3"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_float"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  const vector<materialx::SelectedOutput> selected = {
      {"/Looks/Vector4Extract/Convert", "ND_convert_vector4_vector3", "out", materialx::Type::Vector3},
      {"/Looks/Vector4Extract/ExtractW", "ND_extract_vector4", "out", materialx::Type::Float},
  };
  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  ASSERT_TRUE(materialx::resolve_manifest_outputs(material, "mtlx", selected, &graph, &results, &error))
      << error;
  ASSERT_EQ(results.size(), 2);
  bool saw_convert = false;
  bool saw_extract = false;
  for (const materialx::Node &node : graph.nodes) {
    saw_convert = saw_convert || node.nodedef == "ND_convert_vector4_vector3";
    saw_extract = saw_extract || node.nodedef == "ND_extract_vector4";
  }
  EXPECT_TRUE(saw_convert);
  EXPECT_TRUE(saw_extract);
}

TEST(materialx_usdshade_reader, elides_value_typed_dot_identity_wrappers)
{
  /* Real MaterialX 1.39 evidence for value <dot>: stdlib_defs.mtlx declares
   * input "in" and output "out" with matching type and defaultinput="in";
   * genosl/genglsl/genmdl all implement these nodedefs as sourcecode="{{in}}". */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ValueDot"));
  pxr::UsdShadeShader color = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/ValueDot/Color"));
  pxr::UsdShadeShader dot = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/ValueDot/Dot"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/ValueDot/Surface"));

  color.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color3")));
  color.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.2f, 0.4f, 0.8f));
  color.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  dot.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_dot_color3")));
  ASSERT_TRUE(dot.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color.ConnectableAPI(), pxr::TfToken("out")));
  dot.CreateInput(pxr::TfToken("note"), pxr::SdfValueTypeNames->String).Set(std::string("color passthrough"));
  dot.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(dot.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput().ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source_graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source_graph, &error)) << error;
  ASSERT_EQ(source_graph.nodes.size(), 2);
  EXPECT_EQ(source_graph.nodes[0].nodedef, "ND_constant_color3");
  EXPECT_EQ(source_graph.nodes[1].nodedef, "ND_open_pbr_surface_surfaceshader");
  ASSERT_TRUE(source_graph.nodes[1].links.contains("base_color"));
  EXPECT_EQ(source_graph.nodes[1].links.at("base_color").source_node, source_graph.nodes[0].name);
}

TEST(materialx_usdshade_reader, reads_linked_standard_surface_subsurface_color)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/LinkedSSSColor"));
  pxr::UsdShadeShader color = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/LinkedSSSColor/SSSColor"));
  color.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color3")));
  color.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.8f, 0.2f, 0.1f));
  color.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/LinkedSSSColor/Standard"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_standard_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  surface.CreateInput(pxr::TfToken("subsurface"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("subsurface_color"),
                                  pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const auto read_surface = std::find_if(source.nodes.begin(), source.nodes.end(),
                                         [](const materialx::Node &node) {
                                           return node.name == "Standard";
                                         });
  ASSERT_NE(read_surface, source.nodes.end());
  ASSERT_TRUE(read_surface->links.contains("subsurface_color"));
  EXPECT_EQ(read_surface->links.at("subsurface_color").source_node, "SSSColor");
  EXPECT_EQ(read_surface->links.at("subsurface_color").type, materialx::Type::Color3);
  EXPECT_FALSE(read_surface->color3_inputs.contains("subsurface_color"));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered, &error)) << error;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    if (node->name == "Standard.standard_surface_base") {
      principled = dynamic_cast<PrincipledBsdfNode *>(node);
    }
  }
  ASSERT_NE(principled, nullptr);
  const auto *selection = principled->type->find_input(ustring("use_independent_subsurface_color"));
  ASSERT_NE(selection, nullptr);
  EXPECT_TRUE(principled->get_bool(*selection));
  auto *input = principled->input("Subsurface Color");
  ASSERT_NE(input, nullptr);
  ASSERT_NE(input->link, nullptr);
  auto *literal = dynamic_cast<ColorNode *>(input->link->parent);
  ASSERT_NE(literal, nullptr);
  EXPECT_EQ(literal->get_value(), make_float3(0.8f, 0.2f, 0.1f));
}

TEST(materialx_usdshade_reader, standard_surface_amber_depth_preserves_linked_transmission_color)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/AmberDepth"));
  pxr::UsdShadeShader tint = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/AmberDepth/Tint"));
  tint.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color3")));
  tint.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.25f, 0.5f, 0.8f));
  tint.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/AmberDepth/Standard"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_standard_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  surface.CreateInput(pxr::TfToken("transmission"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  surface.CreateInput(pxr::TfToken("transmission_depth"), pxr::SdfValueTypeNames->Float)
      .Set(0.02f);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("transmission_color"),
                                  pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(tint.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateInput(pxr::TfToken("subsurface"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("subsurface_color"),
                                  pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(tint.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph parsed;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &parsed, &error)) << error;
  const auto read_surface = std::find_if(parsed.nodes.begin(), parsed.nodes.end(),
                                         [](const materialx::Node &node) {
                                           return node.name == "Standard";
                                         });
  ASSERT_NE(read_surface, parsed.nodes.end());
  EXPECT_FLOAT_EQ(read_surface->inputs.at("transmission_depth"), 0.02f);
  for (const char *input_name : {"transmission_color", "subsurface_color"}) {
    const string &source_name = read_surface->links.at(input_name).source_node;
    const auto source_node = std::find_if(parsed.nodes.begin(), parsed.nodes.end(),
                                          [&](const materialx::Node &node) {
                                            return node.name == source_name;
                                          });
    ASSERT_NE(source_node, parsed.nodes.end()) << input_name;
    EXPECT_EQ(source_node->nodedef, "ND_constant_color3") << input_name;
    EXPECT_EQ(source_node->color3_inputs.at("value"), make_float3(0.25f, 0.5f, 0.8f))
        << input_name;
  }
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(parsed, &lowered, &error)) << error;
  VolumeCoefficientsNode *volume = nullptr;
  MaterialXGlassBsdfNode *glass = nullptr;
  ShaderNode *native_tint = nullptr;
  const string tint_name = read_surface->links.at("transmission_color").source_node;
  for (ShaderNode *node : lowered.nodes) {
    if (auto *candidate = dynamic_cast<VolumeCoefficientsNode *>(node)) volume = candidate;
    if (auto *candidate = dynamic_cast<MaterialXGlassBsdfNode *>(node)) glass = candidate;
    if (node->name == tint_name) native_tint = node;
  }
  ASSERT_NE(volume, nullptr);
  ASSERT_NE(glass, nullptr);
  ASSERT_NE(native_tint, nullptr);
  EXPECT_EQ(lowered.output()->input("Volume")->link, volume->output("Volume"));
  EXPECT_EQ(glass->get_color(), one_float3());
  EXPECT_EQ(glass->input("Color")->link, nullptr);
  ASSERT_NE(volume->input("Absorption Coefficients")->link, nullptr);
  std::vector<ShaderNode *> pending = {
      volume->input("Absorption Coefficients")->link->parent};
  std::unordered_set<ShaderNode *> visited;
  bool reaches_tint = false;
  while (!pending.empty()) {
    ShaderNode *node = pending.back();
    pending.pop_back();
    if (node == native_tint) {
      reaches_tint = true;
      break;
    }
    if (!visited.insert(node).second) continue;
    for (ShaderInput *input : node->inputs) {
      if (input->link) pending.push_back(input->link->parent);
    }
  }
  EXPECT_TRUE(reaches_tint);
}

/* Batch 16: a connected transmission or opacity is lowered as the runtime
 * clamp(x, 0, 1) of mx_surface_unlit.osl: trans scales the transmission tint
 * and (1 - trans) the emission; opacity drives the cutout mix Fac. These were
 * refused before, which left the V2/V4/K-transmission/K-opacity
 * surface-unlit-dynamic-v1 graphs unrenderable in Cycles. */
TEST(materialx_usdshade_reader, lowers_surface_unlit_connected_transmission_and_opacity)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Unlit"));
  pxr::UsdShadeShader trans_source = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Trans"));
  pxr::UsdShadeShader opacity_source = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Opacity"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface_unlit")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  surface.CreateInput(pxr::TfToken("emission"), pxr::SdfValueTypeNames->Float).Set(2.0f);
  surface.CreateInput(pxr::TfToken("transmission_color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.9f, 0.8f, 0.7f));
  trans_source.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  trans_source.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  trans_source.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  opacity_source.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  opacity_source.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  opacity_source.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("transmission"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(trans_source.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("opacity"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(opacity_source.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const materialx::Node *unlit = nullptr;
  for (const materialx::Node &node : graph.nodes) {
    unlit = node.nodedef == "ND_surface_unlit" ? &node : unlit;
  }
  ASSERT_NE(unlit, nullptr);
  EXPECT_TRUE(unlit->links.count("transmission"));
  EXPECT_TRUE(unlit->links.count("opacity"));
  EXPECT_FALSE(unlit->inputs.count("transmission"));
  EXPECT_FALSE(unlit->inputs.count("opacity"));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  MathNode *trans_clamp = nullptr, *one_minus = nullptr, *emission_scale = nullptr,
           *opacity_clamp = nullptr;
  VectorMathNode *tint_scale = nullptr;
  EmissionNode *emission = nullptr;
  TransparentBsdfNode *transmission_bsdf = nullptr;
  MixClosureNode *mix = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    if (auto *math = dynamic_cast<MathNode *>(node)) {
      trans_clamp = node->name == "Unlit.unlit_transmission_clamp" ? math : trans_clamp;
      one_minus = node->name == "Unlit.unlit_one_minus_transmission" ? math : one_minus;
      emission_scale = node->name == "Unlit.unlit_emission_weight_scale" ? math : emission_scale;
      opacity_clamp = node->name == "Unlit.unlit_opacity_clamp" ? math : opacity_clamp;
    }
    else if (auto *vmath = dynamic_cast<VectorMathNode *>(node)) {
      tint_scale = node->name == "Unlit.unlit_transmission_color_scale" ? vmath : tint_scale;
    }
    else if (auto *e = dynamic_cast<EmissionNode *>(node)) {
      emission = e;
    }
    else if (auto *t = dynamic_cast<TransparentBsdfNode *>(node)) {
      transmission_bsdf = node->name == "Unlit.unlit_transmission" ? t : transmission_bsdf;
    }
    else if (auto *m = dynamic_cast<MixClosureNode *>(node)) {
      mix = m;
    }
  }
  ASSERT_NE(trans_clamp, nullptr);
  ASSERT_NE(one_minus, nullptr);
  ASSERT_NE(emission_scale, nullptr);
  ASSERT_NE(opacity_clamp, nullptr);
  ASSERT_NE(tint_scale, nullptr);
  ASSERT_NE(emission, nullptr);
  ASSERT_NE(transmission_bsdf, nullptr);
  ASSERT_NE(mix, nullptr);

  EXPECT_EQ(trans_clamp->get_math_type(), NODE_MATH_ADD);
  EXPECT_TRUE(trans_clamp->get_use_clamp());
  EXPECT_FLOAT_EQ(trans_clamp->get_value2(), 0.0f);
  ASSERT_NE(trans_clamp->input("Value1")->link, nullptr);

  EXPECT_EQ(one_minus->get_math_type(), NODE_MATH_SUBTRACT);
  EXPECT_FLOAT_EQ(one_minus->get_value1(), 1.0f);
  EXPECT_EQ(one_minus->input("Value2")->link, trans_clamp->output("Value"));

  EXPECT_EQ(emission_scale->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_FLOAT_EQ(emission_scale->get_value1(), 2.0f);
  EXPECT_EQ(emission_scale->input("Value1")->link, nullptr);
  EXPECT_EQ(emission_scale->input("Value2")->link, one_minus->output("Value"));
  EXPECT_EQ(emission->input("Strength")->link, emission_scale->output("Value"));

  EXPECT_EQ(tint_scale->get_math_type(), NODE_VECTOR_MATH_SCALE);
  EXPECT_EQ(tint_scale->get_vector1(), make_float3(0.9f, 0.8f, 0.7f));
  EXPECT_EQ(tint_scale->input("Vector1")->link, nullptr);
  EXPECT_EQ(tint_scale->input("Scale")->link, trans_clamp->output("Value"));
  /* connect() inserts a Vector->Color convert between the scale and Color. */
  ASSERT_NE(transmission_bsdf->input("Color")->link, nullptr);
  EXPECT_EQ(transmission_bsdf->input("Color")->link->parent->inputs[0]->link,
            tint_scale->output("Vector"));

  EXPECT_TRUE(opacity_clamp->get_use_clamp());
  ASSERT_NE(opacity_clamp->input("Value1")->link, nullptr);
  EXPECT_EQ(mix->input("Fac")->link, opacity_clamp->output("Value"));
}

TEST(materialx_usdshade_reader, admits_convert_float_surfaceshader_with_connected_in)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));

  pxr::UsdShadeShader value = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Value"));
  value.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_multiply_float")));
  value.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  value.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(2.0f);
  value.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);

  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Convert"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_float_surfaceshader")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(value.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ASSERT_EQ(graph.nodes.size(), 3);

  const materialx::Node *multiply = nullptr;
  const materialx::Node *convert = nullptr;
  const materialx::Node *unlit = nullptr;
  for (const materialx::Node &node : graph.nodes) {
    if (node.nodedef == "ND_multiply_float") {
      multiply = &node;
    }
    else if (node.nodedef == "ND_convert_float_color3") {
      convert = &node;
    }
    else if (node.nodedef == "ND_surface_unlit") {
      unlit = &node;
    }
  }
  ASSERT_NE(multiply, nullptr);
  ASSERT_NE(convert, nullptr);
  ASSERT_NE(unlit, nullptr);
  EXPECT_FLOAT_EQ(multiply->inputs.at("in1"), 0.25f);
  EXPECT_FLOAT_EQ(multiply->inputs.at("in2"), 2.0f);
  ASSERT_TRUE(convert->links.contains("in"));
  EXPECT_EQ(convert->links.at("in").source_node, multiply->name);
  EXPECT_EQ(convert->links.at("in").type, materialx::Type::Float);
  ASSERT_TRUE(unlit->links.contains("emission_color"));
  EXPECT_EQ(unlit->links.at("emission_color").source_node, convert->name);
  EXPECT_EQ(unlit->links.at("emission_color").type, materialx::Type::Color3);
  EXPECT_EQ(unlit->inputs.count("opacity"), 0);
}

TEST(materialx_usdshade_reader, admits_public_vector3f_surface_adapter_with_connected_vector4_convert)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Channel57"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Channel57/Surface"));
  pxr::UsdShadeShader tested = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Channel57/UnderTest"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector3_surfaceshader")));
  tested.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector4_vector3")));
  tested.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(10.125f, 11.125f, 12.125f, 13.125f));
  tested.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Vector3f);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Vector3f)
                  .ConnectToSource(tested.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  bool found_tested = false;
  for (const materialx::Node &node : graph.nodes) {
    found_tested |= node.nodedef == "ND_convert_vector4_vector3";
  }
  EXPECT_TRUE(found_tested);
}

TEST(materialx_usdshade_reader, reads_and_lowers_invert_vector3_surface_adapter_literals)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::SdfPath root("/Looks/InvertVectorSurface");
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, root.AppendChild(pxr::TfToken("Surface")));
  pxr::UsdShadeShader invert = pxr::UsdShadeShader::Define(
      stage, root.AppendChild(pxr::TfToken("UnderTest")));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector3_surfaceshader")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(invert.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput().ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  invert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_invert_vector3")));
  invert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(-1.25f, 0.2f, 2.3f));
  invert.CreateInput(pxr::TfToken("amount"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.2f, 2.3f, 3.1f));
  invert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;

  std::unordered_map<string, MathNode *> math_nodes;
  MixClosureNode *surface_node = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (MathNode *math = dynamic_cast<MathNode *>(node)) {
      math_nodes[node->name.string()] = math;
    }
    surface_node = node->name == "Surface" ? dynamic_cast<MixClosureNode *>(node) : surface_node;
  }

  ASSERT_NE(surface_node, nullptr);
  for (int component = 0; component < 3; component++) {
    const char *channel = component == 0 ? "X" : component == 1 ? "Y" : "Z";
    MathNode *subtract = math_nodes[string("UnderTest.") + channel];
    ASSERT_NE(subtract, nullptr) << channel;
    EXPECT_EQ(subtract->get_math_type(), NODE_MATH_SUBTRACT);
    const float expected_amount = component == 0 ? 0.2f : component == 1 ? 2.3f : 3.1f;
    const float expected_input = component == 0 ? -1.25f : component == 1 ? 0.2f : 2.3f;
    EXPECT_FLOAT_EQ(subtract->get_value1(), expected_amount) << channel;
    EXPECT_FLOAT_EQ(subtract->get_value2(), expected_input) << channel;
    EXPECT_EQ(subtract->input("Value1")->link, nullptr) << channel;
    EXPECT_EQ(subtract->input("Value2")->link, nullptr) << channel;
  }
}

TEST(materialx_usdshade_reader, reads_boolean_and_integer_vector2_vector3_typed_unvalued_sdk_zero)
{
  for (const bool is_boolean : {true, false}) {
    for (const bool vector2 : {true, false}) {
      const char *convert_id = is_boolean ?
          (vector2 ? "ND_convert_boolean_vector2" : "ND_convert_boolean_vector3") :
          (vector2 ? "ND_convert_integer_vector2" : "ND_convert_integer_vector3");
      const auto input_type = is_boolean ? pxr::SdfValueTypeNames->Bool :
                                           pxr::SdfValueTypeNames->Int;
      const auto output_type = vector2 ? pxr::SdfValueTypeNames->Float2 :
                                         pxr::SdfValueTypeNames->Float3;
      const auto output_role = vector2 ? materialx::Type::Vector2 : materialx::Type::Vector3;
      const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
      ASSERT_TRUE(stage);
      const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
          stage, pxr::SdfPath("/Looks/ConvertScalarVectorDefault"));
      pxr::UsdShadeShader convert = pxr::UsdShadeShader::Define(
          stage, material.GetPath().AppendChild(pxr::TfToken("Convert")));
      convert.CreateIdAttr(pxr::VtValue(pxr::TfToken(convert_id)));
      pxr::UsdShadeInput input = convert.CreateInput(pxr::TfToken("in"), input_type);
      convert.CreateOutput(pxr::TfToken("out"), output_type);
      ASSERT_TRUE(material.CreateSurfaceOutput().ConnectToSource(
          convert.ConnectableAPI(), pxr::TfToken("out")));

      const auto resolves_default_zero = [&]() {
        materialx::Graph graph;
        vector<materialx::Link> results;
        string error;
        if (!materialx::resolve_manifest_outputs(
                material, "",
                {{convert.GetPath().GetString(), convert_id, "out", output_role}},
                &graph, &results, &error))
        {
          ADD_FAILURE() << convert_id << " resolve_manifest_outputs: " << error;
          return false;
        }
        if (results.size() != 1) {
          ADD_FAILURE() << convert_id << " expected one result, got " << results.size();
          return false;
        }
        const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(),
                                        [](const materialx::Node &node) {
                                          return node.name == "Convert";
                                        });
        if (found == graph.nodes.end()) {
          ADD_FAILURE() << convert_id << " graph omitted Convert node";
          return false;
        }
        if (found->links.contains("in") || !found->int_inputs.contains("in") ||
            found->int_inputs.at("in") != 0)
        {
          ADD_FAILURE() << convert_id << " default graph input mismatch: links="
                        << found->links.contains("in") << " has_int="
                        << found->int_inputs.contains("in") << " value="
                        << (found->int_inputs.contains("in") ? found->int_inputs.at("in") : -999);
          return false;
        }
        ShaderGraph lowered;
        if (!materialx::lower(graph, &lowered, &error)) {
          ADD_FAILURE() << convert_id << " lower: " << error;
          return false;
        }
        CombineXYZNode *vector = nullptr;
        for (ShaderNode *node : lowered.nodes) {
          if (node->name == "Convert") {
            vector = dynamic_cast<CombineXYZNode *>(node);
          }
        }
        if (!vector) {
          ADD_FAILURE() << convert_id << " lowered Convert node is not CombineXYZ";
          return false;
        }
        if (vector->get_x() != 0.0f || vector->get_y() != 0.0f || vector->get_z() != 0.0f) {
          ADD_FAILURE() << convert_id << " lowered XYZ=" << vector->get_x() << ","
                        << vector->get_y() << "," << vector->get_z();
          return false;
        }
        return true;
      };

      ASSERT_TRUE(convert.GetPrim().RemoveProperty(pxr::TfToken("inputs:in")));
      ASSERT_TRUE(resolves_default_zero()) << convert_id << " absent input";
      input = convert.CreateInput(pxr::TfToken("in"), input_type);
      ASSERT_TRUE(resolves_default_zero()) << convert_id << " typed-unvalued";
      if (is_boolean) {
        input.Set(true);
      }
      else {
        input.Set(4);
      }
      materialx::Graph literal_graph;
      vector<materialx::Link> literal_results;
      string literal_error;
      ASSERT_TRUE(materialx::resolve_manifest_outputs(
          material, "",
          {{convert.GetPath().GetString(), convert_id, "out", output_role}},
          &literal_graph, &literal_results, &literal_error)) << literal_error;
      const auto literal_node = std::find_if(
          literal_graph.nodes.begin(), literal_graph.nodes.end(),
          [](const materialx::Node &node) { return node.name == "Convert"; });
      ASSERT_NE(literal_node, literal_graph.nodes.end()) << convert_id << " literal";
      ASSERT_TRUE(literal_node->int_inputs.contains("in")) << convert_id << " literal";
      EXPECT_EQ(literal_node->int_inputs.at("in"), is_boolean ? 1 : 4) << convert_id;

      materialx::Graph rejected_graph;
      vector<materialx::Link> rejected_results;
      if (!vector2) {
        ASSERT_TRUE(convert.GetPrim().RemoveProperty(pxr::TfToken("outputs:out")));
        convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
        ASSERT_TRUE(material.CreateSurfaceOutput().ConnectToSource(
            convert.ConnectableAPI(), pxr::TfToken("out")));
        EXPECT_FALSE(materialx::resolve_manifest_outputs(
            material, "",
            {{convert.GetPath().GetString(), convert_id, "out", output_role}},
            &rejected_graph, &rejected_results, &literal_error)) << convert_id << " color output";
        ASSERT_TRUE(convert.GetPrim().RemoveProperty(pxr::TfToken("outputs:out")));
        convert.CreateOutput(pxr::TfToken("out"), output_type);
        ASSERT_TRUE(material.CreateSurfaceOutput().ConnectToSource(
            convert.ConnectableAPI(), pxr::TfToken("out")));
      }

      ASSERT_TRUE(convert.GetPrim().RemoveProperty(pxr::TfToken("inputs:in")));
      input = convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float);
      EXPECT_FALSE(materialx::resolve_manifest_outputs(
          material, "",
          {{convert.GetPath().GetString(), convert_id, "out", output_role}},
          &rejected_graph, &rejected_results, &literal_error)) << convert_id << " wrong type";

      ASSERT_TRUE(convert.GetPrim().RemoveProperty(pxr::TfToken("inputs:in")));
      input = convert.CreateInput(pxr::TfToken("in"), input_type);
      input.GetAttr().Block();
      EXPECT_FALSE(materialx::resolve_manifest_outputs(
          material, "",
          {{convert.GetPath().GetString(), convert_id, "out", output_role}},
          &rejected_graph, &rejected_results, &literal_error)) << convert_id << " blocked";

      ASSERT_TRUE(convert.GetPrim().RemoveProperty(pxr::TfToken("inputs:in")));
      input = convert.CreateInput(pxr::TfToken("in"), input_type);
      if (is_boolean) {
        input.Set(true, pxr::UsdTimeCode(1.0));
      }
      else {
        input.Set(4, pxr::UsdTimeCode(1.0));
      }
      EXPECT_FALSE(materialx::resolve_manifest_outputs(
          material, "",
          {{convert.GetPath().GetString(), convert_id, "out", output_role}},
          &rejected_graph, &rejected_results, &literal_error)) << convert_id << " sampled";

      ASSERT_TRUE(convert.GetPrim().RemoveProperty(pxr::TfToken("inputs:in")));
      input = convert.CreateInput(pxr::TfToken("in"), input_type);
      ASSERT_TRUE(input.GetAttr().SetConnections(
          {pxr::SdfPath("/Looks/Missing.outputs:out")}));
      EXPECT_FALSE(materialx::resolve_manifest_outputs(
          material, "",
          {{convert.GetPath().GetString(), convert_id, "out", output_role}},
          &rejected_graph, &rejected_results, &literal_error))
          << convert_id << " unresolved connection";
    }
  }
}

TEST(materialx_usdshade_reader, reads_boolean_and_integer_vector4_typed_unvalued_sdk_zero)
{
  for (const bool is_boolean : {true, false}) {
    const char *convert_id = is_boolean ? "ND_convert_boolean_vector4" :
                                          "ND_convert_integer_vector4";
    const char *constant_id = is_boolean ? "ND_constant_boolean" : "ND_constant_integer";
    const pxr::SdfValueTypeName input_type = is_boolean ? pxr::SdfValueTypeNames->Bool :
                                                          pxr::SdfValueTypeNames->Int;
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/ConvertScalarVector4Default"));
    pxr::UsdShadeShader convert = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken("Convert")));
    convert.CreateIdAttr(pxr::VtValue(pxr::TfToken(convert_id)));
    pxr::UsdShadeInput input = convert.CreateInput(pxr::TfToken("in"), input_type);
    convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
    ASSERT_TRUE(material.CreateSurfaceOutput().ConnectToSource(
        convert.ConnectableAPI(), pxr::TfToken("out")));

    const auto read_convert = [&](int *literal, bool *linked) {
      materialx::Graph graph;
      vector<materialx::Link> results;
      string error;
      if (!materialx::resolve_manifest_outputs(
              material, "",
              {{convert.GetPath().GetString(), convert_id, "out", materialx::Type::Vector4}},
              &graph, &results, &error)) {
        return false;
      }
      const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(),
                                      [](const materialx::Node &node) { return node.name == "Convert"; });
      if (found == graph.nodes.end() || results.size() != 1) {
        return false;
      }
      *linked = found->links.contains("in");
      if (!*linked) {
        if (!found->int_inputs.contains("in")) {
          return false;
        }
        *literal = found->int_inputs.at("in");
      }
      ShaderGraph lowered;
      if (!materialx::lower(graph, &lowered)) {
        return false;
      }
      CombineXYZNode *vector = nullptr;
      ShaderNode *w = nullptr;
      for (ShaderNode *node : lowered.nodes) {
        vector = node->name == "Convert" ? dynamic_cast<CombineXYZNode *>(node) : vector;
        w = node->name == "Convert.W" ? node : w;
      }
      if (!vector || !w) {
        return false;
      }
      if (*linked) {
        auto *live_w = dynamic_cast<MathNode *>(w);
        return live_w && live_w->get_math_type() == NODE_MATH_ADD &&
               live_w->input("Value1")->link == vector->input("X")->link &&
               vector->input("X")->link == vector->input("Y")->link &&
               vector->input("X")->link == vector->input("Z")->link;
      }
      auto *literal_w = dynamic_cast<ValueNode *>(w);
      return literal_w && literal_w->get_value() == float(*literal) &&
             vector->get_x() == float(*literal) && vector->get_y() == float(*literal) &&
             vector->get_z() == float(*literal);
    };

    int literal = -99;
    bool linked = true;
    ASSERT_TRUE(read_convert(&literal, &linked)) << convert_id << " typed-unvalued";
    EXPECT_FALSE(linked);
    EXPECT_EQ(literal, 0);
    if (is_boolean) {
      input.Set(true);
    }
    else {
      input.Set(-3);
    }
    ASSERT_TRUE(read_convert(&literal, &linked)) << convert_id << " literal";
    EXPECT_FALSE(linked);
    EXPECT_EQ(literal, is_boolean ? 1 : -3);

    ASSERT_TRUE(convert.GetPrim().RemoveProperty(pxr::TfToken("inputs:in")));
    input = convert.CreateInput(pxr::TfToken("in"), input_type);
    pxr::UsdShadeShader source = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken("Source")));
    source.CreateIdAttr(pxr::VtValue(pxr::TfToken(constant_id)));
    pxr::UsdShadeInput value = source.CreateInput(pxr::TfToken("value"), input_type);
    if (is_boolean) {
      value.Set(true);
    }
    else {
      value.Set(4);
    }
    source.CreateOutput(pxr::TfToken("out"), input_type);
    ASSERT_TRUE(input.ConnectToSource(source.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(read_convert(&literal, &linked)) << convert_id << " linked";
    EXPECT_TRUE(linked);

    ASSERT_TRUE(convert.GetPrim().RemoveProperty(pxr::TfToken("inputs:in")));
    input = convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float);
    EXPECT_FALSE(read_convert(&literal, &linked)) << convert_id << " wrong type";
    ASSERT_TRUE(convert.GetPrim().RemoveProperty(pxr::TfToken("inputs:in")));
    input = convert.CreateInput(pxr::TfToken("in"), input_type);
    input.GetAttr().Block();
    EXPECT_FALSE(read_convert(&literal, &linked)) << convert_id << " blocked";
    ASSERT_TRUE(convert.GetPrim().RemoveProperty(pxr::TfToken("inputs:in")));
    input = convert.CreateInput(pxr::TfToken("in"), input_type);
    if (is_boolean) {
      input.Set(true, pxr::UsdTimeCode(1.0));
    }
    else {
      input.Set(4, pxr::UsdTimeCode(1.0));
    }
    EXPECT_FALSE(read_convert(&literal, &linked)) << convert_id << " sampled";
    ASSERT_TRUE(convert.GetPrim().RemoveProperty(pxr::TfToken("inputs:in")));
    input = convert.CreateInput(pxr::TfToken("in"), input_type);
    ASSERT_TRUE(input.GetAttr().SetConnections({pxr::SdfPath("/Looks/NoSource.outputs:out")}));
    EXPECT_FALSE(read_convert(&literal, &linked)) << convert_id << " invalid connection";
  }
}

TEST(materialx_usdshade_reader, reads_convert_float_vector4_typed_unvalued_sdk_zero)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ConvertFloatVector4Default"));
  pxr::UsdShadeShader convert = pxr::UsdShadeShader::Define(
      stage, material.GetPath().AppendChild(pxr::TfToken("Convert")));
  convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_float_vector4")));
  pxr::UsdShadeInput input = convert.CreateInput(pxr::TfToken("in"),
                                                pxr::SdfValueTypeNames->Float);
  convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));

  const auto read_convert = [&](float *literal) {
    materialx::Graph graph;
    vector<materialx::Link> results;
    string error;
    if (!materialx::resolve_manifest_outputs(
            material,
            "",
            {{convert.GetPath().GetString(), "ND_convert_float_vector4", "out", materialx::Type::Vector4}},
            &graph,
            &results,
            &error)) {
      return false;
    }
    const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(),
                                    [](const materialx::Node &node) {
                                      return node.name == "Convert";
                                    });
    if (found == graph.nodes.end() || !found->inputs.contains("in") || results.size() != 1) {
      return false;
    }
    *literal = found->inputs.at("in");
    ShaderGraph lowered;
    return materialx::lower(graph, &lowered);
  };
  float literal = -1.0f;
  ASSERT_TRUE(read_convert(&literal));
  EXPECT_FLOAT_EQ(literal, 0.0f);
  input.Set(0.375f);
  ASSERT_TRUE(read_convert(&literal));
  EXPECT_FLOAT_EQ(literal, 0.375f);

  input.Set(std::numeric_limits<float>::infinity());
  EXPECT_FALSE(read_convert(&literal));
  input.GetAttr().Block();
  EXPECT_FALSE(read_convert(&literal));
  ASSERT_TRUE(convert.GetPrim().RemoveProperty(pxr::TfToken("inputs:in")));
  convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f);
  EXPECT_FALSE(read_convert(&literal));
  ASSERT_TRUE(convert.GetPrim().RemoveProperty(pxr::TfToken("inputs:in")));
  input = convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float);
  input.Set(0.5f, pxr::UsdTimeCode(1.0));
  EXPECT_FALSE(read_convert(&literal));
  ASSERT_TRUE(convert.GetPrim().RemoveProperty(pxr::TfToken("inputs:in")));
  input = convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(input.GetAttr().SetConnections(
      {pxr::SdfPath("/Looks/NoSource.outputs:out")}));
  EXPECT_FALSE(read_convert(&literal));
}

TEST(materialx_usdshade_reader, reads_logical_boolean_nodes)
{
  /* Real MaterialX conditional nodes from stdlib_defs.mtlx:
   * ND_logical_and/or/xor take boolean in1/in2 and ND_logical_not takes
   * boolean in. stdlib_genosl_impl.mtlx provides native and/or/not operators,
   * and stdlib_ng.mtlx defines xor from not/and/or. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/LogicalMaterial"));
  const auto shader = [&](const char *name, const char *id) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/LogicalMaterial").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    return result;
  };

  pxr::UsdShadeShader surface = shader("OpenPBR", "ND_open_pbr_surface_surfaceshader");
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader true_value = shader("TrueValue", "ND_constant_boolean");
  true_value.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Bool).Set(true);
  true_value.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Bool);
  pxr::UsdShadeShader false_value = shader("FalseValue", "ND_constant_boolean");
  false_value.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Bool).Set(false);
  false_value.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Bool);

  pxr::UsdShadeShader logical_and = shader("LogicalAnd", "ND_logical_and");
  ASSERT_TRUE(logical_and.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Bool)
                  .ConnectToSource(true_value.ConnectableAPI(), pxr::TfToken("out")));
  logical_and.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Bool).Set(false);
  logical_and.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Bool);

  pxr::UsdShadeShader logical_not = shader("LogicalNot", "ND_logical_not");
  ASSERT_TRUE(logical_not.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Bool)
                  .ConnectToSource(logical_and.ConnectableAPI(), pxr::TfToken("out")));
  logical_not.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Bool);

  pxr::UsdShadeShader logical_xor = shader("LogicalXor", "ND_logical_xor");
  ASSERT_TRUE(logical_xor.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Bool)
                  .ConnectToSource(logical_not.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(logical_xor.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Bool)
                  .ConnectToSource(false_value.ConnectableAPI(), pxr::TfToken("out")));
  logical_xor.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Bool);

  pxr::UsdShadeShader as_float = shader("AsFloat", "ND_convert_boolean_float");
  ASSERT_TRUE(as_float.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Bool)
                  .ConnectToSource(logical_xor.ConnectableAPI(), pxr::TfToken("out")));
  as_float.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(as_float.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  const materialx::Node *read_and = nullptr;
  const materialx::Node *read_not = nullptr;
  const materialx::Node *read_xor = nullptr;
  for (const materialx::Node &node : graph.nodes) {
    read_and = node.nodedef == "ND_logical_and" ? &node : read_and;
    read_not = node.nodedef == "ND_logical_not" ? &node : read_not;
    read_xor = node.nodedef == "ND_logical_xor" ? &node : read_xor;
  }
  ASSERT_NE(read_and, nullptr);
  ASSERT_NE(read_not, nullptr);
  ASSERT_NE(read_xor, nullptr);
  EXPECT_TRUE(read_and->links.contains("in1"));
  EXPECT_EQ(read_and->int_inputs.at("in2"), 0);
  EXPECT_TRUE(read_not->links.contains("in"));
  EXPECT_TRUE(read_xor->links.contains("in1"));
  EXPECT_TRUE(read_xor->links.contains("in2"));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  MathNode *xor_value = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    xor_value = node->name == "LogicalXor.float" ? dynamic_cast<MathNode *>(node) : xor_value;
  }
  ASSERT_NE(xor_value, nullptr);
  EXPECT_EQ(xor_value->get_math_type(), NODE_MATH_ABSOLUTE);
}

TEST(materialx_usdshade_reader, vector3_mixed_roles_forward_through_interfaces_and_dot)
{
  for (const bool reverse : {false, true}) {
    auto first = reverse ? pxr::SdfValueTypeNames->Vector3f : pxr::SdfValueTypeNames->Float3;
    auto second = reverse ? pxr::SdfValueTypeNames->Float3 : pxr::SdfValueTypeNames->Vector3f;
    Vector3ContractFixture fixture;
    auto constant = fixture.constant(first);
    auto graph = pxr::UsdShadeNodeGraph::Define(fixture.stage, pxr::SdfPath("/Material/Graph"));
    auto input = graph.CreateInput(pxr::TfToken("value"), second);
    ASSERT_TRUE(input.ConnectToSource(constant.GetOutput(pxr::TfToken("out"))));
    auto output = graph.CreateOutput(pxr::TfToken("out"), first);
    ASSERT_TRUE(output.ConnectToSource(input));
    auto dot = fixture.shader("Dot", "ND_dot_vector3");
    ASSERT_TRUE(dot.CreateInput(pxr::TfToken("in"), second).ConnectToSource(output));
    dot.CreateOutput(pxr::TfToken("out"), first);
    auto convert = fixture.convert(second);
    ASSERT_TRUE(convert.GetInput(pxr::TfToken("in"))
                    .ConnectToSource(dot.GetOutput(pxr::TfToken("out"))));
    materialx::Graph parsed;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(fixture.material, &parsed, &error)) << error;
    ASSERT_EQ(parsed.nodes.size(), 3u); /* Constant + convert + surface; identity dot elided. */
    EXPECT_EQ(parsed.nodes[0].vector3_inputs.at("value"), make_float3(0.2f, 0.4f, 0.6f));
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(parsed, &lowered, &error)) << error;
  }
}

TEST(materialx_usdshade_reader, vector3_mixed_role_literal_dot_preserves_value)
{
  for (auto &type : {pxr::SdfValueTypeNames->Float3, pxr::SdfValueTypeNames->Vector3f}) {
    Vector3ContractFixture fixture;
    auto dot = fixture.shader("Dot", "ND_dot_vector3");
    dot.CreateInput(pxr::TfToken("in"), type).Set(pxr::GfVec3f(0.2f, 0.4f, 0.6f));
    dot.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
    auto convert = fixture.convert(pxr::SdfValueTypeNames->Vector3f);
    ASSERT_TRUE(convert.GetInput(pxr::TfToken("in"))
                    .ConnectToSource(dot.GetOutput(pxr::TfToken("out"))));
    materialx::Graph parsed;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(fixture.material, &parsed, &error)) << error;
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(parsed, &lowered, &error)) << error;
    EXPECT_EQ(parsed.nodes[0].vector3_inputs.at("in"), make_float3(0.2f, 0.4f, 0.6f));
  }
}

TEST(materialx_usdshade_reader, vector3_dangling_literal_fallback_rejects_and_disconnect_restores)
{
  for (auto &type : {pxr::SdfValueTypeNames->Float3, pxr::SdfValueTypeNames->Vector3f}) {
    for (const string &site : {"convert", "constant", "normalmap", "scale", "dot"}) {
      SCOPED_TRACE(site);
      Vector3ContractFixture fixture;
      pxr::UsdShadeInput input;
      if (site == "normalmap" || site == "scale") {
        auto node = fixture.normalmap(type);
        input = node.GetInput(pxr::TfToken(site == "scale" ? "scale" : "in"));
      }
      else {
        auto convert = fixture.convert(type);
        if (site == "convert") {
          input = convert.GetInput(pxr::TfToken("in"));
          input.Set(pxr::GfVec3f(0.2f, 0.4f, 0.6f));
        }
        else {
          auto node = site == "constant" ? fixture.constant(type) :
                                                fixture.shader("Dot", "ND_dot_vector3");
          input = node.CreateInput(pxr::TfToken(site == "constant" ? "value" : "in"), type);
          input.Set(pxr::GfVec3f(0.2f, 0.4f, 0.6f));
          node.CreateOutput(pxr::TfToken("out"), type);
          ASSERT_TRUE(convert.GetInput(pxr::TfToken("in"))
                          .ConnectToSource(node.GetOutput(pxr::TfToken("out"))));
        }
      }
      ASSERT_TRUE(input.GetAttr().SetConnections({pxr::SdfPath("/Missing.outputs:out")}));
      EXPECT_FALSE(input.HasConnectedSource()); /* USD still returns the fallback literal. */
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

TEST(materialx_usdshade_reader, vector3_mixed_valid_invalid_connections_reject_at_each_endpoint)
{
  for (auto &type : {pxr::SdfValueTypeNames->Float3, pxr::SdfValueTypeNames->Vector3f}) {
    for (const string &site : {"convert", "interface", "graph_output", "dot", "normalmap"}) {
      SCOPED_TRACE(site);
      Vector3ContractFixture fixture;
      auto constant = fixture.constant(type);
      auto graph = pxr::UsdShadeNodeGraph::Define(fixture.stage, pxr::SdfPath("/Material/Graph"));
      auto graph_input = graph.CreateInput(pxr::TfToken("value"), type);
      ASSERT_TRUE(graph_input.ConnectToSource(constant.GetOutput(pxr::TfToken("out"))));
      auto graph_output = graph.CreateOutput(pxr::TfToken("out"), type);
      ASSERT_TRUE(graph_output.ConnectToSource(graph_input));
      auto dot = fixture.shader("Dot", "ND_dot_vector3");
      auto dot_input = dot.CreateInput(pxr::TfToken("in"), type);
      ASSERT_TRUE(dot_input.ConnectToSource(graph_output));
      dot.CreateOutput(pxr::TfToken("out"), type);
      auto target = site == "normalmap" ? fixture.normalmap(type) : fixture.convert(type);
      auto target_input = target.GetInput(pxr::TfToken("in"));
      ASSERT_TRUE(target_input.ConnectToSource(dot.GetOutput(pxr::TfToken("out"))));
      auto attr = site == "interface" ? graph_input.GetAttr() :
                        site == "graph_output" ? graph_output.GetAttr() :
                        site == "dot" ? dot_input.GetAttr() : target_input.GetAttr();
      pxr::SdfPathVector paths;
      ASSERT_TRUE(attr.GetConnections(&paths));
      ASSERT_EQ(paths.size(), 1u);
      paths.push_back(pxr::SdfPath("/Missing.outputs:out"));
      ASSERT_TRUE(attr.SetConnections(paths));
      expect_vector3_rejection_without_mutation(fixture);
    }
  }
}

TEST(materialx_usdshade_reader, range_vector3_gamma_roles_read_and_lower_without_value_changes)
{
  /* Real range NodeDefs; use the existing USD fixture and actual reader/lowerer,
   * retaining authored gamma rather than evaluating a reference predicate. */
  for (const auto &role : {pxr::SdfValueTypeNames->Float3, pxr::SdfValueTypeNames->Vector3f}) {
    for (const auto &gamma_role : {pxr::SdfValueTypeNames->Float3, pxr::SdfValueTypeNames->Vector3f}) {
      SCOPED_TRACE(role.GetAsToken().GetString());
      SCOPED_TRACE(gamma_role.GetAsToken().GetString());
      Vector3ContractFixture fixture;
      auto range = vector3_family(fixture, "ND_range_vector3", role);
      const pxr::GfVec3f gamma(0.5f, -2.0f, 3.0f);
      ASSERT_TRUE(range.CreateInput(pxr::TfToken("gamma"), gamma_role).Set(gamma));
      materialx::Graph graph;
      string error;
      ASSERT_TRUE(materialx::read_usdshade_graph(fixture.material, &graph, &error)) << error;
      const auto parsed = std::find_if(graph.nodes.begin(), graph.nodes.end(),
          [](const materialx::Node &node) { return node.name == "Family"; });
      ASSERT_NE(parsed, graph.nodes.end());
      EXPECT_EQ(parsed->nodedef, "ND_range_vector3");
      EXPECT_EQ(parsed->vector3_inputs.at("gamma"), make_float3(0.5f, -2.0f, 3.0f));
      EXPECT_FALSE(parsed->links.contains("gamma"));
      ShaderGraph lowered;
      ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
      ASSERT_NE(lowered.output()->input("Surface")->link, nullptr);
      pxr::GfVec3f after;
      ASSERT_TRUE(range.GetInput(pxr::TfToken("gamma")).Get(&after));
      EXPECT_EQ(after, gamma);
    }
    Vector3ContractFixture fixture;
    auto range = vector3_family(fixture, "ND_range_vector3FA", role);
    ASSERT_TRUE(range.CreateInput(pxr::TfToken("gamma"), pxr::SdfValueTypeNames->Float).Set(1.5f));
    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(fixture.material, &graph, &error)) << error;
    const auto parsed = std::find_if(graph.nodes.begin(), graph.nodes.end(),
        [](const materialx::Node &node) { return node.name == "Family"; });
    ASSERT_NE(parsed, graph.nodes.end());
    EXPECT_EQ(parsed->vector3_inputs.at("gamma"), make_float3(1.5f));
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
    ASSERT_NE(lowered.output()->input("Surface")->link, nullptr);
  }
}

TEST(materialx_usdshade_reader, range_vector3_gamma_constraints_still_reject_without_mutation)
{
  for (const auto &role : {pxr::SdfValueTypeNames->Float3, pxr::SdfValueTypeNames->Vector3f}) {
    for (const string &family : {"ND_range_vector3", "ND_range_vector3FA"}) {
      const bool scalar = family == "ND_range_vector3FA";
      for (const string &mode : {"color3", "vector4", "vector_role_for_scalar", "zero",
                                "negative_zero", "nan", "infinity", "linked"}) {
        if (!scalar && mode == "vector_role_for_scalar") continue;
        for (int component = 0; component < (scalar ? 1 : 3); ++component) {
          SCOPED_TRACE(role.GetAsToken().GetString());
          SCOPED_TRACE(family + ":" + mode);
          SCOPED_TRACE(component);
          Vector3ContractFixture fixture;
          auto range = vector3_family(fixture, family, role);
          auto type = scalar ? pxr::SdfValueTypeNames->Float : role;
          if (mode == "color3") type = pxr::SdfValueTypeNames->Color3f;
          else if (mode == "vector4") type = pxr::SdfValueTypeNames->Float4;
          else if (mode == "vector_role_for_scalar") type = pxr::SdfValueTypeNames->Vector3f;
          auto input = range.CreateInput(pxr::TfToken("gamma"), type);
          if (mode == "color3" || mode == "vector_role_for_scalar") ASSERT_TRUE(input.Set(pxr::GfVec3f(1.0f)));
          else if (mode == "vector4") ASSERT_TRUE(input.Set(pxr::GfVec4f(1.0f)));
          else {
            float bad = 1.0f;
            if (mode == "zero") bad = 0.0f;
            else if (mode == "negative_zero") bad = -0.0f;
            else if (mode == "nan") bad = std::numeric_limits<float>::quiet_NaN();
            else if (mode == "infinity") bad = std::numeric_limits<float>::infinity();
            if (scalar) ASSERT_TRUE(input.Set(bad));
            else {
              pxr::GfVec3f gamma(1.0f);
              gamma[component] = bad;
              ASSERT_TRUE(input.Set(gamma));
            }
            if (mode == "linked") {
              ASSERT_TRUE(input.ConnectToSource(common_operand_source(fixture, input, role)));
            }
          }
          expect_vector3_rejection_without_mutation(fixture);
        }
      }
    }
  }
}

TEST(materialx_usdshade_reader, reads_and_lowers_color3_clamp_all_literal_constant_varying_operands)
{
  /* 2 typed signatures x 27 L/K/V port choices. V is a genuine named primvar,
   * never a constant proxy. Mesh interpolation/pixel evaluation is a later MCP gate. */
  for (const bool fa : {false, true}) {
    for (int input_mode = 0; input_mode < 3; ++input_mode) {
      for (int low_mode = 0; low_mode < 3; ++low_mode) {
        for (int high_mode = 0; high_mode < 3; ++high_mode) {
          SCOPED_TRACE(string(fa ? "FA" : "color3") + ":" + std::to_string(input_mode) +
                       std::to_string(low_mode) + std::to_string(high_mode));
          const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
          const pxr::SdfPath root("/Looks/ClampOperands");
          auto material = pxr::UsdShadeMaterial::Define(stage, root);
          const auto shader = [&](const string &name, const char *id,
                                  const pxr::SdfValueTypeName &type) {
            auto node = pxr::UsdShadeShader::Define(stage, root.AppendChild(pxr::TfToken(name)));
            node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
            node.CreateOutput(pxr::TfToken("out"), type);
            return node;
          };
          auto surface = shader("Surface", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
          auto clamp = shader("Clamp", fa ? "ND_clamp_color3FA" : "ND_clamp_color3", pxr::SdfValueTypeNames->Color3f);
          for (const auto &[name, mode] : {std::pair{"in", input_mode},
                                          std::pair{"low", low_mode},
                                          std::pair{"high", high_mode}}) {
            const bool scalar = fa && string(name) != "in";
            const auto type = scalar ? pxr::SdfValueTypeNames->Float : pxr::SdfValueTypeNames->Color3f;
            auto port = clamp.CreateInput(pxr::TfToken(name), type);
            /* Retained SDK defaults in=0/low=0/high=1; also signed HDR literal in. */
            const float value = string(name) == "high" ? 1.0f : 0.0f;
            if (mode == 0) {
              if (scalar) port.Set(value);
              else port.Set(string(name) == "in" && (low_mode != 0 || high_mode != 0) ?
                            pxr::GfVec3f(-1.25f, 0.2f, 2.3f) : pxr::GfVec3f(value));
            }
            else {
              const char *id = mode == 1 ? (scalar ? "ND_constant_float" : "ND_constant_color3") :
                                          (scalar ? "ND_geompropvalue_float" : "ND_geompropvalue_color3");
              auto producer = shader(string(name) + "Producer", id, type);
              if (mode == 1) {
                auto literal = producer.CreateInput(pxr::TfToken("value"), type);
                if (scalar) literal.Set(value);
                else literal.Set(pxr::GfVec3f(value));
              }
              else {
                producer.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String)
                    .Set(string(name) + "_varying_bounds");
              }
              ASSERT_TRUE(port.ConnectToSource(producer.ConnectableAPI(), pxr::TfToken("out")));
            }
          }
          ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                          .ConnectToSource(clamp.ConnectableAPI(), pxr::TfToken("out")));
          ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                          .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
          materialx::Graph source;
          string error;
          ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
          ASSERT_TRUE(materialx::validate(source));
          ShaderGraph lowered;
          ASSERT_TRUE(materialx::lower(source, &lowered));
          unordered_map<string, ShaderNode *> nodes;
          for (ShaderNode *node : lowered.nodes) nodes.emplace(node->name.string(), node);
          ASSERT_TRUE(nodes.contains("Clamp.input"));
          ASSERT_TRUE(nodes.contains("Clamp"));
          for (const char *channel : {"Red", "Green", "Blue"}) {
            auto *minimum = nodes.at(string("Clamp.") + channel + ".minimum");
            auto *maximum = nodes.at(string("Clamp.") + channel + ".maximum");
            EXPECT_EQ(maximum->input("Value1")->link, nodes.at("Clamp.input")->output(channel));
            EXPECT_EQ(minimum->input("Value1")->link, maximum->output("Value"));
            EXPECT_EQ(nodes.at("Clamp")->input(channel)->link, minimum->output("Value"));
            for (const auto &[name, mode] : {std::pair{"low", low_mode}, std::pair{"high", high_mode}}) {
              ShaderNode *math = string(name) == "low" ? maximum : minimum;
              if (mode != 0 && (!fa || mode == 2)) {
                ShaderOutput *expected = fa ? nodes.at(string(name) + "Producer")->output("Fac") :
                                              nodes.at(string("Clamp.") + name)->output(channel);
                EXPECT_EQ(math->input("Value2")->link, expected);
                if (!fa) EXPECT_EQ(nodes.at(string("Clamp.") + name)->input("Color")->link,
                                   nodes.at(string(name) + "Producer")->output("Color"));
              }
              else {
                EXPECT_EQ(math->input("Value2")->link, nullptr);
                ASSERT_EQ(math->type, MathNode::get_node_type());
                auto *native = static_cast<MathNode *>(math);
                EXPECT_FLOAT_EQ(native->get_value2(), string(name) == "high" ? 1.0f : 0.0f);
              }
            }
          }
          /* Exact typed IR rejects duplicate literal+link and wrong bound types. */
          auto invalid = source;
          for (auto &node : invalid.nodes) if (node.name == "Clamp") {
            node.links["high"] = {"MissingBound", "out", materialx::Type::Color3};
          }
          EXPECT_FALSE(materialx::validate(invalid));
        }
      }
    }
  }
}

TEST(materialx_usdshade_reader, reads_color3_clamp_typed_unvalued_sdk_defaults)
{
  for (const bool fa : {false, true}) {
    for (const char *unvalued_name : {"in", "low", "high"}) {
      SCOPED_TRACE(string(fa ? "color3FA:" : "color3:") + unvalued_name);
      const auto stage = pxr::UsdStage::CreateInMemory();
      const auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/ClampDefault"));
      const auto shader = [&](const char *name, const char *id,
                              const pxr::SdfValueTypeName &type) {
        auto result = pxr::UsdShadeShader::Define(
            stage, material.GetPath().AppendChild(pxr::TfToken(name)));
        result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
        result.CreateOutput(pxr::TfToken("out"), type);
        return result;
      };
      auto surface = shader("Surface", "ND_open_pbr_surface_surfaceshader",
                            pxr::SdfValueTypeNames->Token);
      auto clamp = shader("Clamp", fa ? "ND_clamp_color3FA" : "ND_clamp_color3",
                          pxr::SdfValueTypeNames->Color3f);
      for (const char *name : {"in", "low", "high"}) {
        const bool scalar = fa && string(name) != "in";
        auto input = clamp.CreateInput(pxr::TfToken(name),
                                       scalar ? pxr::SdfValueTypeNames->Float :
                                                pxr::SdfValueTypeNames->Color3f);
        if (string(name) != unvalued_name) {
          const float value = string(name) == "high" ? 1.0f : 0.0f;
          if (scalar) input.Set(value);
          else input.Set(pxr::GfVec3f(value));
        }
      }
      ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"),
                                      pxr::SdfValueTypeNames->Color3f)
                      .ConnectToSource(clamp.ConnectableAPI(), pxr::TfToken("out")));
      ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                      .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
      const auto read = [&]() {
        materialx::Graph graph;
        string error;
        const bool ok = materialx::read_usdshade_graph(material, &graph, &error);
        if (!ok) return false;
        if (!materialx::validate(graph)) return false;
        ShaderGraph lowered;
        if (!materialx::lower(graph, &lowered)) return false;
        const auto node = std::find_if(graph.nodes.begin(), graph.nodes.end(),
                                       [](const materialx::Node &candidate) {
                                         return candidate.name == "Clamp";
                                       });
        if (node == graph.nodes.end()) return false;
        const float expected = string(unvalued_name) == "high" ? 1.0f : 0.0f;
        if (fa && string(unvalued_name) != "in") {
          return node->inputs.contains(unvalued_name) &&
                 node->inputs.at(unvalued_name) == expected;
        }
        return node->color3_inputs.contains(unvalued_name) &&
               node->color3_inputs.at(unvalued_name) == make_float3(expected, expected, expected);
      };
      EXPECT_TRUE(read());
      auto input = clamp.GetInput(pxr::TfToken(unvalued_name));
      input.GetAttr().Block();
      EXPECT_FALSE(read());
    }
  }
}

TEST(materialx_usdshade_reader, reads_connected_vector_clamp_operands)
{
  struct Case {
    const char *nodedef;
    bool vector2;
    bool scalar_bounds;
  };
  const Case cases[] = {{"ND_clamp_vector2", true, false},
                        {"ND_clamp_vector2FA", true, true},
                        {"ND_clamp_vector3", false, false},
                        {"ND_clamp_vector3FA", false, true}};
  for (const Case &item : cases) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/Clamp"));
    const auto shader = [&](const char *name) {
      return pxr::UsdShadeShader::Define(
          stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    };
    const auto source = [&](const char *name, bool scalar) {
      pxr::UsdShadeShader source_shader = shader(name);
      const char *nodedef = scalar ?
                                "ND_geompropvalue_float" :
                            item.vector2 ?
                                "ND_geompropvalue_vector2" :
                                "ND_geompropvalue_vector3";
      source_shader.CreateIdAttr(pxr::VtValue(pxr::TfToken(nodedef)));
      source_shader.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String)
          .Set(name);
      if (scalar) {
        source_shader.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Float)
            .Set(0.0f);
      }
      else if (item.vector2) {
        source_shader.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Float2)
            .Set(pxr::GfVec2f(0.0f));
      }
      else {
        source_shader.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Float3)
            .Set(pxr::GfVec3f(0.0f));
      }
      const pxr::SdfValueTypeName output_type =
          scalar ? pxr::SdfValueTypeNames->Float :
          item.vector2 ? pxr::SdfValueTypeNames->Float2 : pxr::SdfValueTypeNames->Float3;
      source_shader.CreateOutput(pxr::TfToken("out"), output_type);
      return source_shader;
    };

    const pxr::UsdShadeShader input = source("InputGeom", false);
    const pxr::UsdShadeShader low = source("LowGeom", item.scalar_bounds);
    const pxr::UsdShadeShader high = source("HighGeom", item.scalar_bounds);
    pxr::UsdShadeShader clamp = shader("Clamp");
    clamp.CreateIdAttr(pxr::VtValue(pxr::TfToken(item.nodedef)));
    const pxr::SdfValueTypeName vector_type =
        item.vector2 ? pxr::SdfValueTypeNames->Float2 : pxr::SdfValueTypeNames->Float3;
    clamp.CreateOutput(pxr::TfToken("out"), vector_type);
    ASSERT_TRUE(clamp.CreateInput(pxr::TfToken("in"), vector_type)
                    .ConnectToSource(input.ConnectableAPI(), pxr::TfToken("out")));
    const pxr::SdfValueTypeName bound_type =
        item.scalar_bounds ? pxr::SdfValueTypeNames->Float : vector_type;
    ASSERT_TRUE(clamp.CreateInput(pxr::TfToken("low"), bound_type)
                    .ConnectToSource(low.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(clamp.CreateInput(pxr::TfToken("high"), bound_type)
                    .ConnectToSource(high.ConnectableAPI(), pxr::TfToken("out")));

    pxr::UsdShadeShader color = shader("Color");
    color.CreateIdAttr(pxr::VtValue(pxr::TfToken(item.vector2 ?
                                                     "ND_convert_vector2_color3" :
                                                     "ND_convert_vector3_color3")));
    color.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
    ASSERT_TRUE(color.CreateInput(pxr::TfToken("in"), vector_type)
                    .ConnectToSource(clamp.ConnectableAPI(), pxr::TfToken("out")));
    pxr::UsdShadeShader surface = shader("Surface");
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                    .ConnectToSource(color.ConnectableAPI(), pxr::TfToken("out")));
    const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(context)
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error))
        << item.nodedef << ": " << error;
    const auto found = std::find_if(
        graph.nodes.begin(), graph.nodes.end(), [&](const materialx::Node &node) {
          return node.nodedef == item.nodedef;
        });
    ASSERT_NE(found, graph.nodes.end()) << item.nodedef;
    EXPECT_EQ(found->links.at("in").type,
              item.vector2 ? materialx::Type::Vector2 : materialx::Type::Vector3);
    const materialx::Type bound_type_expected =
        item.scalar_bounds ? materialx::Type::Float :
        item.vector2 ? materialx::Type::Vector2 : materialx::Type::Vector3;
    EXPECT_EQ(found->links.at("low").type, bound_type_expected);
    EXPECT_EQ(found->links.at("high").type, bound_type_expected);
    EXPECT_TRUE(materialx::validate(graph)) << item.nodedef;
  }
}

TEST(materialx_usdshade_reader, inverse_trig_vector3_sdk_default_and_authored_operands)
{
  for (const char *nodedef : {"ND_acos_vector3", "ND_asin_vector3"}) {
  for (int mode : {0, 1, 2, 3}) {
    auto [stage, material] = inverse_trig_vector3_default_fixture(nodedef, mode);
    std::string before;
    ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&before));
    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << nodedef << mode << error;
    const auto tested = std::find_if(graph.nodes.begin(), graph.nodes.end(), [nodedef](const auto &node) {
      return node.nodedef == nodedef;
    });
    ASSERT_NE(tested, graph.nodes.end());
    if (mode == 3) {
      EXPECT_TRUE(tested->links.contains("in"));
      EXPECT_FALSE(tested->vector3_inputs.contains("in"));
    }
    else {
      ASSERT_TRUE(tested->vector3_inputs.contains("in"));
      const float3 expected = mode < 2 ? zero_float3() : make_float3(0.25f, -0.5f, 0.75f);
      EXPECT_EQ(tested->vector3_inputs.at("in"), expected);
      EXPECT_FALSE(tested->links.contains("in"));
    }
    EXPECT_TRUE(materialx::validate(graph));
    ShaderGraph lowered;
    EXPECT_TRUE(materialx::lower(graph, &lowered, &error)) << nodedef << mode << error;
    std::string after;
    ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&after));
    EXPECT_EQ(before, after);
  }
  for (int invalid : {0, 1, 2, 3, 4, 5, 6, 7}) {
    auto [stage, material] = inverse_trig_vector3_default_fixture(nodedef, 1, invalid);
    materialx::Graph graph;
    graph.nodes.push_back({"sentinel", "unsupported"});
    string error;
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error)) << invalid;
    EXPECT_FALSE(error.empty());
    ASSERT_EQ(graph.nodes.size(), 1);
    EXPECT_EQ(graph.nodes[0].name, "sentinel");
  }
  }
}

TEST(materialx_usdshade_reader, reads_vector2_dot_sdk_zero_default_without_authoring_source)
{
  /* Absence and typed-but-unvalued are the MaterialX zero default; literal
   * control must retain its own authored vector. USD is never rewritten. */
  for (const int mode : {0, 1, 2}) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/DotVector2Default"));
    pxr::UsdShadeShader dot = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken("Dot")));
    dot.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_dot_vector2")));
    dot.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
    if (mode != 0) {
      const pxr::UsdShadeInput input = dot.CreateInput(
          pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2);
      if (mode == 2) {
        input.Set(pxr::GfVec2f(-1.25f, 0.5f));
      }
    }
    pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken("Surface")));
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector2_surfaceshader")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                    .ConnectToSource(dot.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
    std::string before;
    ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&before));
    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
    const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const auto &node) {
      return node.nodedef == "ND_dot_vector2";
    });
    ASSERT_NE(found, graph.nodes.end());
    EXPECT_EQ(found->vector2_inputs.at("in"),
              mode == 2 ? make_float2(-1.25f, 0.5f) : make_float2(0.0f, 0.0f));
    EXPECT_TRUE(found->links.empty());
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


TEST(materialx_usdshade_reader, rejects_invalid_vector34_dot_inputs_instead_of_defaulting)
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
      const auto material = pxr::UsdShadeMaterial::Define(
          stage, pxr::SdfPath("/Looks/InvalidDotVector"));
      auto dot = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Dot")));
      dot.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      dot.CreateOutput(pxr::TfToken("out"), type);
      const auto input = dot.CreateInput(pxr::TfToken("in"),
                                       mode == 0 ? pxr::SdfValueTypeNames->Float : type);
      if (mode == 0) input.Set(0.25f);
      else if (mode == 1) {
        if (four) input.Set(pxr::GfVec4f(0.25f), pxr::UsdTimeCode(1.0));
        else input.Set(pxr::GfVec3f(0.25f), pxr::UsdTimeCode(1.0));
      }
      else input.GetAttr().Block();
      auto surface = pxr::UsdShadeShader::Define(
          stage, material.GetPath().AppendChild(pxr::TfToken("Surface")));
      surface.CreateIdAttr(pxr::VtValue(pxr::TfToken(surface_id)));
      surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
      ASSERT_TRUE(surface.CreateInput(pxr::TfToken("in"), type)
                      .ConnectToSource(dot.ConnectableAPI(), pxr::TfToken("out")));
      ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                      .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
      materialx::Graph graph;
      string error;
      EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
      EXPECT_FALSE(error.empty());
    }
  }
}

TEST(materialx_usdshade_reader, reads_float_dot_sdk_zero_default_without_authoring_source)
{
  /* Both absent and typed-but-unvalued inputs use the SDK default. Literal
   * control remains authored and must preserve its own value. */
  for (const int mode : {0, 1, 2}) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/DotFloatDefault"));
    pxr::UsdShadeShader dot = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken("Dot")));
    dot.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_dot_float")));
    dot.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
    if (mode != 0) {
      const pxr::UsdShadeInput input = dot.CreateInput(
          pxr::TfToken("in"), pxr::SdfValueTypeNames->Float);
      if (mode == 2) {
        input.Set(0.375f);
      }
    }
    pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken("Surface")));
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_float_surfaceshader")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(dot.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
    std::string before;
    ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&before));
    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
    const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const auto &node) {
      return node.nodedef == "ND_dot_float";
    });
    ASSERT_NE(found, graph.nodes.end());
    EXPECT_FLOAT_EQ(found->inputs.at("in"), mode == 2 ? 0.375f : 0.0f);
    EXPECT_TRUE(found->links.empty());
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

TEST(materialx_usdshade_reader, rejects_float_dot_invalid_authored_inputs_instead_of_defaulting)
{
  for (const int mode : {0, 1, 2}) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/InvalidDotFloat"));
    pxr::UsdShadeShader dot = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken("Dot")));
    dot.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_dot_float")));
    dot.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
    const pxr::UsdShadeInput input = dot.CreateInput(
        pxr::TfToken("in"), mode == 0 ? pxr::SdfValueTypeNames->Int : pxr::SdfValueTypeNames->Float);
    if (mode == 0) {
      input.Set(7);
    }
    else if (mode == 1) {
      input.Set(0.25f, pxr::UsdTimeCode(1.0));
    }
    else {
      input.GetAttr().Block();
    }
    pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken("Surface")));
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_float_surfaceshader")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(dot.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
    materialx::Graph graph;
    string error;
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
    EXPECT_FALSE(error.empty());
  }
}

TEST(materialx_usdshade_reader, unary4_zero_defaults_and_w)
{
  for (const char *id : {"ND_ceil_vector4", "ND_floor_vector4", "ND_sign_vector4",
                         "ND_fract_vector4", "ND_round_vector4", "ND_sin_vector4", "ND_cos_vector4",
                         "ND_tan_vector4", "ND_asin_vector4", "ND_acos_vector4",
                         "ND_sqrt_vector4", "ND_exp_vector4"}) {
    for (const int mode : {1, 0, 2, 3}) {
      const auto stage = pxr::UsdStage::CreateInMemory();
      auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/UnaryVector4Default"));
      auto tested = pxr::UsdShadeShader::Define(
          stage, material.GetPath().AppendChild(pxr::TfToken("Tested")));
      tested.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      tested.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
      const bool bounded = string(id) == "ND_asin_vector4" || string(id) == "ND_acos_vector4" ||
                           string(id) == "ND_sqrt_vector4";
      const pxr::GfVec4f literal = bounded ? pxr::GfVec4f(0.1f, 0.2f, 0.3f, 0.4f) :
                                             pxr::GfVec4f(-1.25f, 0.2f, -2.3f, 3.1f);
      if (mode != 0) {
        auto input = tested.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4);
        if (mode == 2) {
          input.Set(literal);
        }
        if (mode == 3) {
          auto producer = pxr::UsdShadeShader::Define(
              stage, material.GetPath().AppendChild(pxr::TfToken("Constant")));
          producer.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector4")));
          producer.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float4).Set(literal);
          producer.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
          ASSERT_TRUE(input.ConnectToSource(producer.ConnectableAPI(), pxr::TfToken("out")));
        }
      }
      auto extract = pxr::UsdShadeShader::Define(
          stage, material.GetPath().AppendChild(pxr::TfToken("Extract")));
      extract.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_vector4")));
      extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
      ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                      .ConnectToSource(tested.ConnectableAPI(), pxr::TfToken("out")));
      extract.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
      auto surface = pxr::UsdShadeShader::Define(
          stage, material.GetPath().AppendChild(pxr::TfToken("Surface")));
      surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_float_surfaceshader")));
      ASSERT_TRUE(surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                      .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
      surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
      ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                      .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
      std::string before;
      ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&before));
      materialx::Graph graph;
      string error;
      ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << id << " mode=" << mode << ": " << error;
      const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const auto &node) {
        return node.nodedef == id;
      });
      ASSERT_NE(found, graph.nodes.end());
      EXPECT_EQ(found->outputs.at("out"), materialx::Type::Vector4);
      if (mode == 3) {
        ASSERT_EQ(found->links.count("in"), 1);
      }
      else {
        EXPECT_TRUE(found->links.empty());
        const float4 value = found->vector4_inputs.at("in");
        const pxr::GfVec4f expected = mode == 2 ? literal : pxr::GfVec4f(0.0f);
        EXPECT_FLOAT_EQ(value.x, expected[0]);
        EXPECT_FLOAT_EQ(value.y, expected[1]);
        EXPECT_FLOAT_EQ(value.z, expected[2]);
        EXPECT_FLOAT_EQ(value.w, expected[3]);
      }
      ShaderGraph lowered;
      EXPECT_TRUE(materialx::lower(graph, &lowered, &error)) << id << " mode=" << mode << ": " << error;
      std::string after;
      ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&after));
      EXPECT_EQ(before, after);
    }
  }
}

TEST(materialx_usdshade_reader, invert_vector4_sdk_defaults_and_float_amount)
{
  for (const bool scalar_amount : {false, true}) {
    const char *id = scalar_amount ? "ND_invert_vector4FA" : "ND_invert_vector4";
    for (const int mode : {0, 1, 2, 3}) {
      const auto stage = pxr::UsdStage::CreateInMemory();
      auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/InvertVector4Default"));
      auto tested = pxr::UsdShadeShader::Define(
          stage, material.GetPath().AppendChild(pxr::TfToken("Tested")));
      tested.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      tested.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
      if (mode != 0) {
        auto input = tested.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4);
        if (mode == 2) {
          input.Set(pxr::GfVec4f(2.0f, 3.0f, 4.0f, 5.0f));
        }
        auto amount = tested.CreateInput(
            pxr::TfToken("amount"),
            scalar_amount ? pxr::SdfValueTypeNames->Float : pxr::SdfValueTypeNames->Float4);
        if (mode == 3) {
          if (scalar_amount) {
            amount.Set(0.25f);
          }
          else {
            amount.Set(pxr::GfVec4f(0.25f, 0.5f, 0.75f, 1.25f));
          }
        }
      }
      auto surface = pxr::UsdShadeShader::Define(
          stage, material.GetPath().AppendChild(pxr::TfToken("Surface")));
      surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector4_surfaceshader")));
      ASSERT_TRUE(surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                      .ConnectToSource(tested.ConnectableAPI(), pxr::TfToken("out")));
      surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
      ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                      .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
      std::string before;
      ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&before));
      materialx::Graph graph;
      string error;
      ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error))
          << id << " mode=" << mode << ": " << error;
      const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(), [id](const auto &node) {
        return node.nodedef == id;
      });
      ASSERT_NE(found, graph.nodes.end());
      ASSERT_EQ(found->vector4_inputs.count("in"), 1);
      const float4 input = found->vector4_inputs.at("in");
      const float expected_input = mode == 2 ? 2.0f : 0.0f;
      EXPECT_FLOAT_EQ(input.x, expected_input);
      EXPECT_FLOAT_EQ(input.y, mode == 2 ? 3.0f : 0.0f);
      EXPECT_FLOAT_EQ(input.z, mode == 2 ? 4.0f : 0.0f);
      EXPECT_FLOAT_EQ(input.w, mode == 2 ? 5.0f : 0.0f);
      if (scalar_amount) {
        ASSERT_EQ(found->inputs.count("amount"), 1);
        EXPECT_FLOAT_EQ(found->inputs.at("amount"), mode == 3 ? 0.25f : 1.0f);
      }
      else {
        ASSERT_EQ(found->vector4_inputs.count("amount"), 1);
        const float4 amount = found->vector4_inputs.at("amount");
        EXPECT_FLOAT_EQ(amount.x, mode == 3 ? 0.25f : 1.0f);
        EXPECT_FLOAT_EQ(amount.y, mode == 3 ? 0.5f : 1.0f);
        EXPECT_FLOAT_EQ(amount.z, mode == 3 ? 0.75f : 1.0f);
        EXPECT_FLOAT_EQ(amount.w, mode == 3 ? 1.25f : 1.0f);
      }
      ShaderGraph lowered;
      EXPECT_TRUE(materialx::lower(graph, &lowered, &error)) << id << " mode=" << mode << ": " << error;
      std::string after;
      ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&after));
      EXPECT_EQ(before, after);
    }
  }
}

TEST(materialx_usdshade_reader, vector4fa_add_subtract_typed_unvalued_sdk_zero)
{
  for (const char *id : {"ND_add_vector4FA", "ND_subtract_vector4FA"}) {
    for (const bool typed : {false, true}) {
      const auto stage = pxr::UsdStage::CreateInMemory();
      auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/Vector4FADefault"));
      auto tested = pxr::UsdShadeShader::Define(
          stage, material.GetPath().AppendChild(pxr::TfToken("Tested")));
      tested.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      tested.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
      if (typed) {
        tested.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float4);
        tested.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float);
      }
      auto surface = pxr::UsdShadeShader::Define(
          stage, material.GetPath().AppendChild(pxr::TfToken("Surface")));
      surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector4_surfaceshader")));
      ASSERT_TRUE(surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                      .ConnectToSource(tested.ConnectableAPI(), pxr::TfToken("out")));
      surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
      ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                      .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
      std::string before;
      ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&before));
      materialx::Graph graph;
      string error;
      ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error))
          << id << " typed=" << typed << ": " << error;
      const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(), [id](const auto &node) {
        return node.nodedef == id;
      });
      ASSERT_NE(found, graph.nodes.end()) << id;
      ASSERT_EQ(found->vector4_inputs.count("in1"), 1) << id;
      const float4 first = found->vector4_inputs.at("in1");
      EXPECT_FLOAT_EQ(first.x, 0.0f);
      EXPECT_FLOAT_EQ(first.y, 0.0f);
      EXPECT_FLOAT_EQ(first.z, 0.0f);
      EXPECT_FLOAT_EQ(first.w, 0.0f);
      ASSERT_EQ(found->inputs.count("in2"), 1) << id;
      EXPECT_FLOAT_EQ(found->inputs.at("in2"), 0.0f);
      ShaderGraph lowered;
      EXPECT_TRUE(materialx::lower(graph, &lowered, &error)) << id << ": " << error;
      std::string after;
      ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&after));
      EXPECT_EQ(before, after);
    }
  }
}

TEST(materialx_usdshade_reader, add_vector4_sdk_zero_defaults_and_invalid_authored_inputs)
{
  /* Installed stdlib_defs.mtlx declares zero for both vector4 operands. */
  for (const int mode : {0, 1, 2, 3}) {
    const auto stage = pxr::UsdStage::CreateInMemory();
    auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/AddVector4Default"));
    auto tested = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Tested")));
    tested.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_add_vector4")));
    tested.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
    if (mode == 1 || mode == 3) {
      tested.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float4);
      tested.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float4);
    }
    else if (mode == 2) {
      tested.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float4)
          .Set(pxr::GfVec4f(2.0f, 3.0f, 4.0f, 5.0f));
    }
    if (mode == 3) {
      auto constant = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Constant")));
      constant.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector4")));
      constant.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float4)
          .Set(pxr::GfVec4f(2.0f, 3.0f, 4.0f, 5.0f));
      constant.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
      ASSERT_TRUE(tested.GetInput(pxr::TfToken("in1"))
                      .ConnectToSource(constant.ConnectableAPI(), pxr::TfToken("out")));
    }
    auto extract = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Extract")));
    extract.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_vector4")));
    extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
    ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                    .ConnectToSource(tested.ConnectableAPI(), pxr::TfToken("out")));
    extract.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
    auto surface = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Surface")));
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_float_surfaceshader")));
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
    std::string before;
    ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&before));
    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << "mode=" << mode << ": " << error;
    const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const auto &node) {
      return node.nodedef == "ND_add_vector4";
    });
    ASSERT_NE(found, graph.nodes.end());
    EXPECT_EQ(found->outputs.at("out"), materialx::Type::Vector4);
    if (mode == 3) {
      EXPECT_EQ(found->links.count("in1"), 1);
    }
    else {
      ASSERT_EQ(found->vector4_inputs.count("in1"), 1);
      const float4 first = found->vector4_inputs.at("in1");
      EXPECT_FLOAT_EQ(first.x, mode == 2 ? 2.0f : 0.0f);
      EXPECT_FLOAT_EQ(first.y, mode == 2 ? 3.0f : 0.0f);
      EXPECT_FLOAT_EQ(first.z, mode == 2 ? 4.0f : 0.0f);
      EXPECT_FLOAT_EQ(first.w, mode == 2 ? 5.0f : 0.0f);
    }
    ASSERT_EQ(found->vector4_inputs.count("in2"), 1);
    const float4 second = found->vector4_inputs.at("in2");
    EXPECT_FLOAT_EQ(second.x, 0.0f);
    EXPECT_FLOAT_EQ(second.y, 0.0f);
    EXPECT_FLOAT_EQ(second.z, 0.0f);
    EXPECT_FLOAT_EQ(second.w, 0.0f);
    ShaderGraph lowered;
    EXPECT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
    std::string after;
    ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&after));
    EXPECT_EQ(before, after);
  }
  for (const int invalid : {0, 1, 2}) {
    const auto stage = pxr::UsdStage::CreateInMemory();
    auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/InvalidAddVector4"));
    auto tested = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Tested")));
    tested.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_add_vector4")));
    tested.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
    auto input = tested.CreateInput(pxr::TfToken("in2"),
                                    invalid == 0 ? pxr::SdfValueTypeNames->Float : pxr::SdfValueTypeNames->Float4);
    if (invalid == 1) {
      input.Set(pxr::GfVec4f(std::numeric_limits<float>::quiet_NaN()));
    }
    if (invalid == 2) {
      input.Set(pxr::GfVec4f(1.0f), pxr::UsdTimeCode(1.0));
    }
    auto surface = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Surface")));
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector4_surfaceshader")));
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                    .ConnectToSource(tested.ConnectableAPI(), pxr::TfToken("out")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
    materialx::Graph graph;
    string error;
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error)) << "invalid=" << invalid;
  }
}

TEST(materialx_usdshade_reader, subtract_vector4_sdk_zero_defaults_and_invalid_authored_inputs)
{
  for (const int mode : {0, 1, 2, 3}) {
    const auto stage = pxr::UsdStage::CreateInMemory();
    auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/SubtractVector4Default"));
    auto tested = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Tested")));
    tested.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_subtract_vector4")));
    tested.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
    if (mode == 1 || mode == 3) {
      tested.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float4);
      tested.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float4);
    }
    else if (mode == 2) {
      tested.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float4)
          .Set(pxr::GfVec4f(2.0f, 3.0f, 4.0f, 5.0f));
    }
    if (mode == 3) {
      auto constant = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Constant")));
      constant.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector4")));
      constant.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float4)
          .Set(pxr::GfVec4f(2.0f, 3.0f, 4.0f, 5.0f));
      constant.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
      ASSERT_TRUE(tested.GetInput(pxr::TfToken("in1"))
                      .ConnectToSource(constant.ConnectableAPI(), pxr::TfToken("out")));
    }
    auto surface = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Surface")));
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector4_surfaceshader")));
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                    .ConnectToSource(tested.ConnectableAPI(), pxr::TfToken("out")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
    std::string before;
    ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&before));
    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << "mode=" << mode << ": " << error;
    const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const auto &node) {
      return node.nodedef == "ND_subtract_vector4";
    });
    ASSERT_NE(found, graph.nodes.end());
    EXPECT_EQ(found->outputs.at("out"), materialx::Type::Vector4);
    if (mode == 3) {
      EXPECT_EQ(found->links.count("in1"), 1);
    }
    else {
      ASSERT_EQ(found->vector4_inputs.count("in1"), 1);
      const float4 first = found->vector4_inputs.at("in1");
      EXPECT_FLOAT_EQ(first.x, mode == 2 ? 2.0f : 0.0f);
      EXPECT_FLOAT_EQ(first.y, mode == 2 ? 3.0f : 0.0f);
      EXPECT_FLOAT_EQ(first.z, mode == 2 ? 4.0f : 0.0f);
      EXPECT_FLOAT_EQ(first.w, mode == 2 ? 5.0f : 0.0f);
    }
    ASSERT_EQ(found->vector4_inputs.count("in2"), 1);
    const float4 second = found->vector4_inputs.at("in2");
    EXPECT_FLOAT_EQ(second.x, 0.0f);
    EXPECT_FLOAT_EQ(second.y, 0.0f);
    EXPECT_FLOAT_EQ(second.z, 0.0f);
    EXPECT_FLOAT_EQ(second.w, 0.0f);
    ShaderGraph lowered;
    EXPECT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
    std::string after;
    ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&after));
    EXPECT_EQ(before, after);
  }
  for (const int invalid : {0, 1, 2}) {
    const auto stage = pxr::UsdStage::CreateInMemory();
    auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/InvalidSubtractVector4"));
    auto tested = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Tested")));
    tested.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_subtract_vector4")));
    tested.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
    auto input = tested.CreateInput(pxr::TfToken("in2"),
                                    invalid == 0 ? pxr::SdfValueTypeNames->Float : pxr::SdfValueTypeNames->Float4);
    if (invalid == 1) {
      input.Set(pxr::GfVec4f(std::numeric_limits<float>::quiet_NaN()));
    }
    if (invalid == 2) {
      input.Set(pxr::GfVec4f(1.0f), pxr::UsdTimeCode(1.0));
    }
    auto surface = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Surface")));
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector4_surfaceshader")));
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                    .ConnectToSource(tested.ConnectableAPI(), pxr::TfToken("out")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
    materialx::Graph graph;
    string error;
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error)) << "invalid=" << invalid;
  }
}

TEST(materialx_usdshade_reader, multiply_vector4_sdk_defaults_and_invalid_authored_inputs)
{
  /* stdlib_defs.mtlx: in1 defaults to zero, while in2 defaults to one. */
  for (const int mode : {0, 1, 2, 3}) {
    const auto stage = pxr::UsdStage::CreateInMemory();
    auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/MultiplyVector4Default"));
    auto tested = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Tested")));
    tested.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_multiply_vector4")));
    tested.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
    if (mode == 1 || mode == 3) {
      tested.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float4);
      tested.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float4);
    }
    else if (mode == 2) {
      tested.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float4)
          .Set(pxr::GfVec4f(2.0f, 3.0f, 4.0f, 5.0f));
      tested.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float4);
    }
    if (mode == 3) {
      auto constant = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Constant")));
      constant.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector4")));
      constant.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float4)
          .Set(pxr::GfVec4f(2.0f, 3.0f, 4.0f, 5.0f));
      constant.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
      ASSERT_TRUE(tested.GetInput(pxr::TfToken("in1"))
                      .ConnectToSource(constant.ConnectableAPI(), pxr::TfToken("out")));
    }
    auto surface = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Surface")));
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector4_surfaceshader")));
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                    .ConnectToSource(tested.ConnectableAPI(), pxr::TfToken("out")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
    std::string before;
    ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&before));
    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << "mode=" << mode << ": " << error;
    const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const auto &node) {
      return node.nodedef == "ND_multiply_vector4";
    });
    ASSERT_NE(found, graph.nodes.end());
    EXPECT_EQ(found->outputs.at("out"), materialx::Type::Vector4);
    if (mode == 3) {
      EXPECT_EQ(found->links.count("in1"), 1);
    }
    else {
      ASSERT_EQ(found->vector4_inputs.count("in1"), 1);
      const float4 first = found->vector4_inputs.at("in1");
      EXPECT_FLOAT_EQ(first.x, mode == 2 ? 2.0f : 0.0f);
      EXPECT_FLOAT_EQ(first.y, mode == 2 ? 3.0f : 0.0f);
      EXPECT_FLOAT_EQ(first.z, mode == 2 ? 4.0f : 0.0f);
      EXPECT_FLOAT_EQ(first.w, mode == 2 ? 5.0f : 0.0f);
    }
    ASSERT_EQ(found->vector4_inputs.count("in2"), 1);
    const float4 second = found->vector4_inputs.at("in2");
    EXPECT_FLOAT_EQ(second.x, 1.0f);
    EXPECT_FLOAT_EQ(second.y, 1.0f);
    EXPECT_FLOAT_EQ(second.z, 1.0f);
    EXPECT_FLOAT_EQ(second.w, 1.0f);
    ShaderGraph lowered;
    EXPECT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
    std::string after;
    ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&after));
    EXPECT_EQ(before, after);
  }
  for (const char *port : {"in1", "in2"}) {
    for (const int invalid : {0, 1, 2}) {
      const auto stage = pxr::UsdStage::CreateInMemory();
      auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/InvalidMultiplyVector4"));
      auto tested = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Tested")));
      tested.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_multiply_vector4")));
      tested.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
      auto input = tested.CreateInput(pxr::TfToken(port),
                                      invalid == 0 ? pxr::SdfValueTypeNames->Float : pxr::SdfValueTypeNames->Float4);
      if (invalid == 1) {
        input.Set(pxr::GfVec4f(std::numeric_limits<float>::quiet_NaN()));
      }
      if (invalid == 2) {
        input.Set(pxr::GfVec4f(1.0f), pxr::UsdTimeCode(1.0));
      }
      auto surface = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Surface")));
      surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector4_surfaceshader")));
      ASSERT_TRUE(surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                      .ConnectToSource(tested.ConnectableAPI(), pxr::TfToken("out")));
      surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
      ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                      .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
      materialx::Graph graph;
      string error;
      EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error)) << "port=" << port << " invalid=" << invalid;
    }
  }
}

TEST(materialx_usdshade_reader, ln_vector4_sdk_one_default_all_components)
{
  /* stdlib_defs.mtlx declares ND_ln_vector4 in=(1,1,1,1). Test both absent
   * and typed-unvalued D, plus genuine literal and linked input. */
  for (const int mode : {0, 1, 2, 3}) {
    for (const int component : {0, 1, 2, 3}) {
      const auto stage = pxr::UsdStage::CreateInMemory();
      auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/LnVector4Default"));
      auto tested = pxr::UsdShadeShader::Define(
          stage, material.GetPath().AppendChild(pxr::TfToken("Tested")));
      tested.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_ln_vector4")));
      tested.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
      const pxr::GfVec4f literal(0.25f, 0.5f, 2.0f, 4.0f);
      if (mode != 0) {
        auto input = tested.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4);
        if (mode == 2) {
          input.Set(literal);
        }
        if (mode == 3) {
          auto producer = pxr::UsdShadeShader::Define(
              stage, material.GetPath().AppendChild(pxr::TfToken("Constant")));
          producer.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector4")));
          producer.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float4).Set(literal);
          producer.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
          ASSERT_TRUE(input.ConnectToSource(producer.ConnectableAPI(), pxr::TfToken("out")));
        }
      }
      auto extract = pxr::UsdShadeShader::Define(
          stage, material.GetPath().AppendChild(pxr::TfToken("Extract")));
      extract.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_vector4")));
      extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(component);
      ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                      .ConnectToSource(tested.ConnectableAPI(), pxr::TfToken("out")));
      extract.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
      auto surface = pxr::UsdShadeShader::Define(
          stage, material.GetPath().AppendChild(pxr::TfToken("Surface")));
      surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_float_surfaceshader")));
      ASSERT_TRUE(surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                      .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
      surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
      ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                      .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
      std::string before;
      ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&before));
      materialx::Graph graph;
      string error;
      ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error))
          << "mode=" << mode << " component=" << component << ": " << error;
      const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const auto &node) {
        return node.nodedef == "ND_ln_vector4";
      });
      ASSERT_NE(found, graph.nodes.end());
      EXPECT_EQ(found->outputs.at("out"), materialx::Type::Vector4);
      if (mode == 3) {
        EXPECT_EQ(found->links.count("in"), 1);
      }
      else {
        EXPECT_TRUE(found->links.empty());
        const float4 value = found->vector4_inputs.at("in");
        const pxr::GfVec4f expected = mode == 2 ? literal : pxr::GfVec4f(1.0f);
        EXPECT_FLOAT_EQ(value.x, expected[0]);
        EXPECT_FLOAT_EQ(value.y, expected[1]);
        EXPECT_FLOAT_EQ(value.z, expected[2]);
        EXPECT_FLOAT_EQ(value.w, expected[3]);
      }
      ShaderGraph lowered;
      EXPECT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
      std::string after;
      ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&after));
      EXPECT_EQ(before, after);
    }
  }
}

TEST(materialx_usdshade_reader, unary4_zero_defaults_reject_invalid_authored_inputs)
{
  for (const char *id : {"ND_ceil_vector4", "ND_floor_vector4", "ND_sign_vector4",
                         "ND_fract_vector4", "ND_round_vector4", "ND_sin_vector4", "ND_cos_vector4",
                         "ND_tan_vector4", "ND_asin_vector4", "ND_acos_vector4",
                         "ND_sqrt_vector4", "ND_ln_vector4", "ND_exp_vector4"}) {
    for (const int invalid : {0, 1, 2, 3}) {
      const auto stage = pxr::UsdStage::CreateInMemory();
      auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/InvalidUnaryVector4"));
      auto tested = pxr::UsdShadeShader::Define(
          stage, material.GetPath().AppendChild(pxr::TfToken("Tested")));
      tested.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      tested.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
      auto input = tested.CreateInput(pxr::TfToken("in"),
                                     invalid == 0 ? pxr::SdfValueTypeNames->Float :
                                                    pxr::SdfValueTypeNames->Float4);
      if (invalid == 0) input.Set(1.0f);
      else if (invalid == 1) input.GetAttr().Block();
      else if (invalid == 2) input.Set(pxr::GfVec4f(1.0f), pxr::UsdTimeCode(1.0));
      else input.GetAttr().SetConnections({pxr::SdfPath("/Missing.outputs:out")});
      auto surface = pxr::UsdShadeShader::Define(
          stage, material.GetPath().AppendChild(pxr::TfToken("Surface")));
      surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector4_surfaceshader")));
      ASSERT_TRUE(surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                      .ConnectToSource(tested.ConnectableAPI(), pxr::TfToken("out")));
      surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
      ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                      .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
      materialx::Graph graph;
      string error;
      EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error)) << id << " invalid=" << invalid;
      EXPECT_FALSE(error.empty());
    }
  }
}

TEST(materialx_usdshade_reader, integer_round3_sdk_defaults_and_float_links_reach_lowering)
{
  for (const char *id : {"ND_floor_integer", "ND_ceil_integer", "ND_round_integer"}) {
    for (const int mode : {0, 1, 2, 3, 4}) {
      const auto stage = pxr::UsdStage::CreateInMemory();
      auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/IntegerUnary"));
      auto tested = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Tested")));
      tested.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      tested.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Int);
      if (mode != 0) {
        auto input = tested.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float);
        if (mode == 2) input.Set(-2.25f);
        if (mode == 3 || mode == 4) {
          auto producer = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Producer")));
          producer.CreateIdAttr(pxr::VtValue(pxr::TfToken(mode == 3 ? "ND_constant_float" : "ND_geompropvalue_float")));
          producer.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
          if (mode == 3) producer.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(-2.25f);
          else {
            producer.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set(std::string("integer_round3_value"));
            producer.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Float).Set(0.0f);
          }
          ASSERT_TRUE(input.ConnectToSource(producer.ConnectableAPI(), pxr::TfToken("out")));
        }
      }
      auto surface = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken("Surface")));
      surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_integer_surfaceshader")));
      surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
      ASSERT_TRUE(surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Int).ConnectToSource(tested.ConnectableAPI(), pxr::TfToken("out")));
      ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx")).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
      std::string before; stage->GetRootLayer()->ExportToString(&before);
      materialx::Graph graph; string error;
      const bool read = materialx::read_usdshade_graph(material, &graph, &error);
      EXPECT_TRUE(read) << id << " mode=" << mode << " " << error;
      if (!read) continue;
      auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const auto &n) { return n.nodedef == id; });
      ASSERT_NE(found, graph.nodes.end());
      EXPECT_EQ(found->outputs.at("out"), materialx::Type::Integer);
      if (mode == 4) {
        ASSERT_EQ(found->links.size(), 1); EXPECT_EQ(found->links.at("in").type, materialx::Type::Float);
        EXPECT_TRUE(found->inputs.empty());
      }
      else { ASSERT_EQ(found->inputs.size(), 1); EXPECT_FLOAT_EQ(found->inputs.at("in"), mode < 2 ? 0.0f : -2.25f); }
      EXPECT_TRUE(materialx::validate(graph));
      ShaderGraph lowered; ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
      if (mode == 4) {
        auto *math = dynamic_cast<MathNode *>(materialx_multiply_named_node(lowered, found->name + ".float"));
        ASSERT_NE(math, nullptr); EXPECT_NE(math->input("Value1")->link, nullptr);
      }
      std::string after; stage->GetRootLayer()->ExportToString(&after); EXPECT_EQ(before, after);
    }
  }
}

TEST(materialx_usdshade_reader, convert3_sdk_defaults_literals_and_links_reach_lowering)
{
 for (const char *id : {"ND_convert_integer_float","ND_convert_boolean_integer","ND_convert_integer_boolean"}) for (int mode : {0,1,2,3,4}) {
  auto [stage,material] = convert3_default_fixture(id,mode); std::string before; stage->GetRootLayer()->ExportToString(&before); materialx::Graph graph; string error;
  bool read=materialx::read_usdshade_graph(material,&graph,&error); EXPECT_TRUE(read)<<id<<" mode="<<mode<<" "<<error; if(!read)continue;
  auto found=std::find_if(graph.nodes.begin(),graph.nodes.end(),[&](const auto &n){return n.nodedef==id;}); ASSERT_NE(found,graph.nodes.end());
  if(mode<3){ASSERT_TRUE(found->int_inputs.contains("in"));EXPECT_EQ(found->int_inputs.at("in"),mode<2?0:std::string(id)=="ND_convert_boolean_integer"?1:7);EXPECT_FALSE(found->links.contains("in"));}
  else {ASSERT_TRUE(found->links.contains("in"));EXPECT_EQ(found->links.at("in").type,std::string(id)=="ND_convert_boolean_integer"?materialx::Type::Boolean:materialx::Type::Integer);EXPECT_FALSE(found->int_inputs.contains("in"));}
  EXPECT_TRUE(materialx::validate(graph));ShaderGraph lowered;EXPECT_TRUE(materialx::lower(graph,&lowered,&error))<<error;std::string after;stage->GetRootLayer()->ExportToString(&after);EXPECT_EQ(before,after);
 }
}

TEST(materialx_usdshade_reader, convert3_rejects_invalid_authored_defaults_transactionally)
{
 for(const char *id:{"ND_convert_integer_float","ND_convert_boolean_integer","ND_convert_integer_boolean"})for(int invalid:{0,1,2,3,4,5,6,7}){
  auto [stage,material]=convert3_default_fixture(id,invalid==2?1:2,invalid);materialx::Graph graph;graph.nodes.push_back({"sentinel","unsupported"});string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material,&graph,&error))<<id<<" invalid="<<invalid;EXPECT_FALSE(error.empty());ASSERT_EQ(graph.nodes.size(),1);EXPECT_EQ(graph.nodes[0].name,"sentinel");
 }
}

TEST(materialx_usdshade_reader, atan_cross_sdk_defaults_and_links_reach_lowering)
{
 for(const char *id:{"ND_atan2_vector3","ND_crossproduct_vector3"})for(int mode:{0,1,2,3,4,5,6}){
  auto [stage,material]=atan_cross_default_fixture(id,mode);std::string before;stage->GetRootLayer()->ExportToString(&before);materialx::Graph graph;string error;bool read=materialx::read_usdshade_graph(material,&graph,&error);EXPECT_TRUE(read)<<id<<" mode="<<mode<<" "<<error;if(!read)continue;auto found=std::find_if(graph.nodes.begin(),graph.nodes.end(),[&](const auto &n){return n.nodedef==id;});ASSERT_NE(found,graph.nodes.end());
  for(int i=0;i<2;i++){std::string name=std::string(id)=="ND_atan2_vector3"?(i==0?"iny":"inx"):(i==0?"in1":"in2");if(mode==3||mode==4){ASSERT_TRUE(found->links.contains(name));EXPECT_EQ(found->links.at(name).type,materialx::Type::Vector3);}else{ASSERT_TRUE(found->vector3_inputs.contains(name));float3 v=found->vector3_inputs.at(name);bool d=mode<2||(mode==5&&i==0)||(mode==6&&i==1);float a=d?(std::string(id)=="ND_atan2_vector3"&&i==0?1.0f:0.0f):float(i+1);EXPECT_FLOAT_EQ(v.x,a);EXPECT_FLOAT_EQ(v.y,d?a:float(i+2));EXPECT_FLOAT_EQ(v.z,d?a:float(i+3));}}
  EXPECT_TRUE(materialx::validate(graph));ShaderGraph lowered;EXPECT_TRUE(materialx::lower(graph,&lowered,&error))<<error;std::string after;stage->GetRootLayer()->ExportToString(&after);EXPECT_EQ(before,after);
 }
}

TEST(materialx_usdshade_reader, modulo4_sdk_defaults_do_not_expand_sibling_defaults)
{
  for (const char *id : {"ND_power_vector2", "ND_power_vector2FA", "ND_power_vector3", "ND_power_vector3FA"}) for (int mode : {0, 1}) {
    auto [stage, material] = modulo4_default_fixture(id, {mode, mode});
    materialx::Graph graph; graph.nodes.push_back({"sentinel", "unsupported"}); string error;
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error)) << id << " mode=" << mode;
    EXPECT_FALSE(error.empty()); ASSERT_EQ(graph.nodes.size(), 1); EXPECT_EQ(graph.nodes[0].name, "sentinel");
  }
}

TEST(materialx_usdshade_reader, modulo_color3_sdk_defaults_and_linked_literals)
{
  for (const char *id : {"ND_modulo_color3", "ND_modulo_color3FA"}) {
    for (int code = 0; code < 16; ++code) {
      const std::vector<int> modes{code % 4, code / 4};
      auto [stage, material] = modulo_color3_default_fixture(id, modes);
      std::string before; stage->GetRootLayer()->ExportToString(&before);
      materialx::Graph graph; string error;
      ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << id << " modes=" << code << " " << error;
      auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(),
                                [&](const auto &n) { return n.nodedef == id; });
      ASSERT_NE(found, graph.nodes.end());
      for (int i = 0; i < 2; ++i) {
        const std::string name = i == 0 ? "in1" : "in2";
        const bool scalar = std::string(id).ends_with("FA") && i == 1;
        if (modes[i] == 3) {
          ASSERT_TRUE(found->links.contains(name));
          EXPECT_EQ(found->links.at(name).type, scalar ? materialx::Type::Float : materialx::Type::Color3);
          continue;
        }
        const float expected = modes[i] < 2 ? float(i) : float(i) + 0.25f;
        if (scalar) {
          ASSERT_TRUE(found->inputs.contains(name));
          EXPECT_FLOAT_EQ(found->inputs.at(name), expected);
        }
        else {
          ASSERT_TRUE(found->color3_inputs.contains(name));
          const float3 value = found->color3_inputs.at(name);
          EXPECT_FLOAT_EQ(value.x, expected);
          EXPECT_FLOAT_EQ(value.y, expected + (modes[i] < 2 ? 0.0f : 0.25f));
          EXPECT_FLOAT_EQ(value.z, expected + (modes[i] < 2 ? 0.0f : 0.5f));
        }
      }
      EXPECT_TRUE(materialx::validate(graph)); ShaderGraph lowered;
      EXPECT_TRUE(materialx::lower(graph, &lowered, &error)) << id << " " << error;
      std::string after; stage->GetRootLayer()->ExportToString(&after);
      EXPECT_EQ(before, after);
    }
  }
}

TEST(materialx_usdshade_reader, modulo_color3_defaults_reject_malformed_authored_inputs)
{
  for (const char *id : {"ND_modulo_color3", "ND_modulo_color3FA"}) {
    for (int port = 0; port < 2; ++port) for (int invalid = 0; invalid < 5; ++invalid) {
      auto [stage, material] = modulo_color3_default_fixture(id, {2, 2}, invalid, port);
      materialx::Graph graph; graph.nodes.push_back({"sentinel", "unsupported"}); string error;
      EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error))
          << id << " port=" << port << " invalid=" << invalid;
      EXPECT_FALSE(error.empty());
      ASSERT_EQ(graph.nodes.size(), 1);
      EXPECT_EQ(graph.nodes[0].name, "sentinel");
    }
  }
  for (const char *id : {"ND_power_color3", "ND_power_color3FA"}) {
    auto [stage, material] = modulo_color3_default_fixture(id, {1, 1});
    materialx::Graph graph; string error;
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error)) << id;
  }
}

TEST(materialx_usdshade_reader, remap4_reads_and_lowers_all_linked_operand_roles)
{
  for (const char *id : {"ND_remap_vector2", "ND_remap_vector2FA",
                         "ND_remap_vector3", "ND_remap_vector3FA"}) {
    auto [stage, material] = remap4_contract_fixture(id, 2);
    string before; stage->GetRootLayer()->ExportToString(&before);
    materialx::Graph source; string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << id << ": " << error;
    const auto remap = std::find_if(source.nodes.begin(), source.nodes.end(),
                                    [&](const auto &n) { return n.nodedef == id; });
    ASSERT_NE(remap, source.nodes.end());
    ASSERT_EQ(remap->links.size(), 5);
    for (const char *role : {"in", "inlow", "inhigh", "outlow", "outhigh"})
      EXPECT_EQ(remap->links.at(role).source_node, string("Producer_") + role);
    ShaderGraph lowered; ASSERT_TRUE(materialx::lower(source, &lowered)) << id;
    VectorMapRangeNode *range = nullptr;
    for (auto *n : lowered.nodes)
      if (n->name == "Remap") range = dynamic_cast<VectorMapRangeNode *>(n);
    ASSERT_NE(range, nullptr); EXPECT_FALSE(range->get_use_clamp());
    for (const char *socket : {"Vector", "From_Min_FLOAT3", "From_Max_FLOAT3", "To_Min_FLOAT3", "To_Max_FLOAT3"})
      ASSERT_NE(range->input(socket)->link, nullptr) << id << ": " << socket;
    if (string(id).find("FA") != string::npos) {
      for (const auto &[role, socket] : {std::pair{"inlow", "From_Min_FLOAT3"}, std::pair{"inhigh", "From_Max_FLOAT3"},
                                         std::pair{"outlow", "To_Min_FLOAT3"}, std::pair{"outhigh", "To_Max_FLOAT3"}}) {
        auto *convert = dynamic_cast<ConvertNode *>(range->input(socket)->link->parent);
        ASSERT_NE(convert, nullptr); ASSERT_NE(convert->inputs[0]->link, nullptr);
        EXPECT_EQ(convert->inputs[0]->link->parent->name, string("Producer_") + role);
        EXPECT_EQ(convert->inputs[0]->type(), SocketType::FLOAT);
        EXPECT_EQ(range->input(socket)->link->type(), SocketType::VECTOR);
      }
    }
    string after; stage->GetRootLayer()->ExportToString(&after); EXPECT_EQ(before, after);
  }
}

TEST(materialx_usdshade_reader, remap4_reads_genuine_absent_and_typed_unvalued_defaults)
{
  for (const char *id : {"ND_remap_vector2", "ND_remap_vector2FA",
                         "ND_remap_vector3", "ND_remap_vector3FA"}) {
    for (int mode : {0, 1}) {
      auto [stage, material] = remap4_contract_fixture(id, mode);
      string before; stage->GetRootLayer()->ExportToString(&before);
      materialx::Graph source; string error;
      ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << id << " mode=" << mode << ": " << error;
      const auto remap = std::find_if(source.nodes.begin(), source.nodes.end(),
                                      [&](const auto &n) { return n.nodedef == id; });
      ASSERT_NE(remap, source.nodes.end()); EXPECT_TRUE(remap->links.empty());
      const bool fa = string(id).find("FA") != string::npos;
      const bool v2 = string(id).find("vector2") != string::npos;
      for (const char *role : {"in", "inlow", "inhigh", "outlow", "outhigh"}) {
        const float expected = string(role).find("high") != string::npos ? 1.0f : 0.0f;
        if (fa && string(role) != "in") { EXPECT_FLOAT_EQ(remap->inputs.at(role), expected); }
        else if (v2) {
          EXPECT_FLOAT_EQ(remap->vector2_inputs.at(role).x, expected);
          EXPECT_FLOAT_EQ(remap->vector2_inputs.at(role).y, expected);
        }
        else {
          EXPECT_FLOAT_EQ(remap->vector3_inputs.at(role).x, expected);
          EXPECT_FLOAT_EQ(remap->vector3_inputs.at(role).y, expected);
          EXPECT_FLOAT_EQ(remap->vector3_inputs.at(role).z, expected);
        }
      }
      ShaderGraph lowered; ASSERT_TRUE(materialx::lower(source, &lowered)) << id;
      string after; stage->GetRootLayer()->ExportToString(&after); EXPECT_EQ(before, after);
    }
  }
}

TEST(materialx_usdshade_reader, remap4_rejects_authored_malformed_inputs_transactionally)
{
  for (const char *id : {"ND_remap_vector2", "ND_remap_vector2FA", "ND_remap_vector3", "ND_remap_vector3FA"}) {
    const bool v2 = string(id).find("vector2") != string::npos;
    const bool fa = string(id).find("FA") != string::npos;
    for (const char *role : {"in", "inlow", "inhigh", "outlow", "outhigh"}) {
      for (const string bad : {"wrong_type", "blocked", "time", "dangling", "multiple", "nan", "inf"}) {
        auto [stage, material] = remap4_contract_fixture(id, 1);
        auto shader = pxr::UsdShadeShader(stage->GetPrimAtPath(pxr::SdfPath("/Looks/Remap4/Remap")));
        const bool scalar = fa && string(role) != "in";
        auto input = shader.GetInput(pxr::TfToken(role));
        const auto set = [&](float value, const pxr::UsdTimeCode time) {
          if (scalar) input.Set(value, time);
          else if (v2) input.Set(pxr::GfVec2f(value), time);
          else input.Set(pxr::GfVec3f(value), time);
        };
        if (bad == "wrong_type") {
          shader.GetPrim().RemoveProperty(pxr::TfToken(string("inputs:") + role));
          shader.CreateInput(pxr::TfToken(role), pxr::SdfValueTypeNames->Color3f);
        }
        else if (bad == "blocked") input.GetAttr().Block();
        else if (bad == "time") set(0.25f, pxr::UsdTimeCode(1));
        else if (bad == "dangling") {
          set(0.25f, pxr::UsdTimeCode::Default());
          input.GetAttr().SetConnections({pxr::SdfPath("/missing.outputs:out")});
        }
        else if (bad == "multiple") input.GetAttr().SetConnections({
            pxr::SdfPath("/missing.outputs:out"), pxr::SdfPath("/missing2.outputs:out")});
        else set(bad == "nan" ? std::numeric_limits<float>::quiet_NaN() :
                                std::numeric_limits<float>::infinity(), pxr::UsdTimeCode::Default());
        materialx::Graph graph; graph.nodes.push_back({"sentinel", "unsupported"}); string error;
        EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error)) << id << role << bad;
        EXPECT_FALSE(error.empty()); ASSERT_EQ(graph.nodes.size(), 1); EXPECT_EQ(graph.nodes[0].name, "sentinel");
      }
    }
    for (const bool output : {false, true}) {
      auto [stage, material] = remap4_contract_fixture(id, 1);
      auto shader = pxr::UsdShadeShader(stage->GetPrimAtPath(pxr::SdfPath("/Looks/Remap4/Remap")));
      if (output) {
        shader.GetPrim().RemoveProperty(pxr::TfToken("outputs:out"));
        shader.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
      }
      else shader.CreateInput(pxr::TfToken("unexpected"), pxr::SdfValueTypeNames->Float).Set(0.0f);
      materialx::Graph graph; graph.nodes.push_back({"sentinel", "unsupported"}); string error;
      EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
      ASSERT_EQ(graph.nodes.size(), 1); EXPECT_EQ(graph.nodes[0].name, "sentinel");
    }
  }
}

TEST(materialx_usdshade_reader, remap4_keeps_each_link_with_other_roles_genuine_defaults)
{
  for (const char *id : {"ND_remap_vector2", "ND_remap_vector2FA", "ND_remap_vector3", "ND_remap_vector3FA"}) {
    for (const char *linked_role : {"in", "inlow", "inhigh", "outlow", "outhigh"}) {
      auto [stage, material] = remap4_contract_fixture(id, 2);
      auto shader = pxr::UsdShadeShader(stage->GetPrimAtPath(pxr::SdfPath("/Looks/Remap4/Remap")));
      for (const char *role : {"in", "inlow", "inhigh", "outlow", "outhigh"}) {
        if (string(role) == linked_role) continue;
        shader.GetInput(pxr::TfToken(role)).GetAttr().ClearConnections();
        shader.GetInput(pxr::TfToken(role)).GetAttr().Clear();
      }
      materialx::Graph source; string error;
      ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << id << linked_role << error;
      const auto remap = std::find_if(source.nodes.begin(), source.nodes.end(), [&](const auto &n) { return n.nodedef == id; });
      ASSERT_NE(remap, source.nodes.end()); ASSERT_EQ(remap->links.size(), 1);
      EXPECT_EQ(remap->links.at(linked_role).source_node, string("Producer_") + linked_role);
      ShaderGraph lowered; ASSERT_TRUE(materialx::lower(source, &lowered)) << id << linked_role;
    }
  }
}

TEST(materialx_usdshade_reader, convert_four_channel_surfaceshader_wires_connected_w_into_opacity)
{
  /* ND_convert_color4/vector4_surfaceshader take opacity from W. A literal W
   * was folded into the unlit mix Fac, but a CONNECTED (varying) W was
   * extracted and validated and then never wired, so the surface rendered
   * opaque whatever W was (192/576 C1/C2 samples). The connected W must
   * reach the mix Fac through clamp(opacity, 0, 1), as the literal does. */
  const struct {
    const char *convert_id;
    const char *source_id;
    const pxr::SdfValueTypeName *type;
    const char *extract_id;
  } cases[] = {{"ND_convert_color4_surfaceshader",
                "ND_geompropvalue_color4",
                &pxr::SdfValueTypeNames->Color4f,
                "ND_extract_color4"},
               {"ND_convert_vector4_surfaceshader",
                "ND_geompropvalue_vector4",
                &pxr::SdfValueTypeNames->Float4,
                "ND_extract_vector4"}};
  for (const auto &test : cases) {
    SCOPED_TRACE(test.convert_id);
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::SdfPath root("/Looks/ConvertFourChannelW");
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
    pxr::UsdShadeShader source = pxr::UsdShadeShader::Define(
        stage, root.AppendChild(pxr::TfToken("Varying")));
    source.CreateIdAttr(pxr::VtValue(pxr::TfToken(test.source_id)));
    source.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String)
        .Set(string("rgba"));
    source.CreateOutput(pxr::TfToken("out"), *test.type);
    pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
        stage, root.AppendChild(pxr::TfToken("Surface")));
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken(test.convert_id)));
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("in"), *test.type)
                    .ConnectToSource(source.ConnectableAPI(), pxr::TfToken("out")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
    const materialx::Node *unlit = nullptr;
    for (const materialx::Node &node : graph.nodes) {
      unlit = node.nodedef == "ND_surface_unlit" ? &node : unlit;
    }
    ASSERT_NE(unlit, nullptr);
    ASSERT_TRUE(unlit->links.contains("opacity"));
    EXPECT_FALSE(unlit->inputs.contains("opacity"));
    const string extract_name = unlit->links.at("opacity").source_node;
    const auto extract = std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const auto &n) {
      return n.name == extract_name;
    });
    ASSERT_NE(extract, graph.nodes.end());
    EXPECT_EQ(extract->nodedef, test.extract_id);
    EXPECT_EQ(extract->int_inputs.at("index"), 3);

    ShaderGraph lowered;
    string lower_error;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &lower_error)) << lower_error;
    ShaderInput *surface_input = lowered.output()->input("Surface");
    ASSERT_NE(surface_input->link, nullptr);
    auto *mix = dynamic_cast<MixClosureNode *>(surface_input->link->parent);
    ASSERT_NE(mix, nullptr);
    ShaderInput *fac = mix->input("Fac");
    ASSERT_NE(fac->link, nullptr) << "connected W never reached the opacity mix";
    auto *clamp = dynamic_cast<MathNode *>(fac->link->parent);
    ASSERT_NE(clamp, nullptr);
    EXPECT_EQ(clamp->get_math_type(), NODE_MATH_ADD);
    EXPECT_FLOAT_EQ(clamp->get_value2(), 0.0f);
    EXPECT_TRUE(clamp->get_use_clamp());
    ASSERT_NE(clamp->input("Value1")->link, nullptr);
    /* Closure2 (Fac = 1) is the composed emission; Closure1 the cutout. */
    ASSERT_NE(mix->input("Closure1")->link, nullptr);
    EXPECT_NE(dynamic_cast<TransparentBsdfNode *>(mix->input("Closure1")->link->parent), nullptr);
  }
}

CCL_NAMESPACE_END
