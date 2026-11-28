/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* COMPOSITING family reader tests, moved verbatim from
 * materialx_usdshade_reader_test.cpp (phase 3.1 step-16 test
 * carve-out). The displacement-terminal, VDF/volume and viewport
 * shared-fixture mix tests stay in the god TU with the god-side
 * services they exercise. Suite names are unchanged so printed
 * test names stay stable. */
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

CCL_NAMESPACE_END
