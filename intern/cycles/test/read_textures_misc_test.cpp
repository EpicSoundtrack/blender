/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* TEXTURES-MISC family reader tests, moved verbatim from
 * materialx_usdshade_reader_test.cpp (phase 3.1 step-16 test
 * carve-out): latlongimage and UsdUVTexture(_23). Suite names are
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










TEST(materialx_usdshade_reader, reads_and_lowers_latlongimage_with_literal_operands)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/LatLongImage"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };

  pxr::UsdShadeShader latlong = shader("LatLong", "ND_latlongimage", pxr::SdfValueTypeNames->Color3f);
  latlong.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
      .Set(pxr::SdfAssetPath(image_asset.path()));
  latlong.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
  latlong.CreateInput(pxr::TfToken("viewdir"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(1.0f, 0.0f, 0.0f));
  latlong.CreateInput(pxr::TfToken("rotation"), pxr::SdfValueTypeNames->Float).Set(45.0f);

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(latlong.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const auto node = std::find_if(source.nodes.begin(), source.nodes.end(), [](const materialx::Node &n) {
    return n.nodedef == "ND_latlongimage";
  });
  ASSERT_NE(node, source.nodes.end());
  EXPECT_EQ(node->asset_inputs.at("file"), image_asset.path());
  EXPECT_EQ(node->color3_inputs.at("default"), make_float3(0.1f, 0.2f, 0.3f));
  EXPECT_EQ(node->vector3_inputs.at("viewdir"), make_float3(1.0f, 0.0f, 0.0f));
  EXPECT_FLOAT_EQ(node->inputs.at("rotation"), 45.0f);
  EXPECT_FALSE(node->links.contains("viewdir"));
  /* Unauthored file colorspace stays absent (lowered as data). */
  EXPECT_FALSE(node->string_inputs.contains("colorspace"));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));

  /* An authored file colorSpace is carried; an unsupported one is refused. */
  latlong.GetInput(pxr::TfToken("file")).GetAttr().SetColorSpace(pxr::TfToken("srgb_texture"));
  materialx::Graph authored;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &authored, &error)) << error;
  const auto authored_node = std::find_if(
      authored.nodes.begin(), authored.nodes.end(), [](const materialx::Node &n) {
        return n.nodedef == "ND_latlongimage";
      });
  ASSERT_NE(authored_node, authored.nodes.end());
  EXPECT_EQ(authored_node->string_inputs.at("colorspace"), "srgb_texture");
  ShaderGraph authored_lowered;
  ASSERT_TRUE(materialx::lower(authored, &authored_lowered));

  latlong.GetInput(pxr::TfToken("file")).GetAttr().SetColorSpace(pxr::TfToken("acescg"));
  materialx::Graph refused;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &refused, &error));
}

/* Regression coverage for the real CYCLES-vs-OVRTX place2d/UsdUVTexture disagreement
 * investigated in docs/findings/materialx/place2d-cycles-ovrtx-disagreement.md:
 * ND_UsdUVTexture(_23) previously had no native Cycles lowering at all, which the
 * investigation's pixel-level evidence showed manifesting as CYCLES sampling a
 * constant/wrong UV instead of a wired place2d transform (OVRTX varied correctly by
 * surface position; CYCLES did not, despite not raising the usual "could not be
 * lowered" error). This test asserts the wired place2d output genuinely reaches the
 * composed image node's texcoord link -- not a literal/default UV -- so a regression
 * back to a silent constant-UV fallback would be caught here. */

TEST(materialx_usdshade_reader, reads_and_lowers_usd_uv_texture_rgb_with_wired_place2d_st)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/UsdUvTexture"));
  const auto shader = [&](const char *name, const char *id) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/UsdUvTexture").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    return result;
  };

  pxr::UsdShadeShader surface = shader("OpenPBR", "ND_open_pbr_surface_surfaceshader");
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader uv = shader("UV", "ND_geompropvalue_vector2");
  uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  uv.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set(std::string("st"));

  pxr::UsdShadeShader place = shader("Place", "ND_place2d_vector2");
  place.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  place.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(0.5f));
  place.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(2.0f));
  place.CreateInput(pxr::TfToken("rotate"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  place.CreateInput(pxr::TfToken("offset"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(0.25f));
  place.CreateInput(pxr::TfToken("operationorder"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  ASSERT_TRUE(place.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader texture = shader("Texture", "ND_UsdUVTexture_23");
  texture.CreateOutput(pxr::TfToken("rgb"), pxr::SdfValueTypeNames->Color3f);
  texture.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
      .Set(pxr::SdfAssetPath(image_asset.path()));
  ASSERT_TRUE(texture.CreateInput(pxr::TfToken("st"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(place.ConnectableAPI(), pxr::TfToken("out")));

  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(texture.ConnectableAPI(), pxr::TfToken("rgb")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  const auto find_by_nodedef = [&](const string &nodedef) {
    return std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const materialx::Node &node) {
      return node.nodedef == nodedef;
    });
  };

  const auto place_node = find_by_nodedef("ND_place2d_vector2");
  ASSERT_NE(place_node, graph.nodes.end());

  const auto image_node = find_by_nodedef("ND_image_color4");
  ASSERT_NE(image_node, graph.nodes.end());
  EXPECT_EQ(image_node->asset_inputs.at("file"), image_asset.path());
  /* The critical assertion: the composed image's texcoord link genuinely resolves
   * back to the wired place2d node, not a literal/default vector2 -- i.e. this is a
   * real per-fragment UV, not the constant-UV silent fallback the finding doc
   * describes. */
  ASSERT_TRUE(image_node->links.contains("texcoord"));
  EXPECT_EQ(image_node->links.at("texcoord").source_node, place_node->name);
  EXPECT_EQ(image_node->links.at("texcoord").type, materialx::Type::Vector2);

  /* scale/bias were left at their nodedef defaults (1,1,1,1 / 0,0,0,0), so the
   * multiply/add stages should be elided rather than emitted as no-op nodes. */
  EXPECT_EQ(find_by_nodedef("ND_multiply_color4"), graph.nodes.end());
  EXPECT_EQ(find_by_nodedef("ND_add_color4"), graph.nodes.end());

  const auto convert_node = find_by_nodedef("ND_convert_color4_color3");
  ASSERT_NE(convert_node, graph.nodes.end());
  EXPECT_EQ(convert_node->links.at("in").source_node, image_node->name);

  const auto surface_node = find_by_nodedef("ND_open_pbr_surface_surfaceshader");
  ASSERT_NE(surface_node, graph.nodes.end());
  EXPECT_EQ(surface_node->links.at("base_color").source_node, convert_node->name);
}

TEST(materialx_usdshade_reader, reads_and_lowers_usd_uv_texture_rgba_scale_bias_chain)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/UsdUvTextureRgba"));
  const auto shader = [&](const char *name, const char *id) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/UsdUvTextureRgba").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    return result;
  };

  pxr::UsdShadeShader uv = shader("UV", "ND_geompropvalue_vector2");
  uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  uv.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set(std::string("st"));

  pxr::UsdShadeShader texture = shader("Texture", "ND_UsdUVTexture");
  texture.CreateOutput(pxr::TfToken("rgba"), pxr::SdfValueTypeNames->Color4f);
  texture.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
      .Set(pxr::SdfAssetPath(image_asset.path()));
  texture.CreateInput(pxr::TfToken("fallback"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.1f, 0.2f, 0.3f, 0.4f));
  texture.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(2.0f, 3.0f, 4.0f, 5.0f));
  texture.CreateInput(pxr::TfToken("bias"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.01f, 0.02f, 0.03f, 0.04f));
  texture.CreateInput(pxr::TfToken("wrapS"), pxr::SdfValueTypeNames->String).Set(std::string("periodic"));
  texture.CreateInput(pxr::TfToken("wrapT"), pxr::SdfValueTypeNames->String).Set(std::string("periodic"));
  ASSERT_TRUE(texture.CreateInput(pxr::TfToken("st"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader convert = shader("Convert", "ND_convert_color4_color3");
  convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(texture.ConnectableAPI(), pxr::TfToken("rgba")));

  pxr::UsdShadeShader surface = shader("OpenPBR", "ND_open_pbr_surface_surfaceshader");
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto find_by_nodedef = [&](const string &nodedef) {
    return std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const materialx::Node &node) {
      return node.nodedef == nodedef;
    });
  };
  const auto image_node = find_by_nodedef("ND_image_color4");
  ASSERT_NE(image_node, graph.nodes.end());
  EXPECT_EQ(image_node->asset_inputs.at("file"), image_asset.path());
  EXPECT_EQ(image_node->float4_inputs.at("default"), make_float4(0.1f, 0.2f, 0.3f, 0.4f));
  const auto scale_node = find_by_nodedef("ND_multiply_color4");
  ASSERT_NE(scale_node, graph.nodes.end());
  EXPECT_EQ(scale_node->links.at("in1").source_node, image_node->name);
  EXPECT_EQ(scale_node->float4_inputs.at("in2"), make_float4(2.0f, 3.0f, 4.0f, 5.0f));
  const auto bias_node = find_by_nodedef("ND_add_color4");
  ASSERT_NE(bias_node, graph.nodes.end());
  EXPECT_EQ(bias_node->links.at("in1").source_node, scale_node->name);
  EXPECT_EQ(bias_node->float4_inputs.at("in2"), make_float4(0.01f, 0.02f, 0.03f, 0.04f));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_usd_uv_texture_float_channels)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/UsdUvTextureFloatChannels"));
  const auto shader = [&](const char *name, const char *id) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/UsdUvTextureFloatChannels").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    return result;
  };

  pxr::UsdShadeShader uv = shader("UV", "ND_geompropvalue_vector2");
  uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  uv.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set(std::string("st"));

  pxr::UsdShadeShader texture_r = shader("TextureR", "ND_UsdUVTexture_23");
  texture_r.CreateOutput(pxr::TfToken("r"), pxr::SdfValueTypeNames->Float);
  texture_r.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
      .Set(pxr::SdfAssetPath(image_asset.path()));
  ASSERT_TRUE(texture_r.CreateInput(pxr::TfToken("st"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader texture_a = shader("TextureA", "ND_UsdUVTexture_23");
  texture_a.CreateOutput(pxr::TfToken("a"), pxr::SdfValueTypeNames->Float);
  texture_a.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
      .Set(pxr::SdfAssetPath(image_asset.path()));
  ASSERT_TRUE(texture_a.CreateInput(pxr::TfToken("st"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader surface = shader("OpenPBR", "ND_open_pbr_surface_surfaceshader");
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(texture_r.ConnectableAPI(), pxr::TfToken("r")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission_luminance"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(texture_a.ConnectableAPI(), pxr::TfToken("a")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  int extract_count = 0;
  bool saw_red = false;
  bool saw_alpha = false;
  for (const materialx::Node &node : graph.nodes) {
    if (node.nodedef == "ND_extract_color4") {
      extract_count++;
      saw_red |= node.int_inputs.at("index") == 0;
      saw_alpha |= node.int_inputs.at("index") == 3;
      EXPECT_TRUE(node.links.contains("in"));
    }
  }
  EXPECT_EQ(extract_count, 2);
  EXPECT_TRUE(saw_red);
  EXPECT_TRUE(saw_alpha);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_usd_uv_texture_with_literal_st)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/UsdUvTextureLiteralSt"));
  const auto shader = [&](const char *name, const char *id) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/UsdUvTextureLiteralSt").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    return result;
  };

  pxr::UsdShadeShader texture = shader("Texture", "ND_UsdUVTexture_23");
  texture.CreateOutput(pxr::TfToken("rgb"), pxr::SdfValueTypeNames->Color3f);
  texture.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
      .Set(pxr::SdfAssetPath(image_asset.path()));
  texture.CreateInput(pxr::TfToken("st"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.75f));

  pxr::UsdShadeShader surface = shader("OpenPBR", "ND_open_pbr_surface_surfaceshader");
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(texture.ConnectableAPI(), pxr::TfToken("rgb")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  const auto image = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
    return node.nodedef == "ND_image_color4";
  });
  ASSERT_NE(image, graph.nodes.end());
  EXPECT_FALSE(image->links.contains("texcoord"));
  EXPECT_EQ(image->vector2_inputs.at("texcoord"), make_float2(0.25f, 0.75f));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  ImageTextureNode *native_image = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    native_image = node->name == image->name ? dynamic_cast<ImageTextureNode *>(node) : native_image;
  }
  ASSERT_NE(native_image, nullptr);
  /* An unlinked Vector is LINK_TEXTURE_UV: default_inputs() would wire the mesh UV
   * and drop the literal. The literal must arrive
   * through a constant link instead. */
  ShaderOutput *uv_link = native_image->input("Vector")->link;
  ASSERT_NE(uv_link, nullptr);
  /* connect() inserts a vector->point ConvertNode; look through it. */
  if (dynamic_cast<ConvertNode *>(uv_link->parent) != nullptr) {
    uv_link = uv_link->parent->inputs[0]->link;
    ASSERT_NE(uv_link, nullptr);
  }
  CombineXYZNode *constant_uv = dynamic_cast<CombineXYZNode *>(uv_link->parent);
  ASSERT_NE(constant_uv, nullptr);
  for (const ShaderInput *input : constant_uv->inputs) {
    EXPECT_EQ(input->link, nullptr);
  }
  EXPECT_EQ(constant_uv->get_x(), 0.25f);
  EXPECT_EQ(constant_uv->get_y(), 0.75f);
  EXPECT_EQ(constant_uv->get_z(), 0.0f);
}

TEST(materialx_usdshade_reader, usd_uv_texture_v22_literal_st_survives_default_uv_inputs)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/UsdUvTextureV22LiteralSt"));
  const auto shader = [&](const char *name, const char *id) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/UsdUvTextureV22LiteralSt").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    return result;
  };

  pxr::UsdShadeShader texture = shader("Texture", "ND_UsdUVTexture");
  texture.CreateOutput(pxr::TfToken("rgb"), pxr::SdfValueTypeNames->Color3f);
  texture.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
      .Set(pxr::SdfAssetPath(image_asset.path()));
  texture.CreateInput(pxr::TfToken("st"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.125f, 0.5f));
  texture.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(2.0f, 2.0f, 2.0f, 1.0f));

  pxr::UsdShadeShader surface = shader("OpenPBR", "ND_open_pbr_surface_surfaceshader");
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(texture.ConnectableAPI(), pxr::TfToken("rgb")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));

  size_t images = 0;
  for (ShaderNode *node : lowered.nodes) {
    ImageTextureNode *native_image = dynamic_cast<ImageTextureNode *>(node);
    if (native_image == nullptr) {
      continue;
    }
    ++images;
    ShaderOutput *uv_link = native_image->input("Vector")->link;
    ASSERT_NE(uv_link, nullptr);
    if (dynamic_cast<ConvertNode *>(uv_link->parent) != nullptr) {
      uv_link = uv_link->parent->inputs[0]->link;
      ASSERT_NE(uv_link, nullptr);
    }
    /* Must be the authored constant, never a TextureCoordinate UV. */
    EXPECT_EQ(dynamic_cast<TextureCoordinateNode *>(uv_link->parent), nullptr);
    CombineXYZNode *constant_uv = dynamic_cast<CombineXYZNode *>(uv_link->parent);
    ASSERT_NE(constant_uv, nullptr);
    EXPECT_EQ(constant_uv->get_x(), 0.125f);
    EXPECT_EQ(constant_uv->get_y(), 0.5f);
  }
  EXPECT_EQ(images, 1u);
}

/* Companion fail-closed test: Cycles has one extension per image, so an asymmetric
 * wrapS/wrapT (clamp with the default periodic wrapT) has no exact Cycles equivalent
 * and must be rejected with a clear diagnostic without mutating the caller's graph.
 * Symmetric periodic/clamp/mirror lower (batch 16; see
 * usd_uv_texture_wrap_modes_connected_scale_and_empty_file). */
TEST(materialx_usdshade_reader, rejects_usd_uv_texture_non_default_wrap_mode_without_mutating_graph)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/UsdUvTextureClamp"));
  const auto shader = [&](const char *name, const char *id) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/UsdUvTextureClamp").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    return result;
  };

  pxr::UsdShadeShader surface = shader("OpenPBR", "ND_open_pbr_surface_surfaceshader");
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader texture = shader("Texture", "ND_UsdUVTexture_23");
  texture.CreateOutput(pxr::TfToken("rgb"), pxr::SdfValueTypeNames->Color3f);
  texture.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
      .Set(pxr::SdfAssetPath(image_asset.path()));
  texture.CreateInput(pxr::TfToken("wrapS"), pxr::SdfValueTypeNames->String).Set(std::string("clamp"));

  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(texture.ConnectableAPI(), pxr::TfToken("rgb")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  graph.nodes.push_back({"sentinel", "unsupported"});
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("matching wrapS/wrapT"), string::npos) << error;
  ASSERT_EQ(graph.nodes.size(), 1);
  EXPECT_EQ(graph.nodes[0].name, "sentinel");
}

/* ND_UsdUVTexture and _23: the NG
 * routes wrapS/wrapT to the image's u/vaddressmode, so symmetric clamp and
 * mirror lower to Cycles EXTEND and MIRROR; a scale connected to a uniform
 * producer feeds the NG multiply's in2; an omitted file is the empty-filename
 * image, which returns the fallback, with scale/bias still applied. "black"
 * stays refused. */
TEST(materialx_usdshade_reader, usd_uv_texture_wrap_modes_connected_scale_and_empty_file)
{
  const TemporaryImage image_asset;
  enum Mode { CLAMP, MIRROR, BLACK, SCALE_LINK, EMPTY_FILE };
  for (const char *nodedef : {"ND_UsdUVTexture", "ND_UsdUVTexture_23"}) {
    for (const Mode mode : {CLAMP, MIRROR, BLACK, SCALE_LINK, EMPTY_FILE}) {
      SCOPED_TRACE(string(nodedef) + ":" + std::to_string(int(mode)));
      const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
      ASSERT_TRUE(stage);
      const pxr::SdfPath root("/Looks/UsdUvTextureB16");
      const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
      const auto shader = [&](const char *name, const char *id) {
        pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
            stage, root.AppendChild(pxr::TfToken(name)));
        result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
        return result;
      };
      pxr::UsdShadeShader surface = shader("OpenPBR", "ND_open_pbr_surface_surfaceshader");
      surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
      pxr::UsdShadeShader texture = shader("Texture", nodedef);
      texture.CreateOutput(pxr::TfToken("rgb"), pxr::SdfValueTypeNames->Color3f);
      if (mode != EMPTY_FILE) {
        texture.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
            .Set(pxr::SdfAssetPath(image_asset.path()));
        texture.CreateInput(pxr::TfToken("st"), pxr::SdfValueTypeNames->Float2)
            .Set(pxr::GfVec2f(1.375f, -0.625f));
      }
      else {
        texture.CreateInput(pxr::TfToken("fallback"), pxr::SdfValueTypeNames->Color4f)
            .Set(pxr::GfVec4f(0.25f, 0.5f, 0.75f, 1.0f));
        texture.CreateInput(pxr::TfToken("bias"), pxr::SdfValueTypeNames->Color4f)
            .Set(pxr::GfVec4f(0.125f, 0.0f, 0.0f, 0.0f));
      }
      const char *wrap = mode == CLAMP ? "clamp" : mode == MIRROR ? "mirror" :
                         mode == BLACK ? "black" : nullptr;
      if (wrap) {
        texture.CreateInput(pxr::TfToken("wrapS"), pxr::SdfValueTypeNames->String)
            .Set(std::string(wrap));
        texture.CreateInput(pxr::TfToken("wrapT"), pxr::SdfValueTypeNames->String)
            .Set(std::string(wrap));
      }
      if (mode == SCALE_LINK) {
        pxr::UsdShadeShader k = shader("KScale", "ND_constant_color4");
        k.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color4f)
            .Set(pxr::GfVec4f(0.5f, 2.0f, 0.25f, 1.0f));
        k.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
        ASSERT_TRUE(texture.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Color4f)
                        .ConnectToSource(k.ConnectableAPI(), pxr::TfToken("out")));
      }
      ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                      .ConnectToSource(texture.ConnectableAPI(), pxr::TfToken("rgb")));
      const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
      ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                      .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

      materialx::Graph graph;
      string error;
      if (mode == BLACK) {
        graph.nodes.push_back({"sentinel", "unsupported"});
        EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
        EXPECT_NE(error.find("periodic, clamp or mirror"), string::npos) << error;
        ASSERT_EQ(graph.nodes.size(), 1);
        continue;
      }
      ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
      const auto find = [&](const char *id) {
        return std::find_if(graph.nodes.begin(), graph.nodes.end(),
                            [&](const materialx::Node &n) { return n.nodedef == id; });
      };
      if (mode == EMPTY_FILE) {
        EXPECT_EQ(find("ND_image_color4"), graph.nodes.end());
        const auto constant = std::find_if(
            graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &n) {
              return n.nodedef == "ND_constant_color4" && n.name.find(".image") != string::npos;
            });
        ASSERT_NE(constant, graph.nodes.end());
        EXPECT_EQ(constant->float4_inputs.at("value"), make_float4(0.25f, 0.5f, 0.75f, 1.0f));
        const auto add = find("ND_add_color4");
        ASSERT_NE(add, graph.nodes.end());
        EXPECT_EQ(add->links.at("in1").source_node, constant->name);
        EXPECT_EQ(add->float4_inputs.at("in2"), make_float4(0.125f, 0.0f, 0.0f, 0.0f));
      }
      else {
        const auto image = find("ND_image_color4");
        ASSERT_NE(image, graph.nodes.end());
        if (mode == SCALE_LINK) {
          EXPECT_FALSE(image->string_inputs.contains("addressmode"));
          const auto multiply = find("ND_multiply_color4");
          ASSERT_NE(multiply, graph.nodes.end());
          EXPECT_EQ(multiply->links.at("in1").source_node, image->name);
          ASSERT_TRUE(multiply->links.contains("in2"));
          EXPECT_FALSE(multiply->float4_inputs.contains("in2"));
          EXPECT_EQ(multiply->links.at("in2").type, materialx::Type::Color4);
        }
        else {
          EXPECT_EQ(image->string_inputs.at("addressmode"), string(wrap));
        }
      }

      ShaderGraph lowered;
      ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
      int images = 0;
      for (ShaderNode *node : lowered.nodes) {
        if (auto *texture_node = dynamic_cast<ImageTextureNode *>(node)) {
          images++;
          EXPECT_EQ(texture_node->get_extension(),
                    mode == CLAMP ? EXTENSION_EXTEND :
                    mode == MIRROR ? EXTENSION_MIRROR : EXTENSION_REPEAT);
        }
      }
      EXPECT_EQ(images, mode == EMPTY_FILE ? 0 : 1);
    }
  }
}

/* usd_preview_surface.mtlx declares ND_UsdUVTexture_23's
 * <input name="st" type="vector2" defaultgeomprop="UV0"/> (ND_UsdUVTexture
 * inherits it). The add-on authors that as a typed, unvalued float2 st carrying
 * sdrMetadata defaultgeomprop="UV0"; an omitted st is the same NodeDef default.
 * Both must lower to the renderer's default UV set, not fail closed with
 * "requires finite literal or connected vector2 input 'st'". Any other UV set
 * or blank metadata on an unvalued st still fails closed without mutation. */
TEST(materialx_usdshade_reader, usd_uv_texture_unauthored_st_resolves_to_uv0)
{
  const TemporaryImage image_asset;
  for (const char *nodedef : {"ND_UsdUVTexture", "ND_UsdUVTexture_23"}) {
    for (const string mode : {"omitted", "UV0", "UV1", "blank"}) {
      SCOPED_TRACE(string(nodedef) + ":" + mode);
      const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
      ASSERT_TRUE(stage);
      const pxr::SdfPath root("/Looks/UsdUvTextureD0");
      const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
      const auto shader = [&](const char *name, const char *id) {
        pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
            stage, root.AppendChild(pxr::TfToken(name)));
        result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
        return result;
      };
      pxr::UsdShadeShader surface = shader("OpenPBR", "ND_open_pbr_surface_surfaceshader");
      surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
      pxr::UsdShadeShader texture = shader("Texture", nodedef);
      texture.CreateOutput(pxr::TfToken("rgb"), pxr::SdfValueTypeNames->Color3f);
      texture.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
          .Set(pxr::SdfAssetPath(image_asset.path()));
      if (mode != "omitted") {
        pxr::UsdShadeInput st = texture.CreateInput(pxr::TfToken("st"),
                                                    pxr::SdfValueTypeNames->Float2);
        if (mode != "blank") {
          st.SetSdrMetadataByKey(pxr::TfToken("defaultgeomprop"), mode);
        }
        ASSERT_FALSE(st.GetAttr().HasAuthoredValueOpinion());
      }
      ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                      .ConnectToSource(texture.ConnectableAPI(), pxr::TfToken("rgb")));
      const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
      ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                      .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

      materialx::Graph graph;
      string error;
      if (mode == "UV1" || mode == "blank") {
        graph.nodes.push_back({"sentinel", "unsupported"});
        EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
        EXPECT_NE(error.find("input 'st'"), string::npos) << error;
        ASSERT_EQ(graph.nodes.size(), 1);
        EXPECT_EQ(graph.nodes[0].name, "sentinel");
        continue;
      }
      ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
      const auto image = std::find_if(graph.nodes.begin(), graph.nodes.end(),
                                      [](const materialx::Node &n) {
                                        return n.nodedef == "ND_image_color4";
                                      });
      ASSERT_NE(image, graph.nodes.end());
      EXPECT_FALSE(image->links.contains("st"));
      EXPECT_FALSE(image->vector2_inputs.contains("texcoord"));
      ASSERT_TRUE(image->links.contains("texcoord"));
      const materialx::Link link = image->links.at("texcoord");
      EXPECT_EQ(link.type, materialx::Type::Vector2);
      const auto uv = std::find_if(graph.nodes.begin(), graph.nodes.end(),
                                   [&](const materialx::Node &n) {
                                     return n.name == link.source_node;
                                   });
      ASSERT_NE(uv, graph.nodes.end());
      EXPECT_EQ(uv->nodedef, "ND_geompropvalue_vector2");
      EXPECT_TRUE(uv->string_inputs.at("geomprop").empty());

      ShaderGraph lowered;
      ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
      UVMapNode *uv_map = nullptr;
      for (ShaderNode *node : lowered.nodes) {
        if (node->name.string() == uv->name) {
          uv_map = dynamic_cast<UVMapNode *>(node);
        }
      }
      ASSERT_NE(uv_map, nullptr);
      EXPECT_EQ(uv_map->get_attribute(), ustring(""));
      bool reaches_image = false;
      for (ShaderNode *node : lowered.nodes) {
        for (ShaderInput *input : node->inputs) {
          if (input->link && input->link->parent == uv_map &&
              dynamic_cast<ImageTextureNode *>(node) != nullptr)
          {
            reaches_image = true;
          }
        }
      }
      EXPECT_TRUE(reaches_image);
    }
  }
}

CCL_NAMESPACE_END
