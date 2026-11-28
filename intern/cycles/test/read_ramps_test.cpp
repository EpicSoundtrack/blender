/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "testing/testing.h"

#include <cmath>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/base/tf/token.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/sdf/types.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdShade/material.h>
#include <pxr/usd/usdShade/shader.h>

#include "materialx/graph.h"
#include "materialx/read_registry.h"
#include "materialx/usdshade_reader.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"

CCL_NAMESPACE_BEGIN

TEST(materialx_usdshade_reader, reads_and_lowers_vector_ramps_and_splits)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/VectorRamps"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    auto node = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/VectorRamps").AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };

  pxr::UsdShadeShader uv = shader("UV", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
  uv.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.75f));

  pxr::UsdShadeShader ramp2 = shader("Ramp2", "ND_ramplr_vector2", pxr::SdfValueTypeNames->Float2);
  ramp2.CreateInput(pxr::TfToken("valuel"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.1f, 0.2f));
  ramp2.CreateInput(pxr::TfToken("valuer"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.7f, 0.8f));
  ASSERT_TRUE(ramp2.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader split3 = shader(
      "Split3", "ND_splittb_vector3", pxr::SdfValueTypeNames->Float3);
  split3.CreateInput(pxr::TfToken("valuet"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
  split3.CreateInput(pxr::TfToken("valueb"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.7f, 0.8f, 0.9f));
  split3.CreateInput(pxr::TfToken("center"), pxr::SdfValueTypeNames->Float).Set(0.375f);
  ASSERT_TRUE(split3.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader convert = shader(
      "Ramp2To3", "ND_convert_vector2_vector3", pxr::SdfValueTypeNames->Float3);
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(ramp2.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader add = shader("Add", "ND_add_vector3", pxr::SdfValueTypeNames->Float3);
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(split3.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader convert_color = shader(
      "AddToColor", "ND_convert_vector3_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert_color.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(add.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert_color.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const auto ramp = std::find_if(
      source.nodes.begin(), source.nodes.end(), [](const materialx::Node &n) { return n.name == "Ramp2"; });
  ASSERT_NE(ramp, source.nodes.end());
  EXPECT_EQ(ramp->nodedef, "ND_ramplr_vector2");
  EXPECT_EQ(ramp->outputs.at("out"), materialx::Type::Vector2);
  EXPECT_EQ(ramp->vector2_inputs.at("valuel"), make_float2(0.1f, 0.2f));
  const auto split = std::find_if(
      source.nodes.begin(), source.nodes.end(), [](const materialx::Node &n) { return n.name == "Split3"; });
  ASSERT_NE(split, source.nodes.end());
  EXPECT_EQ(split->nodedef, "ND_splittb_vector3");
  EXPECT_EQ(split->outputs.at("out"), materialx::Type::Vector3);
  EXPECT_FLOAT_EQ(split->inputs.at("center"), 0.375f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_vector_ramps_with_literal_texcoords)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/LiteralVectorRamps"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    auto node = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/LiteralVectorRamps").AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };

  pxr::UsdShadeShader ramp2 = shader(
      "Ramp2", "ND_ramplr_vector2", pxr::SdfValueTypeNames->Float2);
  ramp2.CreateInput(pxr::TfToken("valuel"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.1f, 0.2f));
  ramp2.CreateInput(pxr::TfToken("valuer"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.7f, 0.8f));
  ramp2.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.75f));

  pxr::UsdShadeShader ramp3 = shader(
      "Ramp3", "ND_ramptb_vector3", pxr::SdfValueTypeNames->Float3);
  ramp3.CreateInput(pxr::TfToken("valuet"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
  ramp3.CreateInput(pxr::TfToken("valueb"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.7f, 0.8f, 0.9f));
  ramp3.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.75f));

  pxr::UsdShadeShader convert2 = shader(
      "Ramp2To3", "ND_convert_vector2_vector3", pxr::SdfValueTypeNames->Float3);
  ASSERT_TRUE(convert2.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(ramp2.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader add = shader("Add", "ND_add_vector3", pxr::SdfValueTypeNames->Float3);
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(ramp3.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(convert2.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader convert_color = shader(
      "AddToColor", "ND_convert_vector3_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert_color.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(add.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert_color.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const auto find_node = [&](const char *name) {
    return std::find_if(source.nodes.begin(), source.nodes.end(), [&](const materialx::Node &node) {
      return node.name == name;
    });
  };
  const auto read_ramp2 = find_node("Ramp2");
  ASSERT_NE(read_ramp2, source.nodes.end());
  EXPECT_EQ(read_ramp2->vector2_inputs.at("texcoord"), make_float2(0.25f, 0.75f));
  EXPECT_FALSE(read_ramp2->links.contains("texcoord"));
  const auto read_ramp3 = find_node("Ramp3");
  ASSERT_NE(read_ramp3, source.nodes.end());
  EXPECT_EQ(read_ramp3->vector2_inputs.at("texcoord"), make_float2(0.25f, 0.75f));
  EXPECT_FALSE(read_ramp3->links.contains("texcoord"));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_procedural2d_ramp4_remainder)
{
  /* Real MaterialX 1.39 stdlib sources:
   * libraries/stdlib/stdlib_defs.mtlx declares ND_ramp4_float/color3/color4/vector4
   * in nodegroup="procedural2d"; graph.cpp lowers the stdlib_ng.mtlx bilinear
   * clamp/extract/mix graph without approximating. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Ramp4Remainder"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    auto node = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/Ramp4Remainder").AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };

  pxr::UsdShadeShader uv = shader("UV", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
  uv.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.75f));

  pxr::UsdShadeShader ramp_float = shader("RampFloat", "ND_ramp4_float", pxr::SdfValueTypeNames->Float);
  ramp_float.CreateInput(pxr::TfToken("valuetl"), pxr::SdfValueTypeNames->Float).Set(0.1f);
  ramp_float.CreateInput(pxr::TfToken("valuetr"), pxr::SdfValueTypeNames->Float).Set(0.3f);
  ramp_float.CreateInput(pxr::TfToken("valuebl"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  ramp_float.CreateInput(pxr::TfToken("valuebr"), pxr::SdfValueTypeNames->Float).Set(0.7f);
  ASSERT_TRUE(ramp_float.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader ramp_color3 = shader("RampColor3", "ND_ramp4_color3", pxr::SdfValueTypeNames->Color3f);
  ramp_color3.CreateInput(pxr::TfToken("valuetl"), pxr::SdfValueTypeNames->Color3f).Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
  ramp_color3.CreateInput(pxr::TfToken("valuetr"), pxr::SdfValueTypeNames->Color3f).Set(pxr::GfVec3f(0.4f, 0.5f, 0.6f));
  ramp_color3.CreateInput(pxr::TfToken("valuebl"), pxr::SdfValueTypeNames->Color3f).Set(pxr::GfVec3f(0.7f, 0.8f, 0.9f));
  ramp_color3.CreateInput(pxr::TfToken("valuebr"), pxr::SdfValueTypeNames->Color3f).Set(pxr::GfVec3f(1.0f, 1.1f, 1.2f));
  ASSERT_TRUE(ramp_color3.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader ramp_color4 = shader("RampColor4", "ND_ramp4_color4", pxr::SdfValueTypeNames->Color4f);
  ramp_color4.CreateInput(pxr::TfToken("valuetl"), pxr::SdfValueTypeNames->Color4f).Set(pxr::GfVec4f(0.1f, 0.2f, 0.3f, 0.4f));
  ramp_color4.CreateInput(pxr::TfToken("valuetr"), pxr::SdfValueTypeNames->Color4f).Set(pxr::GfVec4f(0.5f, 0.6f, 0.7f, 0.8f));
  ramp_color4.CreateInput(pxr::TfToken("valuebl"), pxr::SdfValueTypeNames->Color4f).Set(pxr::GfVec4f(0.9f, 1.0f, 1.1f, 1.2f));
  ramp_color4.CreateInput(pxr::TfToken("valuebr"), pxr::SdfValueTypeNames->Color4f).Set(pxr::GfVec4f(1.3f, 1.4f, 1.5f, 1.6f));
  ASSERT_TRUE(ramp_color4.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader ramp_vector4 = shader("RampVector4", "ND_ramp4_vector4", pxr::SdfValueTypeNames->Float4);
  ramp_vector4.CreateInput(pxr::TfToken("valuetl"), pxr::SdfValueTypeNames->Float4).Set(pxr::GfVec4f(0.1f, 0.2f, 0.3f, 0.4f));
  ramp_vector4.CreateInput(pxr::TfToken("valuetr"), pxr::SdfValueTypeNames->Float4).Set(pxr::GfVec4f(0.5f, 0.6f, 0.7f, 0.8f));
  ramp_vector4.CreateInput(pxr::TfToken("valuebl"), pxr::SdfValueTypeNames->Float4).Set(pxr::GfVec4f(0.9f, 1.0f, 1.1f, 1.2f));
  ramp_vector4.CreateInput(pxr::TfToken("valuebr"), pxr::SdfValueTypeNames->Float4).Set(pxr::GfVec4f(1.3f, 1.4f, 1.5f, 1.6f));
  ASSERT_TRUE(ramp_vector4.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader convert = shader("VectorToColor", "ND_convert_vector4_color4", pxr::SdfValueTypeNames->Color4f);
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(ramp_vector4.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader mix = shader("Mix", "ND_mix_color4", pxr::SdfValueTypeNames->Color4f);
  ASSERT_TRUE(mix.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(ramp_color4.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(mix.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(mix.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(ramp_float.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader color4_to_color3 = shader(
      "Color4ToColor3", "ND_convert_color4_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(color4_to_color3.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(mix.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(ramp_color3.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color4_to_color3.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const auto find_node = [&](const char *name) {
    return std::find_if(source.nodes.begin(), source.nodes.end(), [&](const materialx::Node &n) {
      return n.name == name;
    });
  };
  ASSERT_NE(find_node("RampFloat"), source.nodes.end());
  EXPECT_EQ(find_node("RampFloat")->nodedef, "ND_ramp4_float");
  EXPECT_EQ(find_node("RampFloat")->inputs.at("valuebr"), 0.7f);
  ASSERT_NE(find_node("RampColor3"), source.nodes.end());
  EXPECT_EQ(find_node("RampColor3")->outputs.at("out"), materialx::Type::Color3);
  EXPECT_EQ(find_node("RampColor3")->color3_inputs.at("valuebr"), make_float3(1.0f, 1.1f, 1.2f));
  ASSERT_NE(find_node("RampColor4"), source.nodes.end());
  EXPECT_EQ(find_node("RampColor4")->outputs.at("out"), materialx::Type::Color4);
  EXPECT_EQ(find_node("RampColor4")->float4_inputs.at("valuebr"), make_float4(1.3f, 1.4f, 1.5f, 1.6f));
  ASSERT_NE(find_node("RampVector4"), source.nodes.end());
  EXPECT_EQ(find_node("RampVector4")->outputs.at("out"), materialx::Type::Vector4);
  EXPECT_EQ(find_node("RampVector4")->vector4_inputs.at("valuebr"), make_float4(1.3f, 1.4f, 1.5f, 1.6f));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_procedural2d_vector4_ramps_and_splits)
{
  /* Real MaterialX 1.39 stdlib_defs.mtlx declares the vector4 ramplr/ramptb
   * and splitlr/splittb siblings in nodegroup="procedural2d". */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Vector4RampSplit"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    auto node = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/Vector4RampSplit").AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };

  pxr::UsdShadeShader uv = shader("UV", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
  uv.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.75f));

  const struct {
    const char *name;
    const char *id;
    const char *first;
    const char *second;
    bool split;
  } cases[] = {{"RampLR", "ND_ramplr_vector4", "valuel", "valuer", false},
               {"RampTB", "ND_ramptb_vector4", "valuet", "valueb", false},
               {"SplitLR", "ND_splitlr_vector4", "valuel", "valuer", true},
               {"SplitTB", "ND_splittb_vector4", "valuet", "valueb", true}};

  for (const auto &test : cases) {
    pxr::UsdShadeShader node = shader(test.name, test.id, pxr::SdfValueTypeNames->Float4);
    node.CreateInput(pxr::TfToken(test.first), pxr::SdfValueTypeNames->Float4)
        .Set(pxr::GfVec4f(0.1f, 0.2f, 0.3f, 0.4f));
    node.CreateInput(pxr::TfToken(test.second), pxr::SdfValueTypeNames->Float4)
        .Set(pxr::GfVec4f(0.5f, 0.6f, 0.7f, 0.8f));
    if (test.split) {
      node.CreateInput(pxr::TfToken("center"), pxr::SdfValueTypeNames->Float).Set(0.375f);
    }
    ASSERT_TRUE(node.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                    .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  }

  pxr::UsdShadeShader convert = shader("ToColor", "ND_convert_vector4_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(pxr::UsdShadeShader(stage->GetPrimAtPath(
                                       pxr::SdfPath("/Looks/Vector4RampSplit/SplitTB")))
                                       .ConnectableAPI(),
                                   pxr::TfToken("out")));
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const auto node = std::find_if(source.nodes.begin(), source.nodes.end(), [](const materialx::Node &n) {
    return n.name == "SplitTB";
  });
  ASSERT_NE(node, source.nodes.end());
  EXPECT_EQ(node->nodedef, "ND_splittb_vector4");
  EXPECT_EQ(node->outputs.at("out"), materialx::Type::Vector4);
  EXPECT_EQ(node->links.at("texcoord").source_node, "UV");
  EXPECT_FLOAT_EQ(node->inputs.at("center"), 0.375f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_vector_ramp4_bilinear_mix)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/VectorRamp4"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    auto node = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/VectorRamp4").AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };

  pxr::UsdShadeShader uv = shader("UV", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
  uv.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.75f));
  pxr::UsdShadeShader ramp4 = shader(
      "Ramp4", "ND_ramp4_vector3", pxr::SdfValueTypeNames->Float3);
  ramp4.CreateInput(pxr::TfToken("valuetl"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
  ramp4.CreateInput(pxr::TfToken("valuetr"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.4f, 0.5f, 0.6f));
  ramp4.CreateInput(pxr::TfToken("valuebl"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.7f, 0.8f, 0.9f));
  ramp4.CreateInput(pxr::TfToken("valuebr"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(1.0f, 1.1f, 1.2f));
  ASSERT_TRUE(ramp4.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader normalmap = shader(
      "NormalMap", "ND_normalmap_float", pxr::SdfValueTypeNames->Float3);
  ASSERT_TRUE(normalmap.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(ramp4.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("geometry_normal"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(normalmap.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const auto parsed = std::find_if(
      source.nodes.begin(), source.nodes.end(), [](const materialx::Node &n) { return n.name == "Ramp4"; });
  ASSERT_NE(parsed, source.nodes.end());
  EXPECT_EQ(parsed->nodedef, "ND_ramp4_vector3");
  EXPECT_EQ(parsed->outputs.at("out"), materialx::Type::Vector3);
  EXPECT_EQ(parsed->vector3_inputs.at("valuebr"), make_float3(1.0f, 1.1f, 1.2f));
  EXPECT_EQ(parsed->links.at("texcoord").source_node, "UV");

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  EXPECT_TRUE(std::any_of(lowered.nodes.begin(), lowered.nodes.end(), [](ShaderNode *node) {
    return node->name == "Ramp4" && dynamic_cast<MixVectorNode *>(node) != nullptr;
  }));
}

TEST(materialx_usdshade_reader, reads_and_lowers_ramp4_literal_texcoord)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/LiteralRamp4"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/LiteralRamp4").AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };

  pxr::UsdShadeShader ramp4 = shader(
      "Ramp4", "ND_ramp4_color3", pxr::SdfValueTypeNames->Color3f);
  ramp4.CreateInput(pxr::TfToken("valuetl"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
  ramp4.CreateInput(pxr::TfToken("valuetr"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.4f, 0.5f, 0.6f));
  ramp4.CreateInput(pxr::TfToken("valuebl"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.7f, 0.8f, 0.9f));
  ramp4.CreateInput(pxr::TfToken("valuebr"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(1.0f, 1.1f, 1.2f));
  ramp4.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.75f));

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(ramp4.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const auto parsed = std::find_if(
      source.nodes.begin(), source.nodes.end(), [](const materialx::Node &node) {
        return node.name == "Ramp4";
      });
  ASSERT_NE(parsed, source.nodes.end());
  EXPECT_EQ(parsed->nodedef, "ND_ramp4_color3");
  EXPECT_EQ(parsed->vector2_inputs.at("texcoord"), make_float2(0.25f, 0.75f));
  EXPECT_FALSE(parsed->links.contains("texcoord"));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_top_to_bottom_color_ramp)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);

  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  pxr::UsdShadeShader uv = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/UV"));
  pxr::UsdShadeShader shift = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/UVShift"));
  pxr::UsdShadeShader shifted_uv = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/ShiftedUV"));
  pxr::UsdShadeShader ramp = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Ramp"));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_vector2")));
  uv.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set("UVMap");
  uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  shift.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector2")));
  shift.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.5f));
  shift.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  shifted_uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_add_vector2")));
  ASSERT_TRUE(shifted_uv.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(shifted_uv.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(shift.ConnectableAPI(), pxr::TfToken("out")));
  shifted_uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  ramp.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_ramptb_color3")));
  ramp.CreateInput(pxr::TfToken("valuet"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
  ramp.CreateInput(pxr::TfToken("valueb"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.7f, 0.8f, 0.9f));
  ASSERT_TRUE(ramp.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(shifted_uv.ConnectableAPI(), pxr::TfToken("out")));
  ramp.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(ramp.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_EQ(source.nodes.size(), 5);
  EXPECT_EQ(source.nodes[2].nodedef, "ND_add_vector2");
  EXPECT_EQ(source.nodes[3].nodedef, "ND_ramptb_color3");
  EXPECT_EQ(source.nodes[3].links.at("texcoord").source_node, "ShiftedUV");
  EXPECT_EQ(source.nodes[3].color3_inputs.at("valuet"), make_float3(0.1f, 0.2f, 0.3f));
  EXPECT_EQ(source.nodes[3].color3_inputs.at("valueb"), make_float3(0.7f, 0.8f, 0.9f));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  MixNode *mix = nullptr;
  SeparateXYZNode *coordinate = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    if (node->name == "Ramp") mix = dynamic_cast<MixNode *>(node);
    if (node->name == "Ramp.coordinate") coordinate = dynamic_cast<SeparateXYZNode *>(node);
  }
  ASSERT_NE(mix, nullptr);
  ASSERT_NE(coordinate, nullptr);
  EXPECT_EQ(mix->get_mix_type(), NODE_MIX_BLEND);
  EXPECT_NE(mix->input("Fac")->link, nullptr);
  EXPECT_EQ(mix->get_color1(), make_float3(0.1f, 0.2f, 0.3f));
  EXPECT_EQ(mix->get_color2(), make_float3(0.7f, 0.8f, 0.9f));
  ASSERT_NE(mix->input("Fac")->link, nullptr);
  EXPECT_EQ(mix->input("Fac")->link->parent->input("Value")->link, coordinate->output("Y"));
}

TEST(materialx_usdshade_reader, reads_and_lowers_top_to_bottom_scalar_ramp)
{
  const pxr::UsdStageRefPtr stage=pxr::UsdStage::CreateInMemory(); ASSERT_TRUE(stage); const pxr::UsdShadeMaterial material=pxr::UsdShadeMaterial::Define(stage,pxr::SdfPath("/Looks/TopBottomRamp"));
  auto surface=pxr::UsdShadeShader::Define(stage,pxr::SdfPath("/Looks/TopBottomRamp/OpenPBR")); auto uv=pxr::UsdShadeShader::Define(stage,pxr::SdfPath("/Looks/TopBottomRamp/UV")); auto ramp=pxr::UsdShadeShader::Define(stage,pxr::SdfPath("/Looks/TopBottomRamp/Ramp"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader"))); surface.CreateOutput(pxr::TfToken("out"),pxr::SdfValueTypeNames->Token); uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_vector2"))); uv.CreateInput(pxr::TfToken("geomprop"),pxr::SdfValueTypeNames->String).Set("st"); uv.CreateOutput(pxr::TfToken("out"),pxr::SdfValueTypeNames->Float2);
  ramp.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_ramptb_float"))); ramp.CreateInput(pxr::TfToken("valuet"),pxr::SdfValueTypeNames->Float).Set(0.2f); ramp.CreateInput(pxr::TfToken("valueb"),pxr::SdfValueTypeNames->Float).Set(0.8f); ASSERT_TRUE(ramp.CreateInput(pxr::TfToken("texcoord"),pxr::SdfValueTypeNames->Float2).ConnectToSource(uv.ConnectableAPI(),pxr::TfToken("out"))); ramp.CreateOutput(pxr::TfToken("out"),pxr::SdfValueTypeNames->Float); ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"),pxr::SdfValueTypeNames->Float).ConnectToSource(ramp.ConnectableAPI(),pxr::TfToken("out")));
  const pxr::TfToken context("mtlx",pxr::TfToken::Immortal); ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),pxr::TfToken("out"))); materialx::Graph source; string error; ASSERT_TRUE(materialx::read_usdshade_graph(material,&source,&error))<<error; ASSERT_EQ(source.nodes[1].nodedef,"ND_ramptb_float"); EXPECT_EQ(source.nodes[1].links.at("texcoord").source_node,"UV"); EXPECT_FLOAT_EQ(source.nodes[1].inputs.at("valuet"),0.2f); EXPECT_FLOAT_EQ(source.nodes[1].inputs.at("valueb"),0.8f);
  ShaderGraph lowered; ASSERT_TRUE(materialx::lower(source,&lowered)); SeparateXYZNode *coordinate=nullptr; ClampNode *clamp=nullptr; for(ShaderNode *node:lowered.nodes){ if(node->name=="Ramp.coordinate") coordinate=dynamic_cast<SeparateXYZNode *>(node); if(node->name=="Ramp.factor") clamp=dynamic_cast<ClampNode *>(node); } ASSERT_NE(coordinate,nullptr); ASSERT_NE(clamp,nullptr); EXPECT_EQ(coordinate->output("Y")->links.size(),1); EXPECT_EQ(clamp->get_clamp_type(),NODE_CLAMP_MINMAX);
}

TEST(materialx_usdshade_reader, reads_scalar_left_to_right_ramp_with_nested_vector2_link)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/ScalarRamp"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/ScalarRamp/OpenPBR"));
  pxr::UsdShadeShader uv = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/ScalarRamp/UV"));
  pxr::UsdShadeShader offset = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/ScalarRamp/Offset"));
  pxr::UsdShadeShader shifted = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/ScalarRamp/Shifted"));
  pxr::UsdShadeShader ramp = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/ScalarRamp/Ramp"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_vector2")));
  uv.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set("UVMap");
  uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  offset.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector2")));
  offset.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(0.25f, 0.5f));
  offset.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  shifted.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_add_vector2")));
  ASSERT_TRUE(shifted.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float2).ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(shifted.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float2).ConnectToSource(offset.ConnectableAPI(), pxr::TfToken("out")));
  shifted.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  ramp.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_ramplr_float")));
  ramp.CreateInput(pxr::TfToken("valuel"), pxr::SdfValueTypeNames->Float).Set(0.2f);
  ramp.CreateInput(pxr::TfToken("valuer"), pxr::SdfValueTypeNames->Float).Set(0.8f);
  ASSERT_TRUE(ramp.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2).ConnectToSource(shifted.ConnectableAPI(), pxr::TfToken("out")));
  ramp.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float).ConnectToSource(ramp.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_EQ(source.nodes.size(), 5);
  EXPECT_EQ(source.nodes[3].nodedef, "ND_ramplr_float");
  EXPECT_EQ(source.nodes[3].links.at("texcoord").source_node, "Shifted");
  EXPECT_FLOAT_EQ(source.nodes[3].inputs.at("valuel"), 0.2f);
  EXPECT_FLOAT_EQ(source.nodes[3].inputs.at("valuer"), 0.8f);
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  MathNode *sum = nullptr;
  MathNode *product = nullptr;
  SeparateXYZNode *coordinate = nullptr;
  ClampNode *clamp = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    sum = node->name == "Ramp" ? dynamic_cast<MathNode *>(node) : sum;
    product = node->name == "Ramp.product" ? dynamic_cast<MathNode *>(node) : product;
    coordinate = node->name == "Ramp.coordinate" ? dynamic_cast<SeparateXYZNode *>(node) : coordinate;
    clamp = node->name == "Ramp.factor" ? dynamic_cast<ClampNode *>(node) : clamp;
  }
  ASSERT_NE(sum, nullptr);
  ASSERT_NE(product, nullptr);
  ASSERT_NE(coordinate, nullptr);
  ASSERT_NE(clamp, nullptr);
  EXPECT_EQ(sum->get_math_type(), NODE_MATH_ADD);
  EXPECT_EQ(sum->input("Value2")->link, product->output("Value"));
  EXPECT_EQ(product->input("Value2")->link, clamp->output("Result"));
  EXPECT_EQ(clamp->input("Value")->link, coordinate->output("X"));
}

TEST(materialx_usdshade_reader, reads_and_lowers_lr_tb_ramps_with_literal_texcoords)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/LiteralRampTexcoord"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/LiteralRampTexcoord").AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };

  pxr::UsdShadeShader color_ramp = shader(
      "ColorRamp", "ND_ramptb_color3", pxr::SdfValueTypeNames->Color3f);
  color_ramp.CreateInput(pxr::TfToken("valuet"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
  color_ramp.CreateInput(pxr::TfToken("valueb"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.7f, 0.8f, 0.9f));
  color_ramp.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.75f));

  pxr::UsdShadeShader scalar_ramp = shader(
      "ScalarRamp", "ND_ramplr_float", pxr::SdfValueTypeNames->Float);
  scalar_ramp.CreateInput(pxr::TfToken("valuel"), pxr::SdfValueTypeNames->Float).Set(0.2f);
  scalar_ramp.CreateInput(pxr::TfToken("valuer"), pxr::SdfValueTypeNames->Float).Set(0.8f);
  scalar_ramp.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.75f));

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color_ramp.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(scalar_ramp.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;

  const auto find_node = [&](const char *name) {
    return std::find_if(source.nodes.begin(), source.nodes.end(), [&](const materialx::Node &node) {
      return node.name == name;
    });
  };
  const auto color = find_node("ColorRamp");
  ASSERT_NE(color, source.nodes.end());
  EXPECT_EQ(color->nodedef, "ND_ramptb_color3");
  EXPECT_EQ(color->vector2_inputs.at("texcoord"), make_float2(0.25f, 0.75f));
  EXPECT_FALSE(color->links.contains("texcoord"));
  const auto scalar = find_node("ScalarRamp");
  ASSERT_NE(scalar, source.nodes.end());
  EXPECT_EQ(scalar->nodedef, "ND_ramplr_float");
  EXPECT_EQ(scalar->vector2_inputs.at("texcoord"), make_float2(0.25f, 0.75f));
  EXPECT_FALSE(scalar->links.contains("texcoord"));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_remaining_lr_tb_ramps_with_literal_texcoords)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/RemainingLiteralRamps"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    auto node = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/RemainingLiteralRamps").AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };

  pxr::UsdShadeShader color_lr = shader("ColorLR", "ND_ramplr_color3", pxr::SdfValueTypeNames->Color3f);
  color_lr.CreateInput(pxr::TfToken("valuel"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
  color_lr.CreateInput(pxr::TfToken("valuer"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.7f, 0.8f, 0.9f));
  color_lr.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.75f));

  pxr::UsdShadeShader scalar_tb = shader("ScalarTB", "ND_ramptb_float", pxr::SdfValueTypeNames->Float);
  scalar_tb.CreateInput(pxr::TfToken("valuet"), pxr::SdfValueTypeNames->Float).Set(0.2f);
  scalar_tb.CreateInput(pxr::TfToken("valueb"), pxr::SdfValueTypeNames->Float).Set(0.8f);
  scalar_tb.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.75f));

  pxr::UsdShadeShader vector2_tb = shader("Vector2TB", "ND_ramptb_vector2", pxr::SdfValueTypeNames->Float2);
  vector2_tb.CreateInput(pxr::TfToken("valuet"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.1f, 0.2f));
  vector2_tb.CreateInput(pxr::TfToken("valueb"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.7f, 0.8f));
  vector2_tb.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.75f));

  pxr::UsdShadeShader vector3_lr = shader("Vector3LR", "ND_ramplr_vector3", pxr::SdfValueTypeNames->Float3);
  vector3_lr.CreateInput(pxr::TfToken("valuel"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
  vector3_lr.CreateInput(pxr::TfToken("valuer"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.7f, 0.8f, 0.9f));
  vector3_lr.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.75f));

  pxr::UsdShadeShader vector2_to_3 = shader(
      "Vector2To3", "ND_convert_vector2_vector3", pxr::SdfValueTypeNames->Float3);
  ASSERT_TRUE(vector2_to_3.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(vector2_tb.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader add = shader("AddVectors", "ND_add_vector3", pxr::SdfValueTypeNames->Float3);
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(vector3_lr.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(vector2_to_3.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader vectors_to_color = shader(
      "VectorsToColor", "ND_convert_vector3_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(vectors_to_color.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(add.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color_lr.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(vectors_to_color.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(scalar_tb.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const auto find_node = [&](const char *name) {
    return std::find_if(source.nodes.begin(), source.nodes.end(), [&](const materialx::Node &node) {
      return node.name == name;
    });
  };
  for (const char *name : {"ColorLR", "ScalarTB", "Vector2TB", "Vector3LR"}) {
    const auto node = find_node(name);
    ASSERT_NE(node, source.nodes.end()) << name;
    EXPECT_EQ(node->vector2_inputs.at("texcoord"), make_float2(0.25f, 0.75f)) << name;
    EXPECT_FALSE(node->links.contains("texcoord")) << name;
  }

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_literal_ramp_color4)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/LiteralRamp"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/LiteralRamp/OpenPBR"));
  pxr::UsdShadeShader ramp = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/LiteralRamp/Ramp"));
  pxr::UsdShadeShader alpha = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/LiteralRamp/Alpha"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ramp.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_ramp")));
  ramp.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(0.25f, 0.75f));
  ramp.CreateInput(pxr::TfToken("type"), pxr::SdfValueTypeNames->Int).Set(0);
  ramp.CreateInput(pxr::TfToken("interpolation"), pxr::SdfValueTypeNames->Int).Set(0);
  ramp.CreateInput(pxr::TfToken("num_intervals"), pxr::SdfValueTypeNames->Int).Set(3);
  for (int index = 1; index <= 10; index++) {
    ramp.CreateInput(pxr::TfToken("interval" + std::to_string(index)), pxr::SdfValueTypeNames->Float)
        .Set(index <= 3 ? float(index - 1) * 0.5f : 1.0f);
    ramp.CreateInput(pxr::TfToken("color" + std::to_string(index)), pxr::SdfValueTypeNames->Color4f)
        .Set(pxr::GfVec4f(1.0f, 1.0f, 1.0f, 1.0f));
  }
  ramp.GetInput(pxr::TfToken("color1")).Set(pxr::GfVec4f(0.0f, 0.0f, 0.0f, 0.2f));
  ramp.GetInput(pxr::TfToken("color2")).Set(pxr::GfVec4f(1.0f, 0.0f, 0.0f, 0.6f));
  ramp.GetInput(pxr::TfToken("color3")).Set(pxr::GfVec4f(0.0f, 0.0f, 1.0f, 1.0f));
  ramp.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
  alpha.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_color4")));
  alpha.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
  ASSERT_TRUE(alpha.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(ramp.ConnectableAPI(), pxr::TfToken("out")));
  alpha.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(alpha.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
    return node.name == "Ramp";
  });
  ASSERT_NE(found, graph.nodes.end());
  EXPECT_EQ(found->nodedef, "ND_ramp");
  EXPECT_EQ(found->outputs.at("out"), materialx::Type::Color4);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  ValueNode *alpha_value = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    alpha_value = node->name == "Ramp.Alpha" ? dynamic_cast<ValueNode *>(node) : alpha_value;
  }
  ASSERT_NE(alpha_value, nullptr);
  EXPECT_FLOAT_EQ(alpha_value->get_value(), 0.4f);
}

TEST(materialx_usdshade_reader, reads_and_lowers_color4_lr_tb_ramps)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Color4Ramps"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader uv = shader("UV", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
  uv.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.75f));
  pxr::UsdShadeShader previous;
  pxr::UsdShadeShader left_right;
  for (const char *id : {"ND_ramplr_color4", "ND_ramptb_color4"}) {
    pxr::UsdShadeShader ramp = shader(id, id, pxr::SdfValueTypeNames->Color4f);
    ASSERT_TRUE(ramp.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                    .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
    if (string(id) == "ND_ramplr_color4") {
      ramp.CreateInput(pxr::TfToken("valuel"), pxr::SdfValueTypeNames->Color4f)
          .Set(pxr::GfVec4f(0.1f, 0.2f, 0.3f, 0.4f));
      ramp.CreateInput(pxr::TfToken("valuer"), pxr::SdfValueTypeNames->Color4f)
          .Set(pxr::GfVec4f(0.5f, 0.6f, 0.7f, 0.8f));
    }
    else {
      ramp.CreateInput(pxr::TfToken("valuet"), pxr::SdfValueTypeNames->Color4f)
          .Set(pxr::GfVec4f(0.1f, 0.2f, 0.3f, 0.45f));
      ramp.CreateInput(pxr::TfToken("valueb"), pxr::SdfValueTypeNames->Color4f)
          .Set(pxr::GfVec4f(0.5f, 0.6f, 0.7f, 0.85f));
    }
    if (string(id) == "ND_ramplr_color4") {
      left_right = ramp;
    }
    previous = ramp;
  }
  pxr::UsdShadeShader alpha = shader("Alpha", "ND_extract_color4", pxr::SdfValueTypeNames->Float);
  alpha.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
  ASSERT_TRUE(alpha.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(left_right.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader convert = shader(
      "RGB", "ND_convert_color4_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(previous.ConnectableAPI(), pxr::TfToken("out")));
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
  EXPECT_NE(
      std::find_if(graph.nodes.begin(),
                   graph.nodes.end(),
                   [](const materialx::Node &node) { return node.nodedef == "ND_ramplr_color4"; }),
      graph.nodes.end());
  EXPECT_NE(
      std::find_if(graph.nodes.begin(),
                   graph.nodes.end(),
                   [](const materialx::Node &node) { return node.nodedef == "ND_ramptb_color4"; }),
      graph.nodes.end());

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  bool found_alpha = false;
  for (ShaderNode *node : lowered.nodes) {
    found_alpha |= node->name == "ND_ramptb_color4.Alpha" && dynamic_cast<MathNode *>(node);
  }
  EXPECT_TRUE(found_alpha);
}

TEST(materialx_usdshade_reader, reads_and_lowers_literal_ramp_gradient)
{
  /* Real MaterialX 1.39 stdlib sources:
   * libraries/stdlib/stdlib_defs.mtlx declares ND_ramp_gradient as ND_ramp's
   * Color4 helper. The native reader admits literal controls and graph.cpp
   * folds the exact stdlib_ng.mtlx interval/interpolation result. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/RampGradient"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };

  pxr::UsdShadeShader gradient = shader("Gradient", "ND_ramp_gradient", pxr::SdfValueTypeNames->Color4f);
  gradient.CreateInput(pxr::TfToken("x"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  gradient.CreateInput(pxr::TfToken("interval1"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  gradient.CreateInput(pxr::TfToken("interval2"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  gradient.CreateInput(pxr::TfToken("color1"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.0f, 0.1f, 0.2f, 0.5f));
  gradient.CreateInput(pxr::TfToken("color2"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(1.0f, 0.9f, 0.8f, 1.0f));
  gradient.CreateInput(pxr::TfToken("interpolation"), pxr::SdfValueTypeNames->Int).Set(1);
  gradient.CreateInput(pxr::TfToken("prev_color"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.25f, 0.25f, 0.25f, 0.25f));
  gradient.CreateInput(pxr::TfToken("interval_num"), pxr::SdfValueTypeNames->Int).Set(1);
  gradient.CreateInput(pxr::TfToken("num_intervals"), pxr::SdfValueTypeNames->Int).Set(2);

  pxr::UsdShadeShader alpha = shader("Alpha", "ND_extract_color4", pxr::SdfValueTypeNames->Float);
  alpha.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
  ASSERT_TRUE(alpha.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(gradient.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader convert = shader(
      "RGB", "ND_convert_color4_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(gradient.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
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
  const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
    return node.nodedef == "ND_ramp_gradient";
  });
  ASSERT_NE(found, graph.nodes.end());
  EXPECT_FLOAT_EQ(found->inputs.at("x"), 0.5f);
  EXPECT_EQ(found->int_inputs.at("interpolation"), 1);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  ValueNode *alpha_value = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    alpha_value = node->name == "Gradient.Alpha" ? dynamic_cast<ValueNode *>(node) : alpha_value;
  }
  ASSERT_NE(alpha_value, nullptr);
  EXPECT_FLOAT_EQ(alpha_value->get_value(), 0.75f);
}

TEST(materialx_usdshade_reader, reads_color4_ramps_with_installed_zero_color_defaults)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/DefaultColor4Ramp"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader uv = shader("UV", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
  uv.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.75f));
  pxr::UsdShadeShader ramp = shader("Ramp", "ND_ramplr_color4", pxr::SdfValueTypeNames->Color4f);
  ASSERT_TRUE(ramp.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader convert = shader(
      "RGB", "ND_convert_color4_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(ramp.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  auto ramp_node = std::find_if(
      graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
        return node.nodedef == "ND_ramplr_color4";
      });
  ASSERT_NE(ramp_node, graph.nodes.end());
  EXPECT_EQ(ramp_node->float4_inputs.at("valuel"), make_float4(0.0f));
  EXPECT_EQ(ramp_node->float4_inputs.at("valuer"), make_float4(0.0f));
}

TEST(materialx_usdshade_reader, rejects_color4_ramp_bad_shape_and_linked_values_without_mutation)
{
  const auto expect_rejected = [](const int rejection) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/BadColor4Ramp" + std::to_string(rejection)));
    const auto shader = [&](const char *name) {
      return pxr::UsdShadeShader::Define(stage,
                                         material.GetPath().AppendChild(pxr::TfToken(name)));
    };
    pxr::UsdShadeShader surface = shader("OpenPBR");
    pxr::UsdShadeShader uv = shader("UV");
    pxr::UsdShadeShader ramp = shader("Ramp");
    pxr::UsdShadeShader convert = shader("RGB");
    pxr::UsdShadeShader linked = shader("LinkedValue");
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector2")));
    uv.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.25f, 0.75f));
    uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
    ramp.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_ramplr_color4")));
    ASSERT_TRUE(ramp.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                    .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
    if (rejection == 0) {
      ramp.CreateInput(pxr::TfToken("unexpected"), pxr::SdfValueTypeNames->Float).Set(1.0f);
    }
    else if (rejection == 1) {
      ramp.CreateOutput(pxr::TfToken("extra"), pxr::SdfValueTypeNames->Color4f);
    }
    else {
      linked.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color3")));
      linked.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
          .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
      linked.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
      ASSERT_TRUE(ramp.CreateInput(pxr::TfToken("valuel"), pxr::SdfValueTypeNames->Color4f)
                      .ConnectToSource(linked.ConnectableAPI(), pxr::TfToken("out")));
    }
    ramp.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
    convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_color4_color3")));
    convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
    ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                    .ConnectToSource(ramp.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                    .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
    const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                      pxr::TfToken("out")));

    materialx::Graph graph;
    graph.nodes.push_back({"sentinel", "unsupported"});
    string error;
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
    EXPECT_NE(error.find("ND_ramplr_color4"), string::npos) << error;
    ASSERT_EQ(graph.nodes.size(), 1);
    EXPECT_EQ(graph.nodes[0].name, "sentinel");
  };

  expect_rejected(0);
  expect_rejected(1);
  expect_rejected(2);
}

TEST(materialx_usdshade_reader, reads_color4_ramps_with_defaults_uv0_and_connectable_endpoints)
{
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Color4RampDefaults"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader surface = shader("OpenPBR");
  pxr::UsdShadeShader ramp = shader("Ramp");
  pxr::UsdShadeShader convert = shader("RGB");
  pxr::UsdShadeShader alpha = shader("Alpha");
  pxr::UsdShadeShader uv = shader("UV0");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ramp.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_ramplr_color4")));
  ramp.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
  uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_vector2")));
  uv.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set("UV0");
  uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  ASSERT_TRUE(ramp.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_color4_color3")));
  convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(ramp.ConnectableAPI(), pxr::TfToken("out")));
  alpha.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_color4")));
  alpha.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
  alpha.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(alpha.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(ramp.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(
      surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
          .ConnectToSource(alpha.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const auto ramp_node = std::find_if(
      source.nodes.begin(), source.nodes.end(), [](const materialx::Node &node) {
        return node.name == "Ramp";
      });
  ASSERT_NE(ramp_node, source.nodes.end());
  EXPECT_EQ(ramp_node->float4_inputs.at("valuel"), zero_float4());
  EXPECT_EQ(ramp_node->float4_inputs.at("valuer"), zero_float4());
  ASSERT_EQ(ramp_node->links.at("texcoord").source_node, "UV0");

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  UVMapNode *uv_map = nullptr;
  MixNode *mix = nullptr;
  MathNode *alpha_delta = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    uv_map = node->name == "UV0" ? dynamic_cast<UVMapNode *>(node) : uv_map;
    mix = node->name == "Ramp" ? dynamic_cast<MixNode *>(node) : mix;
    alpha_delta = node->name == "Ramp.Alpha.delta" ? dynamic_cast<MathNode *>(node) : alpha_delta;
  }
  ASSERT_NE(uv_map, nullptr);
  ASSERT_NE(mix, nullptr);
  ASSERT_NE(alpha_delta, nullptr);
  EXPECT_EQ(uv_map->get_attribute(), ustring("UV0"));
  EXPECT_EQ(mix->get_color1(), zero_float3());
  EXPECT_EQ(mix->get_color2(), zero_float3());
  EXPECT_FLOAT_EQ(alpha_delta->get_value1(), 0.0f);
  EXPECT_FLOAT_EQ(alpha_delta->get_value2(), 0.0f);
}

TEST(materialx_usdshade_reader, accepts_color4_ramp_inputs_from_generic_producers)
{
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Color4RampGeneric"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader surface = shader("OpenPBR");
  pxr::UsdShadeShader left = shader("Left");
  pxr::UsdShadeShader right = shader("Right");
  pxr::UsdShadeShader ramp = shader("Ramp");
  pxr::UsdShadeShader alpha = shader("Alpha");
  pxr::UsdShadeShader uv = shader("UV");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  left.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_add_color4")));
  left.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Color4f).Set(pxr::GfVec4f(0.1f));
  left.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Color4f).Set(pxr::GfVec4f(0.2f));
  left.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
  right.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_multiply_color4")));
  right.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.3f, 0.4f, 0.5f, 0.6f));
  right.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Color4f).Set(pxr::GfVec4f(0.5f));
  right.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
  ramp.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_ramplr_color4")));
  ASSERT_TRUE(ramp.CreateInput(pxr::TfToken("valuel"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(left.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(ramp.CreateInput(pxr::TfToken("valuer"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(right.ConnectableAPI(), pxr::TfToken("out")));
  ramp.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
  uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector2")));
  uv.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.75f));
  uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  ASSERT_TRUE(ramp.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  alpha.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_color4")));
  alpha.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
  alpha.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(alpha.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(ramp.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(
      surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
          .ConnectToSource(alpha.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const auto ramp_node = std::find_if(
      source.nodes.begin(), source.nodes.end(), [](const materialx::Node &node) {
        return node.name == "Ramp";
      });
  ASSERT_NE(ramp_node, source.nodes.end());
  EXPECT_EQ(ramp_node->links.at("valuel").source_node, "Left");
  EXPECT_EQ(ramp_node->links.at("valuer").source_node, "Right");
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  MathNode *left_alpha = nullptr;
  MathNode *right_alpha = nullptr;
  MathNode *alpha_delta = nullptr;
  MathNode *alpha_sum = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    left_alpha = node->name == "Left.Alpha" ? dynamic_cast<MathNode *>(node) : left_alpha;
    right_alpha = node->name == "Right.Alpha" ? dynamic_cast<MathNode *>(node) : right_alpha;
    alpha_delta = node->name == "Ramp.Alpha.delta" ? dynamic_cast<MathNode *>(node) : alpha_delta;
    alpha_sum = node->name == "Ramp.Alpha" ? dynamic_cast<MathNode *>(node) : alpha_sum;
  }
  ASSERT_NE(left_alpha, nullptr);
  ASSERT_NE(right_alpha, nullptr);
  ASSERT_NE(alpha_delta, nullptr);
  ASSERT_NE(alpha_sum, nullptr);
  EXPECT_EQ(alpha_delta->input("Value1")->link, right_alpha->output("Value"));
  EXPECT_EQ(alpha_delta->input("Value2")->link, left_alpha->output("Value"));
  EXPECT_EQ(alpha_sum->input("Value1")->link, left_alpha->output("Value"));
}

TEST(materialx_usdshade_reader, rejects_invalid_color4_ramp_inputs_without_mutation)
{
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/BadColor4Ramp"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };
  pxr::UsdShadeShader surface = shader("OpenPBR");
  pxr::UsdShadeShader ramp = shader("Ramp");
  pxr::UsdShadeShader alpha = shader("Alpha");
  pxr::UsdShadeShader uv = shader("UV");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ramp.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_ramplr_color4")));
  ramp.CreateInput(pxr::TfToken("valuel"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(std::numeric_limits<float>::infinity(), 0.0f, 0.0f, 0.0f));
  ramp.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
  uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector2")));
  uv.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.75f));
  uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  ASSERT_TRUE(ramp.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  alpha.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_color4")));
  alpha.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
  alpha.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(alpha.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(ramp.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(
      surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
          .ConnectToSource(alpha.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  graph.nodes.push_back({"sentinel", "unsupported"});
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("valuel"), string::npos) << error;
  ASSERT_EQ(graph.nodes.size(), 1);
  EXPECT_EQ(graph.nodes[0].name, "sentinel");
}

/* ND_ramp reads a connected texcoord as a link, and folds the
 * OVRTX public-export literal carriers (static ND_combine4_color4,
 * ND_constant_float, ND_constant_integer) back to their exact literals. */
TEST(materialx_usdshade_reader, ramp_connected_texcoord_and_static_literal_carriers)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/Ramp"));
  const auto shader = [&](const char *name, const char *id) {
    auto result = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    return result;
  };
  auto uv = shader("UV", "ND_texcoord_vector2");
  uv.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
  uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  auto ramp = shader("Ramp", "ND_ramp");
  ASSERT_TRUE(ramp.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  auto count = shader("Count", "ND_constant_integer");
  count.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Int).Set(3);
  count.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Int);
  ramp.CreateInput(pxr::TfToken("type"), pxr::SdfValueTypeNames->Int).Set(1);
  ramp.CreateInput(pxr::TfToken("interpolation"), pxr::SdfValueTypeNames->Int).Set(0);
  ASSERT_TRUE(ramp.CreateInput(pxr::TfToken("num_intervals"), pxr::SdfValueTypeNames->Int)
                  .ConnectToSource(count.ConnectableAPI(), pxr::TfToken("out")));
  for (int index = 1; index <= 10; index++) {
    const string n = std::to_string(index);
    const float interval = index <= 3 ? float(index - 1) * 0.5f : 1.0f;
    auto interval_input = ramp.CreateInput(pxr::TfToken("interval" + n), pxr::SdfValueTypeNames->Float);
    auto color_input = ramp.CreateInput(pxr::TfToken("color" + n), pxr::SdfValueTypeNames->Color4f);
    if (index == 2) {
      auto constant = shader("Interval2", "ND_constant_float");
      constant.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(interval);
      constant.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
      ASSERT_TRUE(interval_input.ConnectToSource(constant.ConnectableAPI(), pxr::TfToken("out")));
      auto combine = shader("Color2", "ND_combine4_color4");
      const float components[] = {0.25f, 0.5f, 0.75f, 0.125f};
      for (int c = 0; c < 4; c++) {
        combine.CreateInput(pxr::TfToken("in" + std::to_string(c + 1)), pxr::SdfValueTypeNames->Float)
            .Set(components[c]);
      }
      combine.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
      ASSERT_TRUE(color_input.ConnectToSource(combine.ConnectableAPI(), pxr::TfToken("out")));
    }
    else {
      interval_input.Set(interval);
      color_input.Set(pxr::GfVec4f(1.0f, 1.0f, 1.0f, 1.0f));
    }
  }
  ramp.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
  auto convert = shader("Convert", "ND_convert_color4_color3");
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(ramp.ConnectableAPI(), pxr::TfToken("out")));
  convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  auto surface = shader("OpenPBR", "ND_open_pbr_surface_surfaceshader");
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));
  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto read = std::find_if(graph.nodes.begin(), graph.nodes.end(),
                                 [](const auto &node) { return node.nodedef == "ND_ramp"; });
  ASSERT_NE(read, graph.nodes.end());
  ASSERT_TRUE(read->links.contains("texcoord"));
  EXPECT_FALSE(read->vector2_inputs.contains("texcoord"));
  EXPECT_EQ(read->int_inputs.at("num_intervals"), 3);
  EXPECT_EQ(read->inputs.at("interval2"), 0.5f);
  EXPECT_EQ(read->float4_inputs.at("color2"), make_float4(0.25f, 0.5f, 0.75f, 0.125f));
  ShaderGraph lowered;
  EXPECT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
}

/* OVRTX exports nest the static ramp color carrier as
 * ND_constant_color4(value -> ND_combine4_color4(literals)); the reader folds
 * that chain back to the literal color, and a reversed-interval ramp with a
 * literal texcoord is admitted (NG_ramp is defined for any interval order). */
TEST(materialx_usdshade_reader, ramp_folds_nested_constant_color4_carriers_and_reversed_intervals)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/NestedRamp"));
  const auto shader = [&](const string &name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };
  pxr::UsdShadeShader ramp = shader("Ramp");
  ramp.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_ramp")));
  ramp.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.7f, 0.75f));
  ramp.CreateInput(pxr::TfToken("type"), pxr::SdfValueTypeNames->Int).Set(0);
  ramp.CreateInput(pxr::TfToken("interpolation"), pxr::SdfValueTypeNames->Int).Set(0);
  ramp.CreateInput(pxr::TfToken("num_intervals"), pxr::SdfValueTypeNames->Int).Set(3);
  const float intervals[10] = {0.5f, 0.25f, 0.75f, 1, 1, 1, 1, 1, 1, 1};
  for (int index = 1; index <= 10; index++) {
    ramp.CreateInput(pxr::TfToken("interval" + std::to_string(index)), pxr::SdfValueTypeNames->Float)
        .Set(intervals[index - 1]);
    const string suffix = std::to_string(index);
    pxr::UsdShadeShader combine = shader("Combine" + suffix);
    combine.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_combine4_color4")));
    const float red = index == 2 ? 1.0f : 0.0f;
    const float green = index == 3 ? 1.0f : 0.0f;
    combine.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).Set(red);
    combine.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(green);
    combine.CreateInput(pxr::TfToken("in3"), pxr::SdfValueTypeNames->Float).Set(0.0f);
    combine.CreateInput(pxr::TfToken("in4"), pxr::SdfValueTypeNames->Float).Set(1.0f);
    combine.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
    pxr::UsdShadeShader carrier = shader("Carrier" + suffix);
    carrier.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color4")));
    ASSERT_TRUE(carrier.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color4f)
                    .ConnectToSource(combine.ConnectableAPI(), pxr::TfToken("out")));
    carrier.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
    ASSERT_TRUE(ramp.CreateInput(pxr::TfToken("color" + suffix), pxr::SdfValueTypeNames->Color4f)
                    .ConnectToSource(carrier.ConnectableAPI(), pxr::TfToken("out")));
  }
  ramp.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
  pxr::UsdShadeShader convert = shader("Convert");
  convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_color4_color3")));
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(ramp.ConnectableAPI(), pxr::TfToken("out")));
  convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  pxr::UsdShadeShader surface = shader("OpenPBR");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));
  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(),
                                  [](const materialx::Node &node) { return node.nodedef == "ND_ramp"; });
  ASSERT_NE(found, graph.nodes.end());
  EXPECT_TRUE(found->links.empty());
  EXPECT_FLOAT_EQ(found->float4_inputs.at("color2").x, 1.0f);
  EXPECT_FLOAT_EQ(found->float4_inputs.at("color3").y, 1.0f);
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
  CombineColorNode *color = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    color = node->name == found->name ? dynamic_cast<CombineColorNode *>(node) : color;
  }
  ASSERT_NE(color, nullptr);
  const float t = (0.7f - 0.25f) / (0.75f - 0.25f);
  EXPECT_FLOAT_EQ(color->get_r(), 1.0f - t);
  EXPECT_FLOAT_EQ(color->get_g(), t);
}

/* ND_ramp_gradient folds static ND_constant_* carriers on every control
 * and reads a runtime x as a link. */
TEST(materialx_usdshade_reader, ramp_gradient_constant_carriers_and_linked_x)
{
  for (const bool runtime_x : {false, true}) {
    SCOPED_TRACE(runtime_x);
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/RampGradient"));
    const auto shader = [&](const string &name, const char *id) {
      pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
          stage, material.GetPath().AppendChild(pxr::TfToken(name)));
      result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      return result;
    };
    pxr::UsdShadeShader gradient = shader("Gradient", "ND_ramp_gradient");
    gradient.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
    const auto constant = [&](const char *input, const char *id,
                              const pxr::SdfValueTypeName &type, const pxr::VtValue &value) {
      pxr::UsdShadeShader carrier = shader(string("k_") + input, id);
      carrier.CreateInput(pxr::TfToken("value"), type).Set(value);
      carrier.CreateOutput(pxr::TfToken("out"), type);
      ASSERT_TRUE(gradient.CreateInput(pxr::TfToken(input), type)
                      .ConnectToSource(carrier.ConnectableAPI(), pxr::TfToken("out")));
    };
    if (runtime_x) {
      pxr::UsdShadeShader primvar = shader("prim_x", "ND_geompropvalue_float");
      primvar.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String)
          .Set(std::string("ramp_x"));
      primvar.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
      ASSERT_TRUE(gradient.CreateInput(pxr::TfToken("x"), pxr::SdfValueTypeNames->Float)
                      .ConnectToSource(primvar.ConnectableAPI(), pxr::TfToken("out")));
    }
    else {
      constant("x", "ND_constant_float", pxr::SdfValueTypeNames->Float, pxr::VtValue(0.62f));
    }
    constant("interval1", "ND_constant_float", pxr::SdfValueTypeNames->Float, pxr::VtValue(0.25f));
    constant("interval2", "ND_constant_float", pxr::SdfValueTypeNames->Float, pxr::VtValue(0.85f));
    constant("color1", "ND_constant_color4", pxr::SdfValueTypeNames->Color4f,
             pxr::VtValue(pxr::GfVec4f(0.1f, 0.2f, 0.3f, 1.0f)));
    constant("color2", "ND_constant_color4", pxr::SdfValueTypeNames->Color4f,
             pxr::VtValue(pxr::GfVec4f(0.9f, 0.6f, 0.3f, 0.5f)));
    constant("prev_color", "ND_constant_color4", pxr::SdfValueTypeNames->Color4f,
             pxr::VtValue(pxr::GfVec4f(0.5f, 0.5f, 0.5f, 1.0f)));
    constant("interpolation", "ND_constant_integer", pxr::SdfValueTypeNames->Int, pxr::VtValue(1));
    constant("interval_num", "ND_constant_integer", pxr::SdfValueTypeNames->Int, pxr::VtValue(1));
    constant("num_intervals", "ND_constant_integer", pxr::SdfValueTypeNames->Int, pxr::VtValue(2));
    pxr::UsdShadeShader convert = shader("RGB", "ND_convert_color4_color3");
    ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                    .ConnectToSource(gradient.ConnectableAPI(), pxr::TfToken("out")));
    convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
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
    const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(),
                                    [](const materialx::Node &node) {
                                      return node.nodedef == "ND_ramp_gradient";
                                    });
    ASSERT_NE(found, graph.nodes.end());
    EXPECT_EQ(found->links.contains("x"), runtime_x);
    EXPECT_EQ(found->inputs.contains("x"), !runtime_x);
    if (!runtime_x) {
      EXPECT_FLOAT_EQ(found->inputs.at("x"), 0.62f);
    }
    EXPECT_FLOAT_EQ(found->inputs.at("interval2"), 0.85f);
    EXPECT_EQ(found->int_inputs.at("interpolation"), 1);
    EXPECT_EQ(found->float4_inputs.at("color2"), make_float4(0.9f, 0.6f, 0.3f, 0.5f));
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
  }
}

/* The Boolean and Integer reader chains dispatch every registered NodeDef;
 * they never carried a ramp branch and failed closed at their trailing
 * unsupported-node tails before registration. The family dispatcher's
 * Boolean/Integer mismatch arms must reproduce exactly those tails. The
 * chains are reachable for these producers only through type-inconsistent
 * USD (an authored Bool/Int output on a ramp prim). */
TEST(materialx_usdshade_reader, ramp_boolean_and_integer_chain_requests_fail_closed)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const auto ramp = [&](const char *name, const pxr::SdfValueTypeName &out_type) {
    pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/RampGate").AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_ramplr_float")));
    node.CreateOutput(pxr::TfToken("out"), out_type);
    return node;
  };
  const pxr::UsdShadeShader ramp_bool = ramp("RampBool", pxr::SdfValueTypeNames->Bool);
  const pxr::UsdShadeShader ramp_int = ramp("RampInt", pxr::SdfValueTypeNames->Int);
  pxr::UsdShadeShader consumer = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/RampGate/Consumer"));
  pxr::UsdShadeInput flag = consumer.CreateInput(pxr::TfToken("flag"),
                                                 pxr::SdfValueTypeNames->Bool);
  ASSERT_TRUE(flag.ConnectToSource(ramp_bool.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeInput count = consumer.CreateInput(pxr::TfToken("count"),
                                                  pxr::SdfValueTypeNames->Int);
  ASSERT_TRUE(count.ConnectToSource(ramp_int.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  materialx::Link link;
  std::unordered_set<string> active;
  std::unordered_map<string, string> emitted;
  string error;
  EXPECT_FALSE(
      materialx::core_read_boolean_output(flag, &graph, &link, &active, &emitted, 0, &error));
  EXPECT_EQ(error,
            "MaterialX Boolean node 'ND_ramplr_float' is not a supported native Boolean lowerer "
            "(ND_constant_boolean and integer-to-boolean convert are implemented)");
  EXPECT_TRUE(graph.nodes.empty());
  error.clear();
  active.clear();
  emitted.clear();
  EXPECT_FALSE(
      materialx::core_read_integer_output(count, &graph, &link, &active, &emitted, 0, &error));
  EXPECT_EQ(error,
            "MaterialX Integer node 'ND_ramplr_float' is not a supported native Integer lowerer "
            "(ND_constant_integer, literal integer math, and bool/int converts are implemented)");
  EXPECT_TRUE(graph.nodes.empty());
}
CCL_NAMESPACE_END
