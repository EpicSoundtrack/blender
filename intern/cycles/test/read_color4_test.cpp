/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "testing/testing.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/value.h>
#include <pxr/usd/sdf/layer.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/sdf/types.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdShade/material.h>
#include <pxr/usd/usdShade/shader.h>

#include "materialx/graph.h"
#include "materialx/usdshade_reader.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "scene/shader_nodes_materialx.h"
#include "util/math.h"

#include "materialx_separate4_color4_canonical_fixtures.h"

CCL_NAMESPACE_BEGIN

/* Shared reader-test scaffolding copied file-locally from
 * materialx_usdshade_reader_test.cpp (the original stays there for the
 * remaining image consumers), the same copy the other reader family test
 * files carry. */
namespace {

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

TEST(materialx_usdshade_reader, reads_separate4_color4_literal_operand)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/SeparateColor4Literal"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader separate = shader("Separate");
  separate.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_separate4_color4")));
  separate.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.125f, 0.25f, 0.5f, 0.75f));
  for (const char *name : {"outr", "outg", "outb", "outa"}) {
    separate.CreateOutput(pxr::TfToken(name), pxr::SdfValueTypeNames->Float);
  }

  pxr::UsdShadeShader surface = shader("Surface");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(separate.ConnectableAPI(), pxr::TfToken("outa")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto read_separate = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
    return node.name == "Separate";
  });
  ASSERT_NE(read_separate, graph.nodes.end());
  EXPECT_EQ(read_separate->float4_inputs.at("in"), make_float4(0.125f, 0.25f, 0.5f, 0.75f));
  EXPECT_TRUE(read_separate->links.empty());

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_exact_color4_component_arithmetic)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Color4ComponentArithmetic"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };
  pxr::UsdShadeShader surface = shader("OpenPBR");
  pxr::UsdShadeShader uv = shader("UV");
  pxr::UsdShadeShader image = shader("Image");
  pxr::UsdShadeShader right = shader("Right");
  pxr::UsdShadeShader convert = shader("RGB");
  pxr::UsdShadeShader alpha = shader("Alpha");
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
  right.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_safepower_color4")));
  right.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.5f, 0.75f, 1.25f, 1.5f));
  right.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(2.0f, 3.0f, 4.0f, 5.0f));
  right.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);

  struct Case {
    const char *nodedef;
    bool linked_second;
  };
  const std::array<Case, 8> cases = {{{"ND_add_color4", true},
                                      {"ND_subtract_color4", true},
                                      {"ND_multiply_color4", true},
                                      {"ND_divide_color4", true},
                                      {"ND_min_color4", true},
                                      {"ND_max_color4", true},
                                      {"ND_modulo_color4", true},
                                      {"ND_power_color4", false}}};
  pxr::UsdShadeShader previous = image;
  for (const Case &test : cases) {
    pxr::UsdShadeShader math = shader(test.nodedef);
    math.CreateIdAttr(pxr::VtValue(pxr::TfToken(test.nodedef)));
    math.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
    ASSERT_TRUE(math.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Color4f)
                    .ConnectToSource(previous.ConnectableAPI(), pxr::TfToken("out")));
    if (test.linked_second) {
      ASSERT_TRUE(math.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Color4f)
                      .ConnectToSource(right.ConnectableAPI(), pxr::TfToken("out")));
    }
    else {
      math.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Color4f)
          .Set(pxr::GfVec4f(2.0f, 3.0f, 4.0f, 2.0f));
    }
    previous = math;
  }
  convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_color4_color3")));
  convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(previous.ConnectableAPI(), pxr::TfToken("out")));
  alpha.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_color4")));
  alpha.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
  alpha.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(alpha.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(previous.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"),
                                  pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(alpha.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  for (const Case &test : cases) {
    const auto found = std::find_if(
        graph.nodes.begin(), graph.nodes.end(), [&](const materialx::Node &node) {
          return node.nodedef == test.nodedef;
        });
    ASSERT_NE(found, graph.nodes.end()) << test.nodedef;
    EXPECT_EQ(found->outputs.at("out"), materialx::Type::Color4) << test.nodedef;
    EXPECT_EQ(found->links.at("in1").type, materialx::Type::Color4) << test.nodedef;
    if (test.linked_second) {
      EXPECT_EQ(found->links.at("in2").type, materialx::Type::Color4) << test.nodedef;
    }
    else {
      EXPECT_FLOAT_EQ(found->float4_inputs.at("in2").w, 2.0f) << test.nodedef;
    }
  }
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  MathNode *alpha_add = nullptr;
  MathNode *alpha_power = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    if (node->name == "ND_add_color4.Alpha") {
      alpha_add = dynamic_cast<MathNode *>(node);
    }
    else if (node->name == "ND_power_color4.Alpha") {
      alpha_power = dynamic_cast<MathNode *>(node);
    }
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(alpha_add, nullptr);
  ASSERT_NE(alpha_power, nullptr);
  ASSERT_NE(principled, nullptr);
  EXPECT_NE(alpha_add->input("Value2")->link, nullptr);
  EXPECT_EQ(alpha_power->get_math_type(), NODE_MATH_POWER);
  EXPECT_FLOAT_EQ(alpha_power->get_value2(), 2.0f);
  EXPECT_EQ(principled->input("Roughness")->link, alpha_power->output("Value"));
}

TEST(materialx_usdshade_reader, reads_and_lowers_color4_contrast_adjustment)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Color4Contrast"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };
  pxr::UsdShadeShader surface = shader("OpenPBR");
  pxr::UsdShadeShader source = shader("Source");
  pxr::UsdShadeShader contrast = shader("Contrast");
  pxr::UsdShadeShader convert = shader("RGB");
  pxr::UsdShadeShader alpha = shader("Alpha");

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  source.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color4")));
  source.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.2f, 0.4f, 0.6f, 0.8f));
  source.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
  contrast.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_contrast_color4FA")));
  ASSERT_TRUE(contrast.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(source.ConnectableAPI(), pxr::TfToken("out")));
  contrast.CreateInput(pxr::TfToken("amount"), pxr::SdfValueTypeNames->Float).Set(1.5f);
  contrast.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  contrast.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
  convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_color4_color3")));
  convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(contrast.ConnectableAPI(), pxr::TfToken("out")));
  alpha.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_color4")));
  alpha.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
  alpha.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(alpha.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(contrast.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(alpha.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const materialx::Node *read_contrast = nullptr;
  for (const materialx::Node &node : graph.nodes) {
    read_contrast = node.nodedef == "ND_contrast_color4FA" ? &node : read_contrast;
  }
  ASSERT_NE(read_contrast, nullptr);
  EXPECT_EQ(read_contrast->outputs.at("out"), materialx::Type::Color4);
  EXPECT_EQ(read_contrast->links.at("in").type, materialx::Type::Color4);
  EXPECT_FLOAT_EQ(read_contrast->inputs.at("amount"), 1.5f);
  EXPECT_FLOAT_EQ(read_contrast->inputs.at("pivot"), 0.25f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  MathNode *alpha_result = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    alpha_result = node->name == "Contrast.Alpha" ? dynamic_cast<MathNode *>(node) : alpha_result;
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(alpha_result, nullptr);
  ASSERT_NE(principled, nullptr);
  EXPECT_EQ(principled->input("Roughness")->link, alpha_result->output("Value"));
}

TEST(materialx_usdshade_reader, rejects_invalid_color4_component_arithmetic_without_mutation)
{
  struct Rejection {
    const char *nodedef;
    pxr::GfVec4f first;
    pxr::GfVec4f second;
    const char *expected_error;
  };
  const Rejection rejections[] = {
      {"ND_add_color4",
       pxr::GfVec4f(1.0f, 2.0f, std::numeric_limits<float>::infinity(), 4.0f),
       pxr::GfVec4f(1.0f),
       "finite"},
      {"ND_subtract_color4",
       pxr::GfVec4f(1.0f),
       pxr::GfVec4f(1.0f, 2.0f, 3.0f, std::numeric_limits<float>::quiet_NaN()),
       "finite"},
      {"ND_power_color4",
       pxr::GfVec4f(1.0f),
       pxr::GfVec4f(1.0f, 2.0f, 3.0f, std::numeric_limits<float>::quiet_NaN()),
       "finite"},
      {"ND_divide_color4",
       pxr::GfVec4f(1.0f),
       pxr::GfVec4f(1.0f, std::numeric_limits<float>::infinity(), 1.0f, 1.0f),
       "finite"},
      {"ND_modulo_color4",
       pxr::GfVec4f(1.0f),
       pxr::GfVec4f(1.0f, 1.0f, 0.0f, 1.0f),
       "nonzero"}};
  for (const Rejection &test : rejections) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/InvalidColor4ComponentArithmetic"));
    const auto shader = [&](const char *name) {
      return pxr::UsdShadeShader::Define(
          stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    };
    pxr::UsdShadeShader surface = shader("OpenPBR");
    pxr::UsdShadeShader math = shader("Math");
    pxr::UsdShadeShader convert = shader("RGB");
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    math.CreateIdAttr(pxr::VtValue(pxr::TfToken(test.nodedef)));
    math.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Color4f).Set(test.first);
    math.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Color4f).Set(test.second);
    math.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
    convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_color4_color3")));
    convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
    ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                    .ConnectToSource(math.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                    .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
    const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
        surface.ConnectableAPI(), pxr::TfToken("out")));
    materialx::Graph graph;
    graph.nodes.push_back({"sentinel", "unsupported"});
    string error;
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error)) << test.nodedef;
    EXPECT_NE(error.find(test.expected_error), string::npos) << error;
    ASSERT_EQ(graph.nodes.size(), 1) << test.nodedef;
    EXPECT_EQ(graph.nodes[0].name, "sentinel") << test.nodedef;
  }
}

TEST(materialx_usdshade_reader, reads_and_lowers_exact_color4_component_arithmetic_defaults)
{
  const struct Case {
    const char *nodedef;
    NodeMathType math_type;
    float second_default;
    bool typed_unvalued = false;
  } cases[] = {{"ND_add_color4", NODE_MATH_ADD, 0.0f},
               {"ND_add_color4", NODE_MATH_ADD, 0.0f, true},
               {"ND_subtract_color4", NODE_MATH_SUBTRACT, 0.0f},
               {"ND_subtract_color4", NODE_MATH_SUBTRACT, 0.0f, true},
               {"ND_multiply_color4", NODE_MATH_MATERIALX_MULTIPLY, 1.0f},
               {"ND_multiply_color4", NODE_MATH_MATERIALX_MULTIPLY, 1.0f, true},
               {"ND_divide_color4", NODE_MATH_MATERIALX_DIVIDE, 1.0f},
               {"ND_divide_color4", NODE_MATH_MATERIALX_DIVIDE, 1.0f, true},
               {"ND_min_color4", NODE_MATH_MINIMUM, 0.0f},
               {"ND_max_color4", NODE_MATH_MAXIMUM, 0.0f},
               {"ND_modulo_color4", NODE_MATH_FLOORED_MODULO, 1.0f},
               {"ND_power_color4", NODE_MATH_POWER, 1.0f}};

  for (const Case &test_case : cases) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/Color4ComponentArithmeticDefaults"));
    const auto shader = [&](const char *name) {
      return pxr::UsdShadeShader::Define(
          stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    };
    pxr::UsdShadeShader surface = shader("OpenPBR");
    pxr::UsdShadeShader math = shader("Math");
    pxr::UsdShadeShader convert = shader("RGB");
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    math.CreateIdAttr(pxr::VtValue(pxr::TfToken(test_case.nodedef)));
    math.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
    if (test_case.typed_unvalued) {
      for (const char *name : {"in1", "in2"}) {
        const pxr::UsdShadeInput input = math.CreateInput(
            pxr::TfToken(name), pxr::SdfValueTypeNames->Color4f);
        ASSERT_TRUE(input);
        EXPECT_FALSE(input.GetAttr().HasAuthoredValueOpinion());
      }
    }
    convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_color4_color3")));
    convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
    ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                    .ConnectToSource(math.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                    .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
    const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
        surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error))
        << test_case.nodedef << ": " << error;
    const auto operation = std::find_if(
        graph.nodes.begin(), graph.nodes.end(), [&](const materialx::Node &node) {
          return node.nodedef == test_case.nodedef;
        });
    ASSERT_NE(operation, graph.nodes.end()) << test_case.nodedef;
    if (test_case.typed_unvalued) {
      ASSERT_EQ(operation->float4_inputs.size(), 2) << test_case.nodedef;
      EXPECT_EQ(operation->float4_inputs.at("in1"), make_float4(0.0f));
      EXPECT_EQ(operation->float4_inputs.at("in2"), make_float4(test_case.second_default));
    }
    else {
      EXPECT_TRUE(operation->float4_inputs.empty()) << test_case.nodedef;
    }
    EXPECT_TRUE(operation->links.empty()) << test_case.nodedef;

    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered)) << test_case.nodedef;
    for (const char *channel : {"Red", "Green", "Blue", "Alpha"}) {
      MathNode *found = nullptr;
      const string expected_name = string("Math.") + channel;
      for (ShaderNode *shader_node : lowered.nodes) {
        if (shader_node->name == expected_name) {
          found = dynamic_cast<MathNode *>(shader_node);
          break;
        }
      }
      ASSERT_NE(found, nullptr) << test_case.nodedef << " " << expected_name;
      EXPECT_EQ(found->get_math_type(), test_case.math_type) << test_case.nodedef;
      EXPECT_FLOAT_EQ(found->get_value1(), 0.0f) << test_case.nodedef;
      EXPECT_FLOAT_EQ(found->get_value2(), test_case.second_default) << test_case.nodedef;
    }
  }
}

TEST(materialx_usdshade_reader, subtract_divide_color4fa_sdk_defaults_and_invalid_authored_values)
{
  /* The pinned MaterialX stdlib declares in1 Color4 as zero and in2 Float as
   * zero for Add/Subtract or one for Multiply/Divide.
   * Distinguish no input, typed unvalued, literals, and malformed authored inputs. */
  const struct Case { const char *id; float scalar_default; } cases[] = {
      {"ND_add_color4FA", 0.0f},
      {"ND_subtract_color4FA", 0.0f},
      {"ND_multiply_color4FA", 1.0f},
      {"ND_divide_color4FA", 1.0f}};
  for (const Case &test_case : cases) {
  for (int mode = 0; mode < 9; mode++) {
    const auto stage = pxr::UsdStage::CreateInMemory();
    auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/SubtractColor4FADefault"));
    auto tested = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken("Tested")));
    tested.CreateIdAttr(pxr::VtValue(pxr::TfToken(test_case.id)));
    tested.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
    if (mode != 0) {
      auto color = tested.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Color4f);
      auto amount = tested.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float);
      if (mode == 2) {
        color.Set(pxr::GfVec4f(1.0f, 2.0f, 3.0f, 4.0f));
        amount.Set(0.25f);
      }
      else if (mode == 3) {
        color.GetAttr().Block();
      }
      else if (mode == 4) {
        amount.GetAttr().Block();
      }
      else if (mode == 5) {
        color.Set(pxr::GfVec4f(1.0f), pxr::UsdTimeCode(1.0));
      }
      else if (mode == 6) {
        amount.GetAttr().SetConnections({pxr::SdfPath("/Missing.outputs:out")});
      }
      else if (mode == 7) {
        amount.Set(0.25f, pxr::UsdTimeCode(1.0));
      }
      else if (mode == 8) {
        color.GetAttr().SetConnections({pxr::SdfPath("/Missing.outputs:out")});
      }
    }
    auto extract = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken("Extract")));
    extract.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_color4")));
    extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
    ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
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
    materialx::Graph graph;
    graph.nodes.push_back({"sentinel", "unsupported"});
    string error;
    const bool accepted = materialx::read_usdshade_graph(material, &graph, &error);
    if (mode >= 3) {
      EXPECT_FALSE(accepted) << mode;
      EXPECT_FALSE(error.empty()) << mode;
      ASSERT_EQ(graph.nodes.size(), 1) << mode;
      EXPECT_EQ(graph.nodes[0].name, "sentinel");
      continue;
    }
    ASSERT_TRUE(accepted) << mode << ": " << error;
    const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const auto &node) {
      return node.nodedef == test_case.id;
    });
    ASSERT_NE(found, graph.nodes.end());
    EXPECT_EQ(found->outputs.at("out"), materialx::Type::Color4);
    if (mode == 1) {
      EXPECT_EQ(found->float4_inputs.at("in1"), make_float4(0.0f));
      EXPECT_FLOAT_EQ(found->inputs.at("in2"), test_case.scalar_default);
    }
    if (mode == 2) {
      EXPECT_FLOAT_EQ(found->float4_inputs.at("in1").w, 4.0f);
      EXPECT_FLOAT_EQ(found->inputs.at("in2"), 0.25f);
    }
    ShaderGraph lowered;
    EXPECT_TRUE(materialx::lower(graph, &lowered, &error)) << mode << ": " << error;
  }
  }
}

TEST(materialx_usdshade_reader, reads_and_lowers_clamp_color4_with_color_bounds)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Color4Clamp"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader surface = shader("OpenPBR");
  pxr::UsdShadeShader input = shader("Input");
  pxr::UsdShadeShader low = shader("Low");
  pxr::UsdShadeShader clamp = shader("Clamp");
  pxr::UsdShadeShader alpha = shader("Alpha");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  input.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color4")));
  input.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(-0.4f, 0.2f, 0.8f, 1.6f));
  input.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
  low.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color4")));
  low.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(-0.25f, 0.0f, 0.25f, 0.5f));
  low.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
  clamp.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_clamp_color4")));
  ASSERT_TRUE(clamp.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(input.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(clamp.CreateInput(pxr::TfToken("low"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(low.ConnectableAPI(), pxr::TfToken("out")));
  clamp.CreateInput(pxr::TfToken("high"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.5f, 0.75f, 1.0f, 1.25f));
  clamp.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
  alpha.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_color4")));
  alpha.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
  alpha.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(alpha.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(clamp.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(alpha.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  const auto find_node = [&](const char *name) -> const materialx::Node * {
    const auto found = std::find_if(
        graph.nodes.begin(), graph.nodes.end(), [&](const materialx::Node &node) {
          return node.name == name;
        });
    return found == graph.nodes.end() ? nullptr : &*found;
  };
  const materialx::Node *clamp_node = find_node("Clamp");
  ASSERT_NE(clamp_node, nullptr);
  EXPECT_EQ(clamp_node->nodedef, "ND_clamp_color4");
  EXPECT_EQ(clamp_node->links.at("low").type, materialx::Type::Color4);
  EXPECT_EQ(clamp_node->float4_inputs.at("high"), make_float4(0.5f, 0.75f, 1.0f, 1.25f));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  MathNode *alpha_maximum = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    alpha_maximum = node->name == "Clamp.Alpha.maximum" ? dynamic_cast<MathNode *>(node) :
                                                          alpha_maximum;
  }
  ASSERT_NE(alpha_maximum, nullptr);
  EXPECT_EQ(alpha_maximum->get_math_type(), NODE_MATH_MAXIMUM);
  ASSERT_NE(alpha_maximum->input("Value2")->link, nullptr);
}

TEST(materialx_usdshade_reader, rejects_invalid_clamp_color4_bounds_without_mutation)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/InvalidColor4Clamp"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };
  pxr::UsdShadeShader surface = shader("OpenPBR");
  pxr::UsdShadeShader clamp = shader("Clamp");
  pxr::UsdShadeShader alpha = shader("Alpha");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  clamp.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_clamp_color4")));
  clamp.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.5f, 0.5f, 0.5f, 0.5f));
  clamp.CreateInput(pxr::TfToken("low"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.0f, 0.0f, 2.0f, 0.0f));
  clamp.CreateInput(pxr::TfToken("high"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(1.0f, 1.0f, 1.0f, 1.0f));
  clamp.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
  alpha.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_color4")));
  alpha.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
  alpha.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(alpha.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(clamp.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(alpha.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  graph.nodes.push_back({"sentinel", "unsupported"});
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("low <= high"), string::npos) << error;
  ASSERT_EQ(graph.nodes.size(), 1);
  EXPECT_EQ(graph.nodes[0].name, "sentinel");
}

TEST(materialx_usdshade_reader, reads_exact_color4fa_specials_with_literal_and_linked_scalars)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Color4Specials"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader surface = shader("OpenPBR");
  pxr::UsdShadeShader source = shader("Source");
  pxr::UsdShadeShader linked_amount = shader("LinkedAmount");
  pxr::UsdShadeShader invert = shader("Invert");
  pxr::UsdShadeShader safepower = shader("SafePower");
  pxr::UsdShadeShader clamp = shader("Clamp");
  pxr::UsdShadeShader convert = shader("RGB");

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  source.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_invert_color4FA")));
  source.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.1f, 0.2f, 0.3f, 0.4f));
  source.CreateInput(pxr::TfToken("amount"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  source.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
  linked_amount.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  linked_amount.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.75f);
  linked_amount.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);

  invert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_invert_color4FA")));
  ASSERT_TRUE(invert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(source.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(invert.CreateInput(pxr::TfToken("amount"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(linked_amount.ConnectableAPI(), pxr::TfToken("out")));
  invert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
  safepower.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_safepower_color4FA")));
  ASSERT_TRUE(safepower.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(invert.ConnectableAPI(), pxr::TfToken("out")));
  safepower.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(2.0f);
  safepower.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
  clamp.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_clamp_color4FA")));
  ASSERT_TRUE(clamp.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(safepower.ConnectableAPI(), pxr::TfToken("out")));
  clamp.CreateInput(pxr::TfToken("low"), pxr::SdfValueTypeNames->Float).Set(-0.25f);
  clamp.CreateInput(pxr::TfToken("high"), pxr::SdfValueTypeNames->Float).Set(0.8f);
  clamp.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
  convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_color4_color3")));
  convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(clamp.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  const auto find_node = [&](const char *name) -> const materialx::Node * {
    const auto found = std::find_if(
        graph.nodes.begin(), graph.nodes.end(), [&](const materialx::Node &node) {
          return node.name == name;
        });
    return found == graph.nodes.end() ? nullptr : &*found;
  };
  const materialx::Node *invert_node = find_node("Invert");
  const materialx::Node *safepower_node = find_node("SafePower");
  const materialx::Node *clamp_node = find_node("Clamp");
  ASSERT_NE(invert_node, nullptr);
  ASSERT_NE(safepower_node, nullptr);
  ASSERT_NE(clamp_node, nullptr);
  EXPECT_EQ(invert_node->nodedef, "ND_invert_color4FA");
  EXPECT_EQ(invert_node->links.at("amount").source_node, "LinkedAmount");
  EXPECT_EQ(invert_node->links.at("amount").type, materialx::Type::Float);
  EXPECT_EQ(safepower_node->nodedef, "ND_safepower_color4FA");
  EXPECT_FLOAT_EQ(safepower_node->inputs.at("in2"), 2.0f);
  EXPECT_EQ(clamp_node->nodedef, "ND_clamp_color4FA");
  EXPECT_FLOAT_EQ(clamp_node->inputs.at("low"), -0.25f);
  EXPECT_FLOAT_EQ(clamp_node->inputs.at("high"), 0.8f);
}

TEST(materialx_usdshade_reader, rejects_invalid_color4fa_specials_without_mutation)
{
  const struct Rejection {
    const char *nodedef;
    const char *first_input;
    const char *second_input;
    float second_value;
    const char *expected_error;
  } rejections[] = {{"ND_invert_color4FA",
                     "in",
                     "amount",
                     std::numeric_limits<float>::quiet_NaN(),
                     "finite"},
                    {"ND_safepower_color4FA",
                     "in1",
                     "in2",
                     std::numeric_limits<float>::infinity(),
                     "finite"},
                    {"ND_clamp_color4FA",
                     "in",
                     "high",
                     std::numeric_limits<float>::infinity(),
                     "finite"}};

  for (const Rejection &test : rejections) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/InvalidColor4Specials"));
    const auto shader = [&](const char *name) {
      return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    };
    pxr::UsdShadeShader surface = shader("OpenPBR");
    pxr::UsdShadeShader math = shader("Math");
    pxr::UsdShadeShader convert = shader("RGB");
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    math.CreateIdAttr(pxr::VtValue(pxr::TfToken(test.nodedef)));
    math.CreateInput(pxr::TfToken(test.first_input), pxr::SdfValueTypeNames->Color4f)
        .Set(pxr::GfVec4f(0.1f, 0.2f, 0.3f, 0.4f));
    if (test.nodedef == string("ND_clamp_color4FA")) {
      math.CreateInput(pxr::TfToken("low"), pxr::SdfValueTypeNames->Float).Set(0.0f);
    }
    math.CreateInput(pxr::TfToken(test.second_input), pxr::SdfValueTypeNames->Float)
        .Set(test.second_value);
    math.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
    convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_color4_color3")));
    convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
    ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                    .ConnectToSource(math.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                    .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
    const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
        surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph graph;
    graph.nodes.push_back({"sentinel", "unsupported"});
    string error;
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error)) << test.nodedef;
    EXPECT_NE(error.find(test.expected_error), string::npos) << error;
    ASSERT_EQ(graph.nodes.size(), 1) << test.nodedef;
    EXPECT_EQ(graph.nodes[0].name, "sentinel") << test.nodedef;
  }
}

TEST(materialx_usdshade_reader, reads_and_lowers_convert_color3_color4)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ConvertColor3Color4"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader surface = shader("OpenPBR");
  pxr::UsdShadeShader color3 = shader("Color3");
  pxr::UsdShadeShader color4 = shader("Color4");
  pxr::UsdShadeShader alpha = shader("Alpha");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  color3.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color3")));
  color3.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.2f, 0.4f, 0.6f));
  color3.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  color4.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_color3_color4")));
  ASSERT_TRUE(color4.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color3.ConnectableAPI(), pxr::TfToken("out")));
  color4.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
  alpha.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_color4")));
  alpha.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
  alpha.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(alpha.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(color4.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(alpha.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto convert = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
    return node.nodedef == "ND_convert_color3_color4";
  });
  ASSERT_NE(convert, graph.nodes.end());
  EXPECT_EQ(convert->links.at("in").type, materialx::Type::Color3);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  ValueNode *native_alpha = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    native_alpha = node->name == "Color4.Alpha" ? dynamic_cast<ValueNode *>(node) : native_alpha;
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(native_alpha, nullptr);
  EXPECT_FLOAT_EQ(native_alpha->get_value(), 1.0f);
  ASSERT_NE(principled, nullptr);
  EXPECT_EQ(principled->input("Roughness")->link, native_alpha->output("Value"));
}

TEST(materialx_usdshade_reader, lowers_retained_separate4_color4_all_outputs_and_terminal)
{
  /* Keep the actual public-authoring graph, including all four named outputs,
   * both interval comparisons per component, their products and the terminal.
   * A leaf-only/alpha-only test cannot exercise the crash cohort's full wiring. */
  for (const auto &fixture : materialx_separate4_color4_fixtures::cases) {
    SCOPED_TRACE(fixture.case_id);
    SCOPED_TRACE(fixture.sha256);
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    ASSERT_TRUE(stage->GetRootLayer()->ImportFromString(fixture.usda));
    const pxr::UsdShadeMaterial material(stage->GetPrimAtPath(pxr::SdfPath("/Looks/Material")));
    ASSERT_TRUE(material);
    materialx::Graph source;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
    const auto separate = std::find_if(source.nodes.begin(), source.nodes.end(),
      [](const materialx::Node &node) { return node.nodedef == "ND_separate4_color4"; });
    ASSERT_NE(separate, source.nodes.end());
    for (const char *output : {"outr", "outg", "outb", "outa"}) {
      EXPECT_EQ(separate->outputs.at(output), materialx::Type::Float);
    }
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(source, &lowered, &error)) << error;
    std::unordered_map<string, ShaderNode *> nodes;
    for (ShaderNode *node : lowered.nodes) nodes[node->name.string()] = node;
    ASSERT_NE(lowered.output()->input("Surface")->link, nullptr);
    for (int component = 0; component < 4; ++component) {
      const string prefix = "NG_SeparateAllOutputs__";
      const string lower_name = prefix + "lower" + std::to_string(component) + ".less";
      const string upper_name = prefix + "upper" + std::to_string(component) + ".less";
      ASSERT_TRUE(nodes.contains(lower_name)) << lower_name;
      ASSERT_TRUE(nodes.contains(upper_name)) << upper_name;
      ShaderInput *lower_input = nodes.at(lower_name)->input("Value1");
      ShaderInput *upper_input = nodes.at(upper_name)->input("Value2");
      ASSERT_NE(lower_input, nullptr);
      ASSERT_NE(upper_input, nullptr);
      ASSERT_NE(lower_input->link, nullptr);
      EXPECT_EQ(lower_input->link, upper_input->link);
      /* The USD reader emits a distinct lowering node per consumed named
       * output. Resolve each comparator's actual source instead of assuming
       * that every component shares the first emitted SeparateColor node. */
      const string predicate_name = prefix + "lower" + std::to_string(component);
      const auto predicate = std::find_if(source.nodes.begin(), source.nodes.end(),
        [&](const materialx::Node &node) { return node.name == predicate_name; });
      ASSERT_NE(predicate, source.nodes.end());
      const materialx::Link &endpoint = predicate->links.at("value1");
      static const char *outputs[] = {"outr", "outg", "outb", "outa"};
      EXPECT_EQ(endpoint.source_output, outputs[component]);
      if (component < 3) {
        static const char *channels[] = {"Red", "Green", "Blue"};
        EXPECT_EQ(lower_input->link,
                  nodes.at(endpoint.source_node)->output(channels[component]));
      }
    }
  }
}

TEST(materialx_usdshade_reader, reads_and_lowers_separate4_color4_alpha)
{
  /* stdlib_defs.mtlx declares ND_separate4_color4 with outr/outg/outb/outa
   * float outputs. The alpha output follows the same sidecar used by
   * ND_extract_color4 index 3 rather than fabricating a constant. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/SeparateColor4"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader color = shader(
      "Color4", "ND_constant_color4", pxr::SdfValueTypeNames->Color4f);
  color.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.1f, 0.2f, 0.3f, 0.4f));
  pxr::UsdShadeShader separate = shader(
      "Separate4", "ND_separate4_color4", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(separate.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(color.ConnectableAPI(), pxr::TfToken("out")));
  for (const char *name : {"outr", "outg", "outb", "outa"}) {
    separate.CreateOutput(pxr::TfToken(name), pxr::SdfValueTypeNames->Float);
  }
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(separate.ConnectableAPI(), pxr::TfToken("outa")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto it = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
    return node.name == "Separate4";
  });
  ASSERT_NE(it, graph.nodes.end());
  EXPECT_EQ(it->nodedef, "ND_separate4_color4");
  EXPECT_EQ(it->outputs.at("outa"), materialx::Type::Float);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  bool found_separate = false;
  for (ShaderNode *node : lowered.nodes) {
    found_separate |= node->name == "Separate4" && dynamic_cast<SeparateColorNode *>(node);
  }
  EXPECT_TRUE(found_separate);
}

TEST(materialx_usdshade_reader, reads_convert_float_color4_typed_unvalued_sdk_zero)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ConvertFloatColor4Default"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };
  pxr::UsdShadeShader surface = shader("OpenPBR");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader convert = shader("Convert");
  convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_float_color4")));
  pxr::UsdShadeInput input = convert.CreateInput(pxr::TfToken("in"),
                                                pxr::SdfValueTypeNames->Float);
  convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
  pxr::UsdShadeShader extract = shader("ExtractAlpha");
  extract.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_color4")));
  extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
  ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  extract.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  const auto read_convert = [&]() {
    materialx::Graph graph;
    string error;
    const bool ok = materialx::read_usdshade_graph(material, &graph, &error);
    const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(),
                                    [](const materialx::Node &node) {
                                      return node.name == "Convert";
                                    });
    EXPECT_TRUE(ok) << error;
    EXPECT_NE(found, graph.nodes.end());
    return found == graph.nodes.end() || !found->inputs.contains("in") ? 999.0f :
                                                                    found->inputs.at("in");
  };
  EXPECT_FLOAT_EQ(read_convert(), 0.0f);
  input.Set(0.375f);
  EXPECT_FLOAT_EQ(read_convert(), 0.375f);

  const auto expect_rejected = [&]() {
    materialx::Graph rejected_graph;
    string rejected_error;
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &rejected_graph, &rejected_error));
  };
  input.Set(std::numeric_limits<float>::infinity());
  expect_rejected();
  input.GetAttr().Block();
  expect_rejected();
  ASSERT_TRUE(convert.GetPrim().RemoveProperty(pxr::TfToken("inputs:in")));
  convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f);
  expect_rejected();
  ASSERT_TRUE(convert.GetPrim().RemoveProperty(pxr::TfToken("inputs:in")));
  input = convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float);
  input.Set(0.5f, pxr::UsdTimeCode(1.0));
  expect_rejected();
}

TEST(materialx_usdshade_reader, reads_and_lowers_color4_scalar_converts_and_combine_adapters)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Color4Adapters"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader surface = shader("OpenPBR");
  pxr::UsdShadeShader scalar = shader("Scalar");
  pxr::UsdShadeShader boolean = shader("Boolean");
  pxr::UsdShadeShader integer = shader("Integer");
  pxr::UsdShadeShader color3 = shader("Color3");
  pxr::UsdShadeShader boolean_color4 = shader("BooleanColor4");
  pxr::UsdShadeShader integer_color4 = shader("IntegerColor4");
  pxr::UsdShadeShader combine2 = shader("Combine2");
  pxr::UsdShadeShader boolean_alpha = shader("BooleanAlpha");
  pxr::UsdShadeShader integer_alpha = shader("IntegerAlpha");
  pxr::UsdShadeShader combine2_alpha = shader("Combine2Alpha");
  pxr::UsdShadeShader combine4 = shader("Combine4");
  pxr::UsdShadeShader alpha = shader("Alpha");

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  scalar.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  scalar.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  scalar.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  boolean.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_boolean")));
  boolean.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Bool).Set(true);
  boolean.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Bool);
  integer.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_integer")));
  integer.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Int).Set(7);
  integer.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Int);
  color3.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color3")));
  color3.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
  color3.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  boolean_color4.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_boolean_color4")));
  ASSERT_TRUE(boolean_color4.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Bool)
                  .ConnectToSource(boolean.ConnectableAPI(), pxr::TfToken("out")));
  boolean_color4.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
  integer_color4.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_integer_color4")));
  ASSERT_TRUE(integer_color4.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Int)
                  .ConnectToSource(integer.ConnectableAPI(), pxr::TfToken("out")));
  integer_color4.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
  combine2.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_combine2_color4CF")));
  ASSERT_TRUE(combine2.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color3.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(combine2.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(scalar.ConnectableAPI(), pxr::TfToken("out")));
  combine2.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
  boolean_alpha.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_color4")));
  boolean_alpha.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
  ASSERT_TRUE(boolean_alpha.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(boolean_color4.ConnectableAPI(), pxr::TfToken("out")));
  boolean_alpha.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  integer_alpha.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_color4")));
  integer_alpha.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
  ASSERT_TRUE(integer_alpha.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(integer_color4.ConnectableAPI(), pxr::TfToken("out")));
  integer_alpha.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  combine2_alpha.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_color4")));
  combine2_alpha.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
  ASSERT_TRUE(combine2_alpha.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(combine2.ConnectableAPI(), pxr::TfToken("out")));
  combine2_alpha.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  combine4.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_combine4_color4")));
  ASSERT_TRUE(combine4.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(boolean_alpha.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(combine4.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(integer_alpha.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(combine4.CreateInput(pxr::TfToken("in3"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(combine2_alpha.ConnectableAPI(), pxr::TfToken("out")));
  combine4.CreateInput(pxr::TfToken("in4"), pxr::SdfValueTypeNames->Float).Set(0.8f);
  combine4.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
  alpha.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_color4")));
  alpha.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
  ASSERT_TRUE(alpha.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(combine4.ConnectableAPI(), pxr::TfToken("out")));
  alpha.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(alpha.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto find_node = [&](const char *name) -> const materialx::Node * {
    const auto found = std::find_if(
        graph.nodes.begin(), graph.nodes.end(), [&](const materialx::Node &node) {
          return node.name == name;
        });
    return found == graph.nodes.end() ? nullptr : &*found;
  };
  ASSERT_NE(find_node("BooleanColor4"), nullptr);
  ASSERT_NE(find_node("IntegerColor4"), nullptr);
  ASSERT_NE(find_node("Combine2"), nullptr);
  ASSERT_NE(find_node("Combine4"), nullptr);
  EXPECT_EQ(find_node("BooleanColor4")->nodedef, "ND_convert_boolean_color4");
  EXPECT_EQ(find_node("IntegerColor4")->nodedef, "ND_convert_integer_color4");
  EXPECT_EQ(find_node("Combine2")->nodedef, "ND_combine2_color4CF");
  EXPECT_EQ(find_node("Combine4")->nodedef, "ND_combine4_color4");
  EXPECT_EQ(find_node("BooleanColor4")->links.at("in").type, materialx::Type::Boolean);
  EXPECT_EQ(find_node("IntegerColor4")->links.at("in").type, materialx::Type::Integer);
  EXPECT_EQ(find_node("Combine2")->links.at("in1").type, materialx::Type::Color3);
  EXPECT_EQ(find_node("Combine2")->links.at("in2").type, materialx::Type::Float);
  EXPECT_FLOAT_EQ(find_node("Combine4")->inputs.at("in4"), 0.8f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(principled, nullptr);
  ASSERT_NE(principled->input("Roughness")->link, nullptr);
  EXPECT_EQ(principled->input("Roughness")->link->parent->name, "Combine4.Alpha");
}

TEST(materialx_usdshade_reader, reads_literal_operands_for_combine2_color4cf)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::SdfPath look_path("/Looks/Combine2Color4Literal");
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, look_path);
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, look_path.AppendChild(pxr::TfToken("OpenPBR")));
  pxr::UsdShadeShader combine = pxr::UsdShadeShader::Define(
      stage, look_path.AppendChild(pxr::TfToken("Combine")));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  combine.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_combine2_color4CF")));
  combine.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.2f, 0.4f, 0.6f));
  combine.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(0.8f);
  combine.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_color4"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(combine.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  ASSERT_TRUE(materialx::resolve_manifest_outputs(
      material,
      "mtlx",
      {{combine.GetPath().GetString(), "ND_combine2_color4CF", "out", materialx::Type::Color4}},
      &graph,
      &results,
      &error))
      << error;
  ASSERT_EQ(results.size(), 1);
  ASSERT_EQ(graph.nodes.size(), 1);
  EXPECT_TRUE(graph.nodes[0].links.empty());
  ASSERT_TRUE(graph.nodes[0].color3_inputs.contains("in1"));
  ASSERT_TRUE(graph.nodes[0].inputs.contains("in2"));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
}

TEST(materialx_usdshade_reader, reads_and_lowers_exact_color4fa_scalar_arithmetic)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Color4ScalarArithmetic"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };
  pxr::UsdShadeShader surface = shader("OpenPBR");
  pxr::UsdShadeShader uv = shader("UV");
  pxr::UsdShadeShader image = shader("Image");
  pxr::UsdShadeShader scalar = shader("Scalar");
  pxr::UsdShadeShader convert = shader("RGB");
  pxr::UsdShadeShader alpha = shader("Alpha");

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
  scalar.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  scalar.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  scalar.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);

  struct Case {
    const char *nodedef;
    float scalar;
    bool linked_scalar;
  };
  const std::array<Case, 8> cases = {{{"ND_add_color4FA", 0.125f, false},
                                      {"ND_subtract_color4FA", 0.25f, true},
                                      {"ND_multiply_color4FA", 2.0f, false},
                                      {"ND_divide_color4FA", 2.0f, false},
                                      {"ND_min_color4FA", 0.9f, false},
                                      {"ND_max_color4FA", 0.1f, false},
                                      {"ND_modulo_color4FA", 0.7f, false},
                                      {"ND_power_color4FA", 1.5f, false}}};
  pxr::UsdShadeShader previous = image;
  for (const Case &test : cases) {
    pxr::UsdShadeShader math = shader(test.nodedef);
    math.CreateIdAttr(pxr::VtValue(pxr::TfToken(test.nodedef)));
    math.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
    ASSERT_TRUE(math.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Color4f)
                    .ConnectToSource(previous.ConnectableAPI(), pxr::TfToken("out")));
    if (test.linked_scalar) {
      ASSERT_TRUE(math.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                      .ConnectToSource(scalar.ConnectableAPI(), pxr::TfToken("out")));
    }
    else {
      math.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(test.scalar);
    }
    previous = math;
  }
  convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_color4_color3")));
  convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(previous.ConnectableAPI(), pxr::TfToken("out")));
  alpha.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_color4")));
  alpha.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
  alpha.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(alpha.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(previous.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(alpha.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  for (const Case &test : cases) {
    const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const materialx::Node &node) {
      return node.nodedef == test.nodedef;
    });
    ASSERT_NE(found, graph.nodes.end()) << test.nodedef;
    EXPECT_EQ(found->outputs.at("out"), materialx::Type::Color4) << test.nodedef;
    EXPECT_EQ(found->links.at("in1").type, materialx::Type::Color4) << test.nodedef;
    if (test.linked_scalar) {
      EXPECT_EQ(found->links.at("in2").source_node, "Scalar") << test.nodedef;
      EXPECT_EQ(found->links.at("in2").type, materialx::Type::Float) << test.nodedef;
    }
    else {
      EXPECT_FLOAT_EQ(found->inputs.at("in2"), test.scalar) << test.nodedef;
    }
  }

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  CombineColorNode *rgb_power = nullptr;
  MathNode *alpha_power = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    if (node->name == "ND_power_color4FA") {
      rgb_power = dynamic_cast<CombineColorNode *>(node);
    }
    else if (node->name == "ND_power_color4FA.Alpha") {
      alpha_power = dynamic_cast<MathNode *>(node);
    }
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(rgb_power, nullptr);
  ASSERT_NE(alpha_power, nullptr);
  ASSERT_NE(principled, nullptr);
  EXPECT_EQ(alpha_power->get_math_type(), NODE_MATH_POWER);
  EXPECT_EQ(principled->input("Base Color")->link, rgb_power->output("Color"));
  EXPECT_EQ(principled->input("Roughness")->link, alpha_power->output("Value"));
}

TEST(materialx_usdshade_reader, rejects_invalid_color4fa_scalar_arithmetic_without_mutation)
{
  struct Rejection {
    const char *nodedef;
    pxr::GfVec4f color;
    float scalar;
    const char *expected_error;
  };
  const Rejection rejections[] = {{"ND_add_color4FA",
                                   pxr::GfVec4f(1.0f, 2.0f, std::numeric_limits<float>::infinity(), 4.0f),
                                   0.5f,
                                   "finite"},
                                  {"ND_subtract_color4FA",
                                   pxr::GfVec4f(1.0f, 2.0f, 3.0f, 4.0f),
                                   std::numeric_limits<float>::quiet_NaN(),
                                   "finite"},
                                  {"ND_multiply_color4FA",
                                   pxr::GfVec4f(1.0f, 2.0f, 3.0f, 4.0f),
                                   std::numeric_limits<float>::quiet_NaN(),
                                   "finite"},
                                  {"ND_divide_color4FA",
                                   pxr::GfVec4f(1.0f, 2.0f, 3.0f, 4.0f),
                                   std::numeric_limits<float>::infinity(),
                                   "finite"},
                                  {"ND_modulo_color4FA",
                                   pxr::GfVec4f(1.0f, 2.0f, 3.0f, 4.0f),
                                   0.0f,
                                   "nonzero"}};
  for (const Rejection &test : rejections) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/InvalidColor4ScalarArithmetic"));
    const auto shader = [&](const char *name) {
      return pxr::UsdShadeShader::Define(
          stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    };
    pxr::UsdShadeShader surface = shader("OpenPBR");
    pxr::UsdShadeShader math = shader("Math");
    pxr::UsdShadeShader convert = shader("RGB");
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    math.CreateIdAttr(pxr::VtValue(pxr::TfToken(test.nodedef)));
    math.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Color4f).Set(test.color);
    math.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(test.scalar);
    math.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
    convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_color4_color3")));
    convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
    ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                    .ConnectToSource(math.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                    .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
    const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph graph;
    graph.nodes.push_back({"sentinel", "unsupported"});
    string error;
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error)) << test.nodedef;
    EXPECT_NE(error.find(test.expected_error), string::npos) << error;
    ASSERT_EQ(graph.nodes.size(), 1) << test.nodedef;
    EXPECT_EQ(graph.nodes[0].name, "sentinel") << test.nodedef;
  }
}

TEST(materialx_usdshade_reader, reads_color4_math_with_exact_materialx_defaults)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Color4Defaults"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/Color4Defaults").AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader surface = shader("OpenPBR");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader safepower = shader("DefaultSafePower");
  safepower.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_safepower_color4")));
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
  const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
    return node.nodedef == "ND_safepower_color4";
  });
  ASSERT_NE(found, graph.nodes.end());
  EXPECT_TRUE(found->float4_inputs.empty());
  EXPECT_TRUE(found->links.empty());
  EXPECT_EQ(found->outputs.at("out"), materialx::Type::Color4);

  ShaderGraph lowered;
  EXPECT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_color4_compositing_blends)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::SdfPath root("/Looks/Color4CompositingBlends");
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
      "Background", "ND_constant_color4", pxr::SdfValueTypeNames->Color4f);
  pxr::UsdShadeShader foreground = shader(
      "Foreground", "ND_constant_color4", pxr::SdfValueTypeNames->Color4f);
  pxr::UsdShadeShader factor = shader("Factor", "ND_constant_float", pxr::SdfValueTypeNames->Float);
  background.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.1f, 0.2f, 0.3f, 0.4f));
  foreground.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.7f, 0.5f, 0.3f, 0.8f));
  factor.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.35f);

  struct BlendCase {
    const char *name;
    const char *nodedef;
    NodeMix mix_type;
  };
  const BlendCase cases[] = {{"PlusColor4", "ND_plus_color4", NODE_MIX_ADD},
                             {"MinusColor4", "ND_minus_color4", NODE_MIX_SUB},
                             {"DifferenceColor4", "ND_difference_color4", NODE_MIX_DIFF},
                             {"ScreenColor4", "ND_screen_color4", NODE_MIX_SCREEN},
                             {"OverlayColor4", "ND_overlay_color4", NODE_MIX_OVERLAY}};
  std::vector<pxr::UsdShadeShader> blends;
  for (size_t index = 0; index < std::size(cases); index++) {
    pxr::UsdShadeShader blend = shader(
        cases[index].name, cases[index].nodedef, pxr::SdfValueTypeNames->Color4f);
    ASSERT_TRUE(blend.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Color4f)
                    .ConnectToSource((index == 0 ? background : blends.back()).ConnectableAPI(),
                                     pxr::TfToken("out")));
    ASSERT_TRUE(blend.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Color4f)
                    .ConnectToSource(foreground.ConnectableAPI(), pxr::TfToken("out")));
    if (index % 2 == 0) {
      ASSERT_TRUE(blend.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float)
                      .ConnectToSource(factor.ConnectableAPI(), pxr::TfToken("out")));
    }
    else {
      blend.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float)
          .Set(0.25f + 0.1f * float(index));
    }
    blends.push_back(blend);
  }
  pxr::UsdShadeShader convert_surface = shader(
      "ConvertSurface", "ND_convert_color4_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(convert_surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(blends.back().ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      convert_surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  for (const BlendCase &test_case : cases) {
    const auto it = std::find_if(source.nodes.begin(), source.nodes.end(), [&](const materialx::Node &node) {
      return node.nodedef == test_case.nodedef;
    });
    ASSERT_NE(it, source.nodes.end()) << test_case.nodedef;
    EXPECT_EQ(it->outputs.at("out"), materialx::Type::Color4);
  }
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : lowered.nodes) {
    nodes[node->name.string()] = node;
  }
  ValueNode *factor_node = dynamic_cast<ValueNode *>(nodes["Factor"]);
  ASSERT_NE(factor_node, nullptr);
  for (const BlendCase &test_case : cases) {
    MixColorNode *blend = dynamic_cast<MixColorNode *>(nodes[test_case.name]);
    MixColorNode *alpha_blend = dynamic_cast<MixColorNode *>(
        nodes[string(test_case.name) + ".Alpha.blend"]);
    MathNode *alpha_result = dynamic_cast<MathNode *>(nodes[string(test_case.name) + ".Alpha"]);
    SeparateColorNode *alpha_legacy_rgb = dynamic_cast<SeparateColorNode *>(
        nodes[string(test_case.name) + ".Alpha.legacy_rgb"]);
    ASSERT_NE(blend, nullptr) << test_case.nodedef;
    ASSERT_NE(alpha_blend, nullptr) << test_case.nodedef;
    ASSERT_NE(alpha_result, nullptr) << test_case.nodedef;
    ASSERT_NE(alpha_legacy_rgb, nullptr) << test_case.nodedef;
    EXPECT_EQ(blend->get_blend_type(), test_case.mix_type);
    EXPECT_EQ(alpha_blend->get_blend_type(), test_case.mix_type);
    EXPECT_EQ(alpha_result->get_math_type(), NODE_MATH_ADD);
    EXPECT_EQ(alpha_legacy_rgb->input("Color")->link, alpha_blend->output("Result"));
  }
  EXPECT_EQ(dynamic_cast<MixColorNode *>(nodes["PlusColor4"])->input("Factor")->link,
            factor_node->output("Value"));
  EXPECT_EQ(dynamic_cast<MixColorNode *>(nodes["PlusColor4.Alpha.blend"])->input("Factor")->link,
            factor_node->output("Value"));
}

TEST(materialx_usdshade_reader, reads_and_lowers_color4_burn_dodge_as_materialx_arithmetic)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::SdfPath root("/Looks/Color4BurnDodge");
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, root.AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader background = shader(
      "Background", "ND_constant_color4", pxr::SdfValueTypeNames->Color4f);
  pxr::UsdShadeShader foreground = shader(
      "Foreground", "ND_constant_color4", pxr::SdfValueTypeNames->Color4f);
  background.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.2f, 0.4f, 0.6f, 0.5f));
  foreground.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.0f, 0.25f, 1.0f, 0.75f));

  pxr::UsdShadeShader burn = shader("BurnColor4", "ND_burn_color4", pxr::SdfValueTypeNames->Color4f);
  ASSERT_TRUE(burn.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(background.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(burn.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(foreground.ConnectableAPI(), pxr::TfToken("out")));
  burn.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float).Set(0.5f);

  pxr::UsdShadeShader dodge = shader("DodgeColor4", "ND_dodge_color4", pxr::SdfValueTypeNames->Color4f);
  ASSERT_TRUE(dodge.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(burn.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(dodge.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(foreground.ConnectableAPI(), pxr::TfToken("out")));
  dodge.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float).Set(0.25f);

  pxr::UsdShadeShader convert_surface = shader(
      "ConvertSurface", "ND_convert_color4_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(convert_surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(dodge.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      convert_surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  for (const char *nodedef : {"ND_burn_color4", "ND_dodge_color4"}) {
    const auto it = std::find_if(source.nodes.begin(), source.nodes.end(), [&](const materialx::Node &node) {
      return node.nodedef == nodedef;
    });
    ASSERT_NE(it, source.nodes.end()) << nodedef;
    EXPECT_EQ(it->outputs.at("out"), materialx::Type::Color4);
  }

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : lowered.nodes) {
    nodes[node->name.string()] = node;
  }
  for (const char *name : {"BurnColor4", "DodgeColor4"}) {
    EXPECT_EQ(dynamic_cast<MixColorNode *>(nodes[name]), nullptr) << name;
    ASSERT_NE(dynamic_cast<CombineColorNode *>(nodes[name]), nullptr) << name;
    ASSERT_NE(dynamic_cast<MathNode *>(nodes[string(name) + ".Alpha.result"]), nullptr) << name;
  }
  EXPECT_EQ(nodes["DodgeColor4.Alpha.result"]->input("Value1")->link->parent->name,
            "DodgeColor4.Alpha.sum");
}

TEST(materialx_usdshade_reader, reads_and_lowers_dodge_color4_literal_operands)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::SdfPath root("/Looks/DodgeColor4Literals");
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, root.AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };

  pxr::UsdShadeShader dodge = shader("DodgeColor4", "ND_dodge_color4", pxr::SdfValueTypeNames->Color4f);
  dodge.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.2f, 0.4f, 0.6f, 0.5f));
  dodge.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.0f, 0.25f, 1.0f, 0.75f));
  dodge.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float).Set(0.5f);

  pxr::UsdShadeShader convert_surface = shader(
      "ConvertSurface", "ND_convert_color4_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(convert_surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(dodge.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      convert_surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const auto dodge_node = std::find_if(
      source.nodes.begin(), source.nodes.end(), [](const materialx::Node &node) {
        return node.nodedef == "ND_dodge_color4";
      });
  ASSERT_NE(dodge_node, source.nodes.end());
  EXPECT_TRUE(dodge_node->links.empty());
  EXPECT_EQ(dodge_node->float4_inputs.at("bg"), make_float4(0.2f, 0.4f, 0.6f, 0.5f));
  EXPECT_EQ(dodge_node->float4_inputs.at("fg"), make_float4(0.0f, 0.25f, 1.0f, 0.75f));
  EXPECT_FLOAT_EQ(dodge_node->inputs.at("mix"), 0.5f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : lowered.nodes) {
    nodes[node->name.string()] = node;
  }
  EXPECT_EQ(dynamic_cast<MixColorNode *>(nodes["DodgeColor4"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["DodgeColor4.Alpha.result"]), nullptr);
  EXPECT_EQ(nodes["DodgeColor4.Alpha.result"]->input("Value1")->link->parent->name,
            "DodgeColor4.Alpha.sum");
}

TEST(materialx_usdshade_reader, reads_and_lowers_burn_color4_literal_operands)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::SdfPath root("/Looks/BurnColor4Literals");
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, root.AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };

  pxr::UsdShadeShader burn = shader(
      "BurnColor4", "ND_burn_color4", pxr::SdfValueTypeNames->Color4f);
  burn.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.2f, 0.4f, 0.6f, 0.5f));
  burn.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.0f, 0.25f, 1.0f, 0.75f));
  burn.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float).Set(0.5f);

  pxr::UsdShadeShader convert_surface = shader(
      "ConvertSurface", "ND_convert_color4_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(convert_surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(burn.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      convert_surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const auto burn_node = std::find_if(
      source.nodes.begin(), source.nodes.end(), [](const materialx::Node &node) {
        return node.nodedef == "ND_burn_color4";
      });
  ASSERT_NE(burn_node, source.nodes.end());
  EXPECT_TRUE(burn_node->links.empty());
  EXPECT_EQ(burn_node->float4_inputs.at("bg"), make_float4(0.2f, 0.4f, 0.6f, 0.5f));
  EXPECT_EQ(burn_node->float4_inputs.at("fg"), make_float4(0.0f, 0.25f, 1.0f, 0.75f));
  EXPECT_FLOAT_EQ(burn_node->inputs.at("mix"), 0.5f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : lowered.nodes) {
    nodes[node->name.string()] = node;
  }
  EXPECT_EQ(dynamic_cast<MixColorNode *>(nodes["BurnColor4"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["BurnColor4.Alpha.result"]), nullptr);
  EXPECT_EQ(nodes["BurnColor4.Alpha.result"]->input("Value1")->link->parent->name,
            "BurnColor4.Alpha.sum");
}

TEST(materialx_usdshade_reader, reads_and_lowers_difference_color4_literal_operands)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::SdfPath root("/Looks/DifferenceColor4Literals");
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, root.AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };

  pxr::UsdShadeShader difference = shader(
      "DifferenceColor4", "ND_difference_color4", pxr::SdfValueTypeNames->Color4f);
  difference.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.2f, 0.4f, 0.6f, 0.5f));
  difference.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.7f, 0.5f, 0.3f, 0.8f));
  difference.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float).Set(0.5f);

  pxr::UsdShadeShader convert_surface = shader(
      "ConvertSurface", "ND_convert_color4_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(convert_surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(difference.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      convert_surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const auto difference_node = std::find_if(
      source.nodes.begin(), source.nodes.end(), [](const materialx::Node &node) {
        return node.nodedef == "ND_difference_color4";
      });
  ASSERT_NE(difference_node, source.nodes.end());
  EXPECT_TRUE(difference_node->links.empty());
  EXPECT_EQ(difference_node->float4_inputs.at("bg"), make_float4(0.2f, 0.4f, 0.6f, 0.5f));
  EXPECT_EQ(difference_node->float4_inputs.at("fg"), make_float4(0.7f, 0.5f, 0.3f, 0.8f));
  EXPECT_FLOAT_EQ(difference_node->inputs.at("mix"), 0.5f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : lowered.nodes) {
    nodes[node->name.string()] = node;
  }
  auto *rgb = dynamic_cast<MixColorNode *>(nodes["DifferenceColor4"]);
  ASSERT_NE(rgb, nullptr);
  EXPECT_EQ(rgb->get_blend_type(), NODE_MIX_DIFF);
  auto *alpha_blend = dynamic_cast<MixColorNode *>(nodes["DifferenceColor4.Alpha.blend"]);
  ASSERT_NE(alpha_blend, nullptr);
  EXPECT_EQ(alpha_blend->get_blend_type(), NODE_MIX_DIFF);
  EXPECT_EQ(alpha_blend->input("Factor")->link, nullptr);
}

TEST(materialx_usdshade_reader, reads_and_lowers_owned_alpha_composite_color4_literal_operands)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  const std::pair<const char *, const char *> cases[] = {{"MaskColor4", "ND_mask_color4"},
                                                         {"OverColor4", "ND_over_color4"}};
  int index = 0;
  for (const auto &[name, nodedef] : cases) {
    const pxr::SdfPath root(string("/Looks/OwnedAlphaCompositeLiterals") +
                            std::to_string(index++));
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
    const auto shader = [&](const char *shader_name,
                            const char *id,
                            const pxr::SdfValueTypeName &type) {
      pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
          stage, root.AppendChild(pxr::TfToken(shader_name)));
      result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      result.CreateOutput(pxr::TfToken("out"), type);
      return result;
    };

    pxr::UsdShadeShader composite = shader(name, nodedef, pxr::SdfValueTypeNames->Color4f);
    composite.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Color4f)
        .Set(pxr::GfVec4f(0.2f, 0.4f, 0.6f, 0.5f));
    composite.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Color4f)
        .Set(pxr::GfVec4f(0.7f, 0.5f, 0.3f, 0.8f));
    composite.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float).Set(0.5f);

    pxr::UsdShadeShader convert_surface = shader(
        "ConvertSurface", "ND_convert_color4_surfaceshader", pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(convert_surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                    .ConnectToSource(composite.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
        convert_surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph source;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error))
        << nodedef << ": " << error;
    const auto composite_node = std::find_if(
        source.nodes.begin(), source.nodes.end(), [&](const materialx::Node &node) {
          return node.nodedef == nodedef;
        });
    ASSERT_NE(composite_node, source.nodes.end()) << nodedef;
    EXPECT_TRUE(composite_node->links.empty()) << nodedef;
    EXPECT_EQ(composite_node->float4_inputs.at("bg"), make_float4(0.2f, 0.4f, 0.6f, 0.5f))
        << nodedef;
    EXPECT_EQ(composite_node->float4_inputs.at("fg"), make_float4(0.7f, 0.5f, 0.3f, 0.8f))
        << nodedef;
    EXPECT_FLOAT_EQ(composite_node->inputs.at("mix"), 0.5f) << nodedef;

    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(source, &lowered)) << nodedef;
    std::unordered_map<string, ShaderNode *> nodes;
    for (ShaderNode *node : lowered.nodes) {
      nodes[node->name.string()] = node;
    }
    ASSERT_NE(dynamic_cast<CombineColorNode *>(nodes[name]), nullptr) << nodedef;
    ASSERT_NE(dynamic_cast<MathNode *>(nodes[string(name) + ".Alpha.result"]), nullptr)
        << nodedef;
    if (string(nodedef) == "ND_mask_color4") {
      ASSERT_NE(dynamic_cast<MathNode *>(nodes["MaskColor4.Red.fg_alpha_mix"]), nullptr);
      EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(nodes["MaskColor4.Red.fg_alpha_mix"])->get_value1(),
                      0.8f);
    }
    else {
      ASSERT_NE(dynamic_cast<MathNode *>(nodes["OverColor4.Red.background_alpha_term"]), nullptr);
      EXPECT_FLOAT_EQ(dynamic_cast<MathNode *>(nodes["OverColor4.Red.background_alpha_term"])->get_value1(),
                      0.2f);
    }
  }
}

TEST(materialx_usdshade_reader, reads_and_lowers_alpha_aware_color4_compositing_operators)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::SdfPath root("/Looks/AlphaAwareColor4Compositing");
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, root.AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader background = shader(
      "Background", "ND_constant_color4", pxr::SdfValueTypeNames->Color4f);
  pxr::UsdShadeShader foreground = shader(
      "Foreground", "ND_constant_color4", pxr::SdfValueTypeNames->Color4f);
  pxr::UsdShadeShader factor = shader("Factor", "ND_constant_float", pxr::SdfValueTypeNames->Float);
  background.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.1f, 0.2f, 0.3f, 0.4f));
  foreground.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.7f, 0.5f, 0.3f, 0.8f));
  factor.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.35f);

  struct CompositeCase {
    const char *name;
    const char *nodedef;
  };
  const CompositeCase cases[] = {{"DisjointOverColor4", "ND_disjointover_color4"},
                                 {"InColor4", "ND_in_color4"},
                                 {"MaskColor4", "ND_mask_color4"},
                                 {"MatteColor4", "ND_matte_color4"},
                                 {"OutColor4", "ND_out_color4"},
                                 {"OverColor4", "ND_over_color4"}};
  std::vector<pxr::UsdShadeShader> composites;
  for (size_t index = 0; index < std::size(cases); index++) {
    pxr::UsdShadeShader composite = shader(
        cases[index].name, cases[index].nodedef, pxr::SdfValueTypeNames->Color4f);
    ASSERT_TRUE(composite.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Color4f)
                    .ConnectToSource((index == 0 ? background : composites.back()).ConnectableAPI(),
                                     pxr::TfToken("out")));
    ASSERT_TRUE(composite.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Color4f)
                    .ConnectToSource(foreground.ConnectableAPI(), pxr::TfToken("out")));
    if (index == std::size(cases) - 1) {
      ASSERT_TRUE(composite.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float)
                      .ConnectToSource(factor.ConnectableAPI(), pxr::TfToken("out")));
    }
    else {
      composite.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float).Set(0.5f);
    }
    composites.push_back(composite);
  }
  pxr::UsdShadeShader convert_surface = shader(
      "ConvertSurface", "ND_convert_color4_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(convert_surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(composites.back().ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      convert_surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  for (const CompositeCase &test_case : cases) {
    const auto it = std::find_if(source.nodes.begin(), source.nodes.end(), [&](const materialx::Node &node) {
      return node.nodedef == test_case.nodedef;
    });
    ASSERT_NE(it, source.nodes.end()) << test_case.nodedef;
    EXPECT_EQ(it->outputs.at("out"), materialx::Type::Color4);
  }

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : lowered.nodes) {
    nodes[node->name.string()] = node;
  }
  ASSERT_NE(dynamic_cast<ValueNode *>(nodes["Factor"]), nullptr);
  for (const CompositeCase &test_case : cases) {
    ASSERT_NE(dynamic_cast<CombineColorNode *>(nodes[test_case.name]), nullptr) << test_case.nodedef;
    ASSERT_NE(dynamic_cast<MathNode *>(nodes[string(test_case.name) + ".Alpha.result"]), nullptr)
        << test_case.nodedef;
  }
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["DisjointOverColor4.Red.over_limit"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["DisjointOverColor4.Alpha.composited_alpha"]), nullptr);
  EXPECT_EQ(nodes["OverColor4.Red.mixed_composite"]->input("Value2")->link,
            dynamic_cast<ValueNode *>(nodes["Factor"])->output("Value"));
}

TEST(materialx_usdshade_reader, reads_and_lowers_color4_compositing_defaults)
{
  /* stdlib_defs.mtlx gives the color4 compositing blend families zero fg/bg
   * defaults and a mix default. Missing authored inputs should therefore fold
   * to literal operands and lower(), not fail reader admission. */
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

  const std::pair<const char *, const char *> cases[] = {{"PlusColor4", "ND_plus_color4"},
                                                         {"MinusColor4", "ND_minus_color4"},
                                                         {"DifferenceColor4", "ND_difference_color4"},
                                                         {"BurnColor4", "ND_burn_color4"},
                                                         {"DodgeColor4", "ND_dodge_color4"},
                                                         {"ScreenColor4", "ND_screen_color4"},
                                                         {"OverlayColor4", "ND_overlay_color4"},
                                                         {"DisjointOverColor4", "ND_disjointover_color4"},
                                                         {"InColor4", "ND_in_color4"},
                                                         {"MaskColor4", "ND_mask_color4"},
                                                         {"MatteColor4", "ND_matte_color4"},
                                                         {"OutColor4", "ND_out_color4"},
                                                         {"OverColor4", "ND_over_color4"}};
  int index = 0;
  for (const auto &[name, nodedef] : cases) {
    const pxr::SdfPath root(string("/Looks/Color4CompositingDefaults") + std::to_string(index++));
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
    pxr::UsdShadeShader compositing = shader(root, name, nodedef, pxr::SdfValueTypeNames->Color4f);
    pxr::UsdShadeShader convert_surface = shader(
        root, "ConvertSurface", "ND_convert_color4_surfaceshader", pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(convert_surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                    .ConnectToSource(compositing.ConnectableAPI(), pxr::TfToken("out")));
    const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
        convert_surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph source;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
    const auto it = std::find_if(source.nodes.begin(), source.nodes.end(), [&](const materialx::Node &node) {
      return node.nodedef == nodedef;
    });
    ASSERT_NE(it, source.nodes.end()) << nodedef;
    EXPECT_EQ(it->float4_inputs.at("bg"), zero_float4()) << nodedef;
    EXPECT_EQ(it->float4_inputs.at("fg"), zero_float4()) << nodedef;
    EXPECT_FLOAT_EQ(it->inputs.at("mix"), 1.0f) << nodedef;

    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(source, &lowered));
  }
}

TEST(materialx_usdshade_reader, reads_color4_vector4_role_converts)
{
  /* Real stdlib mappings: stdlib_defs.mtlx declares the Color4/Vector4 role
   * casts plus Vector2/Vector3-to-Color4 siblings; stdlib_ng.mtlx implements
   * them with separate/combineN. The reader must preserve those typed nodedefs
   * rather than falling back to a generic color3 display convert. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Color4Vector4Casts"));
  const auto shader = [&](const char *name, const char *id) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/Color4Vector4Casts").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    return result;
  };

  pxr::UsdShadeShader surface = shader("Surface", "ND_standard_surface_surfaceshader");
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader color = shader("SourceColor4", "ND_constant_color4");
  color.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.1f, 0.2f, 0.3f, 0.4f));
  color.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);

  pxr::UsdShadeShader to_vector4 = shader("Color4ToVector4", "ND_convert_color4_vector4");
  ASSERT_TRUE(to_vector4.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(color.ConnectableAPI(), pxr::TfToken("out")));
  to_vector4.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
  pxr::UsdShadeShader to_color4 = shader("Vector4ToColor4", "ND_convert_vector4_color4");
  ASSERT_TRUE(to_color4.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(to_vector4.ConnectableAPI(), pxr::TfToken("out")));
  to_color4.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);

  pxr::UsdShadeShader to_vector2 = shader("Color4ToVector2", "ND_convert_color4_vector2");
  ASSERT_TRUE(to_vector2.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(to_color4.ConnectableAPI(), pxr::TfToken("out")));
  to_vector2.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader vector2_to_color4 = shader("Vector2ToColor4", "ND_convert_vector2_color4");
  ASSERT_TRUE(vector2_to_color4.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(to_vector2.ConnectableAPI(), pxr::TfToken("out")));
  vector2_to_color4.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
  pxr::UsdShadeShader vector2_color4_to_vector2 = shader("Vector2Color4ToVector2", "ND_convert_color4_vector2");
  ASSERT_TRUE(vector2_color4_to_vector2.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(vector2_to_color4.ConnectableAPI(), pxr::TfToken("out")));
  vector2_color4_to_vector2.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader vector2_to_vector3 = shader("Vector2ToVector3", "ND_convert_vector2_vector3");
  ASSERT_TRUE(vector2_to_vector3.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(vector2_color4_to_vector2.ConnectableAPI(), pxr::TfToken("out")));
  vector2_to_vector3.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);

  pxr::UsdShadeShader vector3_to_color4 = shader("Vector3ToColor4", "ND_convert_vector3_color4");
  ASSERT_TRUE(vector3_to_color4.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(vector2_to_vector3.ConnectableAPI(), pxr::TfToken("out")));
  vector3_to_color4.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
  pxr::UsdShadeShader to_vector3 = shader("Color4ToVector3", "ND_convert_color4_vector3");
  ASSERT_TRUE(to_vector3.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(vector3_to_color4.ConnectableAPI(), pxr::TfToken("out")));
  to_vector3.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);

  pxr::UsdShadeShader add_vectors = shader("AddVectors", "ND_add_vector3");
  ASSERT_TRUE(add_vectors.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(to_vector3.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(add_vectors.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(vector2_to_vector3.ConnectableAPI(), pxr::TfToken("out")));
  add_vectors.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader to_color3 = shader("Vector3ToColor3", "ND_convert_vector3_color3");
  ASSERT_TRUE(to_color3.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(add_vectors.ConnectableAPI(), pxr::TfToken("out")));
  to_color3.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(to_color3.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const auto find = [&](const char *name) {
    return std::find_if(source.nodes.begin(), source.nodes.end(), [&](const materialx::Node &node) {
      return node.name == name;
    });
  };
  ASSERT_NE(find("Color4ToVector4"), source.nodes.end());
  EXPECT_EQ(find("Color4ToVector4")->nodedef, "ND_convert_color4_vector4");
  ASSERT_NE(find("Vector4ToColor4"), source.nodes.end());
  EXPECT_EQ(find("Vector4ToColor4")->nodedef, "ND_convert_vector4_color4");
  ASSERT_NE(find("Color4ToVector3"), source.nodes.end());
  EXPECT_EQ(find("Color4ToVector3")->nodedef, "ND_convert_color4_vector3");
  ASSERT_NE(find("Color4ToVector2"), source.nodes.end());
  EXPECT_EQ(find("Color4ToVector2")->nodedef, "ND_convert_color4_vector2");
  ASSERT_NE(find("Vector2ToColor4"), source.nodes.end());
  EXPECT_EQ(find("Vector2ToColor4")->nodedef, "ND_convert_vector2_color4");
  ASSERT_NE(find("Vector3ToColor4"), source.nodes.end());
  EXPECT_EQ(find("Vector3ToColor4")->nodedef, "ND_convert_vector3_color4");

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
}

TEST(materialx_usdshade_reader, reads_literal_color4_to_vector2_convert)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/LiteralColor4ToVector2"));
  const auto shader = [&](const char *name, const char *id) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/LiteralColor4ToVector2").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    return result;
  };

  pxr::UsdShadeShader surface = shader("OpenPBR", "ND_open_pbr_surface_surfaceshader");
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader convert = shader("Color4ToVector2", "ND_convert_color4_vector2");
  convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.125f, 0.25f, 0.5f, 0.75f));
  convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader to_color3 = shader("Vector2ToColor3", "ND_convert_vector2_color3");
  ASSERT_TRUE(to_color3.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  to_color3.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(to_color3.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const auto found = std::find_if(source.nodes.begin(), source.nodes.end(), [](const materialx::Node &node) {
    return node.name == "Color4ToVector2";
  });
  ASSERT_NE(found, source.nodes.end());
  EXPECT_EQ(found->nodedef, "ND_convert_color4_vector2");
  EXPECT_EQ(found->float4_inputs.at("in"), make_float4(0.125f, 0.25f, 0.5f, 0.75f));
  EXPECT_FALSE(found->links.contains("in"));
  EXPECT_EQ(found->outputs.at("out"), materialx::Type::Vector2);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
}

TEST(materialx_usdshade_reader, reads_literal_vector_to_color4_role_converts)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/LiteralVectorColor4Casts"));
  const auto shader = [&](const char *name, const char *id) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/LiteralVectorColor4Casts").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    return result;
  };

  pxr::UsdShadeShader vector2_to_color4 = shader("Vector2ToColor4", "ND_convert_vector2_color4");
  vector2_to_color4.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.5f));
  vector2_to_color4.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);

  pxr::UsdShadeShader vector2_to_color3 = shader("Vector2ToColor3", "ND_convert_color4_color3");
  ASSERT_TRUE(vector2_to_color3.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(vector2_to_color4.ConnectableAPI(), pxr::TfToken("out")));
  vector2_to_color3.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  pxr::UsdShadeShader vector3_to_color4 = shader("Vector3ToColor4", "ND_convert_vector3_color4");
  vector3_to_color4.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.75f, 0.875f, 0.9375f));
  vector3_to_color4.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);

  pxr::UsdShadeShader vector3_to_color3 = shader("Vector3ToColor3", "ND_convert_color4_color3");
  ASSERT_TRUE(vector3_to_color3.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(vector3_to_color4.ConnectableAPI(), pxr::TfToken("out")));
  vector3_to_color3.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  pxr::UsdShadeShader add = shader("Add", "ND_add_color3");
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(vector2_to_color3.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(vector3_to_color3.ConnectableAPI(), pxr::TfToken("out")));
  add.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  pxr::UsdShadeShader surface = shader("OpenPBR", "ND_open_pbr_surface_surfaceshader");
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(add.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const auto find = [&](const char *name) {
    return std::find_if(source.nodes.begin(), source.nodes.end(), [&](const materialx::Node &node) {
      return node.name == name;
    });
  };
  ASSERT_NE(find("Vector2ToColor4"), source.nodes.end());
  ASSERT_NE(find("Vector3ToColor4"), source.nodes.end());
  EXPECT_EQ(find("Vector2ToColor4")->vector2_inputs.at("in"), make_float2(0.25f, 0.5f));
  EXPECT_EQ(find("Vector3ToColor4")->vector3_inputs.at("in"),
            make_float3(0.75f, 0.875f, 0.9375f));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
}

TEST(materialx_usdshade_reader, ceil_floor_sign_color4_read_sdk_zero_defaults_and_w)
{
  for (const char *id : {"ND_ceil_color4", "ND_floor_color4", "ND_sign_color4"}) {
    for (const int mode : {0, 1, 2, 3}) {
      const auto stage = pxr::UsdStage::CreateInMemory();
      auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/UnaryColor4Default"));
      auto tested = pxr::UsdShadeShader::Define(
          stage, material.GetPath().AppendChild(pxr::TfToken("Tested")));
      tested.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      tested.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
      const pxr::GfVec4f literal(-1.25f, 0.2f, -2.3f, 3.1f);
      if (mode != 0) {
        auto input = tested.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f);
        if (mode == 2) {
          input.Set(literal);
        }
        if (mode == 3) {
          auto producer = pxr::UsdShadeShader::Define(
              stage, material.GetPath().AppendChild(pxr::TfToken("Constant")));
          producer.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color4")));
          producer.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color4f).Set(literal);
          producer.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
          ASSERT_TRUE(input.ConnectToSource(producer.ConnectableAPI(), pxr::TfToken("out")));
        }
      }
      auto extract = pxr::UsdShadeShader::Define(
          stage, material.GetPath().AppendChild(pxr::TfToken("Extract")));
      extract.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_color4")));
      extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
      ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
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
          << id << " mode=" << mode << ": " << error;
      const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const auto &node) {
        return node.nodedef == id;
      });
      ASSERT_NE(found, graph.nodes.end());
      EXPECT_EQ(found->outputs.at("out"), materialx::Type::Color4);
      if (mode == 3) {
        EXPECT_EQ(found->links.count("in"), 1);
      }
      else {
        EXPECT_TRUE(found->links.empty());
        if (mode == 0) {
          EXPECT_TRUE(found->float4_inputs.empty());
        }
        else {
          const float4 value = found->float4_inputs.at("in");
          const pxr::GfVec4f expected = mode == 2 ? literal : pxr::GfVec4f(0.0f);
          EXPECT_FLOAT_EQ(value.x, expected[0]);
          EXPECT_FLOAT_EQ(value.y, expected[1]);
          EXPECT_FLOAT_EQ(value.z, expected[2]);
          EXPECT_FLOAT_EQ(value.w, expected[3]);
        }
      }
      ShaderGraph lowered;
      EXPECT_TRUE(materialx::lower(graph, &lowered, &error)) << id << " mode=" << mode << ": " << error;
      std::string after;
      ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&after));
      EXPECT_EQ(before, after);
    }
  }
}

TEST(materialx_usdshade_reader, ceil_floor_sign_color4_reject_invalid_authored_inputs)
{
  for (const char *id : {"ND_ceil_color4", "ND_floor_color4", "ND_sign_color4"}) {
    for (const int invalid : {0, 1, 2, 3, 4, 5}) {
      const auto stage = pxr::UsdStage::CreateInMemory();
      auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/InvalidColor4Default"));
      auto tested = pxr::UsdShadeShader::Define(
          stage, material.GetPath().AppendChild(pxr::TfToken("Tested")));
      tested.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      tested.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
      auto input = tested.CreateInput(
          pxr::TfToken("in"), invalid == 0 ? pxr::SdfValueTypeNames->Float4 :
                                             pxr::SdfValueTypeNames->Color4f);
      if (invalid == 0) {
        input.Set(pxr::GfVec4f(1.0f));
      }
      else if (invalid == 1) {
        input.GetAttr().Block();
      }
      else if (invalid == 2) {
        input.Set(pxr::GfVec4f(1.0f), pxr::UsdTimeCode(1.0));
      }
      else if (invalid == 3) {
        input.GetAttr().SetConnections({pxr::SdfPath("/Missing.outputs:out")});
      }
      else {
        input.Set(pxr::GfVec4f(invalid == 4 ? std::numeric_limits<float>::infinity() :
                                                std::numeric_limits<float>::quiet_NaN()));
      }
      auto extract = pxr::UsdShadeShader::Define(
          stage, material.GetPath().AppendChild(pxr::TfToken("Extract")));
      extract.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_color4")));
      extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
      ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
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

      materialx::Graph graph;
      graph.nodes.push_back({"sentinel", "unsupported"});
      string error;
      EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error)) << id << invalid;
      EXPECT_FALSE(error.empty()) << id << invalid;
      ASSERT_EQ(graph.nodes.size(), 1);
      EXPECT_EQ(graph.nodes[0].name, "sentinel");
    }
  }
}

CCL_NAMESPACE_END
