/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "testing/testing.h"

#include <cmath>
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

CCL_NAMESPACE_BEGIN

/* Reduced file-local copy of materialx_usdshade_reader_test.cpp's emission
 * fold-probe scaffolding (the original, with its CPU interpreter and the
 * integer/boolean observers, stays there for the integer-observer and
 * conditional tests): only the members the moved hsvadjust test uses, renamed
 * under the born-clean rule (the fold graph -> EmissionFoldGraph, the
 * emission probe -> EmissionFoldProbe). */
namespace {
/* Shared fold-observer scaffolding copied file-locally from
 * materialx_usdshade_reader_test.cpp (the original stays there for its many
 * other fold-observer tests); the probe below uses it in place of the god
 * TU's identical-bodied fold graph. */
class CombineVFConsumerGraph : public ShaderGraph {
 public:
  void fold_constants()
  {
    constant_fold(nullptr);
  }
};

struct EmissionFoldProbe {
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
  /* Returns false (with error) if reading or lowering refuses the graph; otherwise the
   * folded constant emission color, or NaN if the emission color stays linked. */
  bool evaluate(float3 *color, string *error)
  {
    materialx::Graph graph;
    if (!materialx::read_usdshade_graph(material, &graph, error)) {
      return false;
    }
    CombineVFConsumerGraph lowered;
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
};
}  // namespace

TEST(materialx_usdshade_reader, reads_canonical_k_float_contrast_links_and_dynamic_parameters)
{
  for (const bool dynamic_parameters : {false, true}) {
    const auto stage = pxr::UsdStage::CreateInMemory();
    const auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/Material"));
    const auto shader = [&](const char *name, const char *id) {
      auto node = pxr::UsdShadeShader::Define(
          stage, material.GetPath().AppendChild(pxr::TfToken(name)));
      node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      node.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
      return node;
    };
    const auto constant = [&](const char *name, const float value) {
      auto node = shader(name, "ND_constant_float");
      node.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(value);
      return node;
    };
    auto input = constant("Input", -0.25f);
    auto amount = constant("Amount", 0.5f);
    auto pivot = constant("Pivot", 0.5f);
    if (dynamic_parameters) {
      auto sum_amount = shader("SumAmount", "ND_add_float");
      auto sum_pivot = shader("SumPivot", "ND_add_float");
      for (auto sum : {sum_amount, sum_pivot}) {
        sum.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).Set(0.25f);
        sum.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(0.25f);
      }
      amount = sum_amount;
      pivot = sum_pivot;
    }
    auto contrast = shader("Contrast", "ND_contrast_float");
    ASSERT_TRUE(contrast.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(input.GetOutput(pxr::TfToken("out"))));
    ASSERT_TRUE(contrast.CreateInput(pxr::TfToken("amount"), pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(amount.GetOutput(pxr::TfToken("out"))));
    ASSERT_TRUE(contrast.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(pivot.GetOutput(pxr::TfToken("out"))));
    auto surface = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(
                                                         pxr::TfToken("Surface")));
    surface.CreateIdAttr(
        pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"),
                                    pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(contrast.GetOutput(pxr::TfToken("out"))));
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                    .ConnectToSource(surface.GetOutput(pxr::TfToken("out"))));

    materialx::Graph source;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
    const auto found = std::find_if(source.nodes.begin(), source.nodes.end(),
                                    [](const materialx::Node &node) {
                                      return node.nodedef == "ND_contrast_float";
                                    });
    ASSERT_NE(found, source.nodes.end());
    EXPECT_FLOAT_EQ(found->inputs.at("in"), -0.25f);
    for (const char *name : {"amount", "pivot"}) {
      if (dynamic_parameters) {
        EXPECT_EQ(found->links.at(name).type, materialx::Type::Float);
      }
      else {
        EXPECT_FLOAT_EQ(found->inputs.at(name), 0.5f);
      }
    }
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(source, &lowered)) << error;
  }
}

TEST(materialx_usdshade_reader, reads_and_lowers_remaining_contrast_adjustment_forms)
{
  /* Real stdlib adjustment nodedefs: these three were already admitted by the
   * shared contrast reader/lowerer but had no direct ledger-backed structural
   * coverage for their exact full-vs-FA parameter signatures. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ContrastBacklog"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/ContrastBacklog").AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };

  pxr::UsdShadeShader color = shader(
      "ColorContrast", "ND_contrast_color3", pxr::SdfValueTypeNames->Color3f);
  color.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.25f, 0.5f, 0.75f));
  color.CreateInput(pxr::TfToken("amount"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(1.5f, 2.0f, 2.5f));
  color.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.25f, 0.5f, 0.75f));

  pxr::UsdShadeShader vector2 = shader(
      "Vector2FAContrast", "ND_contrast_vector2FA", pxr::SdfValueTypeNames->Float2);
  vector2.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.75f));
  vector2.CreateInput(pxr::TfToken("amount"), pxr::SdfValueTypeNames->Float).Set(2.0f);
  vector2.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float).Set(0.5f);

  pxr::UsdShadeShader vector3 = shader(
      "Vector3Contrast", "ND_contrast_vector3", pxr::SdfValueTypeNames->Float3);
  vector3.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
  vector3.CreateInput(pxr::TfToken("amount"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(1.25f, 1.5f, 1.75f));
  vector3.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.25f, 0.5f, 0.75f));

  pxr::UsdShadeShader color_to_vector = shader(
      "ColorToVector", "ND_convert_color3_vector3", pxr::SdfValueTypeNames->Float3);
  ASSERT_TRUE(color_to_vector.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader vector2_to_vector3 = shader(
      "Vector2ToVector3", "ND_convert_vector2_vector3", pxr::SdfValueTypeNames->Float3);
  ASSERT_TRUE(vector2_to_vector3.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(vector2.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader add_a = shader("AddA", "ND_add_vector3", pxr::SdfValueTypeNames->Float3);
  ASSERT_TRUE(add_a.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(color_to_vector.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(add_a.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(vector2_to_vector3.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader add_b = shader("AddB", "ND_add_vector3", pxr::SdfValueTypeNames->Float3);
  ASSERT_TRUE(add_b.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(add_a.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(add_b.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(vector3.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader displacement = shader(
      "Displacement", "ND_displacement_vector3", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(displacement.CreateInput(pxr::TfToken("displacement"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(add_b.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateDisplacementOutput(context).ConnectToSource(displacement.ConnectableAPI(),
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
  const materialx::Node &color_node = find_node("ColorContrast");
  EXPECT_EQ(color_node.nodedef, "ND_contrast_color3");
  EXPECT_EQ(color_node.color3_inputs.at("amount"), make_float3(1.5f, 2.0f, 2.5f));
  const materialx::Node &vector2_node = find_node("Vector2FAContrast");
  EXPECT_EQ(vector2_node.nodedef, "ND_contrast_vector2FA");
  EXPECT_FLOAT_EQ(vector2_node.inputs.at("amount"), 2.0f);
  const materialx::Node &vector3_node = find_node("Vector3Contrast");
  EXPECT_EQ(vector3_node.nodedef, "ND_contrast_vector3");
  EXPECT_EQ(vector3_node.vector3_inputs.at("pivot"), make_float3(0.25f, 0.5f, 0.75f));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : lowered.nodes) {
    nodes[node->name.string()] = node;
  }
  EXPECT_NE(dynamic_cast<CombineColorNode *>(nodes["ColorContrast"]), nullptr);
  EXPECT_NE(dynamic_cast<CombineXYZNode *>(nodes["Vector2FAContrast"]), nullptr);
  EXPECT_NE(dynamic_cast<CombineXYZNode *>(nodes["Vector3Contrast"]), nullptr);
  EXPECT_NE(dynamic_cast<MathNode *>(nodes["ColorContrast.Green.multiply"]), nullptr);
  EXPECT_NE(dynamic_cast<MathNode *>(nodes["Vector2FAContrast.X.multiply"]), nullptr);
  EXPECT_NE(dynamic_cast<MathNode *>(nodes["Vector3Contrast.Z.multiply"]), nullptr);
}

TEST(materialx_usdshade_reader, reads_color4_adjustment_hsv_and_luminance_nodes)
{
  /* Real MaterialX stdlib_defs.mtlx adjustment nodedefs:
   * ND_rgbtohsv_color4 / ND_hsvtorgb_color4 convert RGB and force alpha to
   * 1.0 in genglsl/genosl; ND_luminance_color4 computes dot(in.rgb,
   * lumacoeffs) while preserving input alpha. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Color4Adjustment"));
  const auto shader = [&](const char *name,
                          const char *id,
                          const pxr::SdfValueTypeName &output_type) {
    pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/Color4Adjustment").AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), output_type);
    return node;
  };

  pxr::UsdShadeShader color = shader("Color", "ND_constant_color4", pxr::SdfValueTypeNames->Color4f);
  color.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.2f, 0.4f, 0.6f, 0.8f));

  pxr::UsdShadeShader rgb_to_hsv = shader(
      "RGBToHSV", "ND_rgbtohsv_color4", pxr::SdfValueTypeNames->Color4f);
  ASSERT_TRUE(rgb_to_hsv.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(color.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader hsv_to_rgb = shader(
      "HSVToRGB", "ND_hsvtorgb_color4", pxr::SdfValueTypeNames->Color4f);
  ASSERT_TRUE(hsv_to_rgb.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(rgb_to_hsv.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader luminance = shader(
      "Luminance", "ND_luminance_color4", pxr::SdfValueTypeNames->Color4f);
  ASSERT_TRUE(luminance.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(hsv_to_rgb.ConnectableAPI(), pxr::TfToken("out")));
  luminance.CreateInput(pxr::TfToken("lumacoeffs"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.2126f, 0.7152f, 0.0722f));

  pxr::UsdShadeShader convert = shader(
      "RGB", "ND_convert_color4_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(luminance.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const materialx::Node *read_luminance = nullptr;
  int adjustment_count = 0;
  for (const materialx::Node &node : graph.nodes) {
    adjustment_count += node.nodedef == "ND_rgbtohsv_color4" ||
                        node.nodedef == "ND_hsvtorgb_color4" ||
                        node.nodedef == "ND_luminance_color4";
    read_luminance = node.nodedef == "ND_luminance_color4" ? &node : read_luminance;
  }
  EXPECT_EQ(adjustment_count, 3);
  ASSERT_NE(read_luminance, nullptr);
  EXPECT_EQ(read_luminance->links.at("in").type, materialx::Type::Color4);
  EXPECT_EQ(read_luminance->color3_inputs.at("lumacoeffs"),
            make_float3(0.2126f, 0.7152f, 0.0722f));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_rgb_hsv_color3_literal_operands)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/RGBHSVColor3Literals"));
  const auto shader = [&](const char *name, const char *id) {
    pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
    return node;
  };

  pxr::UsdShadeShader rgb_to_hsv = shader("RGBToHSV", "ND_rgbtohsv_color3");
  rgb_to_hsv.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.25f, 0.5f, 0.75f));

  pxr::UsdShadeShader hsv_to_rgb = shader("HSVToRGB", "ND_hsvtorgb_color3");
  hsv_to_rgb.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.5f, 0.6666667f, 0.75f));

  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, material.GetPath().AppendChild(pxr::TfToken("OpenPBR")));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(rgb_to_hsv.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(hsv_to_rgb.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const materialx::Node *read_rgb_to_hsv = nullptr;
  const materialx::Node *read_hsv_to_rgb = nullptr;
  for (const materialx::Node &node : graph.nodes) {
    read_rgb_to_hsv = node.nodedef == "ND_rgbtohsv_color3" ? &node : read_rgb_to_hsv;
    read_hsv_to_rgb = node.nodedef == "ND_hsvtorgb_color3" ? &node : read_hsv_to_rgb;
  }
  ASSERT_NE(read_rgb_to_hsv, nullptr);
  EXPECT_EQ(read_rgb_to_hsv->color3_inputs.at("in"), make_float3(0.25f, 0.5f, 0.75f));
  EXPECT_FALSE(read_rgb_to_hsv->links.contains("in"));
  ASSERT_NE(read_hsv_to_rgb, nullptr);
  EXPECT_EQ(read_hsv_to_rgb->color3_inputs.at("in"), make_float3(0.5f, 0.6666667f, 0.75f));
  EXPECT_FALSE(read_hsv_to_rgb->links.contains("in"));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_saturate_color3_and_color4)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Saturate"));
  const auto shader = [&](const char *name,
                          const char *id,
                          const pxr::SdfValueTypeName &output_type) {
    pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), output_type);
    return node;
  };

  pxr::UsdShadeShader color = shader("Color", "ND_constant_color3", pxr::SdfValueTypeNames->Color3f);
  color.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.2f, 0.4f, 0.6f));
  pxr::UsdShadeShader saturate = shader("Saturate", "ND_saturate_color3", pxr::SdfValueTypeNames->Color3f);
  saturate.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.2f, 0.4f, 0.6f));
  saturate.CreateInput(pxr::TfToken("amount"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  saturate.CreateInput(pxr::TfToken("lumacoeffs"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.2126f, 0.7152f, 0.0722f));

  pxr::UsdShadeShader hsvadjust = shader("HSVAdjust", "ND_hsvadjust_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(hsvadjust.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(saturate.ConnectableAPI(), pxr::TfToken("out")));
  /* Public Houdini jade authors this vector3 amount with USD's Vector3f spelling. */
  hsvadjust.CreateInput(pxr::TfToken("amount"), pxr::SdfValueTypeNames->Vector3f)
      .Set(pxr::GfVec3f(0.125f, 0.5f, 1.25f));

  pxr::UsdShadeShader color4 = shader("Color4", "ND_constant_color4", pxr::SdfValueTypeNames->Color4f);
  color4.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.1f, 0.2f, 0.3f, 0.4f));
  pxr::UsdShadeShader saturate4 = shader("Saturate4", "ND_saturate_color4", pxr::SdfValueTypeNames->Color4f);
  ASSERT_TRUE(saturate4.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(color4.ConnectableAPI(), pxr::TfToken("out")));
  saturate4.CreateInput(pxr::TfToken("amount"), pxr::SdfValueTypeNames->Float).Set(0.75f);
  saturate4.CreateInput(pxr::TfToken("lumacoeffs"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.2722287f, 0.6740818f, 0.0536895f));

  pxr::UsdShadeShader hsvadjust4 = shader("HSVAdjust4", "ND_hsvadjust_color4", pxr::SdfValueTypeNames->Color4f);
  ASSERT_TRUE(hsvadjust4.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(saturate4.ConnectableAPI(), pxr::TfToken("out")));
  hsvadjust4.CreateInput(pxr::TfToken("amount"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.25f, 0.75f, 1.5f));

  pxr::UsdShadeShader convert = shader("RGB", "ND_convert_color4_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(hsvadjust4.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(hsvadjust.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const materialx::Node *read_saturate = nullptr;
  const materialx::Node *read_saturate4 = nullptr;
  for (const materialx::Node &node : graph.nodes) {
    read_saturate = node.nodedef == "ND_saturate_color3" ? &node : read_saturate;
    read_saturate4 = node.nodedef == "ND_saturate_color4" ? &node : read_saturate4;
  }
  ASSERT_NE(read_saturate, nullptr);
  EXPECT_EQ(read_saturate->color3_inputs.at("in"), make_float3(0.2f, 0.4f, 0.6f));
  EXPECT_FLOAT_EQ(read_saturate->inputs.at("amount"), 0.25f);
  const materialx::Node *read_hsvadjust = nullptr;
  const materialx::Node *read_hsvadjust4 = nullptr;
  for (const materialx::Node &node : graph.nodes) {
    read_hsvadjust = node.nodedef == "ND_hsvadjust_color3" ? &node : read_hsvadjust;
    read_hsvadjust4 = node.nodedef == "ND_hsvadjust_color4" ? &node : read_hsvadjust4;
  }
  ASSERT_NE(read_hsvadjust, nullptr);
  EXPECT_EQ(read_hsvadjust->links.at("in").type, materialx::Type::Color3);
  EXPECT_EQ(read_hsvadjust->vector3_inputs.at("amount"), make_float3(0.125f, 0.5f, 1.25f));
  ASSERT_NE(read_hsvadjust4, nullptr);
  EXPECT_EQ(read_hsvadjust4->links.at("in").type, materialx::Type::Color4);
  EXPECT_EQ(read_hsvadjust4->vector3_inputs.at("amount"), make_float3(0.25f, 0.75f, 1.5f));
  ASSERT_NE(read_saturate4, nullptr);
  EXPECT_EQ(read_saturate4->links.at("in").type, materialx::Type::Color4);
  EXPECT_FLOAT_EQ(read_saturate4->inputs.at("amount"), 0.75f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_saturate_color_defaults)
{
  /* stdlib_defs.mtlx gives ND_saturate_color3/color4 defaults for the input
   * color, amount, and lumacoeffs. Canonical USD may omit those inputs; the
   * reader must fold the defaults so lower() exercises its literal path rather
   * than failing admission with an unconnected-input error. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/SaturateDefaults"));
  const auto shader = [&](const char *name,
                          const char *id,
                          const pxr::SdfValueTypeName &output_type) {
    pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), output_type);
    return node;
  };

  pxr::UsdShadeShader saturate = shader(
      "Saturate", "ND_saturate_color3", pxr::SdfValueTypeNames->Color3f);
  pxr::UsdShadeShader saturate4 = shader(
      "Saturate4", "ND_saturate_color4", pxr::SdfValueTypeNames->Color4f);
  pxr::UsdShadeShader convert = shader(
      "RGB", "ND_convert_color4_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(saturate4.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(saturate.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const materialx::Node *read_saturate = nullptr;
  const materialx::Node *read_saturate4 = nullptr;
  for (const materialx::Node &node : source.nodes) {
    read_saturate = node.nodedef == "ND_saturate_color3" ? &node : read_saturate;
    read_saturate4 = node.nodedef == "ND_saturate_color4" ? &node : read_saturate4;
  }
  ASSERT_NE(read_saturate, nullptr);
  EXPECT_EQ(read_saturate->color3_inputs.at("in"), zero_float3());
  EXPECT_FLOAT_EQ(read_saturate->inputs.at("amount"), 1.0f);
  EXPECT_EQ(read_saturate->color3_inputs.at("lumacoeffs"),
            make_float3(0.2722287f, 0.6740818f, 0.0536895f));
  ASSERT_NE(read_saturate4, nullptr);
  EXPECT_EQ(read_saturate4->float4_inputs.at("in"), zero_float4());
  EXPECT_FLOAT_EQ(read_saturate4->inputs.at("amount"), 1.0f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_hsvadjust_color_defaults)
{
  /* ND_hsvadjust_color3/color4 default to black input and identity amount
   * (0, 1, 1). Missing authored inputs should therefore lower to the same
   * literal graph, not fail reader admission as an unconnected input. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/HSVAdjustDefaults"));
  const auto shader = [&](const char *name,
                          const char *id,
                          const pxr::SdfValueTypeName &output_type) {
    pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), output_type);
    return node;
  };

  pxr::UsdShadeShader hsvadjust = shader(
      "HSVAdjust", "ND_hsvadjust_color3", pxr::SdfValueTypeNames->Color3f);
  pxr::UsdShadeShader hsvadjust4 = shader(
      "HSVAdjust4", "ND_hsvadjust_color4", pxr::SdfValueTypeNames->Color4f);
  pxr::UsdShadeShader convert = shader(
      "RGB", "ND_convert_color4_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(hsvadjust4.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(hsvadjust.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const materialx::Node *read_hsvadjust = nullptr;
  const materialx::Node *read_hsvadjust4 = nullptr;
  for (const materialx::Node &node : source.nodes) {
    read_hsvadjust = node.nodedef == "ND_hsvadjust_color3" ? &node : read_hsvadjust;
    read_hsvadjust4 = node.nodedef == "ND_hsvadjust_color4" ? &node : read_hsvadjust4;
  }
  ASSERT_NE(read_hsvadjust, nullptr);
  EXPECT_EQ(read_hsvadjust->color3_inputs.at("in"), zero_float3());
  EXPECT_EQ(read_hsvadjust->vector3_inputs.at("amount"), make_float3(0.0f, 1.0f, 1.0f));
  ASSERT_NE(read_hsvadjust4, nullptr);
  EXPECT_EQ(read_hsvadjust4->float4_inputs.at("in"), zero_float4());
  EXPECT_EQ(read_hsvadjust4->vector3_inputs.at("amount"), make_float3(0.0f, 1.0f, 1.0f));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_luminance_color3_literal_input)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/LuminanceLiteral"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/LuminanceLiteral").AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };

  pxr::UsdShadeShader luminance = shader(
      "Luminance", "ND_luminance_color3", pxr::SdfValueTypeNames->Color3f);
  luminance.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.2f, 0.4f, 0.6f));
  luminance.CreateInput(pxr::TfToken("lumacoeffs"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.2126f, 0.7152f, 0.0722f));

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(luminance.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const materialx::Node *read_luminance = nullptr;
  for (const materialx::Node &node : source.nodes) {
    read_luminance = node.nodedef == "ND_luminance_color3" ? &node : read_luminance;
  }
  ASSERT_NE(read_luminance, nullptr);
  EXPECT_EQ(read_luminance->color3_inputs.at("in"), make_float3(0.2f, 0.4f, 0.6f));
  EXPECT_FALSE(read_luminance->links.contains("in"));
  EXPECT_EQ(read_luminance->color3_inputs.at("lumacoeffs"), make_float3(0.2126f, 0.7152f, 0.0722f));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_luminance_color_defaults)
{
  /* ND_luminance_color3/color4 declare defaults for both the input color and
   * lumacoeffs. Omitted authored inputs are legal MaterialX and must fold to
   * typed literals instead of failing reader admission. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/LuminanceDefaults"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };

  pxr::UsdShadeShader luminance = shader(
      "Luminance", "ND_luminance_color3", pxr::SdfValueTypeNames->Color3f);
  pxr::UsdShadeShader luminance4 = shader(
      "Luminance4", "ND_luminance_color4", pxr::SdfValueTypeNames->Color4f);
  pxr::UsdShadeShader convert = shader(
      "RGB", "ND_convert_color4_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(luminance4.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(luminance.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const materialx::Node *read_luminance = nullptr;
  const materialx::Node *read_luminance4 = nullptr;
  for (const materialx::Node &node : source.nodes) {
    read_luminance = node.nodedef == "ND_luminance_color3" ? &node : read_luminance;
    read_luminance4 = node.nodedef == "ND_luminance_color4" ? &node : read_luminance4;
  }
  ASSERT_NE(read_luminance, nullptr);
  EXPECT_EQ(read_luminance->color3_inputs.at("in"), zero_float3());
  EXPECT_EQ(read_luminance->color3_inputs.at("lumacoeffs"),
            make_float3(0.2722287f, 0.6740818f, 0.0536895f));
  ASSERT_NE(read_luminance4, nullptr);
  EXPECT_EQ(read_luminance4->float4_inputs.at("in"), zero_float4());
  EXPECT_EQ(read_luminance4->color3_inputs.at("lumacoeffs"),
            make_float3(0.2722287f, 0.6740818f, 0.0536895f));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_colorcorrect_color3_and_color4)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ColorCorrect"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/ColorCorrect").AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };
  const auto colorcorrect_inputs = [](pxr::UsdShadeShader &node) {
    node.CreateInput(pxr::TfToken("hue"), pxr::SdfValueTypeNames->Float).Set(0.125f);
    node.CreateInput(pxr::TfToken("saturation"), pxr::SdfValueTypeNames->Float).Set(0.5f);
    node.CreateInput(pxr::TfToken("gamma"), pxr::SdfValueTypeNames->Float).Set(1.0f);
    node.CreateInput(pxr::TfToken("lift"), pxr::SdfValueTypeNames->Float).Set(0.2f);
    node.CreateInput(pxr::TfToken("gain"), pxr::SdfValueTypeNames->Float).Set(1.25f);
    node.CreateInput(pxr::TfToken("contrast"), pxr::SdfValueTypeNames->Float).Set(1.5f);
    node.CreateInput(pxr::TfToken("contrastpivot"), pxr::SdfValueTypeNames->Float).Set(0.25f);
    node.CreateInput(pxr::TfToken("exposure"), pxr::SdfValueTypeNames->Float).Set(2.0f);
  };

  pxr::UsdShadeShader color = shader("Color", "ND_constant_color3", pxr::SdfValueTypeNames->Color3f);
  color.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.2f, 0.4f, 0.6f));
  pxr::UsdShadeShader correct = shader(
      "ColorCorrect", "ND_colorcorrect_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(correct.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color.ConnectableAPI(), pxr::TfToken("out")));
  colorcorrect_inputs(correct);

  pxr::UsdShadeShader correct4 = shader(
      "ColorCorrect4", "ND_colorcorrect_color4", pxr::SdfValueTypeNames->Color4f);
  correct4.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.1f, 0.2f, 0.3f, 0.4f));
  colorcorrect_inputs(correct4);

  pxr::UsdShadeShader convert = shader("RGB", "ND_convert_color4_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(correct4.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(correct.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const materialx::Node *read_colorcorrect = nullptr;
  const materialx::Node *read_colorcorrect4 = nullptr;
  for (const materialx::Node &node : source.nodes) {
    read_colorcorrect = node.nodedef == "ND_colorcorrect_color3" ? &node : read_colorcorrect;
    read_colorcorrect4 = node.nodedef == "ND_colorcorrect_color4" ? &node : read_colorcorrect4;
  }
  ASSERT_NE(read_colorcorrect, nullptr);
  EXPECT_EQ(read_colorcorrect->links.at("in").type, materialx::Type::Color3);
  EXPECT_FLOAT_EQ(read_colorcorrect->inputs.at("hue"), 0.125f);
  EXPECT_FLOAT_EQ(read_colorcorrect->inputs.at("contrast"), 1.5f);
  ASSERT_NE(read_colorcorrect4, nullptr);
  EXPECT_EQ(read_colorcorrect4->float4_inputs.at("in"), make_float4(0.1f, 0.2f, 0.3f, 0.4f));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : lowered.nodes) {
    nodes[node->name.string()] = node;
  }
  ASSERT_NE(dynamic_cast<SeparateColorNode *>(nodes["ColorCorrect.hsv.input"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["ColorCorrect.hsv.hue"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["ColorCorrect.hsv.hue.fract"]), nullptr);
  ASSERT_NE(dynamic_cast<CombineColorNode *>(nodes["ColorCorrect.hsv"]), nullptr);
  ASSERT_NE(dynamic_cast<MixNode *>(nodes["ColorCorrect"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["ColorCorrect4.Alpha"]), nullptr);
}

TEST(materialx_usdshade_reader, reads_and_lowers_colorcorrect_defaults)
{
  /* ND_colorcorrect_color3/color4 have defaults for their input color and all
   * scalar controls. Omitted authored inputs are valid MaterialX and must be
   * folded before lower(), not rejected as missing reader operands. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ColorCorrectDefaults"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };

  pxr::UsdShadeShader correct = shader(
      "ColorCorrect", "ND_colorcorrect_color3", pxr::SdfValueTypeNames->Color3f);
  pxr::UsdShadeShader correct4 = shader(
      "ColorCorrect4", "ND_colorcorrect_color4", pxr::SdfValueTypeNames->Color4f);
  pxr::UsdShadeShader convert = shader(
      "RGB", "ND_convert_color4_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(correct4.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(correct.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const materialx::Node *read_colorcorrect = nullptr;
  const materialx::Node *read_colorcorrect4 = nullptr;
  for (const materialx::Node &node : source.nodes) {
    read_colorcorrect = node.nodedef == "ND_colorcorrect_color3" ? &node : read_colorcorrect;
    read_colorcorrect4 = node.nodedef == "ND_colorcorrect_color4" ? &node : read_colorcorrect4;
  }
  ASSERT_NE(read_colorcorrect, nullptr);
  EXPECT_EQ(read_colorcorrect->color3_inputs.at("in"), make_float3(1.0f, 1.0f, 1.0f));
  EXPECT_FLOAT_EQ(read_colorcorrect->inputs.at("hue"), 0.0f);
  EXPECT_FLOAT_EQ(read_colorcorrect->inputs.at("saturation"), 1.0f);
  EXPECT_FLOAT_EQ(read_colorcorrect->inputs.at("gamma"), 1.0f);
  EXPECT_FLOAT_EQ(read_colorcorrect->inputs.at("contrastpivot"), 0.5f);
  ASSERT_NE(read_colorcorrect4, nullptr);
  EXPECT_EQ(read_colorcorrect4->float4_inputs.at("in"), make_float4(1.0f, 1.0f, 1.0f, 0.0f));
  EXPECT_FLOAT_EQ(read_colorcorrect4->inputs.at("gain"), 1.0f);
  EXPECT_FLOAT_EQ(read_colorcorrect4->inputs.at("exposure"), 0.0f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_luminance_color3_with_literal_coefficients)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  pxr::UsdShadeShader color = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Color"));
  pxr::UsdShadeShader luminance = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Luminance"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  color.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color3")));
  color.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.2f, 0.4f, 0.6f));
  color.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  luminance.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_luminance_color3")));
  luminance.CreateInput(pxr::TfToken("lumacoeffs"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.2126f, 0.7152f, 0.0722f));
  luminance.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(luminance.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(luminance.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ASSERT_EQ(graph.nodes.size(), 3);
  EXPECT_EQ(graph.nodes[1].nodedef, "ND_luminance_color3");
  EXPECT_EQ(graph.nodes[1].links.at("in").source_node, "Color");
  EXPECT_EQ(graph.nodes[1].outputs.at("out"), materialx::Type::Color3);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  VectorMathNode *dot = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    if (node->name == "Luminance.luminance") dot = dynamic_cast<VectorMathNode *>(node);
  }
  ASSERT_NE(dot, nullptr);
  EXPECT_EQ(dot->get_math_type(), NODE_VECTOR_MATH_DOT_PRODUCT);
}

TEST(materialx_usdshade_reader, rejects_luminance_color3_with_dynamic_coefficients_without_mutating_graph)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  pxr::UsdShadeShader color = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Color"));
  pxr::UsdShadeShader coefficients = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Coefficients"));
  pxr::UsdShadeShader luminance = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Luminance"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  for (pxr::UsdShadeShader shader : {color, coefficients}) {
    shader.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color3")));
    shader.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
        .Set(pxr::GfVec3f(0.2f, 0.4f, 0.6f));
    shader.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  }
  luminance.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_luminance_color3")));
  luminance.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(luminance.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(luminance.CreateInput(pxr::TfToken("lumacoeffs"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(coefficients.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(luminance.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  graph.nodes.push_back({"sentinel", "unsupported"});
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("lumacoeffs"), string::npos) << error;
  ASSERT_EQ(graph.nodes.size(), 1);
  EXPECT_EQ(graph.nodes[0].name, "sentinel");
}

TEST(materialx_usdshade_reader, reads_and_lowers_vector4_contrast_adjustment)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Vector4Contrast"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };
  pxr::UsdShadeShader surface = shader("OpenPBR");
  pxr::UsdShadeShader source = shader("Source");
  pxr::UsdShadeShader contrast = shader("Contrast");
  pxr::UsdShadeShader convert = shader("RGB");
  pxr::UsdShadeShader w = shader("W");

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  source.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector4")));
  source.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(0.2f, 0.4f, 0.6f, 0.8f));
  source.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
  contrast.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_contrast_vector4FA")));
  ASSERT_TRUE(contrast.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(source.ConnectableAPI(), pxr::TfToken("out")));
  contrast.CreateInput(pxr::TfToken("amount"), pxr::SdfValueTypeNames->Float).Set(1.5f);
  contrast.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  contrast.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
  convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector4_color3")));
  convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(contrast.ConnectableAPI(), pxr::TfToken("out")));
  w.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_vector4")));
  w.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
  w.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(w.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(contrast.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(w.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const materialx::Node *read_contrast = nullptr;
  for (const materialx::Node &node : graph.nodes) {
    read_contrast = node.nodedef == "ND_contrast_vector4FA" ? &node : read_contrast;
  }
  ASSERT_NE(read_contrast, nullptr);
  EXPECT_EQ(read_contrast->outputs.at("out"), materialx::Type::Vector4);
  EXPECT_EQ(read_contrast->links.at("in").type, materialx::Type::Vector4);
  EXPECT_FLOAT_EQ(read_contrast->inputs.at("amount"), 1.5f);
  EXPECT_FLOAT_EQ(read_contrast->inputs.at("pivot"), 0.25f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(principled, nullptr);
  ASSERT_NE(principled->input("Roughness")->link, nullptr);
  MathNode *w_result = dynamic_cast<MathNode *>(principled->input("Roughness")->link->parent);
  ASSERT_NE(w_result, nullptr);
  EXPECT_EQ(w_result->name.string().rfind(".W"), w_result->name.string().size() - 2);
  EXPECT_EQ(w_result->get_math_type(), NODE_MATH_ADD);
  EXPECT_FLOAT_EQ(w_result->get_value2(), 0.25f);
}

/* The contrast role-consumer scaffolding moved WITH its three tests (its only
 * users). */
namespace {
struct ContrastRoleConsumerFixture {
  pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Material"));
  pxr::UsdShadeShader operation;
  bool authored = true;

  pxr::UsdShadeShader shader(const char *name,
                            const char *id,
                            const pxr::SdfValueTypeName &type)
  {
    auto result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    authored &= bool(result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id))));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  }

  ContrastRoleConsumerFixture(const string &family,
                              const pxr::SdfValueTypeName &role,
                              const bool linked_input,
                              const bool default_parameters)
  {
    const bool color = family.find("color3") != string::npos;
    const bool scalar_parameters = family.find("FA") != string::npos;
    operation = shader("Operation", family.c_str(), role);
    auto input = operation.CreateInput(pxr::TfToken("in"), role);
    const pxr::GfVec3f value(-0.25f, 0.25f, 0.75f);
    if (linked_input) {
      auto source = shader("Source", color ? "ND_constant_color3" : "ND_constant_vector3", role);
      authored &= source.CreateInput(pxr::TfToken("value"), role).Set(value);
      authored &= input.ConnectToSource(source.GetOutput(pxr::TfToken("out")));
    }
    else {
      authored &= input.Set(value);
    }
    if (!default_parameters) {
      for (const char *name : {"pivot", "amount"}) {
        auto parameter = operation.CreateInput(
            pxr::TfToken(name), scalar_parameters ? pxr::SdfValueTypeNames->Float : role);
        authored &= scalar_parameters ? parameter.Set(0.5f) : parameter.Set(pxr::GfVec3f(0.5f));
      }
    }
    auto surface = shader("Surface", "ND_surface_unlit", pxr::SdfValueTypeNames->Token);
    authored &= surface.CreateInput(pxr::TfToken("emission"), pxr::SdfValueTypeNames->Float)
                    .Set(1.0f);
    authored &= surface.CreateInput(pxr::TfToken("opacity"), pxr::SdfValueTypeNames->Float)
                    .Set(1.0f);
    auto observed = operation.GetOutput(pxr::TfToken("out"));
    if (!color) {
      auto convert = shader("Observed", "ND_convert_vector3_color3", pxr::SdfValueTypeNames->Color3f);
      authored &= convert.CreateInput(pxr::TfToken("in"), role).ConnectToSource(observed);
      observed = convert.GetOutput(pxr::TfToken("out"));
    }
    authored &= surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f)
                    .ConnectToSource(observed);
    authored &= material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                    .ConnectToSource(surface.GetOutput(pxr::TfToken("out")));
  }
};

void expect_contrast_role_consumer(const ContrastRoleConsumerFixture &fixture,
                                   const float3 expected)
{
  ASSERT_TRUE(fixture.authored);
  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(fixture.material, &graph, &error)) << error;
  /* Reuse the existing native constant-fold observer, without rendered pixels. */
  CombineVFConsumerGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
  EmissionNode *emission = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    if (auto *candidate = dynamic_cast<EmissionNode *>(node)) {
      ASSERT_EQ(emission, nullptr);
      emission = candidate;
    }
  }
  ASSERT_NE(emission, nullptr);
  ASSERT_NE(emission->input("Color")->link, nullptr);
  ASSERT_NE(lowered.output()->input("Surface")->link, nullptr);
  lowered.fold_constants();
  ASSERT_EQ(emission->input("Color")->link, nullptr);
  EXPECT_EQ(emission->get_color(), expected);
  EXPECT_FLOAT_EQ(emission->get_strength(), 1.0f);
}

void expect_contrast_role_rejection(const ContrastRoleConsumerFixture &fixture,
                                    const char *port)
{
  ASSERT_TRUE(fixture.authored);
  string before;
  ASSERT_TRUE(fixture.stage->GetRootLayer()->ExportToString(&before));
  materialx::Graph graph;
  graph.nodes.push_back({"sentinel", "unsupported"});
  graph.nodes[0].vector3_inputs["retained"] = make_float3(1.0f, 2.0f, 3.0f);
  graph.has_displacement = true;
  graph.displacement.value = 0.42f;
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(fixture.material, &graph, &error));
  EXPECT_NE(error.find(port), string::npos) << error;
  ASSERT_EQ(graph.nodes.size(), 1u);
  EXPECT_EQ(graph.nodes[0].name, "sentinel");
  EXPECT_EQ(graph.nodes[0].nodedef, "unsupported");
  EXPECT_EQ(graph.nodes[0].vector3_inputs.at("retained"), make_float3(1.0f, 2.0f, 3.0f));
  EXPECT_TRUE(graph.has_displacement);
  EXPECT_FLOAT_EQ(graph.displacement.value, 0.42f);
  string after;
  ASSERT_TRUE(fixture.stage->GetRootLayer()->ExportToString(&after));
  EXPECT_EQ(after, before);
}
}  // namespace

TEST(materialx_usdshade_reader, contrast_vector3_roles_preserve_literal_linked_and_default_consumers)
{
  /* Case 1221: (.5 + (-.25,.25,.75 - .5) * .5) = (.125,.375,.625).
   * FA retains scalar parameters; connected main operands are supported while
   * connected parameters retain their existing literal-only boundary. */
  for (const string family : {"ND_contrast_vector3", "ND_contrast_vector3FA"}) {
    for (const auto &role : {pxr::SdfValueTypeNames->Float3, pxr::SdfValueTypeNames->Vector3f}) {
      for (const bool linked_input : {false, true}) {
        for (const bool default_parameters : {false, true}) {
          SCOPED_TRACE(family);
          SCOPED_TRACE(role.GetAsToken().GetString());
          SCOPED_TRACE(linked_input ? "linked main operand" : "literal main operand");
          SCOPED_TRACE(default_parameters ? "SDK default parameters" : "explicit parameters");
          ContrastRoleConsumerFixture fixture(family, role, linked_input, default_parameters);
          expect_contrast_role_consumer(fixture, default_parameters ?
              make_float3(-0.25f, 0.25f, 0.75f) : make_float3(0.125f, 0.375f, 0.625f));
        }
      }
    }
  }
}

TEST(materialx_usdshade_reader, contrast_vector3_wrong_parameter_roles_and_links_reject_transactionally)
{
  for (const string family : {"ND_contrast_vector3", "ND_contrast_vector3FA"}) {
    const bool scalar = family.find("FA") != string::npos;
    for (const char *port : {"pivot", "amount"}) {
      for (const auto &wrong : {pxr::SdfValueTypeNames->Color3f,
                                pxr::SdfValueTypeNames->Normal3f,
                                scalar ? pxr::SdfValueTypeNames->Vector3f :
                                         pxr::SdfValueTypeNames->Float}) {
        SCOPED_TRACE(family);
        SCOPED_TRACE(port);
        SCOPED_TRACE(wrong.GetAsToken().GetString());
        ContrastRoleConsumerFixture fixture(family, pxr::SdfValueTypeNames->Float3, false, false);
        ASSERT_TRUE(fixture.operation.GetPrim().RemoveProperty(pxr::TfToken(string("inputs:") + port)));
        auto damaged = fixture.operation.CreateInput(pxr::TfToken(port), wrong);
        ASSERT_TRUE(wrong == pxr::SdfValueTypeNames->Float ? damaged.Set(0.5f) :
                                                          damaged.Set(pxr::GfVec3f(0.5f)));
        expect_contrast_role_rejection(fixture, port);
      }
      ContrastRoleConsumerFixture linked(family, pxr::SdfValueTypeNames->Float3, false, false);
      auto source = linked.shader("Parameter", scalar ? "ND_constant_float" : "ND_constant_vector3",
                                  scalar ? pxr::SdfValueTypeNames->Float : pxr::SdfValueTypeNames->Float3);
      auto value = source.CreateInput(pxr::TfToken("value"),
                                      scalar ? pxr::SdfValueTypeNames->Float : pxr::SdfValueTypeNames->Float3);
      ASSERT_TRUE(scalar ? value.Set(0.5f) : value.Set(pxr::GfVec3f(0.5f)));
      ASSERT_TRUE(linked.operation.GetInput(pxr::TfToken(port))
                      .ConnectToSource(source.GetOutput(pxr::TfToken("out"))));
      expect_contrast_role_rejection(linked, "literal parameter");
    }
  }
}

TEST(materialx_usdshade_reader, contrast_color3_parameter_roles_remain_distinct_from_vector3)
{
  ContrastRoleConsumerFixture valid("ND_contrast_color3", pxr::SdfValueTypeNames->Color3f, false, false);
  expect_contrast_role_consumer(valid, make_float3(0.125f, 0.375f, 0.625f));
  for (const char *port : {"pivot", "amount"}) {
    for (const auto &wrong : {pxr::SdfValueTypeNames->Float3, pxr::SdfValueTypeNames->Vector3f}) {
      SCOPED_TRACE(port);
      SCOPED_TRACE(wrong.GetAsToken().GetString());
      ContrastRoleConsumerFixture fixture("ND_contrast_color3", pxr::SdfValueTypeNames->Color3f, false, false);
      ASSERT_TRUE(fixture.operation.GetPrim().RemoveProperty(pxr::TfToken(string("inputs:") + port)));
      ASSERT_TRUE(fixture.operation.CreateInput(pxr::TfToken(port), wrong).Set(pxr::GfVec3f(0.5f)));
      expect_contrast_role_rejection(fixture, port);
    }
  }
}

TEST(materialx_usdshade_reader, reads_and_lowers_contrast_adjustment_defaults)
{
  /* stdlib_defs.mtlx gives every contrast input a literal default.  Missing
   * authored inputs are valid MaterialX and must be folded by the reader so
   * lower() exercises its literal path instead of failing admission as an
   * unconnected operand. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ContrastDefaults"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };

  struct ContrastCase {
    const char *name;
    const char *nodedef;
    pxr::SdfValueTypeName type;
    materialx::Type output_type;
  };
  const ContrastCase cases[] = {
      {"ContrastFloat", "ND_contrast_float", pxr::SdfValueTypeNames->Float, materialx::Type::Float},
      {"ContrastColor3", "ND_contrast_color3", pxr::SdfValueTypeNames->Color3f, materialx::Type::Color3},
      {"ContrastColor3FA", "ND_contrast_color3FA", pxr::SdfValueTypeNames->Color3f, materialx::Type::Color3},
      {"ContrastColor4", "ND_contrast_color4", pxr::SdfValueTypeNames->Color4f, materialx::Type::Color4},
      {"ContrastColor4FA", "ND_contrast_color4FA", pxr::SdfValueTypeNames->Color4f, materialx::Type::Color4},
      {"ContrastVector2", "ND_contrast_vector2", pxr::SdfValueTypeNames->Float2, materialx::Type::Vector2},
      {"ContrastVector2FA", "ND_contrast_vector2FA", pxr::SdfValueTypeNames->Float2, materialx::Type::Vector2},
      {"ContrastVector3", "ND_contrast_vector3", pxr::SdfValueTypeNames->Float3, materialx::Type::Vector3},
      {"ContrastVector3FA", "ND_contrast_vector3FA", pxr::SdfValueTypeNames->Float3, materialx::Type::Vector3},
      {"ContrastVector4", "ND_contrast_vector4", pxr::SdfValueTypeNames->Float4, materialx::Type::Vector4},
      {"ContrastVector4FA", "ND_contrast_vector4FA", pxr::SdfValueTypeNames->Float4, materialx::Type::Vector4}};

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  vector<materialx::SelectedOutput> selected;
  for (const ContrastCase &test_case : cases) {
    const pxr::UsdShadeShader contrast = shader(test_case.name, test_case.nodedef, test_case.type);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken(test_case.name), test_case.type)
                    .ConnectToSource(contrast.ConnectableAPI(), pxr::TfToken("out")))
        << test_case.nodedef;
    selected.push_back(
        {contrast.GetPath().GetString(), test_case.nodedef, "out", test_case.output_type});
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
    if (node.nodedef == "ND_contrast_float") {
      EXPECT_FLOAT_EQ(node.inputs.at("in"), 0.0f);
      EXPECT_FLOAT_EQ(node.inputs.at("amount"), 1.0f);
      EXPECT_FLOAT_EQ(node.inputs.at("pivot"), 0.5f);
    }
    else if (node.nodedef == "ND_contrast_color3") {
      EXPECT_EQ(node.color3_inputs.at("in"), zero_float3());
      EXPECT_EQ(node.color3_inputs.at("amount"), make_float3(1.0f));
      EXPECT_EQ(node.color3_inputs.at("pivot"), make_float3(0.5f));
    }
    else if (node.nodedef == "ND_contrast_color3FA") {
      EXPECT_EQ(node.color3_inputs.at("in"), zero_float3());
      EXPECT_FLOAT_EQ(node.inputs.at("amount"), 1.0f);
      EXPECT_FLOAT_EQ(node.inputs.at("pivot"), 0.5f);
    }
    else if (node.nodedef == "ND_contrast_color4") {
      EXPECT_EQ(node.float4_inputs.at("in"), zero_float4());
      EXPECT_EQ(node.float4_inputs.at("amount"), make_float4(1.0f));
      EXPECT_EQ(node.float4_inputs.at("pivot"), make_float4(0.5f));
    }
    else if (node.nodedef == "ND_contrast_vector2") {
      EXPECT_EQ(node.vector2_inputs.at("in"), make_float2(0.0f));
      EXPECT_EQ(node.vector2_inputs.at("amount"), make_float2(1.0f));
      EXPECT_EQ(node.vector2_inputs.at("pivot"), make_float2(0.5f));
    }
    else if (node.nodedef == "ND_contrast_vector3") {
      EXPECT_EQ(node.vector3_inputs.at("in"), zero_float3());
      EXPECT_EQ(node.vector3_inputs.at("amount"), make_float3(1.0f));
      EXPECT_EQ(node.vector3_inputs.at("pivot"), make_float3(0.5f));
    }
    else if (node.nodedef == "ND_contrast_vector4") {
      EXPECT_EQ(node.vector4_inputs.at("in"), zero_float4());
      EXPECT_EQ(node.vector4_inputs.at("amount"), make_float4(1.0f));
      EXPECT_EQ(node.vector4_inputs.at("pivot"), make_float4(0.5f));
    }
  }

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_rgb_hsv_color3_round_trip)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/HsvRoundTrip"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/HsvRoundTrip/OpenPBR"));
  pxr::UsdShadeShader color = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/HsvRoundTrip/Color"));
  pxr::UsdShadeShader rgb_to_hsv = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/HsvRoundTrip/RgbToHsv"));
  pxr::UsdShadeShader hsv_to_rgb = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/HsvRoundTrip/HsvToRgb"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  color.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color3")));
  color.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f).Set(
      pxr::GfVec3f(0.2f, 0.6f, 0.8f));
  color.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  rgb_to_hsv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_rgbtohsv_color3")));
  ASSERT_TRUE(rgb_to_hsv.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color.ConnectableAPI(), pxr::TfToken("out")));
  rgb_to_hsv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  hsv_to_rgb.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_hsvtorgb_color3")));
  ASSERT_TRUE(hsv_to_rgb.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(rgb_to_hsv.ConnectableAPI(), pxr::TfToken("out")));
  hsv_to_rgb.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(hsv_to_rgb.ConnectableAPI(), pxr::TfToken("out")));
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
  EXPECT_EQ(find_node("RgbToHsv").nodedef, "ND_rgbtohsv_color3");
  EXPECT_EQ(find_node("HsvToRgb").nodedef, "ND_hsvtorgb_color3");

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_cmlib_colortransform_color3_and_color4)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ColorTransform"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/ColorTransform/OpenPBR"));
  pxr::UsdShadeShader color = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/ColorTransform/Color"));
  pxr::UsdShadeShader srgb = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/ColorTransform/SrgbTexture"));
  pxr::UsdShadeShader color4 = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/ColorTransform/Color4"));
  pxr::UsdShadeShader display_p3 = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/ColorTransform/DisplayP3"));
  pxr::UsdShadeShader extract = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/ColorTransform/ExtractAlpha"));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  color.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color3")));
  color.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f).Set(
      pxr::GfVec3f(0.2f, 0.5f, 0.8f));
  color.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  srgb.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_srgb_texture_to_lin_rec709_color3")));
  srgb.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.2f, 0.5f, 0.8f));
  srgb.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(srgb.ConnectableAPI(), pxr::TfToken("out")));

  color4.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color4")));
  color4.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color4f).Set(
      pxr::GfVec4f(0.25f, 0.5f, 0.75f, 0.875f));
  color4.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
  display_p3.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_srgb_displayp3_to_lin_rec709_color4")));
  ASSERT_TRUE(display_p3.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(color4.ConnectableAPI(), pxr::TfToken("out")));
  display_p3.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
  extract.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_color4")));
  ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(display_p3.ConnectableAPI(), pxr::TfToken("out")));
  extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
  extract.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission_luminance"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));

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
  EXPECT_EQ(find_node("SrgbTexture").nodedef, "ND_srgb_texture_to_lin_rec709_color3");
  EXPECT_EQ(find_node("SrgbTexture").color3_inputs.at("in"), make_float3(0.2f, 0.5f, 0.8f));
  EXPECT_EQ(find_node("DisplayP3").nodedef, "ND_srgb_displayp3_to_lin_rec709_color4");
  EXPECT_EQ(find_node("DisplayP3").links.at("in").source_node, "Color4");

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, hsvadjust_linked_amount_matches_literal_amount)
{
  const struct {
    pxr::GfVec4f in;
    pxr::GfVec3f amount;
  } cases[] = {{pxr::GfVec4f(1.0f, 0.0f, 0.0f, 0.2f), pxr::GfVec3f(1.0f / 3.0f, 1.0f, 1.0f)},
               {pxr::GfVec4f(0.25f, 0.5f, 0.75f, 0.4f), pxr::GfVec3f(-0.2f, 0.5f, 1.25f)},
               {pxr::GfVec4f(0.8f, 0.2f, 0.6f, 0.7f), pxr::GfVec3f(1.2f, 1.5f, 0.6f)}};
  for (const bool color4 : {true, false}) {
    for (const auto &test : cases) {
      float3 results[2];
      for (const bool linked : {false, true}) {
        SCOPED_TRACE(string(color4 ? "color4" : "color3") + (linked ? " linked" : " literal"));
        EmissionFoldProbe probe;
        const pxr::SdfValueTypeName type = color4 ? pxr::SdfValueTypeNames->Color4f :
                                                    pxr::SdfValueTypeNames->Color3f;
        pxr::UsdShadeShader tested = probe.shader(
            "Tested", color4 ? "ND_hsvadjust_color4" : "ND_hsvadjust_color3", type);
        if (color4) {
          tested.CreateInput(pxr::TfToken("in"), type).Set(test.in);
        }
        else {
          tested.CreateInput(pxr::TfToken("in"), type)
              .Set(pxr::GfVec3f(test.in[0], test.in[1], test.in[2]));
        }
        pxr::UsdShadeInput amount = tested.CreateInput(pxr::TfToken("amount"),
                                                       pxr::SdfValueTypeNames->Vector3f);
        if (linked) {
          pxr::UsdShadeShader constant = probe.shader("Amount", "ND_constant_vector3",
                                                      pxr::SdfValueTypeNames->Vector3f);
          constant.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Vector3f)
              .Set(test.amount);
          ASSERT_TRUE(amount.ConnectToSource(constant.GetOutput(pxr::TfToken("out"))));
        }
        else {
          amount.Set(test.amount);
        }
        if (color4) {
          pxr::UsdShadeShader rgb = probe.shader("Observed", "ND_convert_color4_color3",
                                                 pxr::SdfValueTypeNames->Color3f);
          rgb.CreateInput(pxr::TfToken("in"), type)
              .ConnectToSource(tested.GetOutput(pxr::TfToken("out")));
          probe.observe_color3(rgb);
        }
        else {
          probe.observe_color3(tested);
        }
        string error;
        ASSERT_TRUE(probe.evaluate(&results[linked], &error)) << error;
        ASSERT_FALSE(std::isnan(results[linked].x));
      }
      EXPECT_NEAR(results[1].x, results[0].x, 1e-5f);
      EXPECT_NEAR(results[1].y, results[0].y, 1e-5f);
      EXPECT_NEAR(results[1].z, results[0].z, 1e-5f);
    }
  }
  /* Red with hue + 1/3 is green (MaterialX hue is in [0, 1)). */
  EmissionFoldProbe probe;
  pxr::UsdShadeShader tested = probe.shader("Tested", "ND_hsvadjust_color3",
                                            pxr::SdfValueTypeNames->Color3f);
  tested.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(1.0f, 0.0f, 0.0f));
  pxr::UsdShadeShader constant = probe.shader("Amount", "ND_constant_vector3",
                                              pxr::SdfValueTypeNames->Vector3f);
  constant.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Vector3f)
      .Set(pxr::GfVec3f(1.0f / 3.0f, 1.0f, 1.0f));
  tested.CreateInput(pxr::TfToken("amount"), pxr::SdfValueTypeNames->Vector3f)
      .ConnectToSource(constant.GetOutput(pxr::TfToken("out")));
  probe.observe_color3(tested);
  float3 value;
  string error;
  ASSERT_TRUE(probe.evaluate(&value, &error)) << error;
  EXPECT_NEAR(value.x, 0.0f, 1e-5f);
  EXPECT_NEAR(value.y, 1.0f, 1e-5f);
  EXPECT_NEAR(value.z, 0.0f, 1e-5f);
}

TEST(materialx_usdshade_reader, reads_and_lowers_premult_unpremult_color4)
{
  /* Real MaterialX sources: stdlib_defs.mtlx declares ND_premult_color4 and
   * ND_unpremult_color4 as compositing color4 nodes; genosl implementation
   * registry binds them to mx_premult_color4/mx_unpremult_color4. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/PremultMaterial"));
  const auto shader = [&](const char *name, const char *id) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/PremultMaterial").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);
    return result;
  };

  pxr::UsdShadeShader color = shader("Color", "ND_constant_color4");
  color.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.2f, 0.4f, 0.6f, 0.5f));

  pxr::UsdShadeShader premult = shader("Premult", "ND_premult_color4");
  ASSERT_TRUE(premult.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(color.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader unpremult = shader("Unpremult", "ND_unpremult_color4");
  ASSERT_TRUE(unpremult.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(premult.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader convert = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/PremultMaterial/Convert"));
  convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_color4_color3")));
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(unpremult.ConnectableAPI(), pxr::TfToken("out")));
  convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/PremultMaterial/OpenPBR"));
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
  const materialx::Node *read_premult = nullptr;
  const materialx::Node *read_unpremult = nullptr;
  for (const materialx::Node &node : graph.nodes) {
    read_premult = node.nodedef == "ND_premult_color4" ? &node : read_premult;
    read_unpremult = node.nodedef == "ND_unpremult_color4" ? &node : read_unpremult;
  }
  ASSERT_NE(read_premult, nullptr);
  ASSERT_NE(read_unpremult, nullptr);
  EXPECT_EQ(read_premult->links.at("in").type, materialx::Type::Color4);
  EXPECT_EQ(read_unpremult->links.at("in").source_node, read_premult->name);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  MathNode *unpremult_result = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    unpremult_result = node->name == "Unpremult.Red.result" ? dynamic_cast<MathNode *>(node) :
                                                              unpremult_result;
  }
  ASSERT_NE(unpremult_result, nullptr);
  EXPECT_EQ(unpremult_result->get_math_type(), NODE_MATH_ADD);
}

TEST(materialx_usdshade_reader, reads_and_lowers_premult_unpremult_color4_defaults)
{
  /* stdlib_defs.mtlx gives ND_premult_color4 and ND_unpremult_color4 a
   * color4(0, 0, 0, 1) default for input 'in'. Canonical USD may omit that
   * input, so the reader must admit the literal default and still drive
   * lower() through the color4 literal path. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/PremultDefaults"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/PremultDefaults").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };

  pxr::UsdShadeShader premult = shader(
      "Premult", "ND_premult_color4", pxr::SdfValueTypeNames->Color4f);
  pxr::UsdShadeShader unpremult = shader(
      "Unpremult", "ND_unpremult_color4", pxr::SdfValueTypeNames->Color4f);
  pxr::UsdShadeShader convert = shader(
      "Convert", "ND_convert_color4_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(unpremult.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader emission_convert = shader(
      "EmissionConvert", "ND_convert_color4_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(emission_convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(premult.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(emission_convert.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const materialx::Node *read_premult = nullptr;
  const materialx::Node *read_unpremult = nullptr;
  for (const materialx::Node &node : source.nodes) {
    read_premult = node.nodedef == "ND_premult_color4" ? &node : read_premult;
    read_unpremult = node.nodedef == "ND_unpremult_color4" ? &node : read_unpremult;
  }
  ASSERT_NE(read_premult, nullptr);
  ASSERT_NE(read_unpremult, nullptr);
  EXPECT_EQ(read_premult->float4_inputs.at("in"), make_float4(0.0f, 0.0f, 0.0f, 1.0f));
  EXPECT_EQ(read_unpremult->float4_inputs.at("in"), make_float4(0.0f, 0.0f, 0.0f, 1.0f));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
}

CCL_NAMESPACE_END
