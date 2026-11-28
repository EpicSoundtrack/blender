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
 * fold-probe scaffolding (the original, with its CPU interpreter and its
 * other observers, stays there for the remaining observer tests): only the
 * members the moved integer-arm fold tests use, renamed under the born-clean
 * rule (the fold graph -> ConditionalFoldGraph, the emission probe ->
 * IntegerObserverProbe). */
namespace {
class ConditionalFoldGraph : public ShaderGraph {
 public:
  void fold_constants()
  {
    constant_fold(nullptr);
  }
};

struct IntegerObserverProbe {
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
    ConditionalFoldGraph lowered;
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

/* Copied file-locally from materialx_usdshade_reader_test.cpp (the originals
 * stay there for the hair/gltf/lama fixture tests): USDA fixture helpers. */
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

TEST(materialx_usdshade_reader, reads_switch_vector4_integer_selected_connected_arm)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/SwitchVector4I"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader source = shader("VectorSource");
  source.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector4")));
  source.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(1.125f, 2.125f, 3.125f, 4.125f));
  source.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);

  pxr::UsdShadeShader switch_node = shader("VectorSwitchI");
  switch_node.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_switch_vector4I")));
  switch_node.CreateInput(pxr::TfToken("which"), pxr::SdfValueTypeNames->Int).Set(0);
  ASSERT_TRUE(switch_node.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(source.ConnectableAPI(), pxr::TfToken("out")));
  switch_node.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);

  pxr::UsdShadeShader surface = shader("Surface");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector4_surfaceshader")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(switch_node.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto read_switch = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
    return node.name == "VectorSwitchI";
  });
  ASSERT_NE(read_switch, graph.nodes.end());
  EXPECT_EQ(read_switch->int_inputs.at("which"), 0);
  ASSERT_TRUE(read_switch->links.contains("in1"));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_switch_vector4_selected_link)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/SwitchVector4Link"));

  pxr::UsdShadeShader constant = pxr::UsdShadeShader::Define(
      stage, material.GetPath().AppendChild(pxr::TfToken("Vector4Source")));
  constant.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector4")));
  constant.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(0.1f, 0.2f, 0.3f, 0.4f));
  constant.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);

  pxr::UsdShadeShader selector = pxr::UsdShadeShader::Define(
      stage, material.GetPath().AppendChild(pxr::TfToken("Vector4Switch")));
  selector.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_switch_vector4")));
  selector.CreateInput(pxr::TfToken("which"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  ASSERT_TRUE(selector.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(constant.ConnectableAPI(), pxr::TfToken("out")));
  selector.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);

  pxr::UsdShadeShader convert = pxr::UsdShadeShader::Define(
      stage, material.GetPath().AppendChild(pxr::TfToken("RGB")));
  convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector4_color3")));
  convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(selector.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, material.GetPath().AppendChild(pxr::TfToken("OpenPBR")));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto switch_node = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
    return node.nodedef == "ND_switch_vector4";
  });
  ASSERT_NE(switch_node, graph.nodes.end());
  EXPECT_EQ(switch_node->links.at("in1").type, materialx::Type::Vector4);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_switch_selected_connected_arms)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/SwitchSelectedLinks"));
  const auto shader = [&](const char *name,
                          const char *id,
                          const pxr::SdfValueTypeName &output_type) {
    pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), output_type);
    return node;
  };

  pxr::UsdShadeShader float_source = shader("FloatSource", "ND_constant_float", pxr::SdfValueTypeNames->Float);
  float_source.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  pxr::UsdShadeShader color_source = shader("ColorSource", "ND_constant_color3", pxr::SdfValueTypeNames->Color3f);
  color_source.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
  pxr::UsdShadeShader color4_source = shader("Color4Source", "ND_constant_color4", pxr::SdfValueTypeNames->Color4f);
  color4_source.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.2f, 0.4f, 0.6f, 0.8f));
  pxr::UsdShadeShader vector2_source = shader("Vector2Source", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
  vector2_source.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(1.0f, 2.0f));
  pxr::UsdShadeShader vector3_source = shader("Vector3Source", "ND_constant_vector3", pxr::SdfValueTypeNames->Float3);
  vector3_source.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(3.0f, 4.0f, 5.0f));

  struct Case {
    const char *name;
    const char *nodedef;
    pxr::SdfValueTypeName usd_type;
    pxr::UsdShadeShader *source;
    materialx::Type type;
    bool integer_selector;
  } cases[] = {{"FloatSwitch", "ND_switch_float", pxr::SdfValueTypeNames->Float, &float_source, materialx::Type::Float, false},
               {"FloatSwitchI", "ND_switch_floatI", pxr::SdfValueTypeNames->Float, &float_source, materialx::Type::Float, true},
               {"Color3Switch", "ND_switch_color3", pxr::SdfValueTypeNames->Color3f, &color_source, materialx::Type::Color3, false},
               {"Color3SwitchI", "ND_switch_color3I", pxr::SdfValueTypeNames->Color3f, &color_source, materialx::Type::Color3, true},
               {"Color4Switch", "ND_switch_color4", pxr::SdfValueTypeNames->Color4f, &color4_source, materialx::Type::Color4, false},
               {"Color4SwitchI", "ND_switch_color4I", pxr::SdfValueTypeNames->Color4f, &color4_source, materialx::Type::Color4, true},
               {"Vector2Switch", "ND_switch_vector2", pxr::SdfValueTypeNames->Float2, &vector2_source, materialx::Type::Vector2, false},
               {"Vector2SwitchI", "ND_switch_vector2I", pxr::SdfValueTypeNames->Float2, &vector2_source, materialx::Type::Vector2, true},
               {"Vector3Switch", "ND_switch_vector3", pxr::SdfValueTypeNames->Float3, &vector3_source, materialx::Type::Vector3, false},
               {"Vector3SwitchI", "ND_switch_vector3I", pxr::SdfValueTypeNames->Float3, &vector3_source, materialx::Type::Vector3, true}};

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  vector<materialx::SelectedOutput> selected;
  for (const Case &test : cases) {
    pxr::UsdShadeShader switch_node = shader(test.name, test.nodedef, test.usd_type);
    if (test.integer_selector) {
      switch_node.CreateInput(pxr::TfToken("which"), pxr::SdfValueTypeNames->Int).Set(0);
    }
    else {
      switch_node.CreateInput(pxr::TfToken("which"), pxr::SdfValueTypeNames->Float).Set(0.0f);
    }
    ASSERT_TRUE(switch_node.CreateInput(pxr::TfToken("in1"), test.usd_type)
                    .ConnectToSource(test.source->ConnectableAPI(), pxr::TfToken("out")))
        << test.nodedef;
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken(test.name), test.usd_type)
                    .ConnectToSource(switch_node.ConnectableAPI(), pxr::TfToken("out")))
        << test.nodedef;
    selected.push_back({switch_node.GetPath().GetString(), test.nodedef, "out", test.type});
  }
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  vector<materialx::Link> outputs;
  string error;
  ASSERT_TRUE(materialx::resolve_manifest_outputs(material, "mtlx", selected, &graph, &outputs, &error))
      << error;
  for (const Case &test : cases) {
    const auto node = std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const materialx::Node &candidate) {
      return candidate.nodedef == test.nodedef;
    });
    ASSERT_NE(node, graph.nodes.end()) << test.nodedef;
    EXPECT_EQ(node->links.at("in1").type, test.type) << test.nodedef;
  }

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_vector4_conditionals)
{
  /* MaterialX 1.39 stdlib/stdlib_defs.mtlx declares ND_if{greater,greatereq,equal}_vector4
   * as float-predicate Vector4 selects. Exercise the USDShade reader path with
   * Float4 arms and prove lowering preserves the selected W sidecar through extract_vector4. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Vector4Conditional"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader conditional = shader(
      "Conditional", "ND_ifgreatereq_vector4", pxr::SdfValueTypeNames->Float4);
  conditional.CreateInput(pxr::TfToken("value1"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  conditional.CreateInput(pxr::TfToken("value2"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  conditional.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(0.1f, 0.2f, 0.3f, 0.4f));
  conditional.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(0.5f, 0.6f, 0.7f, 0.8f));
  pxr::UsdShadeShader extract = shader(
      "ExtractW", "ND_extract_vector4", pxr::SdfValueTypeNames->Float);
  extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
  ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(conditional.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto conditional_node = std::find_if(
      graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
        return node.name == "Conditional";
      });
  ASSERT_NE(conditional_node, graph.nodes.end());
  EXPECT_EQ(conditional_node->nodedef, "ND_ifgreatereq_vector4");
  EXPECT_EQ(conditional_node->outputs.at("out"), materialx::Type::Vector4);
  EXPECT_EQ(conditional_node->vector4_inputs.at("in1"), make_float4(0.1f, 0.2f, 0.3f, 0.4f));
  EXPECT_EQ(conditional_node->vector4_inputs.at("in2"), make_float4(0.5f, 0.6f, 0.7f, 0.8f));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(principled, nullptr);
  ASSERT_NE(principled->input("Roughness")->link, nullptr);
  EXPECT_EQ(principled->input("Roughness")->link->parent->name, "Conditional.W");
}

TEST(materialx_usdshade_reader, reads_and_lowers_integer_predicate_vector4_conditionals)
{
  /* MaterialX stdlib_defs.mtlx declares ND_ifequal_vector4I with integer
   * value1/value2 and Vector4 in1/in2/out; stdlib_genosl_impl.mtlx implements
   * it as mx_ternary(value1 == value2, in1, in2). */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Vector4IConditional"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader conditional = shader(
      "Conditional", "ND_ifequal_vector4I", pxr::SdfValueTypeNames->Float4);
  conditional.CreateInput(pxr::TfToken("value1"), pxr::SdfValueTypeNames->Int).Set(16777217);
  conditional.CreateInput(pxr::TfToken("value2"), pxr::SdfValueTypeNames->Int).Set(16777216);
  conditional.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(0.1f, 0.2f, 0.3f, 0.4f));
  conditional.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(0.5f, 0.6f, 0.7f, 0.8f));
  pxr::UsdShadeShader extract = shader(
      "ExtractW", "ND_extract_vector4", pxr::SdfValueTypeNames->Float);
  extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
  ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(conditional.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto conditional_node = std::find_if(
      graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
        return node.name == "Conditional";
      });
  ASSERT_NE(conditional_node, graph.nodes.end());
  EXPECT_EQ(conditional_node->nodedef, "ND_ifequal_vector4I");
  EXPECT_EQ(conditional_node->int_inputs.at("value1"), 16777217);
  EXPECT_EQ(conditional_node->int_inputs.at("value2"), 16777216);
  EXPECT_EQ(conditional_node->vector4_inputs.at("in1"), make_float4(0.1f, 0.2f, 0.3f, 0.4f));
  EXPECT_EQ(conditional_node->vector4_inputs.at("in2"), make_float4(0.5f, 0.6f, 0.7f, 0.8f));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  ValueNode *condition = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    condition = node->name == "Conditional.condition" ? dynamic_cast<ValueNode *>(node) : condition;
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(condition, nullptr);
  EXPECT_FLOAT_EQ(condition->get_value(), 0.0f);
  ASSERT_NE(principled, nullptr);
  ASSERT_NE(principled->input("Roughness")->link, nullptr);
  EXPECT_EQ(principled->input("Roughness")->link->parent->name, "Conditional.W");
}

TEST(materialx_usdshade_reader, reads_and_lowers_boolean_predicate_vector4_conditionals)
{
  /* MaterialX stdlib_defs.mtlx declares ND_ifequal_vector4B with boolean
   * value1/value2 and Vector4 in1/in2/out; stdlib_genosl_impl.mtlx implements
   * it as mx_ternary(value1 == value2, in1, in2). */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Vector4BConditional"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader true_value = shader(
      "TrueValue", "ND_constant_boolean", pxr::SdfValueTypeNames->Bool);
  true_value.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Bool).Set(true);
  pxr::UsdShadeShader conditional = shader(
      "Conditional", "ND_ifequal_vector4B", pxr::SdfValueTypeNames->Float4);
  ASSERT_TRUE(conditional.CreateInput(pxr::TfToken("value1"), pxr::SdfValueTypeNames->Bool)
                  .ConnectToSource(true_value.ConnectableAPI(), pxr::TfToken("out")));
  conditional.CreateInput(pxr::TfToken("value2"), pxr::SdfValueTypeNames->Bool).Set(true);
  conditional.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(0.1f, 0.2f, 0.3f, 0.4f));
  conditional.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(0.5f, 0.6f, 0.7f, 0.8f));
  pxr::UsdShadeShader extract = shader(
      "ExtractW", "ND_extract_vector4", pxr::SdfValueTypeNames->Float);
  extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
  ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(conditional.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto conditional_node = std::find_if(
      graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
        return node.name == "Conditional";
      });
  ASSERT_NE(conditional_node, graph.nodes.end());
  EXPECT_EQ(conditional_node->nodedef, "ND_ifequal_vector4B");
  EXPECT_EQ(conditional_node->links.at("value1").source_node, "TrueValue");
  EXPECT_EQ(conditional_node->links.at("value1").type, materialx::Type::Boolean);
  EXPECT_EQ(conditional_node->int_inputs.at("value2"), 1);
  EXPECT_EQ(conditional_node->vector4_inputs.at("in1"), make_float4(0.1f, 0.2f, 0.3f, 0.4f));
  EXPECT_EQ(conditional_node->vector4_inputs.at("in2"), make_float4(0.5f, 0.6f, 0.7f, 0.8f));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  MathNode *condition = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    condition = node->name == "Conditional.condition" ? dynamic_cast<MathNode *>(node) : condition;
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(condition, nullptr);
  EXPECT_EQ(condition->get_math_type(), NODE_MATH_COMPARE);
  ASSERT_NE(condition->input("Value1")->link, nullptr);
  EXPECT_EQ(condition->input("Value1")->link->parent->name, "TrueValue.float");
  EXPECT_FLOAT_EQ(condition->get_value2(), 1.0f);
  ASSERT_NE(principled, nullptr);
  ASSERT_NE(principled->input("Roughness")->link, nullptr);
  EXPECT_EQ(principled->input("Roughness")->link->parent->name, "Conditional.W");
}

TEST(materialx_usdshade_reader, reads_and_lowers_remaining_integer_and_boolean_conditionals)
{
  /* MaterialX 1.39 stdlib/stdlib_defs.mtlx declares integer-valued
   * ND_if{greater,greatereq,equal}_integer and boolean-valued
   * ND_if{greater,greatereq,equal}_boolean in the conditional group;
   * genosl/stdlib_genosl_impl.mtlx implements each as the same mx_ternary
   * predicate used by the existing float/color/vector conditionals. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/RemainingConditionals"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader integer_conditional = shader(
      "IntegerConditional", "ND_ifgreater_integer", pxr::SdfValueTypeNames->Int);
  integer_conditional.CreateInput(pxr::TfToken("value1"), pxr::SdfValueTypeNames->Float).Set(2.0f);
  integer_conditional.CreateInput(pxr::TfToken("value2"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  integer_conditional.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Int).Set(16777217);
  integer_conditional.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Int).Set(-13);

  pxr::UsdShadeShader integer_i_conditional = shader(
      "IntegerIConditional", "ND_ifequal_integerI", pxr::SdfValueTypeNames->Int);
  integer_i_conditional.CreateInput(pxr::TfToken("value1"), pxr::SdfValueTypeNames->Int).Set(42);
  integer_i_conditional.CreateInput(pxr::TfToken("value2"), pxr::SdfValueTypeNames->Int).Set(42);
  integer_i_conditional.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Int).Set(21);
  integer_i_conditional.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Int).Set(17);

  pxr::UsdShadeShader boolean_conditional = shader(
      "BooleanConditional", "ND_ifequal_boolean", pxr::SdfValueTypeNames->Bool);
  boolean_conditional.CreateInput(pxr::TfToken("value1"), pxr::SdfValueTypeNames->Float).Set(0.75f);
  boolean_conditional.CreateInput(pxr::TfToken("value2"), pxr::SdfValueTypeNames->Float).Set(0.75f);

  pxr::UsdShadeShader boolean_i_conditional = shader(
      "BooleanIConditional", "ND_ifgreater_booleanI", pxr::SdfValueTypeNames->Bool);
  boolean_i_conditional.CreateInput(pxr::TfToken("value1"), pxr::SdfValueTypeNames->Int).Set(9);
  boolean_i_conditional.CreateInput(pxr::TfToken("value2"), pxr::SdfValueTypeNames->Int).Set(3);
  pxr::UsdShadeShader integer_to_float = shader(
      "IntegerToFloat", "ND_convert_integer_float", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(integer_to_float.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Int)
                  .ConnectToSource(integer_conditional.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader boolean_to_float = shader(
      "BooleanToFloat", "ND_convert_boolean_float", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(boolean_to_float.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Bool)
                  .ConnectToSource(boolean_conditional.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_integer_i"), pxr::SdfValueTypeNames->Int)
                  .ConnectToSource(integer_i_conditional.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_boolean_i"), pxr::SdfValueTypeNames->Bool)
                  .ConnectToSource(boolean_i_conditional.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(integer_to_float.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(boolean_to_float.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  vector<materialx::Link> outputs;
  string error;
  const vector<materialx::SelectedOutput> selected = {
      {integer_conditional.GetPath().GetString(), "ND_ifgreater_integer", "out", materialx::Type::Integer},
      {integer_i_conditional.GetPath().GetString(), "ND_ifequal_integerI", "out", materialx::Type::Integer},
      {boolean_conditional.GetPath().GetString(), "ND_ifequal_boolean", "out", materialx::Type::Boolean},
      {boolean_i_conditional.GetPath().GetString(), "ND_ifgreater_booleanI", "out", materialx::Type::Boolean}};
  ASSERT_TRUE(materialx::resolve_manifest_outputs(material, "mtlx", selected, &graph, &outputs, &error))
      << error;
  ASSERT_EQ(outputs.size(), 4u);
  EXPECT_EQ(outputs[0].type, materialx::Type::Integer);
  EXPECT_EQ(outputs[1].type, materialx::Type::Integer);
  EXPECT_EQ(outputs[2].type, materialx::Type::Boolean);
  EXPECT_EQ(outputs[3].type, materialx::Type::Boolean);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  ValueNode *integer_value = nullptr;
  ValueNode *integer_i_value = nullptr;
  MathNode *boolean_condition = nullptr;
  std::unordered_map<string, ShaderNode *> nodes;
  ValueNode *boolean_i_condition = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    nodes[node->name.string()] = node;
    integer_value = node->name == "IntegerConditional.float" ? dynamic_cast<ValueNode *>(node) :
                                                               integer_value;
    integer_i_value = node->name == "IntegerIConditional.float" ? dynamic_cast<ValueNode *>(node) :
                                                                 integer_i_value;
    boolean_condition = node->name == "BooleanConditional.condition" ? dynamic_cast<MathNode *>(node) :
                                                                       boolean_condition;
    boolean_i_condition = node->name == "BooleanIConditional.condition" ? dynamic_cast<ValueNode *>(node) :
                                                                         boolean_i_condition;
  }
  ASSERT_NE(integer_value, nullptr);
  ASSERT_NE(integer_i_value, nullptr);
  ASSERT_NE(boolean_condition, nullptr);
  ASSERT_NE(boolean_i_condition, nullptr);
  EXPECT_FLOAT_EQ(integer_value->get_value(), 16777217.0f);
  EXPECT_FLOAT_EQ(integer_i_value->get_value(), 21.0f);
  EXPECT_EQ(boolean_condition->get_math_type(), NODE_MATH_SUBTRACT);
  ASSERT_NE(nodes["BooleanConditional.less"], nullptr);
  auto *less = dynamic_cast<MathNode *>(nodes["BooleanConditional.less"]);
  ASSERT_NE(less, nullptr);
  EXPECT_EQ(less->get_math_type(), NODE_MATH_LESS_THAN);
  ASSERT_NE(nodes["BooleanConditional.greater"], nullptr);
  auto *greater = dynamic_cast<MathNode *>(nodes["BooleanConditional.greater"]);
  ASSERT_NE(greater, nullptr);
  EXPECT_EQ(greater->get_math_type(), NODE_MATH_GREATER_THAN);
  ASSERT_NE(nodes["BooleanConditional.not_less"], nullptr);
  auto *not_less = dynamic_cast<MathNode *>(nodes["BooleanConditional.not_less"]);
  ASSERT_NE(not_less, nullptr);
  EXPECT_EQ(not_less->get_math_type(), NODE_MATH_SUBTRACT);
  for (MathNode *predicate : {less, greater}) {
    EXPECT_FLOAT_EQ(predicate->get_value1(), 0.75f);
    EXPECT_FLOAT_EQ(predicate->get_value2(), 0.75f);
    EXPECT_EQ(predicate->input("Value1")->link, nullptr);
    EXPECT_EQ(predicate->input("Value2")->link, nullptr);
  }
  EXPECT_FLOAT_EQ(not_less->get_value1(), 1.0f);
  EXPECT_EQ(not_less->input("Value2")->link, less->output("Value"));
  EXPECT_EQ(boolean_condition->input("Value1")->link, not_less->output("Value"));
  EXPECT_EQ(boolean_condition->input("Value2")->link, greater->output("Value"));
  EXPECT_FLOAT_EQ(boolean_i_condition->get_value(), 1.0f);
}


TEST(materialx_usdshade_reader, reads_and_lowers_remaining_conditional_backlog)
{
  /* Covers the remaining ledger conditional siblings that were already admitted
   * by the generic conditional readers/lowerers but lacked explicit reader
   * evidence: integer/boolean predicate variants and the greater-equal boolean
   * result forms. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ConditionalBacklog"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  const auto int_predicate = [](pxr::UsdShadeShader &node, const int value1, const int value2) {
    node.CreateInput(pxr::TfToken("value1"), pxr::SdfValueTypeNames->Int).Set(value1);
    node.CreateInput(pxr::TfToken("value2"), pxr::SdfValueTypeNames->Int).Set(value2);
  };
  const auto float_predicate = [](pxr::UsdShadeShader &node, const float value1, const float value2) {
    node.CreateInput(pxr::TfToken("value1"), pxr::SdfValueTypeNames->Float).Set(value1);
    node.CreateInput(pxr::TfToken("value2"), pxr::SdfValueTypeNames->Float).Set(value2);
  };
  const auto bool_predicate = [](pxr::UsdShadeShader &node, const bool value1, const bool value2) {
    node.CreateInput(pxr::TfToken("value1"), pxr::SdfValueTypeNames->Bool).Set(value1);
    node.CreateInput(pxr::TfToken("value2"), pxr::SdfValueTypeNames->Bool).Set(value2);
  };
  const auto float_arms = [](pxr::UsdShadeShader &node, const float in1, const float in2) {
    node.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).Set(in1);
    node.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(in2);
  };
  const auto int_arms = [](pxr::UsdShadeShader &node, const int in1, const int in2) {
    node.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Int).Set(in1);
    node.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Int).Set(in2);
  };

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader equal_float_i = shader("EqualFloatI", "ND_ifequal_floatI", pxr::SdfValueTypeNames->Float);
  int_predicate(equal_float_i, 7, 7);
  float_arms(equal_float_i, 0.61f, 0.12f);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(equal_float_i.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader greatereq_float_i = shader(
      "GreaterEqFloatI", "ND_ifgreatereq_floatI", pxr::SdfValueTypeNames->Float);
  int_predicate(greatereq_float_i, 7, 7);
  float_arms(greatereq_float_i, 0.42f, 0.24f);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(greatereq_float_i.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader greater_integer_i = shader(
      "GreaterIntegerI", "ND_ifgreater_integerI", pxr::SdfValueTypeNames->Int);
  int_predicate(greater_integer_i, 9, 4);
  int_arms(greater_integer_i, 17, 3);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_greater_integer_i"), pxr::SdfValueTypeNames->Int)
                  .ConnectToSource(greater_integer_i.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader greatereq_integer_i = shader(
      "GreaterEqIntegerI", "ND_ifgreatereq_integerI", pxr::SdfValueTypeNames->Int);
  int_predicate(greatereq_integer_i, -2, -2);
  int_arms(greatereq_integer_i, 19, 5);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_greatereq_integer_i"), pxr::SdfValueTypeNames->Int)
                  .ConnectToSource(greatereq_integer_i.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader greatereq_integer = shader(
      "GreaterEqInteger", "ND_ifgreatereq_integer", pxr::SdfValueTypeNames->Int);
  float_predicate(greatereq_integer, 0.5f, 0.5f);
  int_arms(greatereq_integer, 23, 11);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_greatereq_integer"), pxr::SdfValueTypeNames->Int)
                  .ConnectToSource(greatereq_integer.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader equal_integer_b = shader(
      "EqualIntegerB", "ND_ifequal_integerB", pxr::SdfValueTypeNames->Int);
  bool_predicate(equal_integer_b, true, true);
  int_arms(equal_integer_b, 29, 13);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_equal_integer_b"), pxr::SdfValueTypeNames->Int)
                  .ConnectToSource(equal_integer_b.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader greatereq_boolean = shader(
      "GreaterEqBoolean", "ND_ifgreatereq_boolean", pxr::SdfValueTypeNames->Bool);
  float_predicate(greatereq_boolean, 0.25f, 0.25f);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_greatereq_boolean"), pxr::SdfValueTypeNames->Bool)
                  .ConnectToSource(greatereq_boolean.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader equal_boolean_b = shader(
      "EqualBooleanB", "ND_ifequal_booleanB", pxr::SdfValueTypeNames->Bool);
  bool_predicate(equal_boolean_b, true, true);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_equal_boolean_b"), pxr::SdfValueTypeNames->Bool)
                  .ConnectToSource(equal_boolean_b.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader greatereq_boolean_i = shader(
      "GreaterEqBooleanI", "ND_ifgreatereq_booleanI", pxr::SdfValueTypeNames->Bool);
  int_predicate(greatereq_boolean_i, 3, 3);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_greatereq_boolean_i"), pxr::SdfValueTypeNames->Bool)
                  .ConnectToSource(greatereq_boolean_i.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader equal_boolean_i = shader(
      "EqualBooleanI", "ND_ifequal_booleanI", pxr::SdfValueTypeNames->Bool);
  int_predicate(equal_boolean_i, 4, 4);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_equal_boolean_i"), pxr::SdfValueTypeNames->Bool)
                  .ConnectToSource(equal_boolean_i.ConnectableAPI(), pxr::TfToken("out")));

  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  vector<materialx::Link> outputs;
  string error;
  const vector<materialx::SelectedOutput> selected = {
      {equal_float_i.GetPath().GetString(), "ND_ifequal_floatI", "out", materialx::Type::Float},
      {greatereq_float_i.GetPath().GetString(), "ND_ifgreatereq_floatI", "out", materialx::Type::Float},
      {greater_integer_i.GetPath().GetString(), "ND_ifgreater_integerI", "out", materialx::Type::Integer},
      {greatereq_integer_i.GetPath().GetString(), "ND_ifgreatereq_integerI", "out", materialx::Type::Integer},
      {greatereq_integer.GetPath().GetString(), "ND_ifgreatereq_integer", "out", materialx::Type::Integer},
      {equal_integer_b.GetPath().GetString(), "ND_ifequal_integerB", "out", materialx::Type::Integer},
      {greatereq_boolean.GetPath().GetString(), "ND_ifgreatereq_boolean", "out", materialx::Type::Boolean},
      {equal_boolean_b.GetPath().GetString(), "ND_ifequal_booleanB", "out", materialx::Type::Boolean},
      {greatereq_boolean_i.GetPath().GetString(), "ND_ifgreatereq_booleanI", "out", materialx::Type::Boolean},
      {equal_boolean_i.GetPath().GetString(), "ND_ifequal_booleanI", "out", materialx::Type::Boolean}};
  ASSERT_TRUE(materialx::resolve_manifest_outputs(material, "mtlx", selected, &graph, &outputs, &error))
      << error;
  ASSERT_EQ(outputs.size(), selected.size());
  for (const materialx::Link &link : outputs) {
    EXPECT_EQ(link.source_output, "out");
  }

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : lowered.nodes) {
    nodes[node->name.string()] = node;
  }
  ASSERT_NE(dynamic_cast<ValueNode *>(nodes["EqualFloatI.condition"]), nullptr);
  ASSERT_NE(dynamic_cast<ValueNode *>(nodes["GreaterEqFloatI.condition"]), nullptr);
  ASSERT_NE(dynamic_cast<ValueNode *>(nodes["GreaterIntegerI.float"]), nullptr);
  ASSERT_NE(dynamic_cast<ValueNode *>(nodes["GreaterEqIntegerI.float"]), nullptr);
  ASSERT_NE(dynamic_cast<ValueNode *>(nodes["EqualBooleanI.condition"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["GreaterEqBoolean.condition"]), nullptr);
}

TEST(materialx_usdshade_reader, reads_and_lowers_literal_switch_backlog_family)
{
  /* stdlib_defs.mtlx declares sixteen ND_switch_* siblings. graph.cpp already
   * folds a literal selector to the selected literal arm; this verifies the
   * USDShade reader admits the same exact native subset for every remaining
   * ledger PASS-gap switch NodeDef. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/SwitchBacklog"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  const auto float_selector = [](pxr::UsdShadeShader &node, const float which) {
    node.CreateInput(pxr::TfToken("which"), pxr::SdfValueTypeNames->Float).Set(which);
  };
  const auto int_selector = [](pxr::UsdShadeShader &node, const int which) {
    node.CreateInput(pxr::TfToken("which"), pxr::SdfValueTypeNames->Int).Set(which);
  };

  pxr::UsdShadeShader float_switch = shader("SwitchFloat", "ND_switch_float", pxr::SdfValueTypeNames->Float);
  float_selector(float_switch, 2.2f);
  float_switch.CreateInput(pxr::TfToken("in3"), pxr::SdfValueTypeNames->Float).Set(0.75f);
  pxr::UsdShadeShader float_i_switch = shader("SwitchFloatI", "ND_switch_floatI", pxr::SdfValueTypeNames->Float);
  int_selector(float_i_switch, 0);
  float_i_switch.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).Set(0.5f);

  pxr::UsdShadeShader color3_switch = shader("SwitchColor3", "ND_switch_color3", pxr::SdfValueTypeNames->Color3f);
  float_selector(color3_switch, 1.0f);
  color3_switch.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
  pxr::UsdShadeShader color3_i_switch = shader("SwitchColor3I", "ND_switch_color3I", pxr::SdfValueTypeNames->Color3f);
  int_selector(color3_i_switch, 3);
  color3_i_switch.CreateInput(pxr::TfToken("in4"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.4f, 0.5f, 0.6f));

  pxr::UsdShadeShader color4_switch = shader("SwitchColor4", "ND_switch_color4", pxr::SdfValueTypeNames->Color4f);
  float_selector(color4_switch, 4.0f);
  color4_switch.CreateInput(pxr::TfToken("in5"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.1f, 0.2f, 0.3f, 0.4f));
  pxr::UsdShadeShader color4_i_switch = shader("SwitchColor4I", "ND_switch_color4I", pxr::SdfValueTypeNames->Color4f);
  int_selector(color4_i_switch, 5);
  color4_i_switch.CreateInput(pxr::TfToken("in6"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.5f, 0.6f, 0.7f, 0.8f));

  pxr::UsdShadeShader vector2_switch = shader("SwitchVector2", "ND_switch_vector2", pxr::SdfValueTypeNames->Float2);
  float_selector(vector2_switch, 6.0f);
  vector2_switch.CreateInput(pxr::TfToken("in7"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(1.0f, 2.0f));
  pxr::UsdShadeShader vector2_i_switch = shader("SwitchVector2I", "ND_switch_vector2I", pxr::SdfValueTypeNames->Float2);
  int_selector(vector2_i_switch, 7);
  vector2_i_switch.CreateInput(pxr::TfToken("in8"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(3.0f, 4.0f));

  pxr::UsdShadeShader vector3_switch = shader("SwitchVector3", "ND_switch_vector3", pxr::SdfValueTypeNames->Float3);
  float_selector(vector3_switch, 8.0f);
  vector3_switch.CreateInput(pxr::TfToken("in9"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(1.0f, 2.0f, 3.0f));
  pxr::UsdShadeShader vector3_i_switch = shader("SwitchVector3I", "ND_switch_vector3I", pxr::SdfValueTypeNames->Float3);
  int_selector(vector3_i_switch, 9);
  vector3_i_switch.CreateInput(pxr::TfToken("in10"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(4.0f, 5.0f, 6.0f));

  pxr::UsdShadeShader vector4_switch = shader("SwitchVector4", "ND_switch_vector4", pxr::SdfValueTypeNames->Float4);
  float_selector(vector4_switch, 2.0f);
  vector4_switch.CreateInput(pxr::TfToken("in3"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(1.0f, 2.0f, 3.0f, 4.0f));
  pxr::UsdShadeShader vector4_i_switch = shader("SwitchVector4I", "ND_switch_vector4I", pxr::SdfValueTypeNames->Float4);
  int_selector(vector4_i_switch, 1);
  vector4_i_switch.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(5.0f, 6.0f, 7.0f, 8.0f));

  pxr::GfMatrix3d matrix33_value(1.0);
  matrix33_value[0][0] = 2.0;
  pxr::GfMatrix4d matrix44_value(1.0);
  matrix44_value[0][0] = 2.0;
  matrix44_value[1][1] = 3.0;
  matrix44_value[2][2] = 4.0;
  matrix44_value[3][0] = 5.0;
  pxr::UsdShadeShader matrix33_switch = shader("SwitchMatrix33", "ND_switch_matrix33", pxr::SdfValueTypeNames->Matrix3d);
  float_selector(matrix33_switch, 0.0f);
  matrix33_switch.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Matrix3d).Set(matrix33_value);
  pxr::UsdShadeShader matrix33_i_switch = shader("SwitchMatrix33I", "ND_switch_matrix33I", pxr::SdfValueTypeNames->Matrix3d);
  int_selector(matrix33_i_switch, 2);
  matrix33_i_switch.CreateInput(pxr::TfToken("in3"), pxr::SdfValueTypeNames->Matrix3d).Set(matrix33_value);
  pxr::UsdShadeShader matrix44_switch = shader("SwitchMatrix44", "ND_switch_matrix44", pxr::SdfValueTypeNames->Matrix4d);
  float_selector(matrix44_switch, 3.0f);
  matrix44_switch.CreateInput(pxr::TfToken("in4"), pxr::SdfValueTypeNames->Matrix4d).Set(matrix44_value);
  pxr::UsdShadeShader matrix44_i_switch = shader("SwitchMatrix44I", "ND_switch_matrix44I", pxr::SdfValueTypeNames->Matrix4d);
  int_selector(matrix44_i_switch, 4);
  matrix44_i_switch.CreateInput(pxr::TfToken("in5"), pxr::SdfValueTypeNames->Matrix4d).Set(matrix44_value);

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  const auto reach = [&](const char *input_name,
                         const pxr::SdfValueTypeName &type,
                         const pxr::UsdShadeShader &node) {
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken(input_name), type)
                    .ConnectToSource(node.ConnectableAPI(), pxr::TfToken("out")))
        << input_name;
  };
  reach("base_weight", pxr::SdfValueTypeNames->Float, float_switch);
  reach("unused_switch_float_i", pxr::SdfValueTypeNames->Float, float_i_switch);
  reach("base_color", pxr::SdfValueTypeNames->Color3f, color3_switch);
  reach("unused_switch_color3_i", pxr::SdfValueTypeNames->Color3f, color3_i_switch);
  reach("unused_switch_color4", pxr::SdfValueTypeNames->Color4f, color4_switch);
  reach("unused_switch_color4_i", pxr::SdfValueTypeNames->Color4f, color4_i_switch);
  reach("unused_switch_vector2", pxr::SdfValueTypeNames->Float2, vector2_switch);
  reach("unused_switch_vector2_i", pxr::SdfValueTypeNames->Float2, vector2_i_switch);
  reach("unused_switch_vector3", pxr::SdfValueTypeNames->Float3, vector3_switch);
  reach("unused_switch_vector3_i", pxr::SdfValueTypeNames->Float3, vector3_i_switch);
  reach("unused_switch_vector4", pxr::SdfValueTypeNames->Float4, vector4_switch);
  reach("unused_switch_vector4_i", pxr::SdfValueTypeNames->Float4, vector4_i_switch);
  reach("unused_switch_matrix33", pxr::SdfValueTypeNames->Matrix3d, matrix33_switch);
  reach("unused_switch_matrix33_i", pxr::SdfValueTypeNames->Matrix3d, matrix33_i_switch);
  reach("unused_switch_matrix44", pxr::SdfValueTypeNames->Matrix4d, matrix44_switch);
  reach("unused_switch_matrix44_i", pxr::SdfValueTypeNames->Matrix4d, matrix44_i_switch);
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  vector<materialx::Link> outputs;
  string error;
  const vector<materialx::SelectedOutput> selected = {
      {float_switch.GetPath().GetString(), "ND_switch_float", "out", materialx::Type::Float},
      {float_i_switch.GetPath().GetString(), "ND_switch_floatI", "out", materialx::Type::Float},
      {color3_switch.GetPath().GetString(), "ND_switch_color3", "out", materialx::Type::Color3},
      {color3_i_switch.GetPath().GetString(), "ND_switch_color3I", "out", materialx::Type::Color3},
      {color4_switch.GetPath().GetString(), "ND_switch_color4", "out", materialx::Type::Color4},
      {color4_i_switch.GetPath().GetString(), "ND_switch_color4I", "out", materialx::Type::Color4},
      {vector2_switch.GetPath().GetString(), "ND_switch_vector2", "out", materialx::Type::Vector2},
      {vector2_i_switch.GetPath().GetString(), "ND_switch_vector2I", "out", materialx::Type::Vector2},
      {vector3_switch.GetPath().GetString(), "ND_switch_vector3", "out", materialx::Type::Vector3},
      {vector3_i_switch.GetPath().GetString(), "ND_switch_vector3I", "out", materialx::Type::Vector3},
      {vector4_switch.GetPath().GetString(), "ND_switch_vector4", "out", materialx::Type::Vector4},
      {vector4_i_switch.GetPath().GetString(), "ND_switch_vector4I", "out", materialx::Type::Vector4},
      {matrix33_switch.GetPath().GetString(), "ND_switch_matrix33", "out", materialx::Type::Matrix33},
      {matrix33_i_switch.GetPath().GetString(), "ND_switch_matrix33I", "out", materialx::Type::Matrix33},
      {matrix44_switch.GetPath().GetString(), "ND_switch_matrix44", "out", materialx::Type::Matrix44},
      {matrix44_i_switch.GetPath().GetString(), "ND_switch_matrix44I", "out", materialx::Type::Matrix44}};
  ASSERT_TRUE(materialx::resolve_manifest_outputs(material, "mtlx", selected, &graph, &outputs, &error))
      << error;
  ASSERT_EQ(outputs.size(), selected.size());

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : lowered.nodes) {
    nodes[node->name.string()] = node;
  }
  ASSERT_NE(dynamic_cast<ValueNode *>(nodes["SwitchFloat"]), nullptr);
  ASSERT_NE(dynamic_cast<ValueNode *>(nodes["SwitchFloatI"]), nullptr);
  ASSERT_NE(dynamic_cast<ColorNode *>(nodes["SwitchColor3"]), nullptr);
  ASSERT_NE(dynamic_cast<CombineColorNode *>(nodes["SwitchColor4"]), nullptr);
  ASSERT_NE(dynamic_cast<CombineXYZNode *>(nodes["SwitchVector2"]), nullptr);
  ASSERT_NE(dynamic_cast<CombineXYZNode *>(nodes["SwitchVector3"]), nullptr);
  ASSERT_NE(dynamic_cast<CombineXYZNode *>(nodes["SwitchVector4"]), nullptr);
  ASSERT_NE(dynamic_cast<TextureCoordinateNode *>(nodes["SwitchMatrix33"]), nullptr);
  ASSERT_NE(dynamic_cast<TextureCoordinateNode *>(nodes["SwitchMatrix44I"]), nullptr);
}

TEST(materialx_usdshade_reader, reads_and_lowers_non_matrix_switch_defaults)
{
  /* stdlib_defs.mtlx gives the switch selector and every non-matrix arm a
   * literal zero default.  Canonical USD may omit all of them; the reader must
   * materialize those literals so lower() sees a complete native graph instead
   * of rejecting the graph as unconnected. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/SwitchDefaults"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };

  struct SwitchCase {
    const char *name;
    const char *nodedef;
    pxr::SdfValueTypeName type;
    materialx::Type output_type;
  };
  const SwitchCase cases[] = {
      {"SwitchFloat", "ND_switch_float", pxr::SdfValueTypeNames->Float, materialx::Type::Float},
      {"SwitchFloatI", "ND_switch_floatI", pxr::SdfValueTypeNames->Float, materialx::Type::Float},
      {"SwitchColor3", "ND_switch_color3", pxr::SdfValueTypeNames->Color3f, materialx::Type::Color3},
      {"SwitchColor3I", "ND_switch_color3I", pxr::SdfValueTypeNames->Color3f, materialx::Type::Color3},
      {"SwitchColor4", "ND_switch_color4", pxr::SdfValueTypeNames->Color4f, materialx::Type::Color4},
      {"SwitchColor4I", "ND_switch_color4I", pxr::SdfValueTypeNames->Color4f, materialx::Type::Color4},
      {"SwitchVector2", "ND_switch_vector2", pxr::SdfValueTypeNames->Float2, materialx::Type::Vector2},
      {"SwitchVector2I", "ND_switch_vector2I", pxr::SdfValueTypeNames->Float2, materialx::Type::Vector2},
      {"SwitchVector3", "ND_switch_vector3", pxr::SdfValueTypeNames->Float3, materialx::Type::Vector3},
      {"SwitchVector3I", "ND_switch_vector3I", pxr::SdfValueTypeNames->Float3, materialx::Type::Vector3},
      {"SwitchVector4", "ND_switch_vector4", pxr::SdfValueTypeNames->Float4, materialx::Type::Vector4},
      {"SwitchVector4I", "ND_switch_vector4I", pxr::SdfValueTypeNames->Float4, materialx::Type::Vector4},
      {"SwitchMatrix33", "ND_switch_matrix33", pxr::SdfValueTypeNames->Matrix3d, materialx::Type::Matrix33},
      {"SwitchMatrix33I", "ND_switch_matrix33I", pxr::SdfValueTypeNames->Matrix3d, materialx::Type::Matrix33}};

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  vector<materialx::SelectedOutput> selected;
  for (const SwitchCase &test_case : cases) {
    const pxr::UsdShadeShader switch_node = shader(test_case.name, test_case.nodedef, test_case.type);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken(test_case.name), test_case.type)
                    .ConnectToSource(switch_node.ConnectableAPI(), pxr::TfToken("out")));
    selected.push_back(
        {switch_node.GetPath().GetString(), test_case.nodedef, "out", test_case.output_type});
  }
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  vector<materialx::Link> outputs;
  string error;
  ASSERT_TRUE(materialx::resolve_manifest_outputs(material, "mtlx", selected, &source, &outputs, &error))
      << error;
  ASSERT_EQ(outputs.size(), std::size(cases));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : lowered.nodes) {
    nodes[node->name.string()] = node;
  }
  ASSERT_NE(dynamic_cast<ValueNode *>(nodes["SwitchFloat"]), nullptr);
  ASSERT_NE(dynamic_cast<ValueNode *>(nodes["SwitchFloatI"]), nullptr);
  ASSERT_NE(dynamic_cast<ColorNode *>(nodes["SwitchColor3"]), nullptr);
  ASSERT_NE(dynamic_cast<ColorNode *>(nodes["SwitchColor3I"]), nullptr);
  ASSERT_NE(dynamic_cast<CombineColorNode *>(nodes["SwitchColor4"]), nullptr);
  ASSERT_NE(dynamic_cast<CombineColorNode *>(nodes["SwitchColor4I"]), nullptr);
  ASSERT_NE(dynamic_cast<CombineXYZNode *>(nodes["SwitchVector2"]), nullptr);
  ASSERT_NE(dynamic_cast<CombineXYZNode *>(nodes["SwitchVector2I"]), nullptr);
  ASSERT_NE(dynamic_cast<CombineXYZNode *>(nodes["SwitchVector3"]), nullptr);
  ASSERT_NE(dynamic_cast<CombineXYZNode *>(nodes["SwitchVector3I"]), nullptr);
  ASSERT_NE(dynamic_cast<CombineXYZNode *>(nodes["SwitchVector4"]), nullptr);
  ASSERT_NE(dynamic_cast<CombineXYZNode *>(nodes["SwitchVector4I"]), nullptr);
  ASSERT_NE(dynamic_cast<TextureCoordinateNode *>(nodes["SwitchMatrix33"]), nullptr);
  ASSERT_NE(dynamic_cast<TextureCoordinateNode *>(nodes["SwitchMatrix33I"]), nullptr);
}

TEST(materialx_usdshade_reader, linked_switch_selector_expands_to_runtime_ifgreater_chain)
{
  /* A connected 'which' selects in<k> for the smallest k > which (zero for
   * which >= 10). The reader expands it into ND_ifgreater_<type> s1..s10 with a
   * float compare; ND_switch_*I reaches it through ND_convert_integer_float. */
  struct SwitchCase {
    const char *name;
    const char *nodedef;
    pxr::SdfValueTypeName type;
    materialx::Type output_type;
    const char *select_id;
  };
  const SwitchCase cases[] = {
      {"SwitchFloat", "ND_switch_float", pxr::SdfValueTypeNames->Float, materialx::Type::Float, "ND_ifgreater_float"},
      {"SwitchFloatI", "ND_switch_floatI", pxr::SdfValueTypeNames->Float, materialx::Type::Float, "ND_ifgreater_float"},
      {"SwitchColor3I", "ND_switch_color3I", pxr::SdfValueTypeNames->Color3f, materialx::Type::Color3, "ND_ifgreater_color3"},
      {"SwitchColor4I", "ND_switch_color4I", pxr::SdfValueTypeNames->Color4f, materialx::Type::Color4, "ND_ifgreater_color4"},
      {"SwitchVector2I", "ND_switch_vector2I", pxr::SdfValueTypeNames->Float2, materialx::Type::Vector2, "ND_ifgreater_vector2"},
      {"SwitchVector3I", "ND_switch_vector3I", pxr::SdfValueTypeNames->Float3, materialx::Type::Vector3, "ND_ifgreater_vector3"},
      {"SwitchVector4I", "ND_switch_vector4I", pxr::SdfValueTypeNames->Float4, materialx::Type::Vector4, "ND_ifgreater_vector4"}};
  for (const SwitchCase &test_case : cases) {
    SCOPED_TRACE(test_case.nodedef);
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/LinkedSwitch"));
    const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
      pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
          stage, material.GetPath().AppendChild(pxr::TfToken(name)));
      result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      result.CreateOutput(pxr::TfToken("out"), type);
      return result;
    };
    const bool integer = string(test_case.nodedef).back() == 'I';
    pxr::UsdShadeShader which = integer ?
        shader("Which", "ND_constant_integer", pxr::SdfValueTypeNames->Int) :
        shader("Which", "ND_constant_float", pxr::SdfValueTypeNames->Float);
    if (integer) {
      which.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Int).Set(2);
    }
    else {
      which.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(2.5f);
    }
    pxr::UsdShadeShader arm = shader("Arm", "ND_constant_float", pxr::SdfValueTypeNames->Float);
    arm.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.75f);
    pxr::UsdShadeShader switch_node = shader(test_case.name, test_case.nodedef, test_case.type);
    ASSERT_TRUE(switch_node.CreateInput(pxr::TfToken("which"), integer ? pxr::SdfValueTypeNames->Int :
                                                                         pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(which.ConnectableAPI(), pxr::TfToken("out")));
    if (test_case.output_type == materialx::Type::Float) {
      ASSERT_TRUE(switch_node.CreateInput(pxr::TfToken("in3"), pxr::SdfValueTypeNames->Float)
                      .ConnectToSource(arm.ConnectableAPI(), pxr::TfToken("out")));
      switch_node.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).Set(0.125f);
    }
    else if (test_case.output_type == materialx::Type::Color3) {
      switch_node.CreateInput(pxr::TfToken("in3"), test_case.type).Set(pxr::GfVec3f(0.25f, 0.5f, 0.75f));
    }
    else if (test_case.output_type == materialx::Type::Color4 ||
             test_case.output_type == materialx::Type::Vector4) {
      switch_node.CreateInput(pxr::TfToken("in3"), test_case.type).Set(pxr::GfVec4f(0.25f, 0.5f, 0.75f, 1.0f));
    }
    else if (test_case.output_type == materialx::Type::Vector2) {
      switch_node.CreateInput(pxr::TfToken("in3"), test_case.type).Set(pxr::GfVec2f(0.25f, 0.5f));
    }
    else {
      switch_node.CreateInput(pxr::TfToken("in3"), test_case.type).Set(pxr::GfVec3f(0.25f, 0.5f, 0.75f));
    }
    pxr::UsdShadeShader surface = shader(
        "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken(test_case.name), test_case.type)
                    .ConnectToSource(switch_node.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
    vector<materialx::SelectedOutput> selected = {
        {switch_node.GetPath().GetString(), test_case.nodedef, "out", test_case.output_type}};
    materialx::Graph source;
    vector<materialx::Link> outputs;
    string error;
    ASSERT_TRUE(materialx::resolve_manifest_outputs(material, "mtlx", selected, &source, &outputs, &error))
        << error;
    ASSERT_EQ(outputs.size(), 1u);
    std::unordered_map<string, const materialx::Node *> by_name;
    size_t selects = 0;
    for (const materialx::Node &node : source.nodes) {
      by_name[node.name] = &node;
      selects += node.nodedef == test_case.select_id;
    }
    EXPECT_EQ(selects, 10u);
    const materialx::Node *s1 = by_name[outputs[0].source_node];
    ASSERT_NE(s1, nullptr);
    EXPECT_EQ(s1->nodedef, test_case.select_id);
    EXPECT_FLOAT_EQ(s1->inputs.at("value1"), 1.0f);
    ASSERT_TRUE(s1->links.contains("value2"));
    ASSERT_TRUE(s1->links.contains("in2"));
    const materialx::Node *which_source = by_name[s1->links.at("value2").source_node];
    ASSERT_NE(which_source, nullptr);
    EXPECT_EQ(which_source->nodedef, integer ? "ND_convert_integer_float" : "ND_constant_float");
    /* Follow the chain: s2 .. s10, each comparing k > which. */
    const materialx::Node *current = s1;
    for (int index = 2; index <= 10; index++) {
      ASSERT_TRUE(current->links.contains("in2")) << index;
      current = by_name[current->links.at("in2").source_node];
      ASSERT_NE(current, nullptr) << index;
      EXPECT_EQ(current->nodedef, test_case.select_id);
      EXPECT_FLOAT_EQ(current->inputs.at("value1"), float(index));
      EXPECT_EQ(current->links.at("value2").source_node, s1->links.at("value2").source_node);
      if (index == 3 && test_case.output_type == materialx::Type::Float) {
        ASSERT_TRUE(current->links.contains("in1"));
      }
    }
    EXPECT_FALSE(current->links.contains("in2"));
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(source, &lowered, &error)) << error;
  }
}

TEST(materialx_usdshade_reader, reads_and_lowers_color_vector_conditional_gap_family)
{
  /* The color/vector conditional siblings are handled by shared reader/lowerer
   * paths, but the ledger still had PASS-gaps for several concrete NodeDef IDs.
   * Exercise float-, integer-, and boolean-predicate cases directly through
   * manifest output resolution so each selected NodeDef is proven reachable and
   * structurally lowered without requiring a render. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ColorVectorConditionals"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  const auto float_predicate = [](pxr::UsdShadeShader &node, const float value1, const float value2) {
    node.CreateInput(pxr::TfToken("value1"), pxr::SdfValueTypeNames->Float).Set(value1);
    node.CreateInput(pxr::TfToken("value2"), pxr::SdfValueTypeNames->Float).Set(value2);
  };
  const auto int_predicate = [](pxr::UsdShadeShader &node, const int value1, const int value2) {
    node.CreateInput(pxr::TfToken("value1"), pxr::SdfValueTypeNames->Int).Set(value1);
    node.CreateInput(pxr::TfToken("value2"), pxr::SdfValueTypeNames->Int).Set(value2);
  };
  const auto bool_predicate = [](pxr::UsdShadeShader &node, const bool value1, const bool value2) {
    node.CreateInput(pxr::TfToken("value1"), pxr::SdfValueTypeNames->Bool).Set(value1);
    node.CreateInput(pxr::TfToken("value2"), pxr::SdfValueTypeNames->Bool).Set(value2);
  };
  const auto color3_arms = [](pxr::UsdShadeShader &node) {
    node.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Color3f)
        .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
    node.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Color3f)
        .Set(pxr::GfVec3f(0.4f, 0.5f, 0.6f));
  };
  const auto color4_arms = [](pxr::UsdShadeShader &node) {
    node.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Color4f)
        .Set(pxr::GfVec4f(0.1f, 0.2f, 0.3f, 0.4f));
    node.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Color4f)
        .Set(pxr::GfVec4f(0.5f, 0.6f, 0.7f, 0.8f));
  };
  const auto vector2_arms = [](pxr::UsdShadeShader &node) {
    node.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(0.1f, 0.2f));
    node.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(0.3f, 0.4f));
  };
  const auto vector3_arms = [](pxr::UsdShadeShader &node) {
    node.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float3)
        .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
    node.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float3)
        .Set(pxr::GfVec3f(0.4f, 0.5f, 0.6f));
  };

  pxr::UsdShadeShader equal_vector2 = shader(
      "EqualVector2", "ND_ifequal_vector2", pxr::SdfValueTypeNames->Float2);
  float_predicate(equal_vector2, 0.5f, 0.5f);
  vector2_arms(equal_vector2);
  pxr::UsdShadeShader greater_color4 = shader(
      "GreaterColor4", "ND_ifgreater_color4", pxr::SdfValueTypeNames->Color4f);
  float_predicate(greater_color4, 2.0f, 1.0f);
  color4_arms(greater_color4);
  pxr::UsdShadeShader greater_eq_color4 = shader(
      "GreaterEqColor4", "ND_ifgreatereq_color4", pxr::SdfValueTypeNames->Color4f);
  float_predicate(greater_eq_color4, 1.0f, 1.0f);
  color4_arms(greater_eq_color4);
  pxr::UsdShadeShader greater_color3_i = shader(
      "GreaterColor3I", "ND_ifgreater_color3I", pxr::SdfValueTypeNames->Color3f);
  int_predicate(greater_color3_i, 9, 4);
  color3_arms(greater_color3_i);
  pxr::UsdShadeShader greater_eq_color3_i = shader(
      "GreaterEqColor3I", "ND_ifgreatereq_color3I", pxr::SdfValueTypeNames->Color3f);
  int_predicate(greater_eq_color3_i, 4, 4);
  color3_arms(greater_eq_color3_i);
  pxr::UsdShadeShader equal_color3_i = shader(
      "EqualColor3I", "ND_ifequal_color3I", pxr::SdfValueTypeNames->Color3f);
  int_predicate(equal_color3_i, 7, 7);
  color3_arms(equal_color3_i);
  pxr::UsdShadeShader greater_color4_i = shader(
      "GreaterColor4I", "ND_ifgreater_color4I", pxr::SdfValueTypeNames->Color4f);
  int_predicate(greater_color4_i, 10, 2);
  color4_arms(greater_color4_i);
  pxr::UsdShadeShader equal_color4_i = shader(
      "EqualColor4I", "ND_ifequal_color4I", pxr::SdfValueTypeNames->Color4f);
  int_predicate(equal_color4_i, 3, 3);
  color4_arms(equal_color4_i);
  pxr::UsdShadeShader greater_vector2_i = shader(
      "GreaterVector2I", "ND_ifgreater_vector2I", pxr::SdfValueTypeNames->Float2);
  int_predicate(greater_vector2_i, 5, 1);
  vector2_arms(greater_vector2_i);
  pxr::UsdShadeShader greater_eq_vector2_i = shader(
      "GreaterEqVector2I", "ND_ifgreatereq_vector2I", pxr::SdfValueTypeNames->Float2);
  int_predicate(greater_eq_vector2_i, 6, 6);
  vector2_arms(greater_eq_vector2_i);
  pxr::UsdShadeShader equal_vector2_i = shader(
      "EqualVector2I", "ND_ifequal_vector2I", pxr::SdfValueTypeNames->Float2);
  int_predicate(equal_vector2_i, 8, 8);
  vector2_arms(equal_vector2_i);
  pxr::UsdShadeShader greater_vector3_i = shader(
      "GreaterVector3I", "ND_ifgreater_vector3I", pxr::SdfValueTypeNames->Float3);
  int_predicate(greater_vector3_i, 9, 1);
  vector3_arms(greater_vector3_i);
  pxr::UsdShadeShader greater_eq_vector3_i = shader(
      "GreaterEqVector3I", "ND_ifgreatereq_vector3I", pxr::SdfValueTypeNames->Float3);
  int_predicate(greater_eq_vector3_i, 9, 9);
  vector3_arms(greater_eq_vector3_i);
  pxr::UsdShadeShader equal_vector3_i = shader(
      "EqualVector3I", "ND_ifequal_vector3I", pxr::SdfValueTypeNames->Float3);
  int_predicate(equal_vector3_i, 2, 2);
  vector3_arms(equal_vector3_i);
  pxr::UsdShadeShader equal_color3_b = shader(
      "EqualColor3B", "ND_ifequal_color3B", pxr::SdfValueTypeNames->Color3f);
  bool_predicate(equal_color3_b, true, true);
  color3_arms(equal_color3_b);
  pxr::UsdShadeShader equal_vector2_b = shader(
      "EqualVector2B", "ND_ifequal_vector2B", pxr::SdfValueTypeNames->Float2);
  bool_predicate(equal_vector2_b, false, false);
  vector2_arms(equal_vector2_b);
  pxr::UsdShadeShader equal_vector3_b = shader(
      "EqualVector3B", "ND_ifequal_vector3B", pxr::SdfValueTypeNames->Float3);
  bool_predicate(equal_vector3_b, true, true);
  vector3_arms(equal_vector3_b);

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  const auto reach = [&](const char *input_name,
                         const pxr::SdfValueTypeName &type,
                         const pxr::UsdShadeShader &node) {
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken(input_name), type)
                    .ConnectToSource(node.ConnectableAPI(), pxr::TfToken("out")))
        << input_name;
  };
  reach("unused_equal_vector2", pxr::SdfValueTypeNames->Float2, equal_vector2);
  reach("unused_greater_color4", pxr::SdfValueTypeNames->Color4f, greater_color4);
  reach("unused_greater_eq_color4", pxr::SdfValueTypeNames->Color4f, greater_eq_color4);
  reach("base_color", pxr::SdfValueTypeNames->Color3f, greater_color3_i);
  reach("unused_greater_eq_color3_i", pxr::SdfValueTypeNames->Color3f, greater_eq_color3_i);
  reach("unused_equal_color3_i", pxr::SdfValueTypeNames->Color3f, equal_color3_i);
  reach("unused_greater_color4_i", pxr::SdfValueTypeNames->Color4f, greater_color4_i);
  reach("unused_equal_color4_i", pxr::SdfValueTypeNames->Color4f, equal_color4_i);
  reach("unused_greater_vector2_i", pxr::SdfValueTypeNames->Float2, greater_vector2_i);
  reach("unused_greater_eq_vector2_i", pxr::SdfValueTypeNames->Float2, greater_eq_vector2_i);
  reach("unused_equal_vector2_i", pxr::SdfValueTypeNames->Float2, equal_vector2_i);
  reach("unused_greater_vector3_i", pxr::SdfValueTypeNames->Float3, greater_vector3_i);
  reach("unused_greater_eq_vector3_i", pxr::SdfValueTypeNames->Float3, greater_eq_vector3_i);
  reach("unused_equal_vector3_i", pxr::SdfValueTypeNames->Float3, equal_vector3_i);
  reach("unused_equal_color3_b", pxr::SdfValueTypeNames->Color3f, equal_color3_b);
  reach("unused_equal_vector2_b", pxr::SdfValueTypeNames->Float2, equal_vector2_b);
  reach("unused_equal_vector3_b", pxr::SdfValueTypeNames->Float3, equal_vector3_b);
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  vector<materialx::Link> outputs;
  string error;
  const vector<materialx::SelectedOutput> selected = {
      {equal_vector2.GetPath().GetString(), "ND_ifequal_vector2", "out", materialx::Type::Vector2},
      {greater_color4.GetPath().GetString(), "ND_ifgreater_color4", "out", materialx::Type::Color4},
      {greater_eq_color4.GetPath().GetString(), "ND_ifgreatereq_color4", "out", materialx::Type::Color4},
      {greater_color3_i.GetPath().GetString(), "ND_ifgreater_color3I", "out", materialx::Type::Color3},
      {greater_eq_color3_i.GetPath().GetString(), "ND_ifgreatereq_color3I", "out", materialx::Type::Color3},
      {equal_color3_i.GetPath().GetString(), "ND_ifequal_color3I", "out", materialx::Type::Color3},
      {greater_color4_i.GetPath().GetString(), "ND_ifgreater_color4I", "out", materialx::Type::Color4},
      {equal_color4_i.GetPath().GetString(), "ND_ifequal_color4I", "out", materialx::Type::Color4},
      {greater_vector2_i.GetPath().GetString(), "ND_ifgreater_vector2I", "out", materialx::Type::Vector2},
      {greater_eq_vector2_i.GetPath().GetString(), "ND_ifgreatereq_vector2I", "out", materialx::Type::Vector2},
      {equal_vector2_i.GetPath().GetString(), "ND_ifequal_vector2I", "out", materialx::Type::Vector2},
      {greater_vector3_i.GetPath().GetString(), "ND_ifgreater_vector3I", "out", materialx::Type::Vector3},
      {greater_eq_vector3_i.GetPath().GetString(), "ND_ifgreatereq_vector3I", "out", materialx::Type::Vector3},
      {equal_vector3_i.GetPath().GetString(), "ND_ifequal_vector3I", "out", materialx::Type::Vector3},
      {equal_color3_b.GetPath().GetString(), "ND_ifequal_color3B", "out", materialx::Type::Color3},
      {equal_vector2_b.GetPath().GetString(), "ND_ifequal_vector2B", "out", materialx::Type::Vector2},
      {equal_vector3_b.GetPath().GetString(), "ND_ifequal_vector3B", "out", materialx::Type::Vector3}};
  ASSERT_TRUE(materialx::resolve_manifest_outputs(material, "mtlx", selected, &graph, &outputs, &error))
      << error;
  ASSERT_EQ(outputs.size(), selected.size());

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : lowered.nodes) {
    nodes[node->name.string()] = node;
  }
  ASSERT_NE(dynamic_cast<MixVectorNode *>(nodes["EqualVector2"]), nullptr);
  ASSERT_NE(dynamic_cast<MixNode *>(nodes["GreaterColor4"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["GreaterEqColor4.condition"]), nullptr);
  ASSERT_NE(dynamic_cast<ValueNode *>(nodes["GreaterColor3I.condition"]), nullptr);
  ASSERT_NE(dynamic_cast<ValueNode *>(nodes["GreaterEqVector3I.condition"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["EqualColor3B.condition"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["EqualVector2B.condition"]), nullptr);
}

TEST(materialx_usdshade_reader, reads_and_lowers_literal_matrix_conditionals)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/MatrixConditionals"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };

  pxr::UsdShadeShader matrix33 = shader(
      "Matrix33", "ND_ifgreatereq_matrix33", pxr::SdfValueTypeNames->Matrix3d);
  matrix33.CreateInput(pxr::TfToken("value1"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  matrix33.CreateInput(pxr::TfToken("value2"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  matrix33.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Matrix3d)
      .Set(pxr::GfMatrix3d(1, 2, 3, 4, 5, 6, 7, 8, 9));
  matrix33.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Matrix3d)
      .Set(pxr::GfMatrix3d(9, 8, 7, 6, 5, 4, 3, 2, 1));

  pxr::UsdShadeShader matrix44 = shader(
      "Matrix44", "ND_ifequal_matrix44B", pxr::SdfValueTypeNames->Matrix4d);
  matrix44.CreateInput(pxr::TfToken("value1"), pxr::SdfValueTypeNames->Bool).Set(false);
  matrix44.CreateInput(pxr::TfToken("value2"), pxr::SdfValueTypeNames->Bool).Set(true);
  matrix44.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Matrix4d)
      .Set(pxr::GfMatrix4d(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 10, 20, 30, 1));
  matrix44.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Matrix4d)
      .Set(pxr::GfMatrix4d(2, 0, 0, 0, 0, 3, 0, 0, 0, 0, 4, 0, 40, 50, 60, 1));

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_matrix33"), pxr::SdfValueTypeNames->Matrix3d)
                  .ConnectToSource(matrix33.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_matrix44"), pxr::SdfValueTypeNames->Matrix4d)
                  .ConnectToSource(matrix44.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  vector<materialx::Link> outputs;
  string error;
  const vector<materialx::SelectedOutput> selected = {
      {matrix33.GetPath().GetString(), "ND_ifgreatereq_matrix33", "out", materialx::Type::Matrix33},
      {matrix44.GetPath().GetString(), "ND_ifequal_matrix44B", "out", materialx::Type::Matrix44}};
  ASSERT_TRUE(materialx::resolve_manifest_outputs(material, "mtlx", selected, &graph, &outputs, &error))
      << error;
  ASSERT_EQ(outputs.size(), selected.size());

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : lowered.nodes) {
    nodes[node->name.string()] = node;
  }
  auto *lowered33 = dynamic_cast<TextureCoordinateNode *>(nodes["Matrix33"]);
  auto *lowered44 = dynamic_cast<TextureCoordinateNode *>(nodes["Matrix44"]);
  ASSERT_NE(lowered33, nullptr);
  ASSERT_NE(lowered44, nullptr);
  EXPECT_FLOAT_EQ(lowered33->get_ob_tfm().x.x, 1.0f);
  EXPECT_FLOAT_EQ(lowered33->get_ob_tfm().z.z, 9.0f);
  EXPECT_FLOAT_EQ(lowered44->get_ob_tfm().x.x, 2.0f);
  EXPECT_FLOAT_EQ(lowered44->get_ob_tfm().x.w, 40.0f);
  EXPECT_FLOAT_EQ(lowered44->get_ob_tfm().z.w, 60.0f);
}

TEST(materialx_usdshade_reader, reads_and_lowers_integer_result_predicate_with_linked_operand)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/IntegerResultPredicate"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  const pxr::SdfValueTypeName integer = pxr::SdfValueTypeNames->Int;
  pxr::UsdShadeShader reader = shader("Reader", "ND_geompropvalue_integer", integer);
  reader.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String)
      .Set(string("conditional_value1"));
  reader.CreateInput(pxr::TfToken("default"), integer).Set(0);
  pxr::UsdShadeShader predicate = shader("Match", "ND_ifequal_integerI", integer);
  ASSERT_TRUE(predicate.CreateInput(pxr::TfToken("value1"), integer)
                  .ConnectToSource(reader.ConnectableAPI(), pxr::TfToken("out")));
  predicate.CreateInput(pxr::TfToken("value2"), integer).Set(7);
  predicate.CreateInput(pxr::TfToken("in1"), integer).Set(5);
  predicate.CreateInput(pxr::TfToken("in2"), integer).Set(-3);
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_integer"), integer)
                  .ConnectToSource(predicate.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  vector<materialx::Link> outputs;
  string error;
  const vector<materialx::SelectedOutput> selected = {
      {predicate.GetPath().GetString(), "ND_ifequal_integerI", "out", materialx::Type::Integer}};
  ASSERT_TRUE(materialx::resolve_manifest_outputs(material, "mtlx", selected, &graph, &outputs,
                                                  &error))
      << error;
  const materialx::Node *node = nullptr;
  for (const materialx::Node &candidate : graph.nodes) {
    if (candidate.nodedef == "ND_ifequal_integerI") {
      node = &candidate;
    }
  }
  ASSERT_NE(node, nullptr);
  ASSERT_TRUE(node->links.count("value1"));
  EXPECT_EQ(node->int_inputs.at("value2"), 7);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  MathNode *select = nullptr;
  for (ShaderNode *lowered_node : lowered.nodes) {
    if (lowered_node->name == node->name + ".float") {
      select = dynamic_cast<MathNode *>(lowered_node);
    }
  }
  ASSERT_NE(select, nullptr);
  EXPECT_EQ(select->get_math_type(), NODE_MATH_MULTIPLY_ADD);
  EXPECT_FLOAT_EQ(select->get_value2(), 8.0f);
  EXPECT_FLOAT_EQ(select->get_value3(), -3.0f);
  ASSERT_NE(select->input("Value1")->link, nullptr);
  EXPECT_EQ(select->input("Value1")->link->parent->name.string(), node->name + ".condition");
}

TEST(materialx_usdshade_reader, reads_and_lowers_linked_float_conditionals)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/FloatConditionals"));
  const auto shader = [&](const char *name, const char *id) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/FloatConditionals").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
    return result;
  };
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/FloatConditionals/OpenPBR"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader one = shader("One", "ND_constant_float");
  one.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  pxr::UsdShadeShader greater = shader("Greater", "ND_ifgreater_float");
  pxr::UsdShadeShader greater_equal = shader("GreaterEqual", "ND_ifgreatereq_float");
  pxr::UsdShadeShader equal = shader("Equal", "ND_ifequal_float");

  ASSERT_TRUE(greater.CreateInput(pxr::TfToken("value1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(one.ConnectableAPI(), pxr::TfToken("out")));
  greater.CreateInput(pxr::TfToken("value2"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  greater.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).Set(0.75f);
  greater.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  ASSERT_TRUE(greater_equal.CreateInput(pxr::TfToken("value1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(greater.ConnectableAPI(), pxr::TfToken("out")));
  greater_equal.CreateInput(pxr::TfToken("value2"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  greater_equal.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  greater_equal.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  ASSERT_TRUE(equal.CreateInput(pxr::TfToken("value1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(greater_equal.ConnectableAPI(), pxr::TfToken("out")));
  equal.CreateInput(pxr::TfToken("value2"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  equal.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).Set(0.8f);
  equal.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(0.2f);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(equal.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  std::unordered_map<string, ShaderNode *> nodes;
  int greater_count = 0, less_count = 0, subtract_count = 0;
  int compare_count = 0, maximum_count = 0, mix_count = 0, select_count = 0;
  for (ShaderNode *node : lowered.nodes) {
    nodes[node->name.string()] = node;
    if (const auto *math = dynamic_cast<MathNode *>(node)) {
      select_count += math->get_math_type() == NODE_MATH_MATERIALX_SELECT;
      greater_count += math->get_math_type() == NODE_MATH_GREATER_THAN;
      less_count += math->get_math_type() == NODE_MATH_LESS_THAN;
      subtract_count += math->get_math_type() == NODE_MATH_SUBTRACT;
      compare_count += math->get_math_type() == NODE_MATH_COMPARE;
      maximum_count += math->get_math_type() == NODE_MATH_MAXIMUM;
    }
    mix_count += dynamic_cast<MixFloatNode *>(node) != nullptr;
  }
  EXPECT_EQ(greater_count, 2);
  EXPECT_EQ(less_count, 2);
  EXPECT_EQ(subtract_count, 3);
  EXPECT_EQ(compare_count, 0);
  EXPECT_EQ(maximum_count, 0);
  /* True selects, not 0/1-factor Mix nodes (0 * NaN leaked; measured). */
  EXPECT_EQ(mix_count, 0);
  EXPECT_EQ(select_count, 3);

  for (const char *name : {"Greater", "Greater.condition", "GreaterEqual",
                           "GreaterEqual.less", "GreaterEqual.condition", "Equal",
                           "Equal.less", "Equal.greater", "Equal.not_less",
                           "Equal.condition", "OpenPBR"}) {
    ASSERT_NE(nodes[name], nullptr) << name;
  }
  for (const char *name : {"Greater", "GreaterEqual", "Equal"}) {
    auto *select = dynamic_cast<MathNode *>(nodes[name]);
    ASSERT_NE(select, nullptr) << name;
    EXPECT_EQ(select->get_math_type(), NODE_MATH_MATERIALX_SELECT);
    EXPECT_EQ(select->input("Value1")->link,
              nodes[string(name) + ".condition"]->output("Value"));
  }
  EXPECT_EQ(nodes["Greater.condition"]->input("Value1")->link, nullptr);
  EXPECT_FLOAT_EQ(
      dynamic_cast<MathNode *>(nodes["Greater.condition"])->get_value1(), 1.0f);
  EXPECT_FLOAT_EQ(
      dynamic_cast<MathNode *>(nodes["Greater.condition"])->get_value2(), 1.0f);
  EXPECT_EQ(nodes["GreaterEqual.less"]->input("Value1")->link,
            nodes["Greater"]->output("Value"));
  EXPECT_EQ(nodes["GreaterEqual.condition"]->input("Value2")->link,
            nodes["GreaterEqual.less"]->output("Value"));
  EXPECT_EQ(nodes["Equal.less"]->input("Value1")->link,
            nodes["GreaterEqual"]->output("Value"));
  EXPECT_EQ(nodes["Equal.greater"]->input("Value1")->link,
            nodes["GreaterEqual"]->output("Value"));
  EXPECT_EQ(nodes["Equal.not_less"]->input("Value2")->link,
            nodes["Equal.less"]->output("Value"));
  EXPECT_EQ(nodes["Equal.condition"]->input("Value1")->link,
            nodes["Equal.not_less"]->output("Value"));
  EXPECT_EQ(nodes["Equal.condition"]->input("Value2")->link,
            nodes["Equal.greater"]->output("Value"));
  EXPECT_EQ(nodes["OpenPBR"]->input("Roughness")->link,
            nodes["Equal"]->output("Value"));

  const auto *greater_select = dynamic_cast<MathNode *>(nodes["Greater"]);
  const auto *greater_equal_select = dynamic_cast<MathNode *>(nodes["GreaterEqual"]);
  const auto *equal_select = dynamic_cast<MathNode *>(nodes["Equal"]);
  EXPECT_FLOAT_EQ(greater_select->get_value3(), 0.25f);
  EXPECT_FLOAT_EQ(greater_select->get_value2(), 0.75f);
  EXPECT_FLOAT_EQ(greater_equal_select->get_value3(), 0.0f);
  EXPECT_FLOAT_EQ(greater_equal_select->get_value2(), 0.5f);
  EXPECT_FLOAT_EQ(equal_select->get_value3(), 0.2f);
  EXPECT_FLOAT_EQ(equal_select->get_value2(), 0.8f);
}

TEST(materialx_usdshade_reader, reads_and_lowers_linked_color3_conditionals)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ColorConditionals"));
  const auto shader = [&](const char *name, const char *id) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/ColorConditionals").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
    return result;
  };
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/ColorConditionals/OpenPBR"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  const auto color = [&](const char *name, const pxr::GfVec3f &value) {
    pxr::UsdShadeShader result = shader(name, "ND_constant_color3");
    result.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f).Set(value);
    return result;
  };
  pxr::UsdShadeShader red = color("Red", pxr::GfVec3f(0.8f, 0.1f, 0.1f));
  pxr::UsdShadeShader green = color("Green", pxr::GfVec3f(0.1f, 0.8f, 0.1f));
  pxr::UsdShadeShader blue = color("Blue", pxr::GfVec3f(0.1f, 0.1f, 0.8f));
  pxr::UsdShadeShader white = color("White", pxr::GfVec3f(0.8f));
  pxr::UsdShadeShader greater = shader("Greater", "ND_ifgreater_color3");
  pxr::UsdShadeShader greater_equal = shader("GreaterEqual", "ND_ifgreatereq_color3");
  pxr::UsdShadeShader equal = shader("Equal", "ND_ifequal_color3");
  for (pxr::UsdShadeShader conditional : {greater, greater_equal, equal}) {
    conditional.CreateInput(pxr::TfToken("value1"), pxr::SdfValueTypeNames->Float).Set(1.0f);
    conditional.CreateInput(pxr::TfToken("value2"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  }
  ASSERT_TRUE(greater.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(red.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(greater.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(green.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(greater_equal.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(greater.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(greater_equal.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(blue.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(equal.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(greater_equal.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(equal.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(white.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(equal.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  std::unordered_map<string, ShaderNode *> nodes;
  int greater_count = 0, less_count = 0, subtract_count = 0;
  int compare_count = 0, maximum_count = 0, mix_count = 0;
  for (ShaderNode *node : lowered.nodes) {
    nodes[node->name.string()] = node;
    if (const auto *math = dynamic_cast<MathNode *>(node)) {
      greater_count += math->get_math_type() == NODE_MATH_GREATER_THAN;
      less_count += math->get_math_type() == NODE_MATH_LESS_THAN;
      subtract_count += math->get_math_type() == NODE_MATH_SUBTRACT;
      compare_count += math->get_math_type() == NODE_MATH_COMPARE;
      maximum_count += math->get_math_type() == NODE_MATH_MAXIMUM;
    }
    mix_count += dynamic_cast<MixNode *>(node) != nullptr;
  }
  EXPECT_EQ(greater_count, 2);
  EXPECT_EQ(less_count, 2);
  EXPECT_EQ(subtract_count, 3);
  EXPECT_EQ(compare_count, 0);
  EXPECT_EQ(maximum_count, 0);
  EXPECT_EQ(mix_count, 3);
  ASSERT_NE(nodes["Greater"], nullptr);
  ASSERT_NE(dynamic_cast<MixNode *>(nodes["Greater"]), nullptr);
  ASSERT_NE(nodes["GreaterEqual"], nullptr);
  ASSERT_NE(dynamic_cast<MixNode *>(nodes["GreaterEqual"]), nullptr);
  ASSERT_NE(nodes["Equal"], nullptr);
  ASSERT_NE(dynamic_cast<MixNode *>(nodes["Equal"]), nullptr);
  ASSERT_NE(nodes["Greater.condition"], nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["Greater.condition"]), nullptr);
  EXPECT_EQ(static_cast<MathNode *>(nodes["Greater.condition"])->get_math_type(), NODE_MATH_GREATER_THAN);
  ASSERT_NE(nodes["GreaterEqual.less"], nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["GreaterEqual.less"]), nullptr);
  EXPECT_EQ(static_cast<MathNode *>(nodes["GreaterEqual.less"])->get_math_type(), NODE_MATH_LESS_THAN);
  ASSERT_NE(nodes["GreaterEqual.condition"], nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["GreaterEqual.condition"]), nullptr);
  EXPECT_EQ(static_cast<MathNode *>(nodes["GreaterEqual.condition"])->get_math_type(), NODE_MATH_SUBTRACT);
  ASSERT_NE(nodes["Equal.less"], nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["Equal.less"]), nullptr);
  EXPECT_EQ(static_cast<MathNode *>(nodes["Equal.less"])->get_math_type(), NODE_MATH_LESS_THAN);
  ASSERT_NE(nodes["Equal.greater"], nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["Equal.greater"]), nullptr);
  EXPECT_EQ(static_cast<MathNode *>(nodes["Equal.greater"])->get_math_type(), NODE_MATH_GREATER_THAN);
  ASSERT_NE(nodes["Equal.not_less"], nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["Equal.not_less"]), nullptr);
  EXPECT_EQ(static_cast<MathNode *>(nodes["Equal.not_less"])->get_math_type(), NODE_MATH_SUBTRACT);
  ASSERT_NE(nodes["Equal.condition"], nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["Equal.condition"]), nullptr);
  EXPECT_EQ(static_cast<MathNode *>(nodes["Equal.condition"])->get_math_type(), NODE_MATH_SUBTRACT);
  for (const char *name : {"Greater.condition", "GreaterEqual.less", "Equal.less", "Equal.greater"}) {
    auto *predicate = static_cast<MathNode *>(nodes[name]);
    EXPECT_FLOAT_EQ(predicate->get_value1(), 1.0f);
    EXPECT_FLOAT_EQ(predicate->get_value2(), 1.0f);
    EXPECT_EQ(predicate->input("Value1")->link, nullptr);
    EXPECT_EQ(predicate->input("Value2")->link, nullptr);
  }
  EXPECT_EQ(nodes["Greater"]->input("Fac")->link,
            nodes["Greater.condition"]->output("Value"));
  EXPECT_EQ(nodes["GreaterEqual"]->input("Fac")->link,
            nodes["GreaterEqual.condition"]->output("Value"));
  EXPECT_EQ(nodes["Equal"]->input("Fac")->link,
            nodes["Equal.condition"]->output("Value"));
  EXPECT_EQ(nodes["GreaterEqual.condition"]->input("Value2")->link,
            nodes["GreaterEqual.less"]->output("Value"));
  EXPECT_EQ(nodes["Equal.not_less"]->input("Value2")->link,
            nodes["Equal.less"]->output("Value"));
  EXPECT_EQ(nodes["Equal.condition"]->input("Value1")->link,
            nodes["Equal.not_less"]->output("Value"));
  EXPECT_EQ(nodes["Equal.condition"]->input("Value2")->link,
            nodes["Equal.greater"]->output("Value"));
}

TEST(materialx_usdshade_reader, reads_and_lowers_linked_vector3_conditionals)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory(); ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/VectorConditionals"));
  const auto shader = [&](const char *name, const char *id) { pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/VectorConditionals").AppendChild(pxr::TfToken(name))); node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id))); node.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3); return node; };
  pxr::UsdShadeShader first = shader("First", "ND_constant_vector3"); first.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(1.0f, 0.0f, 0.0f));
  pxr::UsdShadeShader second = shader("Second", "ND_constant_vector3"); second.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(0.0f, 1.0f, 0.0f));
  pxr::UsdShadeShader greater = shader("Greater", "ND_ifgreater_vector3"), greater_equal = shader("GreaterEqual", "ND_ifgreatereq_vector3"), equal = shader("Equal", "ND_ifequal_vector3");
  for (pxr::UsdShadeShader node : {greater, greater_equal, equal}) { node.CreateInput(pxr::TfToken("value1"), pxr::SdfValueTypeNames->Float).Set(1.0f); node.CreateInput(pxr::TfToken("value2"), pxr::SdfValueTypeNames->Float).Set(1.0f); }
  ASSERT_TRUE(greater.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float3).ConnectToSource(first.ConnectableAPI(), pxr::TfToken("out"))); ASSERT_TRUE(greater.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float3).ConnectToSource(second.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(greater_equal.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float3).ConnectToSource(greater.ConnectableAPI(), pxr::TfToken("out"))); ASSERT_TRUE(greater_equal.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float3).ConnectToSource(second.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(equal.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float3).ConnectToSource(greater_equal.ConnectableAPI(), pxr::TfToken("out"))); ASSERT_TRUE(equal.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float3).ConnectToSource(first.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader normalmap = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/VectorConditionals/Normalmap")); normalmap.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_normalmap_float"))); normalmap.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3); ASSERT_TRUE(normalmap.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3).ConnectToSource(equal.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/VectorConditionals/OpenPBR")); surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader"))); surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token); ASSERT_TRUE(surface.CreateInput(pxr::TfToken("geometry_normal"), pxr::SdfValueTypeNames->Float3).ConnectToSource(normalmap.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal); ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
  materialx::Graph source; string error; ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error; ShaderGraph lowered; ASSERT_TRUE(materialx::lower(source, &lowered));
  std::unordered_map<string, ShaderNode *> nodes;
  int greater_count = 0, less_count = 0, subtract_count = 0;
  int compare_count = 0, maximum_count = 0, mix_count = 0;
  for (ShaderNode *node : lowered.nodes) {
    nodes[node->name.string()] = node;
    if (const auto *math = dynamic_cast<MathNode *>(node)) {
      greater_count += math->get_math_type() == NODE_MATH_GREATER_THAN;
      less_count += math->get_math_type() == NODE_MATH_LESS_THAN;
      subtract_count += math->get_math_type() == NODE_MATH_SUBTRACT;
      compare_count += math->get_math_type() == NODE_MATH_COMPARE;
      maximum_count += math->get_math_type() == NODE_MATH_MAXIMUM;
    }
    mix_count += dynamic_cast<MixVectorNode *>(node) != nullptr;
  }
  EXPECT_EQ(greater_count, 2);
  EXPECT_EQ(less_count, 2);
  EXPECT_EQ(subtract_count, 3);
  EXPECT_EQ(compare_count, 0);
  EXPECT_EQ(maximum_count, 0);
  EXPECT_EQ(mix_count, 3);
  ASSERT_NE(nodes["Greater"], nullptr);
  ASSERT_NE(dynamic_cast<MixVectorNode *>(nodes["Greater"]), nullptr);
  ASSERT_NE(nodes["GreaterEqual"], nullptr);
  ASSERT_NE(dynamic_cast<MixVectorNode *>(nodes["GreaterEqual"]), nullptr);
  ASSERT_NE(nodes["Equal"], nullptr);
  ASSERT_NE(dynamic_cast<MixVectorNode *>(nodes["Equal"]), nullptr);
  ASSERT_NE(nodes["Greater.condition"], nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["Greater.condition"]), nullptr);
  EXPECT_EQ(static_cast<MathNode *>(nodes["Greater.condition"])->get_math_type(), NODE_MATH_GREATER_THAN);
  ASSERT_NE(nodes["GreaterEqual.less"], nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["GreaterEqual.less"]), nullptr);
  EXPECT_EQ(static_cast<MathNode *>(nodes["GreaterEqual.less"])->get_math_type(), NODE_MATH_LESS_THAN);
  ASSERT_NE(nodes["GreaterEqual.condition"], nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["GreaterEqual.condition"]), nullptr);
  EXPECT_EQ(static_cast<MathNode *>(nodes["GreaterEqual.condition"])->get_math_type(), NODE_MATH_SUBTRACT);
  ASSERT_NE(nodes["Equal.less"], nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["Equal.less"]), nullptr);
  EXPECT_EQ(static_cast<MathNode *>(nodes["Equal.less"])->get_math_type(), NODE_MATH_LESS_THAN);
  ASSERT_NE(nodes["Equal.greater"], nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["Equal.greater"]), nullptr);
  EXPECT_EQ(static_cast<MathNode *>(nodes["Equal.greater"])->get_math_type(), NODE_MATH_GREATER_THAN);
  ASSERT_NE(nodes["Equal.not_less"], nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["Equal.not_less"]), nullptr);
  EXPECT_EQ(static_cast<MathNode *>(nodes["Equal.not_less"])->get_math_type(), NODE_MATH_SUBTRACT);
  ASSERT_NE(nodes["Equal.condition"], nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(nodes["Equal.condition"]), nullptr);
  EXPECT_EQ(static_cast<MathNode *>(nodes["Equal.condition"])->get_math_type(), NODE_MATH_SUBTRACT);
  for (const char *name : {"Greater.condition", "GreaterEqual.less", "Equal.less", "Equal.greater"}) {
    auto *predicate = static_cast<MathNode *>(nodes[name]);
    EXPECT_FLOAT_EQ(predicate->get_value1(), 1.0f);
    EXPECT_FLOAT_EQ(predicate->get_value2(), 1.0f);
    EXPECT_EQ(predicate->input("Value1")->link, nullptr);
    EXPECT_EQ(predicate->input("Value2")->link, nullptr);
  }
  EXPECT_EQ(nodes["Greater"]->input("Factor")->link,
            nodes["Greater.condition"]->output("Value"));
  EXPECT_EQ(nodes["GreaterEqual"]->input("Factor")->link,
            nodes["GreaterEqual.condition"]->output("Value"));
  EXPECT_EQ(nodes["Equal"]->input("Factor")->link,
            nodes["Equal.condition"]->output("Value"));
  EXPECT_EQ(nodes["GreaterEqual.condition"]->input("Value2")->link,
            nodes["GreaterEqual.less"]->output("Value"));
  EXPECT_EQ(nodes["Equal.not_less"]->input("Value2")->link,
            nodes["Equal.less"]->output("Value"));
  EXPECT_EQ(nodes["Equal.condition"]->input("Value1")->link,
            nodes["Equal.not_less"]->output("Value"));
  EXPECT_EQ(nodes["Equal.condition"]->input("Value2")->link,
            nodes["Equal.greater"]->output("Value"));
}

TEST(materialx_usdshade_reader, integer_predicate_float_conditional_reads_connected_operands)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::SdfPath look_path("/Looks/IntPredicate");
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, look_path);
  const auto define = [&](const char *name, const char *nodedef) {
    pxr::UsdShadeShader shader = pxr::UsdShadeShader::Define(
        stage, look_path.AppendChild(pxr::TfToken(name)));
    shader.CreateIdAttr(pxr::VtValue(pxr::TfToken(nodedef)));
    return shader;
  };
  pxr::UsdShadeShader under_test = define("under_test", "ND_constant_integer");
  under_test.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Int).Set(2147483647);
  under_test.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Int);
  pxr::UsdShadeShader bound = define("bound", "ND_geompropvalue_integer");
  bound.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String)
      .Set(string("bound_lower"));
  bound.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Int).Set(0);
  bound.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Int);
  pxr::UsdShadeShader mask = define("mask", "ND_ifequal_floatI");
  mask.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  mask.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  ASSERT_TRUE(mask.CreateInput(pxr::TfToken("value1"), pxr::SdfValueTypeNames->Int)
                  .ConnectToSource(under_test.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(mask.CreateInput(pxr::TfToken("value2"), pxr::SdfValueTypeNames->Int)
                  .ConnectToSource(bound.ConnectableAPI(), pxr::TfToken("out")));
  mask.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader convert = define("display", "ND_convert_float_color3");
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(mask.ConnectableAPI(), pxr::TfToken("out")));
  convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  pxr::UsdShadeShader surface = define("Surface", "ND_standard_surface_surfaceshader");
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto conditional = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
    return node.nodedef == "ND_ifequal_floatI";
  });
  ASSERT_NE(conditional, graph.nodes.end());
  EXPECT_TRUE(conditional->int_inputs.empty());
  ASSERT_TRUE(conditional->links.contains("value1"));
  ASSERT_TRUE(conditional->links.contains("value2"));
  EXPECT_EQ(conditional->links.at("value1").type, materialx::Type::Integer);
  EXPECT_EQ(conditional->links.at("value2").type, materialx::Type::Integer);
  ASSERT_TRUE(materialx::validate(graph));
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered)) << "connected integer predicate";
}


/* With the add-on's
 * private Int32 word projection (measured ND_constant_integer read),
 * ND_ifequal_floatI / ND_ifgreater_floatI
 * compare ND_constant_integer 2147483647 against the private word attribute
 * exactly; one-Float32 comparison made 2147483646 == 2147483647. */
TEST(materialx_usdshade_reader, integer_predicate_private_words_compare_int32_exactly)
{
  for (const char *nodedef : {"ND_ifequal_floatI", "ND_ifgreater_floatI"}) {
    SCOPED_TRACE(nodedef);
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    const pxr::SdfPath look_path("/Looks/IntWords");
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, look_path);
    const auto define = [&](const char *name, const char *id) {
      pxr::UsdShadeShader shader = pxr::UsdShadeShader::Define(
          stage, look_path.AppendChild(pxr::TfToken(name)));
      shader.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      return shader;
    };
    pxr::UsdShadeShader under_test = define("under_test", "ND_constant_integer");
    under_test.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Int).Set(2147483647);
    under_test.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Int);
    pxr::UsdShadeShader bound = define("bound", "ND_geompropvalue_integer");
    bound.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String)
        .Set(string("bound_negative"));
    bound.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Int).Set(0);
    bound.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Int);
    pxr::UsdShadeShader mask = define("mask", nodedef);
    mask.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).Set(1.0f);
    mask.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(0.0f);
    ASSERT_TRUE(mask.CreateInput(pxr::TfToken("value1"), pxr::SdfValueTypeNames->Int)
                    .ConnectToSource(under_test.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(mask.CreateInput(pxr::TfToken("value2"), pxr::SdfValueTypeNames->Int)
                    .ConnectToSource(bound.ConnectableAPI(), pxr::TfToken("out")));
    const auto set_string = [&](const char *name, const string &value) {
      mask.CreateInput(pxr::TfToken(name), pxr::SdfValueTypeNames->String).Set(value);
    };
    set_string("mx_private_words_value2", "__mx_private_i32_words_12667394ac87b1a2");
    set_string("mx_public_geomprop_value2", "bound_negative");
    set_string("mx_public_graph_sha256", string(64, 'a'));
    set_string("mx_projection_descriptor_sha256", string(64, 'b'));
    mask.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
    pxr::UsdShadeShader convert = define("display", "ND_convert_float_color3");
    ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(mask.ConnectableAPI(), pxr::TfToken("out")));
    convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
    pxr::UsdShadeShader surface = define("Surface", "ND_standard_surface_surfaceshader");
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                    .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
    const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                      pxr::TfToken("out")));
    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
    const auto conditional = std::find_if(
        graph.nodes.begin(), graph.nodes.end(),
        [&](const materialx::Node &node) { return node.nodedef == nodedef; });
    ASSERT_NE(conditional, graph.nodes.end());
    EXPECT_FALSE(conditional->links.contains("value2"));
    EXPECT_EQ(conditional->string_inputs.at("mx_private_words_value2"),
              "__mx_private_i32_words_12667394ac87b1a2");
    ASSERT_TRUE(materialx::validate(graph));
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
    ShaderNode *condition = nullptr;
    AttributeNode *attribute = nullptr;
    for (ShaderNode *node : lowered.nodes) {
      const string name = node->name.string();
      if (name.size() > 10 && name.compare(name.size() - 10, 10, ".condition") == 0 &&
          name.find(".i32.") == string::npos)
      {
        condition = node;
      }
      if (auto *a = dynamic_cast<AttributeNode *>(node)) {
        attribute = a->get_attribute() == ustring("__mx_private_i32_words_12667394ac87b1a2") ?
                        a : attribute;
      }
    }
    ASSERT_NE(condition, nullptr);
    ASSERT_NE(attribute, nullptr);
    /* Evaluate the lowered condition for a given private word pair. */
    std::function<float(ShaderOutput *, float, float)> eval =
        [&](ShaderOutput *output, const float high, const float low) -> float {
      ShaderNode *node = output->parent;
      if (auto *value = dynamic_cast<ValueNode *>(node)) {
        return value->get_value();
      }
      if (dynamic_cast<SeparateXYZNode *>(node)) {
        ShaderNode *source_node = node->input("Vector")->link->parent;
        while (dynamic_cast<ConvertNode *>(source_node) != nullptr) {
          source_node = source_node->inputs[0]->link->parent;
        }
        auto *source = dynamic_cast<AttributeNode *>(source_node);
        EXPECT_NE(source, nullptr) << source_node->type->name.string();
        EXPECT_TRUE(source != nullptr &&
                    source->get_attribute() == ustring("__mx_private_i32_words_12667394ac87b1a2"));
        return output->name() == "X" ? high : output->name() == "Y" ? low : 0.0f;
      }
      if (dynamic_cast<ConvertNode *>(node)) {
        return eval(node->inputs[0]->link, high, low);
      }
      auto *math = dynamic_cast<MathNode *>(node);
      EXPECT_NE(math, nullptr) << node->name.string();
      if (math == nullptr) {
        return NAN;
      }
      const float a = math->input("Value1")->link ? eval(math->input("Value1")->link, high, low) :
                                                    math->get_value1();
      const float b = math->input("Value2")->link ? eval(math->input("Value2")->link, high, low) :
                                                    math->get_value2();
      switch (math->get_math_type()) {
        case NODE_MATH_GREATER_THAN:
          return a > b ? 1.0f : 0.0f;
        case NODE_MATH_LESS_THAN:
          return a < b ? 1.0f : 0.0f;
        case NODE_MATH_MAXIMUM:
          return std::max(a, b);
        case NODE_MATH_SUBTRACT:
          return a - b;
        case NODE_MATH_MULTIPLY:
          return a * b;
        default:
          ADD_FAILURE() << "unexpected math type in " << node->name.string();
          return NAN;
      }
    };
    const bool equal = string(nodedef) == "ND_ifequal_floatI";
    /* 2147483647 = (32767, 65535); 2147483646 = (32767, 65534);
     * -2147483648 = (-32768, 0). */
    ShaderOutput *result = condition->output("Value");
    EXPECT_EQ(eval(result, 32767.0f, 65535.0f), equal ? 1.0f : 0.0f);
    EXPECT_EQ(eval(result, 32767.0f, 65534.0f), equal ? 0.0f : 1.0f);
    EXPECT_EQ(eval(result, -32768.0f, 0.0f), equal ? 0.0f : 1.0f);
  }
}


/* ND_if*_integerI result arms may be direct static ND_constant_integer
 * producers, with linked or literal predicate operands (measured host
 * behavior, ported with its observer fixture). */
TEST(materialx_usdshade_reader, integerI_predicates_fold_constant_integer_arms)
{
  const struct {
    const char *id;
    int value1;
    int value2;
    bool linked_predicate;
    float expected;
  } cases[] = {{"ND_ifequal_integerI", 4, 4, true, 10.0f},
               {"ND_ifequal_integerI", 4, 5, true, -10.0f},
               {"ND_ifequal_integerI", 4, 4, false, 10.0f},
               {"ND_ifgreater_integerI", 5, 4, true, 10.0f},
               {"ND_ifgreater_integerI", 4, 4, true, -10.0f},
               {"ND_ifgreater_integerI", 4, 4, false, -10.0f},
               {"ND_ifgreatereq_integerI", 4, 4, true, 10.0f},
               {"ND_ifgreatereq_integerI", 3, 4, true, -10.0f},
               {"ND_ifgreatereq_integerI", 5, 4, false, 10.0f}};
  for (const auto &test : cases) {
    SCOPED_TRACE(string(test.id) + " " + std::to_string(test.value1) + " " +
                 std::to_string(test.value2) + (test.linked_predicate ? " linked" : " literal"));
    IntegerObserverProbe probe;
    pxr::UsdShadeShader predicate = probe.shader("Predicate", test.id, pxr::SdfValueTypeNames->Int);
    const pxr::SdfValueTypeName integer = pxr::SdfValueTypeNames->Int;
    ASSERT_TRUE(predicate.CreateInput(pxr::TfToken("in1"), integer)
                    .ConnectToSource(probe.constant_integer("K1", 10).ConnectableAPI(),
                                     pxr::TfToken("out")));
    ASSERT_TRUE(predicate.CreateInput(pxr::TfToken("in2"), integer)
                    .ConnectToSource(probe.constant_integer("K2", -10).ConnectableAPI(),
                                     pxr::TfToken("out")));
    if (test.linked_predicate) {
      ASSERT_TRUE(predicate.CreateInput(pxr::TfToken("value1"), integer)
                      .ConnectToSource(probe.constant_integer("V1", test.value1).ConnectableAPI(),
                                       pxr::TfToken("out")));
      ASSERT_TRUE(predicate.CreateInput(pxr::TfToken("value2"), integer)
                      .ConnectToSource(probe.constant_integer("V2", test.value2).ConnectableAPI(),
                                       pxr::TfToken("out")));
    }
    else {
      predicate.CreateInput(pxr::TfToken("value1"), integer).Set(test.value1);
      predicate.CreateInput(pxr::TfToken("value2"), integer).Set(test.value2);
    }
    probe.observe_integer(predicate);
    float3 color;
    string error;
    ASSERT_TRUE(probe.evaluate(&color, &error)) << error;
    EXPECT_EQ(color, make_float3(test.expected)) << color.x;
  }

  /* A non-constant producer for a result arm stays refused. */
  IntegerObserverProbe probe;
  pxr::UsdShadeShader predicate = probe.shader(
      "Predicate", "ND_ifequal_integerI", pxr::SdfValueTypeNames->Int);
  pxr::UsdShadeShader add = probe.shader("Add", "ND_add_integer", pxr::SdfValueTypeNames->Int);
  add.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Int).Set(1);
  add.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Int).Set(2);
  ASSERT_TRUE(predicate.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Int)
                  .ConnectToSource(add.ConnectableAPI(), pxr::TfToken("out")));
  predicate.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Int).Set(0);
  predicate.CreateInput(pxr::TfToken("value1"), pxr::SdfValueTypeNames->Int).Set(0);
  predicate.CreateInput(pxr::TfToken("value2"), pxr::SdfValueTypeNames->Int).Set(0);
  probe.observe_integer(predicate);
  float3 color;
  string error;
  EXPECT_FALSE(probe.evaluate(&color, &error));
}


/* ND_ifequal_integerB result arms may be direct static ND_constant_integer
 * producers; linked ND_constant_boolean selectors pick the arm (measured
 * host behavior, ported with its observer fixture). */
TEST(materialx_usdshade_reader, ifequal_integerB_folds_constant_integer_arms)
{
  for (const bool linked_selector : {true, false}) {
    for (const bool value2 : {true, false}) {
      SCOPED_TRACE(string(linked_selector ? "linked" : "literal") +
                   (value2 ? " equal" : " different"));
      IntegerObserverProbe probe;
      pxr::UsdShadeShader predicate = probe.shader(
          "Predicate", "ND_ifequal_integerB", pxr::SdfValueTypeNames->Int);
      const pxr::SdfValueTypeName integer = pxr::SdfValueTypeNames->Int;
      const pxr::SdfValueTypeName boolean = pxr::SdfValueTypeNames->Bool;
      ASSERT_TRUE(predicate.CreateInput(pxr::TfToken("in1"), integer)
                      .ConnectToSource(probe.constant_integer("K1", 11).ConnectableAPI(),
                                       pxr::TfToken("out")));
      ASSERT_TRUE(predicate.CreateInput(pxr::TfToken("in2"), integer)
                      .ConnectToSource(probe.constant_integer("K2", -11).ConnectableAPI(),
                                       pxr::TfToken("out")));
      if (linked_selector) {
        ASSERT_TRUE(predicate.CreateInput(pxr::TfToken("value1"), boolean)
                        .ConnectToSource(probe.constant_boolean("B1", true).ConnectableAPI(),
                                         pxr::TfToken("out")));
        ASSERT_TRUE(predicate.CreateInput(pxr::TfToken("value2"), boolean)
                        .ConnectToSource(probe.constant_boolean("B2", value2).ConnectableAPI(),
                                         pxr::TfToken("out")));
      }
      else {
        predicate.CreateInput(pxr::TfToken("value1"), boolean).Set(true);
        predicate.CreateInput(pxr::TfToken("value2"), boolean).Set(value2);
      }
      probe.observe_integer(predicate);
      float3 color;
      string error;
      ASSERT_TRUE(probe.evaluate(&color, &error)) << error;
      EXPECT_EQ(color, make_float3(value2 ? 11.0f : -11.0f)) << color.x;
    }
  }
}

TEST(materialx_usdshade_reader, reads_vector2_and_color4_float_predicate_conditionals)
{
  /* Real MaterialX stdlib_defs.mtlx nodedefs:
   * ND_ifgreater_vector2 has float value1/value2 and vector2 in1/in2/out;
   * ND_ifequal_color4 has float value1/value2 and color4 in1/in2/out. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ConditionalMaterial"));
  const auto shader = [&](const char *name, const char *id) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/ConditionalMaterial").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    return result;
  };

  pxr::UsdShadeShader surface = shader("OpenPBR", "ND_open_pbr_surface_surfaceshader");
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader vector2_conditional = shader("Vector2Conditional", "ND_ifgreater_vector2");
  vector2_conditional.CreateInput(pxr::TfToken("value1"), pxr::SdfValueTypeNames->Float)
      .Set(3.0f);
  vector2_conditional.CreateInput(pxr::TfToken("value2"), pxr::SdfValueTypeNames->Float)
      .Set(2.0f);
  vector2_conditional.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.5f));
  vector2_conditional.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.75f, 1.0f));
  vector2_conditional.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);

  pxr::UsdShadeShader to_vector3 = shader("ToVector3", "ND_convert_vector2_vector3");
  ASSERT_TRUE(to_vector3.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(vector2_conditional.ConnectableAPI(), pxr::TfToken("out")));
  to_vector3.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);

  pxr::UsdShadeShader normalmap = shader("NormalMap", "ND_normalmap_float");
  ASSERT_TRUE(normalmap.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(to_vector3.ConnectableAPI(), pxr::TfToken("out")));
  normalmap.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("geometry_normal"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(normalmap.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader color4_conditional = shader("Color4Conditional", "ND_ifequal_color4");
  color4_conditional.CreateInput(pxr::TfToken("value1"), pxr::SdfValueTypeNames->Float)
      .Set(1.0f);
  color4_conditional.CreateInput(pxr::TfToken("value2"), pxr::SdfValueTypeNames->Float)
      .Set(1.0f);
  color4_conditional.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.1f, 0.2f, 0.3f, 0.4f));
  color4_conditional.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Color4f)
      .Set(pxr::GfVec4f(0.5f, 0.6f, 0.7f, 0.8f));
  color4_conditional.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color4f);

  pxr::UsdShadeShader to_color3 = shader("ToColor3", "ND_convert_color4_color3");
  ASSERT_TRUE(to_color3.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(color4_conditional.ConnectableAPI(), pxr::TfToken("out")));
  to_color3.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(to_color3.ConnectableAPI(), pxr::TfToken("out")));

  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  const materialx::Node *read_vector2 = nullptr;
  const materialx::Node *read_color4 = nullptr;
  for (const materialx::Node &node : graph.nodes) {
    read_vector2 = node.nodedef == "ND_ifgreater_vector2" ? &node : read_vector2;
    read_color4 = node.nodedef == "ND_ifequal_color4" ? &node : read_color4;
  }
  ASSERT_NE(read_vector2, nullptr);
  EXPECT_FLOAT_EQ(read_vector2->inputs.at("value1"), 3.0f);
  EXPECT_EQ(read_vector2->vector2_inputs.at("in1"), make_float2(0.25f, 0.5f));
  EXPECT_EQ(read_vector2->outputs.at("out"), materialx::Type::Vector2);

  ASSERT_NE(read_color4, nullptr);
  EXPECT_FLOAT_EQ(read_color4->inputs.at("value2"), 1.0f);
  EXPECT_EQ(read_color4->float4_inputs.at("in2"), make_float4(0.5f, 0.6f, 0.7f, 0.8f));
  EXPECT_EQ(read_color4->outputs.at("out"), materialx::Type::Color4);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  MixVectorNode *vector_mix = nullptr;
  MixNode *color_mix = nullptr;
  MathNode *alpha_sum = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    vector_mix = node->name == "Vector2Conditional" ? dynamic_cast<MixVectorNode *>(node) : vector_mix;
    color_mix = node->name == "Color4Conditional" ? dynamic_cast<MixNode *>(node) : color_mix;
    alpha_sum = node->name == "Color4Conditional.Alpha" ? dynamic_cast<MathNode *>(node) : alpha_sum;
  }
  ASSERT_NE(vector_mix, nullptr);
  ASSERT_NE(color_mix, nullptr);
  ASSERT_NE(alpha_sum, nullptr);
  EXPECT_EQ(vector_mix->get_b(), make_float3(0.25f, 0.5f, 0.0f));
  EXPECT_EQ(color_mix->get_color2(), make_float3(0.1f, 0.2f, 0.3f));
  EXPECT_FLOAT_EQ(alpha_sum->get_value1(), 0.8f);
}

TEST(materialx_usdshade_reader, lineage_integer_result_conditionals_constant_arms_and_varying_predicates)
{
  for (const char *id : {"ND_ifequal_integer", "ND_ifgreater_integer", "ND_ifgreatereq_integer"}) {
    const string consumer =
        "  def Shader \"as_float\" {\n"
        "   uniform token info:id = \"ND_convert_integer_float\"\n"
        "   int inputs:in.connect = </Looks/Material/under_test.outputs:out>\n"
        "   float outputs:out\n"
        "  }\n"
        "  def Shader \"convert\" {\n"
        "   uniform token info:id = \"ND_convert_float_surfaceshader\"\n"
        "   float inputs:in.connect = </Looks/Material/as_float.outputs:out>\n"
        "   token outputs:out\n"
        "  }\n";
    {
      const string usda = lineage_material(
          "/Looks/Material/convert.outputs:out",
          "  def Shader \"k1\" {\n"
          "   uniform token info:id = \"ND_constant_integer\"\n"
          "   int inputs:value = 70000\n"
          "   int outputs:out\n"
          "  }\n"
          "  def Shader \"k2\" {\n"
          "   uniform token info:id = \"ND_constant_integer\"\n"
          "   int inputs:value = -3\n"
          "   int outputs:out\n"
          "  }\n"
          "  def Shader \"under_test\" {\n"
          "   uniform token info:id = \"" + string(id) + "\"\n"
          "   int inputs:in1.connect = </Looks/Material/k1.outputs:out>\n"
          "   int inputs:in2.connect = </Looks/Material/k2.outputs:out>\n"
          "   float inputs:value1 = 1\n"
          "   float inputs:value2 = 1\n"
          "   int outputs:out\n"
          "  }\n" + consumer);
      ShaderGraph lowered;
      string error;
      ASSERT_TRUE(lineage_lower_usda(usda, &lowered, &error)) << id << ": " << error;
      /* Literal predicate 1 vs 1 folds the selected constant arm. */
      ValueNode *value = dynamic_cast<ValueNode *>(lineage_find(lowered, "under_test.float"));
      ASSERT_NE(value, nullptr) << id;
      EXPECT_FLOAT_EQ(value->get_value(), string(id) == "ND_ifgreater_integer" ? -3.0f : 70000.0f)
          << id;
    }
    {
      const string usda = lineage_material(
          "/Looks/Material/convert.outputs:out",
          "  def Shader \"v1\" {\n"
          "   uniform token info:id = \"ND_geompropvalue_float\"\n"
          "   uniform string inputs:geomprop = \"conditional_value1\"\n"
          "   float inputs:default = 0\n"
          "   float outputs:out\n"
          "  }\n"
          "  def Shader \"v2\" {\n"
          "   uniform token info:id = \"ND_geompropvalue_float\"\n"
          "   uniform string inputs:geomprop = \"conditional_value2\"\n"
          "   float inputs:default = 0\n"
          "   float outputs:out\n"
          "  }\n"
          "  def Shader \"under_test\" {\n"
          "   uniform token info:id = \"" + string(id) + "\"\n"
          "   int inputs:in1 = 10\n"
          "   int inputs:in2 = -10\n"
          "   float inputs:value1.connect = </Looks/Material/v1.outputs:out>\n"
          "   float inputs:value2.connect = </Looks/Material/v2.outputs:out>\n"
          "   int outputs:out\n"
          "  }\n" + consumer);
      ShaderGraph lowered;
      string error;
      ASSERT_TRUE(lineage_lower_usda(usda, &lowered, &error)) << id << ": " << error;
      /* Varying predicate: exact 16-bit words of 10 = 0 * 65536 + 10 and -10 = -1 * 65536 +
       * 65526, selected by the runtime condition. */
      MathNode *high = dynamic_cast<MathNode *>(lineage_find(lowered, "under_test.i32.high.delta"));
      MathNode *low = dynamic_cast<MathNode *>(lineage_find(lowered, "under_test.i32.low.delta"));
      MathNode *product = dynamic_cast<MathNode *>(lineage_find(lowered, "under_test.i32.low.product"));
      ASSERT_NE(high, nullptr) << id;
      ASSERT_NE(low, nullptr) << id;
      ASSERT_NE(product, nullptr) << id;
      EXPECT_FLOAT_EQ(high->get_value1(), 0.0f) << id;
      EXPECT_FLOAT_EQ(low->get_value1(), 10.0f) << id;
      EXPECT_FLOAT_EQ(high->get_value2(), -1.0f) << id;
      EXPECT_FLOAT_EQ(low->get_value2(), 65526.0f) << id;
      EXPECT_NE(product->input("Value2")->link, nullptr) << id;
      EXPECT_NE(lineage_find(lowered, "under_test.float"), nullptr) << id;
    }
  }
}

CCL_NAMESPACE_END
