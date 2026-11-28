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

#include <pxr/base/gf/matrix3d.h>
#include <pxr/base/gf/matrix4d.h>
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
#include "scene/constant_fold.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "scene/shader_nodes_materialx.h"
#include "util/math.h"

CCL_NAMESPACE_BEGIN

/* Shared reader-test scaffolding copied file-locally from
 * materialx_usdshade_reader_test.cpp (the originals stay there for the
 * remaining consumers): the emission observer probe, reduced to the
 * members this family's tests use, and the USDA fixture helpers. */
namespace {
class VectorFoldGraph : public ShaderGraph {
 public:
  void fold_constants()
  {
    constant_fold(nullptr);
  }
};

struct VectorObserverProbe {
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
    VectorFoldGraph lowered;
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

TEST(materialx_usdshade_reader, reads_and_lowers_exact_vector_rotation_utilities)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader uv = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/TestMaterial/UV"));
  uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector2")));
  uv.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(0.25f, 0.75f));
  uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);

  pxr::UsdShadeShader rotate2d = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Rotate2D"));
  rotate2d.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_rotate2d_vector2")));
  ASSERT_TRUE(rotate2d.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  rotate2d.CreateInput(pxr::TfToken("amount"), pxr::SdfValueTypeNames->Float).Set(90.0f);
  rotate2d.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);

  pxr::UsdShadeShader to_vector3 = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/ToVector3"));
  to_vector3.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector2_vector3")));
  ASSERT_TRUE(to_vector3.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(rotate2d.ConnectableAPI(), pxr::TfToken("out")));
  to_vector3.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);

  pxr::UsdShadeShader angle = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Angle"));
  angle.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  angle.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(180.0f);
  angle.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);

  pxr::UsdShadeShader rotate3d = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Rotate3D"));
  rotate3d.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_rotate3d_vector3")));
  ASSERT_TRUE(rotate3d.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(to_vector3.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(rotate3d.CreateInput(pxr::TfToken("amount"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(angle.ConnectableAPI(), pxr::TfToken("out")));
  rotate3d.CreateInput(pxr::TfToken("axis"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.0f, 1.0f, 0.0f));
  rotate3d.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);

  pxr::UsdShadeShader normalmap = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/NormalMap"));
  normalmap.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_normalmap_float")));
  ASSERT_TRUE(normalmap.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(rotate3d.ConnectableAPI(), pxr::TfToken("out")));
  normalmap.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);

  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("geometry_normal"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(normalmap.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  const materialx::Node *read_rotate2d = nullptr;
  const materialx::Node *read_rotate3d = nullptr;
  for (const materialx::Node &node : graph.nodes) {
    read_rotate2d = node.nodedef == "ND_rotate2d_vector2" ? &node : read_rotate2d;
    read_rotate3d = node.nodedef == "ND_rotate3d_vector3" ? &node : read_rotate3d;
  }
  ASSERT_NE(read_rotate2d, nullptr);
  EXPECT_EQ(read_rotate2d->links.at("in").type, materialx::Type::Vector2);
  EXPECT_FLOAT_EQ(read_rotate2d->inputs.at("amount"), 90.0f);
  ASSERT_NE(read_rotate3d, nullptr);
  EXPECT_EQ(read_rotate3d->links.at("amount").type, materialx::Type::Float);
  EXPECT_EQ(read_rotate3d->vector3_inputs.at("axis"), make_float3(0.0f, 1.0f, 0.0f));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  MaterialXVectorRotateNode *native_rotate2d = nullptr;
  MaterialXVectorRotateNode *native_rotate3d = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    native_rotate2d = node->name == "Rotate2D" ? dynamic_cast<MaterialXVectorRotateNode *>(node) : native_rotate2d;
    native_rotate3d = node->name == "Rotate3D" ? dynamic_cast<MaterialXVectorRotateNode *>(node) : native_rotate3d;
  }
  ASSERT_NE(native_rotate2d, nullptr);
  EXPECT_EQ(native_rotate2d->get_rotate_type(), NODE_VECTOR_ROTATE_TYPE_AXIS_Z);
  ASSERT_NE(native_rotate3d, nullptr);
  EXPECT_EQ(native_rotate3d->get_rotate_type(), NODE_VECTOR_ROTATE_TYPE_AXIS);
}

TEST(materialx_usdshade_reader, reads_and_lowers_vector3f_rotate3d_output)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader rotate = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Rotate"));
  rotate.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_rotate3d_vector3")));
  rotate.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Vector3f)
      .Set(pxr::GfVec3f(1.0f, 0.0f, 0.0f));
  rotate.CreateInput(pxr::TfToken("amount"), pxr::SdfValueTypeNames->Float).Set(90.0f);
  rotate.CreateInput(pxr::TfToken("axis"), pxr::SdfValueTypeNames->Vector3f)
      .Set(pxr::GfVec3f(0.0f, 1.0f, 0.0f));
  rotate.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Vector3f);

  pxr::UsdShadeShader color = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/VectorToColor"));
  color.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector3_color3")));
  ASSERT_TRUE(color.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Vector3f)
                  .ConnectToSource(rotate.ConnectableAPI(), pxr::TfToken("out")));
  color.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  EXPECT_NE(lowered.output()->input("Surface")->link, nullptr);
}

TEST(materialx_usdshade_reader, reads_and_lowers_connected_rotate3d_geomprop_axis)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader axis = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Axis"));
  axis.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_vector3")));
  axis.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set("posrandom");
  axis.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.0f));
  axis.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Vector3f);

  pxr::UsdShadeShader rotate = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Rotate"));
  rotate.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_rotate3d_vector3")));
  rotate.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Vector3f)
      .Set(pxr::GfVec3f(1.0f, 0.0f, 0.0f));
  rotate.CreateInput(pxr::TfToken("amount"), pxr::SdfValueTypeNames->Float).Set(45.0f);
  ASSERT_TRUE(rotate.CreateInput(pxr::TfToken("axis"), pxr::SdfValueTypeNames->Vector3f)
                  .ConnectToSource(axis.ConnectableAPI(), pxr::TfToken("out")));
  rotate.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Vector3f);

  pxr::UsdShadeShader color = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/VectorToColor"));
  color.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector3_color3")));
  ASSERT_TRUE(color.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Vector3f)
                  .ConnectToSource(rotate.ConnectableAPI(), pxr::TfToken("out")));
  color.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const materialx::Node *read_rotate = nullptr;
  for (const materialx::Node &node : graph.nodes) {
    read_rotate = node.nodedef == "ND_rotate3d_vector3" ? &node : read_rotate;
  }
  ASSERT_NE(read_rotate, nullptr);
  EXPECT_EQ(read_rotate->links.at("axis").type, materialx::Type::Vector3);
  EXPECT_FALSE(read_rotate->vector3_inputs.contains("axis"));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  AttributeNode *native_axis = nullptr;
  MaterialXVectorRotateNode *native_rotate = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    native_axis = node->name == "Axis" ? dynamic_cast<AttributeNode *>(node) : native_axis;
    native_rotate = node->name == "Rotate" ? dynamic_cast<MaterialXVectorRotateNode *>(node) : native_rotate;
  }
  ASSERT_NE(native_axis, nullptr);
  ASSERT_NE(native_rotate, nullptr);
  EXPECT_EQ(native_rotate->input("Axis")->link, native_axis->output("Vector"));
}

TEST(materialx_usdshade_reader, rejects_unsafe_vector_rotation_utilities_without_mutating_graph)
{
  const auto expect_rejected = [](const char *nodedef,
                                  const pxr::SdfValueTypeName &vector_type,
                                  const pxr::VtValue &input_value,
                                  const pxr::VtValue &axis_value,
                                  const float amount,
                                  const bool connect_amount) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/TestMaterial"));
    pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

    pxr::UsdShadeShader rotate = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/TestMaterial/Rotate"));
    rotate.CreateIdAttr(pxr::VtValue(pxr::TfToken(nodedef)));
    rotate.CreateInput(pxr::TfToken("in"), vector_type).Set(input_value);
    if (connect_amount) {
      pxr::UsdShadeShader angle = pxr::UsdShadeShader::Define(
          stage, pxr::SdfPath("/Looks/TestMaterial/Angle"));
      angle.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
      angle.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(amount);
      angle.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
      ASSERT_TRUE(rotate.CreateInput(pxr::TfToken("amount"), pxr::SdfValueTypeNames->Float)
                      .ConnectToSource(angle.ConnectableAPI(), pxr::TfToken("out")));
    }
    else {
      rotate.CreateInput(pxr::TfToken("amount"), pxr::SdfValueTypeNames->Float).Set(amount);
    }
    if (string(nodedef) == "ND_rotate3d_vector3") {
      rotate.CreateInput(pxr::TfToken("axis"), pxr::SdfValueTypeNames->Float3).Set(axis_value);
    }
    rotate.CreateOutput(pxr::TfToken("out"), vector_type);

    if (vector_type == pxr::SdfValueTypeNames->Float2) {
      pxr::UsdShadeShader to_vector3 = pxr::UsdShadeShader::Define(
          stage, pxr::SdfPath("/Looks/TestMaterial/ToVector3"));
      to_vector3.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector2_vector3")));
      ASSERT_TRUE(to_vector3.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                      .ConnectToSource(rotate.ConnectableAPI(), pxr::TfToken("out")));
      to_vector3.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
      pxr::UsdShadeShader normalmap = pxr::UsdShadeShader::Define(
          stage, pxr::SdfPath("/Looks/TestMaterial/NormalMap"));
      normalmap.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_normalmap_float")));
      ASSERT_TRUE(normalmap.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                      .ConnectToSource(to_vector3.ConnectableAPI(), pxr::TfToken("out")));
      normalmap.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
      ASSERT_TRUE(surface.CreateInput(pxr::TfToken("geometry_normal"), pxr::SdfValueTypeNames->Float3)
                      .ConnectToSource(normalmap.ConnectableAPI(), pxr::TfToken("out")));
    }
    else {
      pxr::UsdShadeShader normalmap = pxr::UsdShadeShader::Define(
          stage, pxr::SdfPath("/Looks/TestMaterial/NormalMap"));
      normalmap.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_normalmap_float")));
      ASSERT_TRUE(normalmap.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                      .ConnectToSource(rotate.ConnectableAPI(), pxr::TfToken("out")));
      normalmap.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
      ASSERT_TRUE(surface.CreateInput(pxr::TfToken("geometry_normal"), pxr::SdfValueTypeNames->Float3)
                      .ConnectToSource(normalmap.ConnectableAPI(), pxr::TfToken("out")));
    }
    const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph graph;
    graph.nodes.push_back({"sentinel", "unsupported"});
    string error;
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
    EXPECT_NE(error.find("rotate"), string::npos) << error;
    ASSERT_EQ(graph.nodes.size(), 1);
    EXPECT_EQ(graph.nodes[0].name, "sentinel");
  };

  expect_rejected("ND_rotate2d_vector2",
                  pxr::SdfValueTypeNames->Float2,
                  pxr::VtValue(pxr::GfVec2f(1.0f, 0.0f)),
                  pxr::VtValue(pxr::GfVec3f(0.0f)),
                  std::numeric_limits<float>::infinity(),
                  false);
  expect_rejected("ND_rotate3d_vector3",
                  pxr::SdfValueTypeNames->Float3,
                  pxr::VtValue(pxr::GfVec3f(1.0f, 0.0f, 0.0f)),
                  pxr::VtValue(pxr::GfVec3f(0.0f, 0.0f, 0.0f)),
                  45.0f,
                  false);
}

TEST(materialx_usdshade_reader, reads_vector4_norm_and_metric_math)
{
  /* Real MaterialX stdlib sources: stdlib_defs.mtlx declares vector4
   * normalize/magnitude/distance/dotproduct in nodegroup="math"; genglsl lines
   * 443-456 and genosl lines 432-445 implement them as normalize/length/
   * distance/dot over all four components. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Vector4NormMetric"));
  const auto shader = [&](const char *name, const char *id) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    return result;
  };
  const auto connect4 = [](pxr::UsdShadeShader &node,
                           const char *input,
                           pxr::UsdShadeShader &source) {
    return node.CreateInput(pxr::TfToken(input), pxr::SdfValueTypeNames->Float4)
        .ConnectToSource(source.ConnectableAPI(), pxr::TfToken("out"));
  };

  pxr::UsdShadeShader first = shader("First", "ND_constant_vector4");
  first.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(3.0f, 4.0f, 0.0f, 12.0f));
  first.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
  pxr::UsdShadeShader second = shader("Second", "ND_constant_vector4");
  second.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(1.0f, 2.0f, 3.0f, 4.0f));
  second.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);

  pxr::UsdShadeShader normalize = shader("Normalize", "ND_normalize_vector4");
  normalize.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
  ASSERT_TRUE(connect4(normalize, "in", first));
  pxr::UsdShadeShader magnitude = shader("Magnitude", "ND_magnitude_vector4");
  magnitude.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(connect4(magnitude, "in", normalize));
  pxr::UsdShadeShader distance = shader("Distance", "ND_distance_vector4");
  distance.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(connect4(distance, "in1", normalize));
  ASSERT_TRUE(connect4(distance, "in2", second));
  pxr::UsdShadeShader dot = shader("Dot", "ND_dotproduct_vector4");
  dot.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(connect4(dot, "in1", normalize));
  ASSERT_TRUE(connect4(dot, "in2", second));

  pxr::UsdShadeShader convert = shader("RGB", "ND_convert_vector4_color3");
  convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(connect4(convert, "in", normalize));
  pxr::UsdShadeShader surface = shader("OpenPBR", "ND_open_pbr_surface_surfaceshader");
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(magnitude.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(distance.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_metalness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(dot.ConnectableAPI(), pxr::TfToken("out")));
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
  ASSERT_NE(dynamic_cast<VectorMathNode *>(lowered_nodes["Normalize"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered_nodes["Magnitude"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered_nodes["Distance"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered_nodes["Dot"]), nullptr);
}

TEST(materialx_usdshade_reader, reads_and_lowers_exact_vector2_magnitude_and_dotproduct)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Vector2Metrics"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/Vector2Metrics").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader first = shader("First", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader second = shader("Second", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader magnitude = shader("Magnitude", "ND_magnitude_vector2", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader dotproduct = shader("DotProduct", "ND_dotproduct_vector2", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader sum = shader("Sum", "ND_add_float", pxr::SdfValueTypeNames->Float);
  first.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(3.0f, 4.0f));
  second.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(1.0f, 2.0f));
  ASSERT_TRUE(magnitude.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(first.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(dotproduct.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(first.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(dotproduct.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(second.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(sum.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(magnitude.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(sum.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(dotproduct.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(sum.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  bool found_magnitude = false, found_dotproduct = false;
  for (ShaderNode *node : lowered.nodes) {
    if (const auto *math = dynamic_cast<VectorMathNode *>(node)) {
      found_magnitude |= math->get_math_type() == NODE_VECTOR_MATH_LENGTH;
      found_dotproduct |= math->get_math_type() == NODE_VECTOR_MATH_DOT_PRODUCT;
    }
  }
  EXPECT_TRUE(found_magnitude);
  EXPECT_TRUE(found_dotproduct);
}

TEST(materialx_usdshade_reader, reads_and_lowers_exact_vector2_distance)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Vector2Distance"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/Vector2Distance").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader first = shader("First", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader second = shader("Second", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader distance = shader("Distance", "ND_distance_vector2", pxr::SdfValueTypeNames->Float);
  first.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(3.0f, 4.0f));
  second.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(0.0f, 0.0f));
  ASSERT_TRUE(distance.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(first.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(distance.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(second.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(distance.ConnectableAPI(), pxr::TfToken("out")));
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
    math = node->name == "Distance" ? dynamic_cast<VectorMathNode *>(node) : math;
  }
  ASSERT_NE(math, nullptr);
  EXPECT_EQ(math->get_math_type(), NODE_VECTOR_MATH_DISTANCE);
}

TEST(materialx_usdshade_reader, reads_and_lowers_exact_vector3_distance)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Vector3Distance"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/Vector3Distance").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader first = shader("First", "ND_constant_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader second = shader("Second", "ND_constant_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader distance = shader("Distance", "ND_distance_vector3", pxr::SdfValueTypeNames->Float);
  first.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3).Set(
      pxr::GfVec3f(3.0f, 4.0f, 0.0f));
  second.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3).Set(
      pxr::GfVec3f(0.0f, 0.0f, 0.0f));
  ASSERT_TRUE(distance.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(first.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(distance.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(second.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(distance.ConnectableAPI(), pxr::TfToken("out")));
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
    math = node->name == "Distance" ? dynamic_cast<VectorMathNode *>(node) : math;
  }
  ASSERT_NE(math, nullptr);
  EXPECT_EQ(math->get_math_type(), NODE_VECTOR_MATH_DISTANCE);
}

TEST(materialx_usdshade_reader, reads_and_lowers_exact_vector3_crossproduct)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Vector3Crossproduct"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/Vector3Crossproduct").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader first = shader("First", "ND_constant_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader second = shader("Second", "ND_constant_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader crossproduct = shader(
      "Cross", "ND_crossproduct_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader normalmap = shader("NormalMap", "ND_normalmap_float", pxr::SdfValueTypeNames->Float3);
  first.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3).Set(
      pxr::GfVec3f(1.0f, 0.0f, 0.0f));
  second.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3).Set(
      pxr::GfVec3f(0.0f, 1.0f, 0.0f));
  ASSERT_TRUE(crossproduct.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(first.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(crossproduct.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(second.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(normalmap.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(crossproduct.ConnectableAPI(), pxr::TfToken("out")));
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
    math = node->name == "Cross" ? dynamic_cast<VectorMathNode *>(node) : math;
  }
  ASSERT_NE(math, nullptr);
  EXPECT_EQ(math->get_math_type(), NODE_VECTOR_MATH_CROSS_PRODUCT);
}

TEST(materialx_usdshade_reader, reads_chained_vector3_normalize_magnitude_and_dotproduct)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ChainedVector3Math"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/ChainedVector3Math").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader first = shader("First", "ND_constant_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader second = shader("Second", "ND_constant_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader normalize = shader("Normalize", "ND_normalize_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader magnitude = shader("Magnitude", "ND_magnitude_vector3", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader dot = shader("Dot", "ND_dotproduct_vector3", pxr::SdfValueTypeNames->Float);
  first.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3).Set(
      pxr::GfVec3f(3.0f, 4.0f, 0.0f));
  second.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3).Set(
      pxr::GfVec3f(0.0f, 1.0f, 0.0f));
  ASSERT_TRUE(normalize.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(first.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(magnitude.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(normalize.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(dot.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(normalize.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(dot.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(second.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(magnitude.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_metalness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(dot.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const auto find_node = [&](const char *name) -> const materialx::Node & {
    const auto it = std::find_if(source.nodes.begin(), source.nodes.end(), [&](const materialx::Node &node) {
      return node.name == name;
    });
    EXPECT_NE(it, source.nodes.end());
    return *it;
  };
  EXPECT_NE(find_node("Normalize").links.at("in").source_node.find("First"), string::npos);
  EXPECT_NE(find_node("Magnitude").links.at("in").source_node.find("Normalize"), string::npos);
  EXPECT_NE(find_node("Dot").links.at("in1").source_node.find("Normalize"), string::npos);
  EXPECT_NE(find_node("Dot").links.at("in2").source_node.find("Second"), string::npos);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  VectorMathNode *native_normalize = nullptr;
  VectorMathNode *native_magnitude = nullptr;
  VectorMathNode *native_dot = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    native_normalize = node->name == "Normalize" ? dynamic_cast<VectorMathNode *>(node) : native_normalize;
    native_magnitude = node->name == "Magnitude" ? dynamic_cast<VectorMathNode *>(node) : native_magnitude;
    native_dot = node->name == "Dot" ? dynamic_cast<VectorMathNode *>(node) : native_dot;
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(native_normalize, nullptr);
  ASSERT_NE(native_magnitude, nullptr);
  ASSERT_NE(native_dot, nullptr);
  ASSERT_NE(principled, nullptr);
  EXPECT_EQ(native_normalize->get_math_type(), NODE_VECTOR_MATH_NORMALIZE);
  EXPECT_EQ(native_magnitude->get_math_type(), NODE_VECTOR_MATH_LENGTH);
  EXPECT_EQ(native_dot->get_math_type(), NODE_VECTOR_MATH_DOT_PRODUCT);
  ASSERT_NE(native_magnitude->input("Vector1")->link, nullptr);
  ASSERT_NE(native_dot->input("Vector1")->link, nullptr);
  EXPECT_NE(native_magnitude->input("Vector1")->link->parent->name.find("Normalize"), string::npos);
  EXPECT_NE(native_dot->input("Vector1")->link->parent->name.find("Normalize"), string::npos);
  EXPECT_EQ(principled->input("Roughness")->link, native_magnitude->output("Value"));
  EXPECT_EQ(principled->input("Metallic")->link, native_dot->output("Value"));
}

TEST(materialx_usdshade_reader, reads_and_lowers_exact_vector2_normalize)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Vector2Normalize"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/Vector2Normalize").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader input = shader("Input", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader normalize = shader("Normalize", "ND_normalize_vector2", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader extract = shader("Extract", "ND_extract_vector2", pxr::SdfValueTypeNames->Float);
  input.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(3.0f, 4.0f));
  ASSERT_TRUE(normalize.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(input.ConnectableAPI(), pxr::TfToken("out")));
  extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
  ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(normalize.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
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
    math = node->name == "Normalize" ? dynamic_cast<VectorMathNode *>(node) : math;
  }
  ASSERT_NE(math, nullptr);
  EXPECT_EQ(math->get_math_type(), NODE_VECTOR_MATH_NORMALIZE);
}

TEST(materialx_usdshade_reader, reads_and_lowers_reflect_vector3)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory(); ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/Reflect"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/Reflect/OpenPBR"));
  pxr::UsdShadeShader incident = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/Reflect/Incident"));
  pxr::UsdShadeShader normal = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/Reflect/Normal"));
  pxr::UsdShadeShader reflect = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/Reflect/Reflect"));
  pxr::UsdShadeShader magnitude = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/Reflect/Magnitude"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader"))); surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  for (auto [shader, value] : {std::pair{incident, pxr::GfVec3f(0.0f, -1.0f, 0.0f)}, std::pair{normal, pxr::GfVec3f(0.0f, 1.0f, 0.0f)}}) {
    shader.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector3"))); shader.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3).Set(value); shader.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  }
  reflect.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_reflect_vector3"))); reflect.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  reflect.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Vector3f).Set(pxr::GfVec3f(1.0f, -1.0f, 0.0f));
  reflect.CreateInput(pxr::TfToken("normal"), pxr::SdfValueTypeNames->Vector3f).Set(pxr::GfVec3f(0.0f, 1.0f, 0.0f));
  magnitude.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_magnitude_vector3"))); magnitude.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(magnitude.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3).ConnectToSource(reflect.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float).ConnectToSource(magnitude.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal); ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
  materialx::Graph graph; string error; ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto it = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) { return node.name == "Reflect"; });
  ASSERT_NE(it, graph.nodes.end()); EXPECT_EQ(it->nodedef, "ND_reflect_vector3"); EXPECT_EQ(it->outputs.at("out"), materialx::Type::Vector3);
  ShaderGraph lowered; ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_refract_vector3_with_connected_ior)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory(); ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/Refract"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/Refract/OpenPBR"));
  pxr::UsdShadeShader incident = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/Refract/Incident"));
  pxr::UsdShadeShader normal = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/Refract/Normal"));
  pxr::UsdShadeShader ior = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/Refract/Ior"));
  pxr::UsdShadeShader refract = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/Refract/Refract"));
  pxr::UsdShadeShader magnitude = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/Refract/Magnitude"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader"))); surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  incident.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector3"))); incident.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(0.8660254f, 0.0f, -0.5f)); incident.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  normal.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector3"))); normal.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(0.0f, 0.0f, 1.0f)); normal.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  ior.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float"))); ior.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(1.5f); ior.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  refract.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_refract_vector3"))); refract.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  refract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Vector3f).Set(pxr::GfVec3f(0.8660254f, 0.0f, -0.5f));
  refract.CreateInput(pxr::TfToken("normal"), pxr::SdfValueTypeNames->Vector3f).Set(pxr::GfVec3f(0.0f, 0.0f, 1.0f));
  ASSERT_TRUE(refract.CreateInput(pxr::TfToken("ior"), pxr::SdfValueTypeNames->Float).ConnectToSource(ior.ConnectableAPI(), pxr::TfToken("out")));
  magnitude.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_magnitude_vector3"))); magnitude.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(magnitude.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3).ConnectToSource(refract.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float).ConnectToSource(magnitude.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal); ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph; string error; ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto it = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) { return node.name == "Refract"; });
  ASSERT_NE(it, graph.nodes.end()); EXPECT_EQ(it->nodedef, "ND_refract_vector3"); EXPECT_EQ(it->links.at("scale").source_node, "Ior");
  ShaderGraph lowered; ASSERT_TRUE(materialx::lower(graph, &lowered));
  VectorMathNode *native_refract = nullptr;
  for (ShaderNode *node : lowered.nodes) native_refract = node->name == "Refract" ? dynamic_cast<VectorMathNode *>(node) : native_refract;
  ASSERT_NE(native_refract, nullptr); EXPECT_EQ(native_refract->get_math_type(), NODE_VECTOR_MATH_REFRACT);
  ASSERT_NE(native_refract->input("Scale")->link, nullptr); EXPECT_EQ(native_refract->input("Scale")->link->parent->name, "Ior");
}

TEST(materialx_usdshade_reader, reads_and_lowers_native_materialx_space_transform_family)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  pxr::UsdShadeShader input = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/InputVector"));
  pxr::UsdShadeShader point = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/PointTransform"));
  pxr::UsdShadeShader vector = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/VectorTransform"));
  pxr::UsdShadeShader normal = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/NormalTransform"));
  pxr::UsdShadeShader color = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/VectorToColor"));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  input.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector3")));
  input.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.25f, 0.5f, 0.75f));
  input.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);

  point.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_transformpoint_vector3")));
  ASSERT_TRUE(point.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(input.ConnectableAPI(), pxr::TfToken("out")));
  point.CreateInput(pxr::TfToken("fromspace"), pxr::SdfValueTypeNames->String).Set("object");
  point.CreateInput(pxr::TfToken("tospace"), pxr::SdfValueTypeNames->String).Set("world");
  point.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);

  vector.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_transformvector_vector3")));
  ASSERT_TRUE(vector.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(point.ConnectableAPI(), pxr::TfToken("out")));
  vector.CreateInput(pxr::TfToken("fromspace"), pxr::SdfValueTypeNames->String).Set("world");
  vector.CreateInput(pxr::TfToken("tospace"), pxr::SdfValueTypeNames->String).Set("camera");
  vector.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);

  normal.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_transformnormal_vector3")));
  ASSERT_TRUE(normal.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(vector.ConnectableAPI(), pxr::TfToken("out")));
  normal.CreateInput(pxr::TfToken("fromspace"), pxr::SdfValueTypeNames->String).Set("camera");
  normal.CreateInput(pxr::TfToken("tospace"), pxr::SdfValueTypeNames->String).Set("object");
  normal.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);

  color.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector3_color3")));
  ASSERT_TRUE(color.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(normal.ConnectableAPI(), pxr::TfToken("out")));
  color.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color.ConnectableAPI(), pxr::TfToken("out")));

  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  bool saw_point = false, saw_vector = false, saw_normal = false;
  for (const materialx::Node &node : graph.nodes) {
    saw_point |= node.nodedef == "ND_transformpoint_vector3" &&
                 node.string_inputs.at("fromspace") == "object" &&
                 node.string_inputs.at("tospace") == "world";
    saw_vector |= node.nodedef == "ND_transformvector_vector3" &&
                  node.string_inputs.at("fromspace") == "world" &&
                  node.string_inputs.at("tospace") == "camera";
    saw_normal |= node.nodedef == "ND_transformnormal_vector3" &&
                  node.string_inputs.at("fromspace") == "camera" &&
                  node.string_inputs.at("tospace") == "object";
  }
  EXPECT_TRUE(saw_point);
  EXPECT_TRUE(saw_vector);
  EXPECT_TRUE(saw_normal);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  int transform_count = 0;
  for (ShaderNode *node : lowered.nodes) {
    if (node->type == VectorTransformNode::get_node_type()) {
      transform_count++;
    }
  }
  EXPECT_EQ(transform_count, 3);
}

TEST(materialx_usdshade_reader, reads_vector3f_literal_space_transform_normal)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader transform = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/NormalTransform"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Surface"));

  transform.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_transformnormal_vector3")));
  ASSERT_TRUE(transform.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Vector3f)
                  .Set(pxr::GfVec3f(1.0f, 2.0f, 3.0f)));
  transform.CreateInput(pxr::TfToken("fromspace"), pxr::SdfValueTypeNames->String).Set("object");
  transform.CreateInput(pxr::TfToken("tospace"), pxr::SdfValueTypeNames->String).Set("world");
  transform.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Vector3f);
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector3_surfaceshader")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Vector3f)
                  .ConnectToSource(transform.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto node = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &candidate) {
    return candidate.nodedef == "ND_transformnormal_vector3";
  });
  ASSERT_NE(node, graph.nodes.end());
  EXPECT_EQ(node->vector3_inputs.at("in"), make_float3(1.0f, 2.0f, 3.0f));
  EXPECT_EQ(node->string_inputs.at("fromspace"), "object");
  EXPECT_EQ(node->string_inputs.at("tospace"), "world");
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
  VectorTransformNode *native = nullptr;
  for (ShaderNode *candidate : lowered.nodes) {
    native = candidate->name == node->name ? dynamic_cast<VectorTransformNode *>(candidate) : native;
  }
  ASSERT_NE(native, nullptr);
  EXPECT_EQ(native->get_transform_type(), NODE_VECTOR_TRANSFORM_TYPE_NORMAL);
  EXPECT_EQ(native->get_convert_from(), NODE_VECTOR_TRANSFORM_CONVERT_SPACE_OBJECT);
  EXPECT_EQ(native->get_convert_to(), NODE_VECTOR_TRANSFORM_CONVERT_SPACE_WORLD);
  EXPECT_EQ(native->get_vector(), make_float3(1.0f, 2.0f, 3.0f));
}

TEST(materialx_usdshade_reader, rejects_malformed_native_materialx_space_transform_signature)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  pxr::UsdShadeShader transform = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/BadTransform"));
  pxr::UsdShadeShader color = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/VectorToColor"));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  transform.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_transformpoint_vector3")));
  transform.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.25f, 0.5f, 0.75f));
  transform.CreateInput(pxr::TfToken("fromspace"), pxr::SdfValueTypeNames->String).Set("model");
  transform.CreateInput(pxr::TfToken("tospace"), pxr::SdfValueTypeNames->String).Set("world");
  transform.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  color.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector3_color3")));
  ASSERT_TRUE(color.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(transform.ConnectableAPI(), pxr::TfToken("out")));
  color.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("literal supported transform space"), string::npos) << error;
  EXPECT_TRUE(graph.nodes.empty());
}

TEST(materialx_usdshade_reader, rejects_manifest_vector4_output_for_unsupported_normalize)
{
  /* ND_normalize_vector4 is a real stdlib_defs.mtlx MATH node, but the current
   * Vector4 sidecar ABI does not implement a true four-dimensional normalize. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/UnsupportedVector4"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/UnsupportedVector4/OpenPBR"));
  pxr::UsdShadeShader add = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/UnsupportedVector4/Add"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  add.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_normalize_vector4")));
  add.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_vector4"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(add.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  const vector<materialx::SelectedOutput> selected = {
      {"/Looks/UnsupportedVector4/Add", "ND_normalize_vector4", "out", materialx::Type::Vector4},
  };
  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  EXPECT_FALSE(
      materialx::resolve_manifest_outputs(material, "mtlx", selected, &graph, &results, &error));
  EXPECT_NE(error.find("ND_normalize_vector4"), string::npos);
  EXPECT_TRUE(graph.nodes.empty());
  EXPECT_TRUE(results.empty());
}

TEST(materialx_usdshade_reader, reflect_refract_unvalued_normal_is_nworld)
{
  for (const char *id : {"ND_reflect_vector3", "ND_refract_vector3"}) {
    for (const bool unvalued : {true, false}) {
      SCOPED_TRACE(string(id) + (unvalued ? " unvalued" : " literal"));
      VectorObserverProbe probe;
      const pxr::SdfValueTypeName vector3 = pxr::SdfValueTypeNames->Vector3f;
      pxr::UsdShadeShader tested = probe.shader("Tested", id, vector3);
      tested.CreateInput(pxr::TfToken("in"), vector3).Set(pxr::GfVec3f(1.0f, -1.0f, 0.0f));
      pxr::UsdShadeInput normal = tested.CreateInput(pxr::TfToken("normal"), vector3);
      if (!unvalued) {
        normal.Set(pxr::GfVec3f(0.0f, 1.0f, 0.0f));
      }
      if (string(id) == "ND_refract_vector3") {
        tested.CreateInput(pxr::TfToken("ior"), pxr::SdfValueTypeNames->Float).Set(1.0f);
      }
      pxr::UsdShadeShader color = probe.shader("Observed", "ND_convert_vector3_color3",
                                               pxr::SdfValueTypeNames->Color3f);
      color.CreateInput(pxr::TfToken("in"), vector3)
          .ConnectToSource(tested.GetOutput(pxr::TfToken("out")));
      probe.observe_color3(color);

      materialx::Graph graph;
      string error;
      ASSERT_TRUE(materialx::read_usdshade_graph(probe.material, &graph, &error)) << error;
      const auto it = std::find_if(graph.nodes.begin(), graph.nodes.end(),
                                   [](const materialx::Node &node) { return node.name == "Tested"; });
      ASSERT_NE(it, graph.nodes.end());
      if (unvalued) {
        ASSERT_TRUE(it->links.count("in2"));
        const auto normal_node = std::find_if(
            graph.nodes.begin(), graph.nodes.end(), [&](const materialx::Node &node) {
              return node.name == it->links.at("in2").source_node;
            });
        ASSERT_NE(normal_node, graph.nodes.end());
        EXPECT_EQ(normal_node->nodedef, "ND_normal_vector3");
        EXPECT_EQ(normal_node->string_inputs.at("space"), "world");
        ShaderGraph lowered;
        ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
      }
      else if (string(id) == "ND_reflect_vector3") {
        /* reflect(I, N) = I - 2 dot(N, I) N = (1, 1, 0) for the literal normal. */
        float3 value;
        ASSERT_TRUE(probe.evaluate(&value, &error)) << error;
        EXPECT_NEAR(value.x, 1.0f, 1e-6f);
        EXPECT_NEAR(value.y, 1.0f, 1e-6f);
        EXPECT_NEAR(value.z, 0.0f, 1e-6f);
      }
    }
  }

  /* The Nworld default reaches the lowered reflect as a live shading normal. */
  VectorObserverProbe probe;
  const pxr::SdfValueTypeName vector3 = pxr::SdfValueTypeNames->Vector3f;
  pxr::UsdShadeShader tested = probe.shader("Tested", "ND_reflect_vector3", vector3);
  tested.CreateInput(pxr::TfToken("in"), vector3).Set(pxr::GfVec3f(1.0f, -1.0f, 0.0f));
  tested.CreateInput(pxr::TfToken("normal"), vector3);
  pxr::UsdShadeShader color = probe.shader("Observed", "ND_convert_vector3_color3",
                                           pxr::SdfValueTypeNames->Color3f);
  color.CreateInput(pxr::TfToken("in"), vector3)
      .ConnectToSource(tested.GetOutput(pxr::TfToken("out")));
  probe.observe_color3(color);
  float3 value;
  string error;
  ASSERT_TRUE(probe.evaluate(&value, &error)) << error;
  EXPECT_TRUE(std::isnan(value.x)) << "emission must stay linked to the shading normal";
}

TEST(materialx_usdshade_reader, space_transforms_read_sdk_default_in_and_empty_spaces)
{
  for (const char *id : {"ND_transformnormal_vector3",
                         "ND_transformpoint_vector3",
                         "ND_transformvector_vector3"})
  {
    SCOPED_TRACE(id);
    const string usda = lineage_material(
        "/Looks/Material/convert.outputs:out",
        "  def Shader \"xform\" {\n"
        "   uniform token info:id = \"" + string(id) + "\"\n"
        "   uniform string inputs:fromspace\n"
        "   vector3f inputs:in\n"
        "   uniform string inputs:tospace\n"
        "   vector3f outputs:out\n"
        "  }\n"
        "  def Shader \"convert\" {\n"
        "   uniform token info:id = \"ND_convert_vector3_surfaceshader\"\n"
        "   vector3f inputs:in.connect = </Looks/Material/xform.outputs:out>\n"
        "   token outputs:out\n"
        "  }\n");
    ShaderGraph lowered;
    string error;
    ASSERT_TRUE(lineage_lower_usda(usda, &lowered, &error)) << error;
    VectorMathNode *normalize = nullptr;
    VectorTransformNode *transform = nullptr;
    for (ShaderNode *node : lowered.nodes) {
      if (auto *math = dynamic_cast<VectorMathNode *>(node);
          math && math->get_math_type() == NODE_VECTOR_MATH_NORMALIZE)
      {
        normalize = math;
      }
      transform = transform ? transform : dynamic_cast<VectorTransformNode *>(node);
    }
    if (string(id) == "ND_transformnormal_vector3") {
      /* Identity transformnormal still normalizes (MaterialX hardware transform node). */
      ASSERT_NE(normalize, nullptr);
      EXPECT_EQ(transform, nullptr);
      EXPECT_EQ(normalize->get_vector1(), make_float3(0.0f, 0.0f, 1.0f));
    }
    else {
      ASSERT_NE(transform, nullptr);
      EXPECT_EQ(transform->get_vector(), make_float3(0.0f, 0.0f, 0.0f));
      EXPECT_EQ(transform->get_convert_from(), transform->get_convert_to());
    }
  }

  /* One empty space against a named one is not an identity: still refused. */
  const string mixed = lineage_material(
      "/Looks/Material/convert.outputs:out",
      "  def Shader \"xform\" {\n"
      "   uniform token info:id = \"ND_transformvector_vector3\"\n"
      "   uniform string inputs:fromspace\n"
      "   vector3f inputs:in = (1, 2, 3)\n"
      "   uniform string inputs:tospace = \"world\"\n"
      "   vector3f outputs:out\n"
      "  }\n"
      "  def Shader \"convert\" {\n"
      "   uniform token info:id = \"ND_convert_vector3_surfaceshader\"\n"
      "   vector3f inputs:in.connect = </Looks/Material/xform.outputs:out>\n"
      "   token outputs:out\n"
      "  }\n");
  ShaderGraph lowered;
  string error;
  EXPECT_FALSE(lineage_lower_usda(mixed, &lowered, &error));
}
CCL_NAMESPACE_END
