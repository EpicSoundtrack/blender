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
#include "materialx/read_registry.h"
#include "materialx/usdshade_reader.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "scene/shader_nodes_materialx.h"
#include "util/math.h"

CCL_NAMESPACE_BEGIN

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

TEST(materialx_usdshade_reader, reads_and_lowers_literal_matrix_arithmetic)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/MatrixArithmetic"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };

  const pxr::GfMatrix3d a(1, 2, 3, 0, 1, 4, 5, 6, 0);
  const pxr::GfMatrix3d b(2, 0, 0, 0, 3, 0, 0, 0, 4);
  const struct Matrix33Case {
    const char *name;
    const char *nodedef;
    bool unary;
    bool scalar_second;
  } matrix33_cases[] = {{"Add", "ND_add_matrix33", false, false},
                        {"AddScalar", "ND_add_matrix33FA", false, true},
                        {"Subtract", "ND_subtract_matrix33", false, false},
                        {"SubtractScalar", "ND_subtract_matrix33FA", false, true},
                        {"Multiply", "ND_multiply_matrix33", false, false},
                        {"Divide", "ND_divide_matrix33", false, false},
                        {"Transpose", "ND_transpose_matrix33", true, false},
                        {"Invert", "ND_invertmatrix_matrix33", true, false}};
  vector<materialx::SelectedOutput> selected;
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, material.GetPath().AppendChild(pxr::TfToken("OpenPBR")));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  for (const Matrix33Case &item : matrix33_cases) {
    pxr::UsdShadeShader matrix = shader(item.name, item.nodedef, pxr::SdfValueTypeNames->Matrix3d);
    matrix.CreateInput(pxr::TfToken(item.unary ? "in" : "in1"), pxr::SdfValueTypeNames->Matrix3d).Set(a);
    if (!item.unary) {
      if (item.scalar_second) {
        matrix.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(2.0f);
      }
      else {
        matrix.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Matrix3d).Set(b);
      }
    }
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken(string("unused_") + item.name),
                                    pxr::SdfValueTypeNames->Matrix3d)
                    .ConnectToSource(matrix.ConnectableAPI(), pxr::TfToken("out")));
    selected.push_back(
        {matrix.GetPath().GetString(), item.nodedef, "out", materialx::Type::Matrix33});
  }

  const pxr::GfMatrix4d affine_a(2, 0, 0, 0, 0, 4, 0, 0, 0, 0, 5, 0, 4, 8, 10, 1);
  const pxr::GfMatrix4d linear_a(2, 0, 0, 0, 0, 4, 0, 0, 0, 0, 5, 0, 0, 0, 0, 1);
  const pxr::GfMatrix4d affine_b(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 8, 9, 10, 1);
  const struct Matrix44Case {
    const char *name;
    const char *nodedef;
    bool unary;
    bool scalar_second;
    bool use_linear_operand;
  } matrix44_cases[] = {{"Add44", "ND_add_matrix44", false, false, false},
                        {"Subtract44", "ND_subtract_matrix44", false, false, false},
                        {"AddScalar44", "ND_add_matrix44FA", false, true, false},
                        {"SubtractScalar44", "ND_subtract_matrix44FA", false, true, false},
                        {"Multiply44", "ND_multiply_matrix44", false, false, false},
                        {"Divide44", "ND_divide_matrix44", false, false, false},
                        {"Transpose44", "ND_transpose_matrix44", true, false, true},
                        {"Invert44", "ND_invertmatrix_matrix44", true, false, false}};
  for (const Matrix44Case &item : matrix44_cases) {
    pxr::UsdShadeShader matrix = shader(item.name, item.nodedef, pxr::SdfValueTypeNames->Matrix4d);
    matrix.CreateInput(pxr::TfToken(item.unary ? "in" : "in1"), pxr::SdfValueTypeNames->Matrix4d)
        .Set(item.use_linear_operand ? linear_a : affine_a);
    if (!item.unary) {
      if (item.scalar_second) {
        matrix.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(0.0f);
      }
      else {
        const bool additive = string(item.nodedef) == "ND_add_matrix44" ||
                              string(item.nodedef) == "ND_subtract_matrix44";
        matrix.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Matrix4d)
            .Set(additive ? pxr::GfMatrix4d(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 8, 9, 10, 0) :
                             affine_b);
      }
    }
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken(string("unused_") + item.name),
                                    pxr::SdfValueTypeNames->Matrix4d)
                    .ConnectToSource(matrix.ConnectableAPI(), pxr::TfToken("out")));
    selected.push_back(
        {matrix.GetPath().GetString(), item.nodedef, "out", materialx::Type::Matrix44});
  }
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  vector<materialx::Link> outputs;
  string error;
  ASSERT_TRUE(materialx::resolve_manifest_outputs(material, "mtlx", selected, &graph, &outputs, &error))
      << error;
  ASSERT_EQ(outputs.size(), selected.size());
  EXPECT_EQ(graph.nodes.size(), selected.size());

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : lowered.nodes) {
    nodes[node->name.string()] = node;
  }
  ASSERT_NE(dynamic_cast<TextureCoordinateNode *>(nodes["Add"]), nullptr);
  ASSERT_NE(dynamic_cast<TextureCoordinateNode *>(nodes["AddScalar"]), nullptr);
  ASSERT_NE(dynamic_cast<TextureCoordinateNode *>(nodes["Subtract"]), nullptr);
  ASSERT_NE(dynamic_cast<TextureCoordinateNode *>(nodes["SubtractScalar"]), nullptr);
  ASSERT_NE(dynamic_cast<TextureCoordinateNode *>(nodes["Multiply"]), nullptr);
  ASSERT_NE(dynamic_cast<TextureCoordinateNode *>(nodes["Divide"]), nullptr);
  ASSERT_NE(dynamic_cast<TextureCoordinateNode *>(nodes["Transpose"]), nullptr);
  ASSERT_NE(dynamic_cast<TextureCoordinateNode *>(nodes["Invert"]), nullptr);
  ASSERT_NE(dynamic_cast<TextureCoordinateNode *>(nodes["Add44"]), nullptr);
  ASSERT_NE(dynamic_cast<TextureCoordinateNode *>(nodes["Subtract44"]), nullptr);
  ASSERT_NE(dynamic_cast<TextureCoordinateNode *>(nodes["AddScalar44"]), nullptr);
  ASSERT_NE(dynamic_cast<TextureCoordinateNode *>(nodes["SubtractScalar44"]), nullptr);
  ASSERT_NE(dynamic_cast<TextureCoordinateNode *>(nodes["Multiply44"]), nullptr);
  ASSERT_NE(dynamic_cast<TextureCoordinateNode *>(nodes["Divide44"]), nullptr);
  ASSERT_NE(dynamic_cast<TextureCoordinateNode *>(nodes["Transpose44"]), nullptr);
  ASSERT_NE(dynamic_cast<TextureCoordinateNode *>(nodes["Invert44"]), nullptr);
  EXPECT_FLOAT_EQ(static_cast<TextureCoordinateNode *>(nodes["AddScalar"])->get_ob_tfm().x.x,
                  3.0f);
  EXPECT_FLOAT_EQ(static_cast<TextureCoordinateNode *>(nodes["Transpose"])->get_ob_tfm().x.y,
                  2.0f);
  EXPECT_FLOAT_EQ(static_cast<TextureCoordinateNode *>(nodes["Invert"])->get_ob_tfm().x.x,
                  -24.0f);
  EXPECT_FLOAT_EQ(static_cast<TextureCoordinateNode *>(nodes["Add44"])->get_ob_tfm().x.w,
                  12.0f);
  EXPECT_FLOAT_EQ(static_cast<TextureCoordinateNode *>(nodes["Subtract44"])->get_ob_tfm().x.w,
                  -4.0f);
  EXPECT_FLOAT_EQ(static_cast<TextureCoordinateNode *>(nodes["AddScalar44"])->get_ob_tfm().x.x,
                  2.0f);
  EXPECT_FLOAT_EQ(static_cast<TextureCoordinateNode *>(nodes["SubtractScalar44"])->get_ob_tfm().y.y,
                  4.0f);
  EXPECT_FLOAT_EQ(static_cast<TextureCoordinateNode *>(nodes["Multiply44"])->get_ob_tfm().x.w,
                  12.0f);
  EXPECT_FLOAT_EQ(static_cast<TextureCoordinateNode *>(nodes["Divide44"])->get_ob_tfm().x.x,
                  2.0f);
  EXPECT_FLOAT_EQ(static_cast<TextureCoordinateNode *>(nodes["Transpose44"])->get_ob_tfm().x.w,
                  0.0f);
  EXPECT_FLOAT_EQ(static_cast<TextureCoordinateNode *>(nodes["Invert44"])->get_ob_tfm().x.x,
                  0.5f);
}

TEST(materialx_usdshade_reader, reads_and_lowers_connected_unary_matrix_arithmetic)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ConnectedMatrixArithmetic"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };

  pxr::UsdShadeShader source33 = shader(
      "Source33", "ND_constant_matrix33", pxr::SdfValueTypeNames->Matrix3d);
  source33.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Matrix3d)
      .Set(pxr::GfMatrix3d(1, 2, 3, 0, 1, 4, 5, 6, 0));
  pxr::UsdShadeShader source44 = shader(
      "Source44", "ND_constant_matrix44", pxr::SdfValueTypeNames->Matrix4d);
  source44.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Matrix4d)
      .Set(pxr::GfMatrix4d(2, 0, 0, 0, 0, 4, 0, 0, 0, 0, 5, 0, 0, 0, 0, 1));

  const struct Case {
    const char *name;
    const char *nodedef;
    pxr::UsdShadeShader *source;
    pxr::SdfValueTypeName type;
    materialx::Type output_type;
  } cases[] = {{"Transpose33", "ND_transpose_matrix33", &source33, pxr::SdfValueTypeNames->Matrix3d, materialx::Type::Matrix33},
               {"Invert33", "ND_invertmatrix_matrix33", &source33, pxr::SdfValueTypeNames->Matrix3d, materialx::Type::Matrix33},
               {"Transpose44", "ND_transpose_matrix44", &source44, pxr::SdfValueTypeNames->Matrix4d, materialx::Type::Matrix44},
               {"Invert44", "ND_invertmatrix_matrix44", &source44, pxr::SdfValueTypeNames->Matrix4d, materialx::Type::Matrix44}};

  vector<materialx::SelectedOutput> selected;
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  for (const Case &item : cases) {
    pxr::UsdShadeShader matrix = shader(item.name, item.nodedef, item.type);
    ASSERT_TRUE(matrix.CreateInput(pxr::TfToken("in"), item.type)
                    .ConnectToSource(item.source->ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken(string("unused_") + item.name), item.type)
                    .ConnectToSource(matrix.ConnectableAPI(), pxr::TfToken("out")));
    selected.push_back({matrix.GetPath().GetString(), item.nodedef, "out", item.output_type});
  }
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  vector<materialx::Link> outputs;
  string error;
  ASSERT_TRUE(materialx::resolve_manifest_outputs(material, "mtlx", selected, &graph, &outputs, &error))
      << error;
  ASSERT_EQ(outputs.size(), selected.size());

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : lowered.nodes) {
    nodes[node->name.string()] = node;
  }
  auto *transpose33 = dynamic_cast<TextureCoordinateNode *>(nodes["Transpose33"]);
  auto *invert33 = dynamic_cast<TextureCoordinateNode *>(nodes["Invert33"]);
  auto *transpose44 = dynamic_cast<TextureCoordinateNode *>(nodes["Transpose44"]);
  auto *invert44 = dynamic_cast<TextureCoordinateNode *>(nodes["Invert44"]);
  ASSERT_NE(transpose33, nullptr);
  ASSERT_NE(invert33, nullptr);
  ASSERT_NE(transpose44, nullptr);
  ASSERT_NE(invert44, nullptr);
  EXPECT_FLOAT_EQ(transpose33->get_ob_tfm().x.y, 2.0f);
  EXPECT_FLOAT_EQ(invert33->get_ob_tfm().x.x, -24.0f);
  EXPECT_FLOAT_EQ(transpose44->get_ob_tfm().x.w, 0.0f);
  EXPECT_FLOAT_EQ(invert44->get_ob_tfm().x.x, 0.5f);
}

TEST(materialx_usdshade_reader, reads_and_lowers_literal_matrix_determinants)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/MatrixDeterminants"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };

  pxr::UsdShadeShader matrix33 = shader(
      "Matrix33Determinant", "ND_determinant_matrix33", pxr::SdfValueTypeNames->Float);
  matrix33.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Matrix3d)
      .Set(pxr::GfMatrix3d(1, 2, 3, 0, 1, 4, 5, 6, 0));
  pxr::UsdShadeShader matrix44 = shader(
      "Matrix44Determinant", "ND_determinant_matrix44", pxr::SdfValueTypeNames->Float);
  matrix44.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Matrix4d)
      .Set(pxr::GfMatrix4d(2, 0, 0, 0, 0, 3, 0, 0, 0, 0, 6, 0, 4, 5, 7, 1));
  pxr::UsdShadeShader projective_matrix44 = shader(
      "ProjectiveMatrix44Determinant", "ND_determinant_matrix44", pxr::SdfValueTypeNames->Float);
  projective_matrix44.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Matrix4d)
      .Set(pxr::GfMatrix4d(2, 0, 0, 4, 0, 7, 0, 0, 0, 0, -7, 0, 0, 0, 0, 1));
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(matrix33.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(matrix44.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("coat_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(projective_matrix44.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  vector<materialx::Link> outputs;
  string error;
  const vector<materialx::SelectedOutput> selected = {
      {matrix33.GetPath().GetString(), "ND_determinant_matrix33", "out", materialx::Type::Float},
      {matrix44.GetPath().GetString(), "ND_determinant_matrix44", "out", materialx::Type::Float},
      {projective_matrix44.GetPath().GetString(),
       "ND_determinant_matrix44",
       "out",
       materialx::Type::Float}};
  ASSERT_TRUE(materialx::resolve_manifest_outputs(material, "mtlx", selected, &graph, &outputs, &error))
      << error;
  ASSERT_EQ(outputs.size(), selected.size());
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : lowered.nodes) {
    nodes[node->name.string()] = node;
  }
  auto *det33 = dynamic_cast<ValueNode *>(nodes["Matrix33Determinant"]);
  auto *det44 = dynamic_cast<ValueNode *>(nodes["Matrix44Determinant"]);
  auto *projective_det44 = dynamic_cast<ValueNode *>(nodes["ProjectiveMatrix44Determinant"]);
  ASSERT_NE(det33, nullptr);
  ASSERT_NE(det44, nullptr);
  ASSERT_NE(projective_det44, nullptr);
  EXPECT_FLOAT_EQ(det33->get_value(), 1.0f);
  EXPECT_FLOAT_EQ(det44->get_value(), 36.0f);
  EXPECT_FLOAT_EQ(projective_det44->get_value(), -98.0f);
}

TEST(materialx_usdshade_reader, reads_and_lowers_literal_creatematrix_and_transformmatrix)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/MatrixConstruction"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };

  pxr::UsdShadeShader create33 = shader(
      "Create33", "ND_creatematrix_vector3_matrix33", pxr::SdfValueTypeNames->Matrix3d);
  create33.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(1, 2, 3));
  create33.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(4, 5, 6));
  create33.CreateInput(pxr::TfToken("in3"), pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(7, 8, 9));

  pxr::UsdShadeShader create44 = shader(
      "Create44", "ND_creatematrix_vector3_matrix44", pxr::SdfValueTypeNames->Matrix4d);
  create44.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(1, 0, 0));
  create44.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(0, 2, 0));
  create44.CreateInput(pxr::TfToken("in3"), pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(0, 0, 3));
  create44.CreateInput(pxr::TfToken("in4"), pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(0, 0, 0));

  pxr::UsdShadeShader create44v = shader(
      "Create44Vector4", "ND_creatematrix_vector4_matrix44", pxr::SdfValueTypeNames->Matrix4d);
  create44v.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float4).Set(pxr::GfVec4f(1, 0, 0, 0));
  create44v.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float4).Set(pxr::GfVec4f(0, 2, 0, 0));
  create44v.CreateInput(pxr::TfToken("in3"), pxr::SdfValueTypeNames->Float4).Set(pxr::GfVec4f(0, 0, 3, 0));
  create44v.CreateInput(pxr::TfToken("in4"), pxr::SdfValueTypeNames->Float4).Set(pxr::GfVec4f(4, 5, 6, 1));

  const pxr::GfMatrix3d mat3(1, 0, 10, 0, 1, 20, 0, 0, 1);
  const pxr::GfMatrix4d mat4(2, 0, 0, 0, 0, 3, 0, 0, 0, 0, 4, 0, 4, 5, 6, 1);
  pxr::UsdShadeShader transform2 = shader(
      "Transform2", "ND_transformmatrix_vector2M3", pxr::SdfValueTypeNames->Float2);
  transform2.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(2, 3));
  transform2.CreateInput(pxr::TfToken("mat"), pxr::SdfValueTypeNames->Matrix3d).Set(mat3);
  pxr::UsdShadeShader transform3 = shader(
      "Transform3", "ND_transformmatrix_vector3", pxr::SdfValueTypeNames->Float3);
  transform3.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(1, 2, 3));
  transform3.CreateInput(pxr::TfToken("mat"), pxr::SdfValueTypeNames->Matrix3d)
      .Set(pxr::GfMatrix3d(2, 0, 0, 0, 3, 0, 0, 0, 4));
  pxr::UsdShadeShader transform3m4 = shader(
      "Transform3M4", "ND_transformmatrix_vector3M4", pxr::SdfValueTypeNames->Float3);
  transform3m4.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(1, 2, 3));
  transform3m4.CreateInput(pxr::TfToken("mat"), pxr::SdfValueTypeNames->Matrix4d).Set(mat4);
  pxr::UsdShadeShader transform4 = shader(
      "Transform4", "ND_transformmatrix_vector4", pxr::SdfValueTypeNames->Float4);
  transform4.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4).Set(pxr::GfVec4f(1, 2, 3, 1));
  transform4.CreateInput(pxr::TfToken("mat"), pxr::SdfValueTypeNames->Matrix4d).Set(mat4);

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  const auto reach = [&](const char *input_name,
                         const pxr::SdfValueTypeName &type,
                         const pxr::UsdShadeShader &node) {
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken(input_name), type)
                    .ConnectToSource(node.ConnectableAPI(), pxr::TfToken("out")))
        << input_name;
  };
  reach("unused_create33", pxr::SdfValueTypeNames->Matrix3d, create33);
  reach("unused_create44", pxr::SdfValueTypeNames->Matrix4d, create44);
  reach("unused_create44v", pxr::SdfValueTypeNames->Matrix4d, create44v);
  reach("unused_transform2", pxr::SdfValueTypeNames->Float2, transform2);
  reach("unused_transform3", pxr::SdfValueTypeNames->Float3, transform3);
  reach("unused_transform3m4", pxr::SdfValueTypeNames->Float3, transform3m4);
  reach("unused_transform4", pxr::SdfValueTypeNames->Float4, transform4);
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  vector<materialx::Link> outputs;
  string error;
  const vector<materialx::SelectedOutput> selected = {
      {create33.GetPath().GetString(), "ND_creatematrix_vector3_matrix33", "out", materialx::Type::Matrix33},
      {create44.GetPath().GetString(), "ND_creatematrix_vector3_matrix44", "out", materialx::Type::Matrix44},
      {create44v.GetPath().GetString(), "ND_creatematrix_vector4_matrix44", "out", materialx::Type::Matrix44},
      {transform2.GetPath().GetString(), "ND_transformmatrix_vector2M3", "out", materialx::Type::Vector2},
      {transform3.GetPath().GetString(), "ND_transformmatrix_vector3", "out", materialx::Type::Vector3},
      {transform3m4.GetPath().GetString(), "ND_transformmatrix_vector3M4", "out", materialx::Type::Vector3},
      {transform4.GetPath().GetString(), "ND_transformmatrix_vector4", "out", materialx::Type::Vector4}};
  ASSERT_TRUE(materialx::resolve_manifest_outputs(material, "mtlx", selected, &graph, &outputs, &error))
      << error;
  ASSERT_EQ(outputs.size(), selected.size());

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : lowered.nodes) {
    nodes[node->name.string()] = node;
  }
  ASSERT_NE(dynamic_cast<TextureCoordinateNode *>(nodes["Create33"]), nullptr);
  ASSERT_NE(dynamic_cast<TextureCoordinateNode *>(nodes["Create44Vector4"]), nullptr);
  ASSERT_NE(dynamic_cast<CombineXYZNode *>(nodes["Transform2"]), nullptr);
  ASSERT_NE(dynamic_cast<CombineXYZNode *>(nodes["Transform3M4"]), nullptr);
  ASSERT_NE(dynamic_cast<ValueNode *>(nodes["Transform4.W"]), nullptr);
}

TEST(materialx_usdshade_reader, reads_transformmatrix_nodes_with_connected_matrix_inputs)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ConnectedMatrixTransform"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };

  pxr::UsdShadeShader matrix33 = shader(
      "Matrix33", "ND_constant_matrix33", pxr::SdfValueTypeNames->Matrix3d);
  matrix33.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Matrix3d)
      .Set(pxr::GfMatrix3d(2, 0, 0, 0, 3, 0, 5, 7, 1));
  pxr::UsdShadeShader matrix44 = shader(
      "Matrix44", "ND_creatematrix_vector4_matrix44", pxr::SdfValueTypeNames->Matrix4d);
  matrix44.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(2, 0, 0, 0));
  matrix44.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(0, 3, 0, 0));
  matrix44.CreateInput(pxr::TfToken("in3"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(0, 0, 4, 0));
  matrix44.CreateInput(pxr::TfToken("in4"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(5, 7, 11, 1));

  pxr::UsdShadeShader transform2 = shader(
      "Transform2", "ND_transformmatrix_vector2M3", pxr::SdfValueTypeNames->Float2);
  transform2.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(2, 3));
  ASSERT_TRUE(transform2.CreateInput(pxr::TfToken("mat"), pxr::SdfValueTypeNames->Matrix3d)
                  .ConnectToSource(matrix33.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader transform3 = shader(
      "Transform3", "ND_transformmatrix_vector3", pxr::SdfValueTypeNames->Float3);
  transform3.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(-2, 0.5f, 4));
  ASSERT_TRUE(transform3.CreateInput(pxr::TfToken("mat"), pxr::SdfValueTypeNames->Matrix3d)
                  .ConnectToSource(matrix33.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader transform3m4 = shader(
      "Transform3M4", "ND_transformmatrix_vector3M4", pxr::SdfValueTypeNames->Float3);
  transform3m4.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(1, 2, 3));
  ASSERT_TRUE(transform3m4.CreateInput(pxr::TfToken("mat"), pxr::SdfValueTypeNames->Matrix4d)
                  .ConnectToSource(matrix44.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader transform4 = shader(
      "Transform4", "ND_transformmatrix_vector4", pxr::SdfValueTypeNames->Float4);
  transform4.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4).Set(pxr::GfVec4f(1, 2, 3, 2));
  ASSERT_TRUE(transform4.CreateInput(pxr::TfToken("mat"), pxr::SdfValueTypeNames->Matrix4d)
                  .ConnectToSource(matrix44.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_transform2"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(transform2.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_transform3"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(transform3.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_transform3m4"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(transform3m4.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_transform4"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(transform4.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  vector<materialx::Link> outputs;
  string error;
  const vector<materialx::SelectedOutput> selected = {
      {transform2.GetPath().GetString(), "ND_transformmatrix_vector2M3", "out", materialx::Type::Vector2},
      {transform3.GetPath().GetString(), "ND_transformmatrix_vector3", "out", materialx::Type::Vector3},
      {transform3m4.GetPath().GetString(), "ND_transformmatrix_vector3M4", "out", materialx::Type::Vector3},
      {transform4.GetPath().GetString(), "ND_transformmatrix_vector4", "out", materialx::Type::Vector4}};
  ASSERT_TRUE(materialx::resolve_manifest_outputs(material, "mtlx", selected, &graph, &outputs, &error))
      << error;
  ASSERT_EQ(outputs.size(), selected.size());
  const auto transform3_it = std::find_if(
      graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
        return node.name == "Transform3";
      });
  ASSERT_NE(transform3_it, graph.nodes.end());
  ASSERT_TRUE(transform3_it->links.contains("mat"));
  EXPECT_NE(transform3_it->links.at("mat").source_node.find("Matrix33"), string::npos);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : lowered.nodes) {
    nodes[node->name.string()] = node;
  }
  auto *vector2 = dynamic_cast<CombineXYZNode *>(nodes["Transform2"]);
  auto *vector3 = dynamic_cast<CombineXYZNode *>(nodes["Transform3"]);
  auto *vector3m4 = dynamic_cast<CombineXYZNode *>(nodes["Transform3M4"]);
  auto *vector4 = dynamic_cast<CombineXYZNode *>(nodes["Transform4"]);
  auto *vector4_w = dynamic_cast<ValueNode *>(nodes["Transform4.W"]);
  ASSERT_NE(vector2, nullptr);
  ASSERT_NE(vector3, nullptr);
  ASSERT_NE(vector3m4, nullptr);
  ASSERT_NE(vector4, nullptr);
  ASSERT_NE(vector4_w, nullptr);
  EXPECT_FLOAT_EQ(vector2->get_x(), 9.0f);
  EXPECT_FLOAT_EQ(vector2->get_y(), 16.0f);
  EXPECT_FLOAT_EQ(vector3->get_x(), 16.0f);
  EXPECT_FLOAT_EQ(vector3->get_y(), 29.5f);
  EXPECT_FLOAT_EQ(vector3->get_z(), 4.0f);
  EXPECT_FLOAT_EQ(vector3m4->get_x(), 7.0f);
  EXPECT_FLOAT_EQ(vector3m4->get_y(), 13.0f);
  EXPECT_FLOAT_EQ(vector3m4->get_z(), 23.0f);
  EXPECT_FLOAT_EQ(vector4->get_x(), 12.0f);
  EXPECT_FLOAT_EQ(vector4->get_y(), 20.0f);
  EXPECT_FLOAT_EQ(vector4->get_z(), 34.0f);
  EXPECT_FLOAT_EQ(vector4_w->get_value(), 2.0f);
}

TEST(materialx_usdshade_reader, rejects_manifest_matrix33_output_for_unsupported_operation_as_missing_sink)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/UnsupportedMatrix33"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/UnsupportedMatrix33/OpenPBR"));
  pxr::UsdShadeShader transpose = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/UnsupportedMatrix33/Transpose"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  transpose.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_transpose_matrix33")));
  transpose.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Matrix3d);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_matrix33"), pxr::SdfValueTypeNames->Matrix3d)
                  .ConnectToSource(transpose.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  const vector<materialx::SelectedOutput> selected = {
      {"/Looks/UnsupportedMatrix33/Transpose", "ND_transpose_matrix33", "out", materialx::Type::Matrix33},
  };
  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  EXPECT_FALSE(
      materialx::resolve_manifest_outputs(material, "mtlx", selected, &graph, &results, &error));
  EXPECT_NE(error.find("ND_transpose_matrix33"), string::npos);
  EXPECT_TRUE(graph.nodes.empty());
  EXPECT_TRUE(results.empty());
}

TEST(materialx_usdshade_reader, projective_invertmatrix44_and_constant_matrix_fold_into_vector4_consumer)
{
  const pxr::GfMatrix4d projective(1, 2, 0, 0, 0, 2, 3, 0, 0, 0, 3, 4, 5, 6, 7, 1);
  double gj[4][8];
  for (int r = 0; r < 4; r++) {
    for (int c = 0; c < 4; c++) {
      gj[r][c] = projective[r][c];
      gj[r][c + 4] = r == c ? 1.0 : 0.0;
    }
  }
  for (int c = 0; c < 4; c++) {
    int pivot = c;
    for (int r = c + 1; r < 4; r++) {
      if (std::fabs(gj[r][c]) > std::fabs(gj[pivot][c])) pivot = r;
    }
    for (int k = 0; k < 8; k++) std::swap(gj[c][k], gj[pivot][k]);
    const double p = gj[c][c];
    for (int k = 0; k < 8; k++) gj[c][k] /= p;
    for (int r = 0; r < 4; r++) {
      if (r == c) continue;
      const double f = gj[r][c];
      for (int k = 0; k < 8; k++) gj[r][k] -= f * gj[c][k];
    }
  }
  for (int mode = 0; mode < 3; mode++) {
    SCOPED_TRACE(mode);
    const auto stage = pxr::UsdStage::CreateInMemory();
    const auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/Projective"));
    const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
      auto result = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
      result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      result.CreateOutput(pxr::TfToken("out"), type);
      return result;
    };
    const auto matrix_type = pxr::SdfValueTypeNames->Matrix4d;
    auto observer = shader("Observer", "ND_transformmatrix_vector4", pxr::SdfValueTypeNames->Float4);
    auto observer_in = observer.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4);
    auto observer_mat = observer.CreateInput(pxr::TfToken("mat"), matrix_type);
    if (mode < 2) {
      /* L2 (literal) / K2 (constant-connected) inverse feeding the observer. */
      auto inverse = shader("Inverse", "ND_invertmatrix_matrix44", matrix_type);
      auto inverse_in = inverse.CreateInput(pxr::TfToken("in"), matrix_type);
      if (mode == 0) {
        ASSERT_TRUE(inverse_in.Set(projective));
      }
      else {
        auto constant = shader("Constant", "ND_constant_matrix44", matrix_type);
        ASSERT_TRUE(constant.CreateInput(pxr::TfToken("value"), matrix_type).Set(projective));
        ASSERT_TRUE(inverse_in.ConnectToSource(constant.ConnectableAPI(), pxr::TfToken("out")));
      }
      ASSERT_TRUE(observer_in.Set(pxr::GfVec4f(0.5f, -1.0f, 2.0f, 0.25f)));
      ASSERT_TRUE(observer_mat.ConnectToSource(inverse.ConnectableAPI(), pxr::TfToken("out")));
    }
    else {
      /* transformmatrix K2: constant-connected projective 'mat' and 'in'. */
      auto constant = shader("Constant", "ND_constant_matrix44", matrix_type);
      ASSERT_TRUE(constant.CreateInput(pxr::TfToken("value"), matrix_type).Set(projective));
      ASSERT_TRUE(observer_mat.ConnectToSource(constant.ConnectableAPI(), pxr::TfToken("out")));
      auto vector = shader("Vector", "ND_constant_vector4", pxr::SdfValueTypeNames->Float4);
      ASSERT_TRUE(vector.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float4)
                      .Set(pxr::GfVec4f(0.25f, -3.0f, 2.0f, 0.5f)));
      ASSERT_TRUE(observer_in.ConnectToSource(vector.ConnectableAPI(), pxr::TfToken("out")));
    }
    auto surface = shader("Surface", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_vector4"), pxr::SdfValueTypeNames->Float4)
                    .ConnectToSource(observer.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
    materialx::Graph parsed;
    vector<materialx::Link> outputs;
    string error;
    const vector<materialx::SelectedOutput> selected = {
        {observer.GetPath().GetString(), "ND_transformmatrix_vector4", "out", materialx::Type::Vector4}};
    ASSERT_TRUE(materialx::resolve_manifest_outputs(material, "", selected, &parsed, &outputs, &error))
        << error;
    const auto found = std::find_if(parsed.nodes.begin(), parsed.nodes.end(), [](const auto &n) {
      return n.nodedef == "ND_transformmatrix_vector4";
    });
    ASSERT_NE(found, parsed.nodes.end());
    ASSERT_TRUE(found->matrix44_inputs.contains("mat"));
    EXPECT_FALSE(found->links.contains("mat"));
    const std::array<float, 16> &mat = found->matrix44_inputs.at("mat");
    for (int i = 0; i < 16; i++) {
      const double expected = mode < 2 ? gj[i / 4][i % 4 + 4] : projective[i / 4][i % 4];
      EXPECT_NEAR(mat[size_t(i)], expected, 1.0e-5 * (1.0 + std::fabs(expected))) << i;
    }
    EXPECT_EQ(found->links.contains("in"), mode == 2);
    for (const auto &node : parsed.nodes) {
      EXPECT_NE(node.nodedef, "ND_constant_matrix44") << "no projective carrier node";
    }
    ShaderGraph lowered;
    EXPECT_TRUE(materialx::lower(parsed, &lowered, &error)) << error;
  }
}

TEST(materialx_usdshade_reader, static_transpose_matrix44_folds_into_full16_vector4_consumer)
{
  const pxr::GfMatrix4d affine(2, 0, 0, 0, 0, 3, 0, 0, 0, 0, 4, 0, 5, 6, 7, 1);
  const pxr::GfMatrix4d projective(1, 2, 0, 0, 0, 2, 3, 0, 0, 0, 3, 4, 5, 6, 7, 1);
  for (int mode = 0; mode < 4; mode++) {
    SCOPED_TRACE(mode);
    const pxr::GfMatrix4d &source = (mode % 2 == 0) ? affine : projective;
    const auto stage = pxr::UsdStage::CreateInMemory();
    const auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/Transpose"));
    const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
      auto result = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
      result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      result.CreateOutput(pxr::TfToken("out"), type);
      return result;
    };
    const auto matrix_type = pxr::SdfValueTypeNames->Matrix4d;
    auto observer = shader("Observer", "ND_transformmatrix_vector4", pxr::SdfValueTypeNames->Float4);
    ASSERT_TRUE(observer.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                    .Set(pxr::GfVec4f(1.0f, 0.0f, 0.0f, 0.0f)));
    auto observer_mat = observer.CreateInput(pxr::TfToken("mat"), matrix_type);
    auto transpose = shader("Transpose", "ND_transpose_matrix44", matrix_type);
    auto transpose_in = transpose.CreateInput(pxr::TfToken("in"), matrix_type);
    if (mode < 2) {
      ASSERT_TRUE(transpose_in.Set(source));
    }
    else {
      auto constant = shader("Constant", "ND_constant_matrix44", matrix_type);
      ASSERT_TRUE(constant.CreateInput(pxr::TfToken("value"), matrix_type).Set(source));
      ASSERT_TRUE(transpose_in.Set(pxr::GfMatrix4d(1.0)));
      ASSERT_TRUE(transpose_in.ConnectToSource(constant.ConnectableAPI(), pxr::TfToken("out")));
    }
    ASSERT_TRUE(observer_mat.ConnectToSource(transpose.ConnectableAPI(), pxr::TfToken("out")));
    auto surface = shader("Surface", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_vector4"), pxr::SdfValueTypeNames->Float4)
                    .ConnectToSource(observer.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
    materialx::Graph parsed;
    vector<materialx::Link> outputs;
    string error;
    const vector<materialx::SelectedOutput> selected = {
        {observer.GetPath().GetString(), "ND_transformmatrix_vector4", "out", materialx::Type::Vector4}};
    ASSERT_TRUE(materialx::resolve_manifest_outputs(material, "", selected, &parsed, &outputs, &error))
        << error;
    const auto found = std::find_if(parsed.nodes.begin(), parsed.nodes.end(), [](const auto &n) {
      return n.nodedef == "ND_transformmatrix_vector4";
    });
    ASSERT_NE(found, parsed.nodes.end());
    ASSERT_TRUE(found->matrix44_inputs.contains("mat"));
    EXPECT_FALSE(found->links.contains("mat"));
    const std::array<float, 16> &mat = found->matrix44_inputs.at("mat");
    for (int i = 0; i < 16; i++) {
      EXPECT_EQ(mat[size_t(i)], float(source[i % 4][i / 4])) << i;
    }
    for (const auto &node : parsed.nodes) {
      EXPECT_NE(node.nodedef, "ND_transpose_matrix44") << "folded, no carrier node";
    }
    ShaderGraph lowered;
    EXPECT_TRUE(materialx::lower(parsed, &lowered, &error)) << error;
  }
}

TEST(materialx_usdshade_reader, transformmatrix_vector4_varying_matrix_and_input_reach_lowering)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  const pxr::SdfPath root("/Looks/VaryingMatrix");
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
  const auto shader = [&](const char *name, const char *id) {
    pxr::UsdShadeShader s = pxr::UsdShadeShader::Define(stage, root.AppendChild(pxr::TfToken(name)));
    s.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    return s;
  };
  pxr::UsdShadeShader combine = shader("Row3", "ND_combine4_vector4");
  int index = 0;
  for (const char *in : {"in1", "in2", "in3", "in4"}) {
    pxr::UsdShadeShader reader = shader((string("Reader") + std::to_string(index++)).c_str(),
                                        "ND_geompropvalue_float");
    reader.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String)
        .Set(string("v_row3_") + std::to_string(index));
    reader.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Float).Set(0.0f);
    reader.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
    ASSERT_TRUE(combine.CreateInput(pxr::TfToken(in), pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(reader.ConnectableAPI(), pxr::TfToken("out")));
  }
  combine.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
  pxr::UsdShadeShader create = shader("VMat", "ND_creatematrix_vector4_matrix44");
  create.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float4).Set(pxr::GfVec4f(2, 0, 0, 0));
  create.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float4).Set(pxr::GfVec4f(0, 3, 0, 0));
  create.CreateInput(pxr::TfToken("in3"), pxr::SdfValueTypeNames->Float4).Set(pxr::GfVec4f(0, 0, 4, 0));
  ASSERT_TRUE(create.CreateInput(pxr::TfToken("in4"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(combine.ConnectableAPI(), pxr::TfToken("out")));
  create.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Matrix4d);
  pxr::UsdShadeShader inverse = shader("Inverse", "ND_invertmatrix_matrix44");
  ASSERT_TRUE(inverse.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Matrix4d)
                  .ConnectToSource(create.ConnectableAPI(), pxr::TfToken("out")));
  inverse.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Matrix4d);
  pxr::UsdShadeShader forward = shader("Forward", "ND_transformmatrix_vector4");
  forward.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4).Set(pxr::GfVec4f(1, 0, 0, 0));
  ASSERT_TRUE(forward.CreateInput(pxr::TfToken("mat"), pxr::SdfValueTypeNames->Matrix4d)
                  .ConnectToSource(create.ConnectableAPI(), pxr::TfToken("out")));
  forward.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
  pxr::UsdShadeShader probe = shader("Probe", "ND_transformmatrix_vector4");
  ASSERT_TRUE(probe.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(forward.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(probe.CreateInput(pxr::TfToken("mat"), pxr::SdfValueTypeNames->Matrix4d)
                  .ConnectToSource(inverse.ConnectableAPI(), pxr::TfToken("out")));
  probe.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
  pxr::UsdShadeShader extract = shader("Extract", "ND_extract_vector4");
  ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(probe.ConnectableAPI(), pxr::TfToken("out")));
  extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
  extract.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader surface = shader("Surface", "ND_convert_float_surfaceshader");
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const auto find = [&](const char *id) {
    return std::find_if(source.nodes.begin(), source.nodes.end(), [&](const auto &n) {
      return n.nodedef == id;
    });
  };
  ASSERT_NE(find("ND_creatematrix_vector4_matrix44"), source.nodes.end());
  EXPECT_TRUE(find("ND_creatematrix_vector4_matrix44")->links.contains("in4"));
  EXPECT_TRUE(find("ND_invertmatrix_matrix44")->links.contains("in1"));
  EXPECT_TRUE(materialx::validate(source));
  ShaderGraph lowered;
  EXPECT_TRUE(materialx::lower(source, &lowered, &error)) << error;
}

TEST(materialx_usdshade_reader, folds_general_matrix44_arithmetic_only_into_vector4_literal_consumer)
{
  const char *ids[] = {"ND_add_matrix44", "ND_subtract_matrix44",
                      "ND_add_matrix44FA", "ND_subtract_matrix44FA",
                      "ND_multiply_matrix44", "ND_divide_matrix44"};
  const std::array<std::array<float, 4>, 6> expected = {{
      {9.5f, -1.0f, 1.0f, 12.0f}, {5.5f, 1.0f, -7.0f, 4.0f},
      {8.75f, 1.25f, -1.75f, 9.25f}, {6.25f, -1.25f, -4.25f, 6.75f},
      {15.0f, 7.5f, -6.0f, 13.0f}, {3.75f, -3.75f, 0.375f, 3.8125f}}};
  for (int mode = 0; mode < 8; mode++) {
    for (const bool linked_constants : {false, true}) {
      SCOPED_TRACE(mode);
      SCOPED_TRACE(linked_constants);
      const auto stage = pxr::UsdStage::CreateInMemory();
      const auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/Full16"));
      const auto shader = [&](const char *name, const char *id,
                              const pxr::SdfValueTypeName &type) {
        auto result = pxr::UsdShadeShader::Define(
            stage, material.GetPath().AppendChild(pxr::TfToken(name)));
        result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
        result.CreateOutput(pxr::TfToken("out"), type);
        return result;
      };
      const auto matrix_type = pxr::SdfValueTypeNames->Matrix4d;
      const pxr::GfMatrix4d A(1, 2, 0, 1, 0, 1, 3, 0,
                             2, 0, 1, 2, 1, 0, 0, 2);
      const pxr::GfMatrix4d B = mode == 7 ?
          pxr::GfMatrix4d(2, 1, 0, 0, 2, 1, 0, 0,
                         0, 0, 2, 1, 0, 0, 0, 2) :
          pxr::GfMatrix4d(2, 1, 0, 0, 0, 1, 1, 0,
                         0, 0, 2, 1, 0, 0, 0, 2);
      const char *id = mode == 6 ? "ND_multiply_matrix44" :
                       mode == 7 ? "ND_divide_matrix44" : ids[mode];
      auto op = shader("Arithmetic", id, matrix_type);
      const auto operand = [&](const char *name, const pxr::GfMatrix4d &value,
                               const char *constant_name) {
        auto input = op.CreateInput(pxr::TfToken(name), matrix_type);
        if (linked_constants) {
          auto constant = shader(constant_name, "ND_constant_matrix44", matrix_type);
          ASSERT_TRUE(constant.CreateInput(pxr::TfToken("value"), matrix_type).Set(value));
          ASSERT_TRUE(input.ConnectToSource(constant.ConnectableAPI(), pxr::TfToken("out")));
        }
        else {
          ASSERT_TRUE(input.Set(value));
        }
      };
      operand("in1", A, "ConstantA");
      if (mode == 2 || mode == 3) {
        ASSERT_TRUE(op.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(0.5f));
      }
      else {
        operand("in2", B, "ConstantB");
      }
      pxr::UsdShadeShader terminal = op;
      if (mode == 6) {
        auto subtract = shader("Subtract", "ND_subtract_matrix44FA", matrix_type);
        ASSERT_TRUE(subtract.CreateInput(pxr::TfToken("in1"), matrix_type)
                        .ConnectToSource(op.ConnectableAPI(), pxr::TfToken("out")));
        ASSERT_TRUE(subtract.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(0.5f));
        terminal = subtract;
      }
      auto dot = shader("Dot", "ND_dot_matrix44", matrix_type);
      auto dot_in = dot.CreateInput(pxr::TfToken("in"), matrix_type);
      if (linked_constants) {
        const auto constant_a = pxr::UsdShadeShader(stage->GetPrimAtPath(
            material.GetPath().AppendChild(pxr::TfToken("ConstantA"))));
        ASSERT_TRUE(dot_in.ConnectToSource(constant_a.ConnectableAPI(), pxr::TfToken("out")));
      }
      else {
        ASSERT_TRUE(dot_in.Set(A));
      }
      ASSERT_TRUE(op.GetInput(pxr::TfToken("in1")).ConnectToSource(
          dot.ConnectableAPI(), pxr::TfToken("out")));
      ASSERT_TRUE(dot.GetPrim().CreateAttribute(pxr::TfToken("inputs:note"),
                         pxr::SdfValueTypeNames->String, false, pxr::SdfVariabilityUniform)
                      .Set(std::string("")));
      auto observer = shader("Observer", "ND_transformmatrix_vector4", pxr::SdfValueTypeNames->Float4);
      ASSERT_TRUE(observer.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                      .Set(pxr::GfVec4f(1, -2, 3, 0.5f)));
      ASSERT_TRUE(observer.CreateInput(pxr::TfToken("mat"), matrix_type)
                      .ConnectToSource(terminal.ConnectableAPI(), pxr::TfToken("out")));
      // Authenticate manifest reachability using the established surface fixture contract.
      auto surface = shader("Surface", "ND_open_pbr_surface_surfaceshader",
                            pxr::SdfValueTypeNames->Token);
      ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_vector4"), pxr::SdfValueTypeNames->Float4)
                      .ConnectToSource(observer.ConnectableAPI(), pxr::TfToken("out")));
      ASSERT_TRUE(material.CreateSurfaceOutput().ConnectToSource(
          surface.ConnectableAPI(), pxr::TfToken("out")));
      string before;
      ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&before));
      materialx::Graph parsed;
      vector<materialx::Link> outputs;
      string error;
      const vector<materialx::SelectedOutput> selected = {
          {observer.GetPath().GetString(), "ND_transformmatrix_vector4", "out", materialx::Type::Vector4}};
      if (mode == 7) {
        EXPECT_FALSE(materialx::resolve_manifest_outputs(material, "", selected, &parsed, &outputs, &error));
        EXPECT_NE(error.find("nonsingular"), string::npos) << error;
      }
      else {
        ASSERT_TRUE(materialx::resolve_manifest_outputs(material, "", selected, &parsed, &outputs, &error)) << error;
        // No non-affine Matrix44 node ever reaches the Transform carrier.
        ASSERT_EQ(parsed.nodes.size(), 1u);
        ASSERT_EQ(parsed.nodes[0].nodedef, "ND_transformmatrix_vector4");
        ASSERT_EQ(parsed.nodes[0].matrix44_inputs.at("mat").size(), 16u);
        EXPECT_TRUE(parsed.nodes[0].links.empty());
        ShaderGraph lowered;
        ASSERT_TRUE(materialx::lower(parsed, &lowered, &error)) << error;
        CombineXYZNode *xyz = nullptr;
        ValueNode *w = nullptr;
        for (ShaderNode *node : lowered.nodes) {
          if (node->name == "Observer") xyz = dynamic_cast<CombineXYZNode *>(node);
          if (node->name == "Observer.W") w = dynamic_cast<ValueNode *>(node);
        }
        ASSERT_NE(xyz, nullptr);
        ASSERT_NE(w, nullptr);
        const auto out = mode == 6 ? std::array<float, 4>{13.75f, 6.25f, -7.25f, 11.75f} : expected[mode];
        EXPECT_FLOAT_EQ(xyz->get_x(), out[0]);
        EXPECT_FLOAT_EQ(xyz->get_y(), out[1]);
        EXPECT_FLOAT_EQ(xyz->get_z(), out[2]);
        EXPECT_FLOAT_EQ(w->get_value(), out[3]);
        // Requesting that same arithmetic as standalone Matrix44 still fails closed.
        materialx::Graph standalone;
        vector<materialx::Link> standalone_outputs;
        const vector<materialx::SelectedOutput> standalone_selected = {
            {op.GetPath().GetString(), id, "out", materialx::Type::Matrix44}};
        EXPECT_FALSE(materialx::resolve_manifest_outputs(
            material, "", standalone_selected, &standalone, &standalone_outputs, &error));
      }
      string after;
      ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&after));
      EXPECT_EQ(after, before);
    }
  }
}

TEST(materialx_usdshade_reader, bounds_full16_closure_and_preserves_plain_default_routes)
{
  // These are real reader graphs, not a second implementation of the folder.
  for (int mode = 0; mode < 7; mode++) {
    SCOPED_TRACE(mode);
    const auto stage = pxr::UsdStage::CreateInMemory();
    const auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/Bounds"));
    const auto mt = pxr::SdfValueTypeNames->Matrix4d;
    const auto make_shader = [&](const string &name, const char *id,
                                 const pxr::SdfValueTypeName &type) {
      auto result = pxr::UsdShadeShader::Define(
          stage, material.GetPath().AppendChild(pxr::TfToken(name)));
      result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      result.CreateOutput(pxr::TfToken("out"), type);
      return result;
    };
    auto terminal = make_shader("Constant", "ND_constant_matrix44", mt);
    if (mode == 1) {
      // Existing Dot interface-literal route must remain intact.
      auto exposed = material.CreateInput(pxr::TfToken("matrix"), mt);
      ASSERT_TRUE(exposed.Set(pxr::GfMatrix4d(1.0)));
      terminal = make_shader("Dot", "ND_dot_matrix44", mt);
      ASSERT_TRUE(terminal.CreateInput(pxr::TfToken("in"), mt).ConnectToSource(
          material.ConnectableAPI(), pxr::TfToken("matrix"), pxr::UsdShadeAttributeType::Input));
      terminal.GetPrim().CreateAttribute(pxr::TfToken("inputs:note"),
          pxr::SdfValueTypeNames->String, false, pxr::SdfVariabilityUniform).Set(string(""));
    }
    if (mode >= 2) {
      ASSERT_TRUE(terminal.CreateInput(pxr::TfToken("value"), mt).Set(pxr::GfMatrix4d(1.0)));
      const int levels = mode == 2 ? 20 : mode == 6 ? 70 : 1;
      for (int level = 0; level < levels; level++) {
        auto arithmetic = make_shader("Multiply" + std::to_string(level),
                                      "ND_multiply_matrix44", mt);
        auto in1 = arithmetic.CreateInput(pxr::TfToken("in1"), mt);
        auto in2 = arithmetic.CreateInput(pxr::TfToken("in2"), mt);
        ASSERT_TRUE(in1.ConnectToSource(terminal.ConnectableAPI(), pxr::TfToken("out")));
        ASSERT_TRUE(in2.ConnectToSource(terminal.ConnectableAPI(), pxr::TfToken("out")));
        if (mode == 3) {
          ASSERT_TRUE(in1.ConnectToSource(arithmetic.ConnectableAPI(), pxr::TfToken("out")));
        }
        else if (mode == 4 || mode == 5) {
          in1.DisconnectSource();
          pxr::GfMatrix4d value(1.0);
          if (mode == 4) value[0][0] = 1.0e300; // Finite double, nonfinite float32.
          ASSERT_TRUE(in1.Set(value));
          if (mode == 5) ASSERT_TRUE(in1.Set(value, pxr::UsdTimeCode(1.0)));
        }
        terminal = arithmetic;
      }
    }
    auto observer = make_shader("Observer", "ND_transformmatrix_vector4",
                                pxr::SdfValueTypeNames->Float4);
    ASSERT_TRUE(observer.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                    .Set(pxr::GfVec4f(1.0f, -2.0f, 3.0f, 0.5f)));
    ASSERT_TRUE(observer.CreateInput(pxr::TfToken("mat"), mt).ConnectToSource(
        terminal.ConnectableAPI(), pxr::TfToken("out")));
    // Preserve the same surface-terminal/reachability contract in guard fixtures.
    auto surface = make_shader("Surface", "ND_open_pbr_surface_surfaceshader",
                               pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_vector4"), pxr::SdfValueTypeNames->Float4)
                    .ConnectToSource(observer.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(material.CreateSurfaceOutput().ConnectToSource(
        surface.ConnectableAPI(), pxr::TfToken("out")));
    materialx::Graph parsed;
    vector<materialx::Link> outputs;
    string error;
    const vector<materialx::SelectedOutput> selected = {
        {observer.GetPath().GetString(), "ND_transformmatrix_vector4", "out", materialx::Type::Vector4}};
    const bool ok = materialx::resolve_manifest_outputs(
        material, "", selected, &parsed, &outputs, &error);
    if (mode <= 2) {
      ASSERT_TRUE(ok) << error;
      ShaderGraph lowered;
      ASSERT_TRUE(materialx::lower(parsed, &lowered, &error)) << error;
      CombineXYZNode *xyz = nullptr;
      ValueNode *w = nullptr;
      for (ShaderNode *node : lowered.nodes) {
        if (node->name == "Observer") xyz = dynamic_cast<CombineXYZNode *>(node);
        if (node->name == "Observer.W") w = dynamic_cast<ValueNode *>(node);
      }
      ASSERT_NE(xyz, nullptr);
      ASSERT_NE(w, nullptr);
      EXPECT_FLOAT_EQ(xyz->get_x(), 1.0f);
      EXPECT_FLOAT_EQ(xyz->get_y(), -2.0f);
      EXPECT_FLOAT_EQ(xyz->get_z(), 3.0f);
      EXPECT_FLOAT_EQ(w->get_value(), 0.5f);
    }
    else {
      EXPECT_FALSE(ok) << "cycle/overflow/time/depth closure must fail closed";
      EXPECT_FALSE(error.empty());
    }
  }
}

TEST(materialx_usdshade_reader, lineage_creatematrix44_vector3_linked_rows_and_projective_rows)
{
  const string consumer =
      "  def Shader \"convert\" {\n"
      "   uniform token info:id = \"ND_convert_vector4_surfaceshader\"\n"
      "   float4 inputs:in.connect = </Looks/Material/xf.outputs:out>\n"
      "   token outputs:out\n"
      "  }\n";
  {
    string rows;
    string links;
    const char *values[] = {"(1, 0, 0)", "(0, 1, 0)", "(0, 0, 1)", "(0.25, 0.5, 0.75)"};
    for (int row = 0; row < 4; row++) {
      const string name = "row" + std::to_string(row + 1);
      rows += "  def Shader \"" + name + "\" {\n"
              "   uniform token info:id = \"ND_constant_vector3\"\n"
              "   vector3f inputs:value = " + values[row] + "\n"
              "   vector3f outputs:out\n"
              "  }\n";
      links += "   vector3f inputs:in" + std::to_string(row + 1) + ".connect = </Looks/Material/" +
               name + ".outputs:out>\n";
    }
    const string usda = lineage_material(
        "/Looks/Material/convert.outputs:out",
        rows +
            "  def Shader \"create\" {\n"
            "   uniform token info:id = \"ND_creatematrix_vector3_matrix44\"\n" +
            links +
            "   matrix4d outputs:out\n"
            "  }\n"
            "  def Shader \"xf\" {\n"
            "   uniform token info:id = \"ND_transformmatrix_vector4\"\n"
            "   float4 inputs:in = (0, 0, 0, 1)\n"
            "   matrix4d inputs:mat.connect = </Looks/Material/create.outputs:out>\n"
            "   float4 outputs:out\n"
            "  }\n" +
            consumer);
    ShaderGraph lowered;
    string error;
    ASSERT_TRUE(lineage_lower_usda(usda, &lowered, &error)) << error;
    ShaderNode *xyz = nullptr;
    for (ShaderNode *node : lowered.nodes) {
      xyz = node->name == "xf" ? node : xyz;
    }
    MathNode *w = dynamic_cast<MathNode *>(lineage_find(lowered, "xf.W"));
    ASSERT_NE(xyz, nullptr);
    ASSERT_NE(w, nullptr);
    /* v = (0,0,0,1) selects row 4: XYZ come from the connected row, W is the implied 1. */
    EXPECT_NE(xyz->input("X")->link, nullptr);
    EXPECT_EQ(w->input("Value1")->link, nullptr);
    EXPECT_FLOAT_EQ(w->get_value1(), 1.0f);
  }
  {
    const string usda = lineage_material(
        "/Looks/Material/convert.outputs:out",
        "  def Shader \"create\" {\n"
        "   uniform token info:id = \"ND_creatematrix_vector4_matrix44\"\n"
        "   float4 inputs:in1 = (1, 2, 3, 4)\n"
        "   float4 inputs:in2 = (4, 5, 6, 7)\n"
        "   float4 inputs:in3 = (7, 8, 9, 10)\n"
        "   float4 inputs:in4 = (10, 11, 12, 13)\n"
        "   matrix4d outputs:out\n"
        "  }\n"
        "  def Shader \"xf\" {\n"
        "   uniform token info:id = \"ND_transformmatrix_vector4\"\n"
        "   float4 inputs:in = (0, 1, 0, 0)\n"
        "   matrix4d inputs:mat.connect = </Looks/Material/create.outputs:out>\n"
        "   float4 outputs:out\n"
        "  }\n" +
            consumer);
    ShaderGraph lowered;
    string error;
    ASSERT_TRUE(lineage_lower_usda(usda, &lowered, &error)) << error;
    CombineXYZNode *xyz = nullptr;
    for (ShaderNode *node : lowered.nodes) {
      xyz = node->name == "xf" ? dynamic_cast<CombineXYZNode *>(node) : xyz;
    }
    ValueNode *w = dynamic_cast<ValueNode *>(lineage_find(lowered, "xf.W"));
    ASSERT_NE(xyz, nullptr);
    ASSERT_NE(w, nullptr);
    EXPECT_FLOAT_EQ(xyz->get_x(), 4.0f);
    EXPECT_FLOAT_EQ(xyz->get_y(), 5.0f);
    EXPECT_FLOAT_EQ(xyz->get_z(), 6.0f);
    EXPECT_FLOAT_EQ(w->get_value(), 7.0f);
  }
  {
    /* A projective literal still has no affine carrier for any other consumer. */
    const string usda = lineage_material(
        "/Looks/Material/convert.outputs:out",
        "  def Shader \"create\" {\n"
        "   uniform token info:id = \"ND_creatematrix_vector4_matrix44\"\n"
        "   float4 inputs:in1 = (1, 2, 3, 4)\n"
        "   float4 inputs:in2 = (4, 5, 6, 7)\n"
        "   float4 inputs:in3 = (7, 8, 9, 10)\n"
        "   float4 inputs:in4 = (10, 11, 12, 13)\n"
        "   matrix4d outputs:out\n"
        "  }\n"
        "  def Shader \"inverse\" {\n"
        "   uniform token info:id = \"ND_invertmatrix_matrix44\"\n"
        "   matrix4d inputs:in.connect = </Looks/Material/create.outputs:out>\n"
        "   matrix4d outputs:out\n"
        "  }\n"
        "  def Shader \"xf\" {\n"
        "   uniform token info:id = \"ND_transformmatrix_vector4\"\n"
        "   float4 inputs:in = (0, 1, 0, 0)\n"
        "   matrix4d inputs:mat.connect = </Looks/Material/inverse.outputs:out>\n"
        "   float4 outputs:out\n"
        "  }\n" +
            consumer);
    ShaderGraph lowered;
    string error;
    EXPECT_FALSE(lineage_lower_usda(usda, &lowered, &error));
  }
}

TEST(materialx_usdshade_reader, reads_connected_matrix33_rows_and_folds_projective_determinant44)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Matrix"));
  const auto shader = [&](const char *name, const char *id) {
    pxr::UsdShadeShader s = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    s.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    return s;
  };
  pxr::UsdShadeShader surface = shader("OpenPBR", "ND_open_pbr_surface_surfaceshader");
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader row = shader("Row", "ND_combine3_vector3");
  row.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  row.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  row.CreateInput(pxr::TfToken("in3"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  row.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Vector3f);
  pxr::UsdShadeShader create = shader("Create", "ND_creatematrix_vector3_matrix33");
  ASSERT_TRUE(create.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Vector3f)
                  .ConnectToSource(row.ConnectableAPI(), pxr::TfToken("out")));
  create.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Vector3f)
      .Set(pxr::GfVec3f(0, 3, 0));
  create.CreateInput(pxr::TfToken("in3"), pxr::SdfValueTypeNames->Vector3f)
      .Set(pxr::GfVec3f(5, 7, 1));
  create.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Matrix3d);
  pxr::UsdShadeShader inverse = shader("Inverse", "ND_invertmatrix_matrix33");
  ASSERT_TRUE(inverse.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Matrix3d)
                  .ConnectToSource(create.ConnectableAPI(), pxr::TfToken("out")));
  inverse.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Matrix3d);
  pxr::UsdShadeShader transform = shader("Transform", "ND_transformmatrix_vector3");
  transform.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Vector3f)
      .Set(pxr::GfVec3f(1, 0, 0));
  ASSERT_TRUE(transform.CreateInput(pxr::TfToken("mat"), pxr::SdfValueTypeNames->Matrix3d)
                  .ConnectToSource(inverse.ConnectableAPI(), pxr::TfToken("out")));
  transform.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Vector3f);
  pxr::UsdShadeShader extract = shader("Extract", "ND_extract_vector3");
  ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Vector3f)
                  .ConnectToSource(transform.ConnectableAPI(), pxr::TfToken("out")));
  extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
  extract.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader divide = shader("Divide", "ND_divide_matrix44");
  divide.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Matrix4d)
      .Set(pxr::GfMatrix4d(1.25, 0, 0, 0, 0, -2.5, 0, 0, 0, 0, 3.75, 0, 0, 0, 0, -4.5));
  divide.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Matrix4d)
      .Set(pxr::GfMatrix4d(2, 0, 0, 0, 0, -0.5, 0, 0, 0, 0, 4, 0, 0, 0, 0, -3));
  divide.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Matrix4d);
  pxr::UsdShadeShader determinant = shader("Determinant", "ND_determinant_matrix44");
  ASSERT_TRUE(determinant.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Matrix4d)
                  .ConnectToSource(divide.ConnectableAPI(), pxr::TfToken("out")));
  determinant.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(determinant.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const materialx::Node *create_node = nullptr;
  const materialx::Node *determinant_node = nullptr;
  for (const materialx::Node &node : graph.nodes) {
    if (node.nodedef == "ND_creatematrix_vector3_matrix33") {
      create_node = &node;
    }
    if (node.nodedef == "ND_determinant_matrix44") {
      determinant_node = &node;
    }
  }
  ASSERT_NE(create_node, nullptr);
  EXPECT_EQ(create_node->links.at("in1").type, materialx::Type::Vector3);
  EXPECT_FALSE(create_node->vector3_inputs.contains("in1"));
  EXPECT_EQ(create_node->vector3_inputs.at("in3"), make_float3(5, 7, 1));
  ASSERT_NE(determinant_node, nullptr);
  /* in1 * inverse(in2) = diag(0.625, 5, 0.9375, 1.5), folded into the literal. */
  ASSERT_TRUE(determinant_node->links.empty());
  const std::array<float, 16> &folded = determinant_node->matrix44_inputs.at("in");
  EXPECT_FLOAT_EQ(folded[0], 0.625f);
  EXPECT_FLOAT_EQ(folded[5], 5.0f);
  EXPECT_FLOAT_EQ(folded[10], 0.9375f);
  EXPECT_FLOAT_EQ(folded[15], 1.5f);
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_runtime_primvar_matrix44_determinant)
{
  string usda =
      "#usda 1.0\n"
      "def Scope \"Looks\" {\n"
      " def Material \"Material\" {\n"
      "  token outputs:mtlx:surface.connect = </Looks/Material/Root.outputs:surface>\n"
      "  def NodeGraph \"Root\" {\n"
      "   token outputs:surface.connect = </Looks/Material/Root/Nested.outputs:surface>\n"
      "   def NodeGraph \"Nested\" {\n"
      "    token outputs:surface.connect = </Looks/Material/Root/Nested/det_observer_convert.outputs:out>\n";
  const string nested = "</Looks/Material/Root/Nested/";
  const auto shader = [&](const string &name, const string &id, const string &body) {
    usda += "    def Shader \"" + name + "\" {\n     uniform token info:id = \"" + id + "\"\n" + body +
            "    }\n";
  };
  shader("determinant",
         "ND_determinant_matrix44",
         "     matrix4d inputs:in = ( (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1) )\n"
         "     matrix4d inputs:in.connect = " + nested + "creatematrix.outputs:out>\n"
         "     float outputs:out\n");
  const char *identity_rows[] = {"(1, 0, 0, 0)", "(0, 1, 0, 0)", "(0, 0, 1, 0)", "(0, 0, 0, 1)"};
  const char *combines[] = {"combine4", "combine4_2", "combine4_3", "combine4_4"};
  string create_body;
  for (int r = 0; r < 4; r++) {
    const string port = "in" + std::to_string(r + 1);
    create_body += "     float4 inputs:" + port + " = " + identity_rows[r] + "\n     float4 inputs:" +
                   port + ".connect = " + nested + combines[r] + ".outputs:out>\n";
  }
  shader("creatematrix", "ND_creatematrix_vector4_matrix44", create_body + "     matrix4d outputs:out\n");
  for (int r = 0; r < 4; r++) {
    string body;
    for (int c = 0; c < 4; c++) {
      const int index = r * 4 + c;
      const string leaf = index == 0 ? "geompropvalue" : "geompropvalue_" + std::to_string(index + 1);
      const string port = "in" + std::to_string(c + 1);
      body += "     float inputs:" + port + " = 0\n     float inputs:" + port + ".connect = " +
              nested + leaf + ".outputs:out>\n";
      shader(leaf,
             "ND_geompropvalue_float",
             "     float inputs:default = 0\n     uniform string inputs:geomprop = \"det_m_" +
                 std::to_string(r) + std::to_string(c) + "\"\n     float outputs:out\n");
    }
    shader(combines[r], "ND_combine4_vector4", body + "     float4 outputs:out\n");
  }
  const auto bound = [&](const char *name, const char *geomprop, const char *fallback) {
    shader(name,
           "ND_geompropvalue_float",
           string("     float inputs:default = ") + fallback +
               "\n     uniform string inputs:geomprop = \"" + geomprop +
               "\"\n     float outputs:out\n");
  };
  bound("det_observer_lower_bound", "det_observer_lower", "0.9998999");
  bound("det_observer_upper_bound", "det_observer_upper", "1.0001001");
  bound("det_observer_negative_bound", "det_observer_negative", "1.0101001");
  const auto compare = [&](const char *name, const string &value1, const string &value2) {
    shader(name,
           "ND_ifgreatereq_float",
           "     float inputs:in1 = 1\n     float inputs:in2 = 0\n     float inputs:value1.connect = " +
               nested + value1 + ".outputs:out>\n     float inputs:value2.connect = " + nested +
               value2 + ".outputs:out>\n     float outputs:out\n");
  };
  compare("det_observer_ifgreatereq", "determinant", "det_observer_lower_bound");
  compare("det_observer_ifgreatereq_2", "det_observer_upper_bound", "determinant");
  compare("det_observer_ifgreatereq_3", "determinant", "det_observer_negative_bound");
  shader("det_observer_combine3",
         "ND_combine3_color3",
         "     float inputs:in1.connect = " + nested + "det_observer_ifgreatereq.outputs:out>\n"
         "     float inputs:in2.connect = " + nested + "det_observer_ifgreatereq_2.outputs:out>\n"
         "     float inputs:in3.connect = " + nested + "det_observer_ifgreatereq_3.outputs:out>\n"
         "     color3f outputs:out\n");
  shader("det_observer_convert",
         "ND_convert_color3_surfaceshader",
         "     color3f inputs:in.connect = " + nested + "det_observer_combine3.outputs:out>\n"
         "     token outputs:out\n");
  usda += "   }\n  }\n }\n}\n";

  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  ASSERT_TRUE(stage->GetRootLayer()->ImportFromString(usda));
  const pxr::UsdShadeMaterial material(stage->GetPrimAtPath(pxr::SdfPath("/Looks/Material")));
  ASSERT_TRUE(material);
  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const materialx::Node *determinant = nullptr;
  for (const materialx::Node &node : graph.nodes) {
    if (node.nodedef == "ND_determinant_matrix44") {
      determinant = &node;
    }
  }
  ASSERT_NE(determinant, nullptr);
  /* The authored identity default beside the connection is not a literal. */
  ASSERT_EQ(determinant->links.size(), 1u);
  EXPECT_EQ(determinant->links.at("in").type, materialx::Type::Matrix44);
  EXPECT_TRUE(determinant->matrix44_inputs.empty());
  ASSERT_TRUE(materialx::validate(graph));
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
  MathNode *result = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    if (node->name == ustring(determinant->name)) {
      result = dynamic_cast<MathNode *>(node);
    }
  }
  ASSERT_NE(result, nullptr);
  /* Driven per shading point by the primvar cells, not folded. */
  EXPECT_NE(result->input("Value1")->link, nullptr);
  EXPECT_EQ(result->get_math_type(), NODE_MATH_ADD);
  EXPECT_EQ(result->get_value2(), 0.0f);
}

TEST(materialx_usdshade_reader, reads_and_lowers_runtime_primvar_matrix33_divide)
{
  string usda =
      "#usda 1.0\n"
      "def Scope \"Looks\" {\n"
      " def Material \"Material\" {\n"
      "  token outputs:mtlx:surface.connect = </Looks/Material/Root.outputs:surface>\n"
      "  def NodeGraph \"Root\" {\n"
      "   token outputs:surface.connect = </Looks/Material/Root/mask_surface.outputs:out>\n";
  const string root = "</Looks/Material/Root/";
  const auto shader = [&](const string &name, const string &id, const string &body) {
    usda += "   def Shader \"" + name + "\" {\n    uniform token info:id = \"" + id + "\"\n" + body +
            "   }\n";
  };
  shader("p_in1",
         "ND_geompropvalue_vector3",
         "    vector3f inputs:default = (0, 0, 0)\n"
         "    uniform string inputs:geomprop = \"nzx_p\"\n    vector3f outputs:out\n");
  shader("cm_in1",
         "ND_creatematrix_vector3_matrix33",
         "    vector3f inputs:in1 = (1, 0, 0)\n    vector3f inputs:in1.connect = " + root +
             "p_in1.outputs:out>\n    vector3f inputs:in2 = (-2, 1, 0.25)\n"
             "    vector3f inputs:in3 = (0, 0, 2)\n    matrix3d outputs:out\n");
  shader("under_test",
         "ND_divide_matrix33",
         "    matrix3d inputs:in1 = ( (1, 0, 0), (0, 1, 0), (0, 0, 1) )\n"
         "    matrix3d inputs:in1.connect = " + root + "cm_in1.outputs:out>\n"
         "    matrix3d inputs:in2 = ( (2, 1, 0), (0, 4, 2), (0, 0, 0.5) )\n"
         "    matrix3d outputs:out\n");
  const char *basis[] = {"(1, 0, 0)", "(0, 1, 0)", "(0, 0, 1)"};
  for (int r = 0; r < 3; r++) {
    const string obs = "obs" + std::to_string(r);
    shader(obs,
           "ND_transformmatrix_vector3",
           string("    vector3f inputs:in = ") + basis[r] +
               "\n    matrix3d inputs:mat = ( (1, 0, 0), (0, 1, 0), (0, 0, 1) )\n"
               "    matrix3d inputs:mat.connect = " + root + "under_test.outputs:out>\n"
               "    vector3f outputs:out\n");
    shader(obs + "_x",
           "ND_extract_vector3",
           "    vector3f inputs:in.connect = " + root + obs + ".outputs:out>\n"
           "    uniform int inputs:index = " + std::to_string(r) + "\n    float outputs:out\n");
  }
  shader("mask",
         "ND_combine3_color3",
         "    float inputs:in1.connect = " + root + "obs0_x.outputs:out>\n"
         "    float inputs:in2.connect = " + root + "obs1_x.outputs:out>\n"
         "    float inputs:in3.connect = " + root + "obs2_x.outputs:out>\n"
         "    color3f outputs:out\n");
  shader("mask_surface",
         "ND_convert_color3_surfaceshader",
         "    color3f inputs:in.connect = " + root + "mask.outputs:out>\n    token outputs:out\n");
  usda += "  }\n }\n}\n";

  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  ASSERT_TRUE(stage->GetRootLayer()->ImportFromString(usda));
  const pxr::UsdShadeMaterial material(stage->GetPrimAtPath(pxr::SdfPath("/Looks/Material")));
  ASSERT_TRUE(material);
  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const materialx::Node *divide = nullptr;
  for (const materialx::Node &node : graph.nodes) {
    if (node.nodedef == "ND_divide_matrix33") {
      divide = &node;
    }
  }
  ASSERT_NE(divide, nullptr);
  /* The runtime in1 link is kept (the authored default is not a literal);
   * in2 stays the literal. */
  ASSERT_EQ(divide->links.size(), 1u);
  EXPECT_EQ(divide->links.at("in1").type, materialx::Type::Matrix33);
  ASSERT_EQ(divide->matrix33_inputs.size(), 1u);
  const std::array<float, 9> in2 = {2, 1, 0, 0, 4, 2, 0, 0, 0.5f};
  EXPECT_EQ(divide->matrix33_inputs.at("in2"), in2);
  ASSERT_TRUE(materialx::validate(graph));
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
  int observers = 0;
  for (ShaderNode *node : lowered.nodes) {
    const string name = node->name.string();
    if (name.size() >= 4 && name.compare(name.size() - 4, 3, "obs") == 0) {
      CombineXYZNode *observer = dynamic_cast<CombineXYZNode *>(node);
      ASSERT_NE(observer, nullptr) << name;
      /* Result row 0 = primvar row * inverse(in2) is driven per shading
       * point; rows 1-2 depend only on literals and fold to constants. */
      const bool linked = observer->input("X")->link || observer->input("Y")->link ||
                          observer->input("Z")->link;
      EXPECT_EQ(linked, name.back() == '0') << name;
      /* Measured expectations for the folded rows (in1 rows times
       * inverse(in2) = ((0.5, -0.125, 0.5), (0, 0.25, -1), (0, 0, 2))). */
      if (name.back() == '1') {
        EXPECT_NEAR(observer->get_x(), -1.0f, 2e-6f);
        EXPECT_NEAR(observer->get_y(), 0.5f, 2e-6f);
        EXPECT_NEAR(observer->get_z(), -1.5f, 2e-6f);
      }
      else if (name.back() == '2') {
        EXPECT_NEAR(observer->get_x(), 0.0f, 2e-6f);
        EXPECT_NEAR(observer->get_y(), 0.0f, 2e-6f);
        EXPECT_NEAR(observer->get_z(), 4.0f, 2e-6f);
      }
      observers++;
    }
  }
  EXPECT_EQ(observers, 3);
}

TEST(materialx_usdshade_reader, reads_and_lowers_connected_in_transformmatrix_vector3m4)
{
  string usda =
      "#usda 1.0\n"
      "def Scope \"Looks\" {\n"
      " def Material \"Material\" {\n"
      "  token outputs:mtlx:surface.connect = </Looks/Material/Root.outputs:surface>\n"
      "  def NodeGraph \"Root\" {\n"
      "   token outputs:surface.connect = </Looks/Material/Root/surface.outputs:out>\n";
  const string root = "</Looks/Material/Root/";
  const auto shader = [&](const string &name, const string &id, const string &body) {
    usda += "   def Shader \"" + name + "\" {\n    uniform token info:id = \"" + id + "\"\n" + body +
            "   }\n";
  };
  shader("constant_in",
         "ND_constant_vector3",
         "    vector3f inputs:value = (0.25, -3, 2)\n    vector3f outputs:out\n");
  shader("constant_mat",
         "ND_constant_matrix44",
         "    matrix4d inputs:value = ( (2, 0, 0, 0), (0, 3, 0, 0), (0, 0, 4, 0), (7, -8, 9, 1) )\n"
         "    matrix4d outputs:out\n");
  shader("under_test",
         "ND_transformmatrix_vector3M4",
         "    vector3f inputs:in.connect = " + root + "constant_in.outputs:out>\n"
         "    matrix4d inputs:mat.connect = " + root + "constant_mat.outputs:out>\n"
         "    vector3f outputs:out\n");
  shader("extract",
         "ND_extract_vector3",
         "    vector3f inputs:in.connect = " + root + "under_test.outputs:out>\n"
         "    uniform int inputs:index = 0\n    float outputs:out\n");
  shader("surface",
         "ND_convert_float_surfaceshader",
         "    float inputs:in.connect = " + root + "extract.outputs:out>\n    token outputs:out\n");
  usda += "  }\n }\n}\n";

  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  ASSERT_TRUE(stage->GetRootLayer()->ImportFromString(usda));
  const pxr::UsdShadeMaterial material(stage->GetPrimAtPath(pxr::SdfPath("/Looks/Material")));
  ASSERT_TRUE(material);
  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const materialx::Node *transform = nullptr;
  for (const materialx::Node &node : graph.nodes) {
    if (node.nodedef == "ND_transformmatrix_vector3M4") {
      transform = &node;
    }
  }
  ASSERT_NE(transform, nullptr);
  ASSERT_TRUE(transform->links.contains("in"));
  EXPECT_EQ(transform->links.at("in").type, materialx::Type::Vector3);
  EXPECT_FALSE(transform->vector3_inputs.contains("in"));
  ASSERT_TRUE(materialx::validate(graph));
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
  CombineXYZNode *result = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    if (node->name == ustring(transform->name)) {
      result = dynamic_cast<CombineXYZNode *>(node);
    }
  }
  ASSERT_NE(result, nullptr);
  /* x = 0.25 * 2 + 7 = 7.5, driven through the connected 'in'. */
  EXPECT_NE(result->input("X")->link, nullptr);
}

TEST(materialx_usdshade_reader, reads_and_lowers_runtime_primvar_mat_transformmatrix_vector3m4)
{
  string usda =
      "#usda 1.0\n"
      "def Scope \"Looks\" {\n"
      " def Material \"Material\" {\n"
      "  token outputs:mtlx:surface.connect = </Looks/Material/Root.outputs:surface>\n"
      "  def NodeGraph \"Root\" {\n"
      "   token outputs:surface.connect = </Looks/Material/Root/Nested.outputs:surface>\n"
      "   def NodeGraph \"Nested\" {\n"
      "    token outputs:surface.connect = "
      "</Looks/Material/Root/Nested/NG_NODE_UNDER_TEST___mask_surface.outputs:out>\n";
  const string nested = "</Looks/Material/Root/Nested/NG_NODE_UNDER_TEST_";
  const auto shader = [&](const string &name, const string &id, const string &body) {
    usda += "    def Shader \"NG_NODE_UNDER_TEST_" + name + "\" {\n     uniform token info:id = \"" +
            id + "\"\n" + body + "    }\n";
  };
  shader("_under_test",
         "ND_transformmatrix_vector3M4",
         "     vector3f inputs:in.connect = " + nested + "__varying_in.outputs:out>\n"
         "     matrix4d inputs:mat.connect = " + nested + "__varying_mat.outputs:out>\n"
         "     vector3f outputs:out\n");
  shader("__extract_component",
         "ND_extract_vector3",
         "     vector3f inputs:in.connect = " + nested + "_under_test.outputs:out>\n"
         "     uniform int inputs:index = 0\n     float outputs:out\n");
  shader("__varying_in",
         "ND_geompropvalue_vector3",
         "     vector3f inputs:default = (0, 0, 0)\n"
         "     uniform string inputs:geomprop = \"math_varying_in\"\n     vector3f outputs:out\n");
  const auto primvar_float = [&](const string &name, const string &geomprop) {
    shader(name,
           "ND_geompropvalue_float",
           "     float inputs:default = 0\n     uniform string inputs:geomprop = \"" + geomprop +
               "\"\n     float outputs:out\n");
  };
  primvar_float("__varying_bound_lower", "math_varying_bound_lower");
  primvar_float("__varying_bound_upper", "math_varying_bound_upper");
  primvar_float("__varying_bound_negative", "math_varying_bound_negative");
  const auto compare = [&](const string &name, const string &value1, const string &value2) {
    shader(name,
           "ND_ifgreatereq_float",
           "     float inputs:in1 = 1\n     float inputs:in2 = 0\n     float inputs:value1.connect = " +
               nested + value1 + ".outputs:out>\n     float inputs:value2.connect = " + nested +
               value2 + ".outputs:out>\n     float outputs:out\n");
  };
  compare("__mask_lower", "__extract_component", "__varying_bound_lower");
  compare("__mask_upper", "__varying_bound_upper", "__extract_component");
  compare("__mask_negative", "__extract_component", "__varying_bound_negative");
  shader("__mask_rgb",
         "ND_combine3_color3",
         "     float inputs:in1.connect = " + nested + "__mask_lower.outputs:out>\n"
         "     float inputs:in2.connect = " + nested + "__mask_upper.outputs:out>\n"
         "     float inputs:in3.connect = " + nested + "__mask_negative.outputs:out>\n"
         "     color3f outputs:out\n");
  shader("__mask_surface",
         "ND_convert_color3_surfaceshader",
         "     color3f inputs:in.connect = " + nested + "__mask_rgb.outputs:out>\n"
         "     token outputs:out\n");
  string create_body;
  for (int r = 0; r < 4; r++) {
    create_body += "     float4 inputs:in" + std::to_string(r + 1) + ".connect = " + nested +
                   "__matrix_row" + std::to_string(r) + ".outputs:out>\n";
  }
  shader("__varying_mat", "ND_creatematrix_vector4_matrix44", create_body + "     matrix4d outputs:out\n");
  for (int r = 0; r < 4; r++) {
    string body;
    for (int c = 0; c < 4; c++) {
      const string cell = std::to_string(r) + std::to_string(c);
      body += "     float inputs:in" + std::to_string(c + 1) + ".connect = " + nested +
              "__matrix_cell" + cell + ".outputs:out>\n";
      primvar_float("__matrix_cell" + cell, "math_varying_mat_" + cell);
    }
    shader("__matrix_row" + std::to_string(r), "ND_combine4_vector4", body + "     float4 outputs:out\n");
  }
  usda += "   }\n  }\n }\n}\n";

  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  ASSERT_TRUE(stage->GetRootLayer()->ImportFromString(usda));
  const pxr::UsdShadeMaterial material(stage->GetPrimAtPath(pxr::SdfPath("/Looks/Material")));
  ASSERT_TRUE(material);
  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const materialx::Node *transform = nullptr;
  for (const materialx::Node &node : graph.nodes) {
    if (node.nodedef == "ND_transformmatrix_vector3M4") {
      transform = &node;
    }
  }
  ASSERT_NE(transform, nullptr);
  ASSERT_EQ(transform->links.size(), 2u);
  EXPECT_EQ(transform->links.at("in").type, materialx::Type::Vector3);
  EXPECT_EQ(transform->links.at("mat").type, materialx::Type::Matrix44);
  EXPECT_TRUE(transform->vector3_inputs.empty());
  EXPECT_TRUE(transform->matrix44_inputs.empty());
  ASSERT_TRUE(materialx::validate(graph));
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
  CombineXYZNode *result = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    if (node->name == ustring(transform->name)) {
      result = dynamic_cast<CombineXYZNode *>(node);
    }
  }
  ASSERT_NE(result, nullptr);
  /* Every component driven per shading point by the primvar cells. */
  EXPECT_NE(result->input("X")->link, nullptr);
  EXPECT_NE(result->input("Y")->link, nullptr);
  EXPECT_NE(result->input("Z")->link, nullptr);
}

TEST(materialx_usdshade_reader, divide_matrix44_runtime_in1_becomes_multiply_by_inverse)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/DivideRuntime"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };
  pxr::UsdShadeShader row = shader("Row");
  row.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_position_vector3")));
  row.CreateInput(pxr::TfToken("space"), pxr::SdfValueTypeNames->String).Set(string("world"));
  row.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader create = shader("Create");
  create.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_creatematrix_vector3_matrix44")));
  ASSERT_TRUE(create.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(row.ConnectableAPI(), pxr::TfToken("out")));
  create.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(-1.0f, 0.0f, 0.0f));
  create.CreateInput(pxr::TfToken("in3"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.0f, 0.0f, 2.0f));
  create.CreateInput(pxr::TfToken("in4"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.5f, 0.0f, 0.0f));
  create.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Matrix4d);
  pxr::UsdShadeShader divide = shader("Divide");
  divide.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_divide_matrix44")));
  ASSERT_TRUE(divide.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Matrix4d)
                  .ConnectToSource(create.ConnectableAPI(), pxr::TfToken("out")));
  pxr::GfMatrix4d divisor(1.0);
  divisor[0][0] = 2.0;
  divisor[1][1] = 0.5;
  divisor[2][2] = 4.0;
  divisor[3][1] = 1.0;
  divide.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Matrix4d).Set(divisor);
  divide.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Matrix4d);
  pxr::UsdShadeShader transform = shader("Transform");
  transform.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_transformmatrix_vector4")));
  transform.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(1.0f, 0.5f, 0.25f, 1.0f));
  ASSERT_TRUE(transform.CreateInput(pxr::TfToken("mat"), pxr::SdfValueTypeNames->Matrix4d)
                  .ConnectToSource(divide.ConnectableAPI(), pxr::TfToken("out")));
  transform.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
  pxr::UsdShadeShader extract = shader("Extract");
  extract.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_vector4")));
  ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(transform.ConnectableAPI(), pxr::TfToken("out")));
  extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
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
  const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(),
                                  [](const materialx::Node &node) { return node.name == "Divide"; });
  ASSERT_NE(found, graph.nodes.end());
  EXPECT_EQ(found->nodedef, "ND_multiply_matrix44");
  EXPECT_FLOAT_EQ(found->matrix44_inputs.at("in2")[0], 0.5f);
  EXPECT_FLOAT_EQ(found->matrix44_inputs.at("in2")[5], 2.0f);
  EXPECT_FLOAT_EQ(found->matrix44_inputs.at("in2")[10], 0.25f);
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
}

TEST(materialx_usdshade_reader, divide_matrix44_runtime_in1_constant_node_in2)
{
  for (const bool projective : {false, true}) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/DivideRuntimeConstant"));
    const auto shader = [&](const char *name) {
      return pxr::UsdShadeShader::Define(stage,
                                         material.GetPath().AppendChild(pxr::TfToken(name)));
    };
    pxr::UsdShadeShader row = shader("Row");
    row.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_position_vector3")));
    row.CreateInput(pxr::TfToken("space"), pxr::SdfValueTypeNames->String).Set(string("world"));
    row.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
    pxr::UsdShadeShader create = shader("Create");
    create.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_creatematrix_vector3_matrix44")));
    ASSERT_TRUE(create.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float3)
                    .ConnectToSource(row.ConnectableAPI(), pxr::TfToken("out")));
    create.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float3)
        .Set(pxr::GfVec3f(0.0f, 0.5f, 0.0f));
    create.CreateInput(pxr::TfToken("in3"), pxr::SdfValueTypeNames->Float3)
        .Set(pxr::GfVec3f(0.25f, 0.0f, 4.0f));
    create.CreateInput(pxr::TfToken("in4"), pxr::SdfValueTypeNames->Float3)
        .Set(pxr::GfVec3f(1.0f, -2.0f, 0.5f));
    create.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Matrix4d);
    pxr::GfMatrix4d divisor(1.0);
    divisor[0][0] = 2.0;
    divisor[1][1] = 0.5;
    divisor[2][2] = 4.0;
    divisor[3][1] = 1.0;
    if (projective) {
      divisor[0][3] = 0.25;
    }
    pxr::UsdShadeShader constant = shader("Divisor");
    constant.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_matrix44")));
    constant.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Matrix4d).Set(divisor);
    constant.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Matrix4d);
    pxr::UsdShadeShader divide = shader("Divide");
    divide.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_divide_matrix44")));
    ASSERT_TRUE(divide.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Matrix4d)
                    .ConnectToSource(create.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(divide.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Matrix4d)
                    .ConnectToSource(constant.ConnectableAPI(), pxr::TfToken("out")));
    divide.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Matrix4d);
    pxr::UsdShadeShader transform = shader("Transform");
    transform.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_transformmatrix_vector4")));
    transform.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
        .Set(pxr::GfVec4f(1.0f, 0.5f, 0.25f, 1.0f));
    ASSERT_TRUE(transform.CreateInput(pxr::TfToken("mat"), pxr::SdfValueTypeNames->Matrix4d)
                    .ConnectToSource(divide.ConnectableAPI(), pxr::TfToken("out")));
    transform.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
    pxr::UsdShadeShader extract = shader("Extract");
    extract.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_vector4")));
    ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                    .ConnectToSource(transform.ConnectableAPI(), pxr::TfToken("out")));
    extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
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
    const bool read = materialx::read_usdshade_graph(material, &graph, &error);
    if (projective) {
      EXPECT_FALSE(read);
      EXPECT_NE(error.find("not affine"), string::npos) << error;
      continue;
    }
    ASSERT_TRUE(read) << error;
    const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(),
                                    [](const materialx::Node &node) { return node.name == "Divide"; });
    ASSERT_NE(found, graph.nodes.end());
    EXPECT_EQ(found->nodedef, "ND_multiply_matrix44");
    EXPECT_FALSE(found->links.contains("in2"));
    EXPECT_FLOAT_EQ(found->matrix44_inputs.at("in2")[0], 0.5f);
    EXPECT_FLOAT_EQ(found->matrix44_inputs.at("in2")[5], 2.0f);
    EXPECT_FLOAT_EQ(found->matrix44_inputs.at("in2")[10], 0.25f);
    EXPECT_FLOAT_EQ(found->matrix44_inputs.at("in2")[13], -2.0f);
    for (const materialx::Node &node : graph.nodes) {
      EXPECT_NE(node.nodedef, "ND_constant_matrix44");
    }
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
  }
}

/* The Matrix33 and Matrix44 reader chains gained their first registry hooks
 * with this family, so every registered NodeDef now dispatches there; the
 * chains never carried branches for the other families and failed closed at
 * their trailing unsupported-node tails. Every family dispatcher's
 * Matrix33/Matrix44 mismatch arms must reproduce exactly those tails, and a
 * matrix id requested from another typed chain must keep that chain's tail.
 * These chains are reachable for such producers only through
 * type-inconsistent USD (an authored Matrix3d/Matrix4d output on a non-matrix
 * prim, or a Float output on a matrix prim). */
TEST(materialx_usdshade_reader, matrix_chain_requests_dispatch_registered_ids_fail_closed)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const auto shader = [&](const char *name, const char *id,
                          const pxr::SdfValueTypeName &out_type) {
    pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/MatrixGate").AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), out_type);
    return node;
  };
  const pxr::UsdShadeShader ramp33 = shader(
      "RampM33", "ND_ramplr_float", pxr::SdfValueTypeNames->Matrix3d);
  const pxr::UsdShadeShader ramp44 = shader(
      "RampM44", "ND_ramplr_float", pxr::SdfValueTypeNames->Matrix4d);
  const pxr::UsdShadeShader add33 = shader(
      "AddM33Float", "ND_add_matrix33", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader consumer = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/MatrixGate/Consumer"));
  pxr::UsdShadeInput mat33 = consumer.CreateInput(pxr::TfToken("mat33"),
                                                  pxr::SdfValueTypeNames->Matrix3d);
  ASSERT_TRUE(mat33.ConnectToSource(ramp33.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeInput mat44 = consumer.CreateInput(pxr::TfToken("mat44"),
                                                  pxr::SdfValueTypeNames->Matrix4d);
  ASSERT_TRUE(mat44.ConnectToSource(ramp44.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeInput scalar = consumer.CreateInput(pxr::TfToken("scalar"),
                                                   pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(scalar.ConnectToSource(add33.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  materialx::Link link;
  std::unordered_set<string> active;
  std::unordered_map<string, string> emitted;
  string error;
  EXPECT_FALSE(
      materialx::core_read_matrix33_output(mat33, &graph, &link, &active, &emitted, 0, &error));
  EXPECT_EQ(error,
            "MaterialX Matrix33 node 'ND_ramplr_float' is not a supported native Matrix33 "
            "lowerer (only ND_constant_matrix33, literal matrix conditionals, and literal matrix "
            "arithmetic are implemented)");
  EXPECT_TRUE(graph.nodes.empty());
  error.clear();
  active.clear();
  emitted.clear();
  EXPECT_FALSE(
      materialx::core_read_matrix44_output(mat44, &graph, &link, &active, &emitted, 0, &error));
  EXPECT_EQ(error,
            "MaterialX Matrix44 node 'ND_ramplr_float' is not a supported native Matrix44 "
            "lowerer (only ND_constant_matrix44, literal matrix conditionals, and literal matrix "
            "arithmetic are implemented)");
  EXPECT_TRUE(graph.nodes.empty());
  error.clear();
  active.clear();
  emitted.clear();
  std::unordered_map<string, string> emitted_color4;
  EXPECT_FALSE(materialx::core_read_float_output(
      scalar, &graph, &link, &active, &emitted, &emitted_color4, 0, &error));
  EXPECT_EQ(error,
            "MaterialX float input requires a supported float node, got ND_add_matrix33");
  EXPECT_TRUE(graph.nodes.empty());
}

CCL_NAMESPACE_END
