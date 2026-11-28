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

/* Shared reader-test scaffolding copied or moved file-locally from
 * materialx_usdshade_reader_test.cpp: the one-pixel image fixture and the
 * emission fold graph are copies (their originals keep their remaining
 * consumers); the CombineVF and Place2d fixtures moved with their only
 * tests. */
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

class CombineVFConsumerGraph : public ShaderGraph {
 public:
  void fold_constants()
  {
    constant_fold(nullptr);
  }
};

struct CombineVFConsumerFixture {
  pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Material"));
  pxr::UsdShadeShader combine;
  bool authored = true;

  pxr::UsdShadeShader shader(const char *name,
                            const char *id,
                            const pxr::SdfValueTypeName &output_type)
  {
    auto result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    authored &= bool(result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id))));
    result.CreateOutput(pxr::TfToken("out"), output_type);
    return result;
  }

  CombineVFConsumerFixture(const pxr::SdfValueTypeName &role,
                           const bool linked,
                           const bool observe_w)
  {
    const pxr::GfVec3f xyz(10.125f, 11.125f, 12.125f);
    combine = shader("Combine", "ND_combine2_vector4VF", pxr::SdfValueTypeNames->Float4);
    auto in1 = combine.CreateInput(pxr::TfToken("in1"), role);
    auto in2 = combine.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float);
    if (linked) {
      auto source = shader("SourceXYZ", "ND_constant_vector3", role);
      authored &= source.CreateInput(pxr::TfToken("value"), role).Set(xyz);
      authored &= in1.ConnectToSource(source.GetOutput(pxr::TfToken("out")));
      auto scalar = shader("SourceW", "ND_constant_float", pxr::SdfValueTypeNames->Float);
      authored &= scalar.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float)
                      .Set(-2.5f);
      authored &= in2.ConnectToSource(scalar.GetOutput(pxr::TfToken("out")));
    }
    else {
      authored &= in1.Set(xyz);
      authored &= in2.Set(-2.5f);
    }
    auto observed = shader("Observed",
                           observe_w ? "ND_convert_float_color3" : "ND_convert_vector4_color3",
                           pxr::SdfValueTypeNames->Color3f);
    if (observe_w) {
      auto extract = shader("ExtractW", "ND_extract_vector4", pxr::SdfValueTypeNames->Float);
      authored &= extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
      authored &= extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                      .ConnectToSource(combine.GetOutput(pxr::TfToken("out")));
      authored &= observed.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                      .ConnectToSource(extract.GetOutput(pxr::TfToken("out")));
    }
    else {
      authored &= observed.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                      .ConnectToSource(combine.GetOutput(pxr::TfToken("out")));
    }
    auto surface = shader("Surface", "ND_surface_unlit", pxr::SdfValueTypeNames->Token);
    authored &= surface.CreateInput(pxr::TfToken("emission"), pxr::SdfValueTypeNames->Float)
                    .Set(1.0f);
    authored &= surface.CreateInput(pxr::TfToken("opacity"), pxr::SdfValueTypeNames->Float)
                    .Set(1.0f);
    authored &= surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f)
                    .ConnectToSource(observed.GetOutput(pxr::TfToken("out")));
    authored &= material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                    .ConnectToSource(surface.GetOutput(pxr::TfToken("out")));
  }
};
}  // namespace

/* MaterialX ND_place2d_vector2 with its spec-typed integer operationorder,
 * SDK defaults for unauthored inputs, and linked
 * texcoord/pivot/scale/offset/rotate/operationorder controls. */
namespace {
struct Place2dFixture {
  pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  pxr::UsdShadeMaterial material;
  pxr::UsdShadeShader place;
  Place2dFixture()
  {
    material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/Place2d"));
    place = shader("Place", "ND_place2d_vector2", pxr::SdfValueTypeNames->Float2);
    pxr::UsdShadeShader surface = shader(
        "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
    surface.CreateInput(pxr::TfToken("unused_place"), pxr::SdfValueTypeNames->Float2)
        .ConnectToSource(place.ConnectableAPI(), pxr::TfToken("out"));
    material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
        .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out"));
  }
  pxr::UsdShadeShader shader(const char *name, const char *id, const pxr::SdfValueTypeName &type)
  {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  }
  bool read(materialx::Graph *graph, string *error)
  {
    vector<materialx::Link> outputs;
    const vector<materialx::SelectedOutput> selected = {
        {place.GetPath().GetString(), "ND_place2d_vector2", "out", materialx::Type::Vector2}};
    return materialx::resolve_manifest_outputs(material, "mtlx", selected, graph, &outputs, error);
  }
};
}  // namespace

TEST(materialx_usdshade_reader, reads_separate2_vector2_literal_operand)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/SeparateVector2"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader separate = shader("Separate");
  separate.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_separate2_vector2")));
  separate.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(10.125f, 11.125f));
  separate.CreateOutput(pxr::TfToken("outx"), pxr::SdfValueTypeNames->Float);
  separate.CreateOutput(pxr::TfToken("outy"), pxr::SdfValueTypeNames->Float);

  pxr::UsdShadeShader combine = shader("Combine");
  combine.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_combine2_vector2")));
  ASSERT_TRUE(combine.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(separate.ConnectableAPI(), pxr::TfToken("outx")));
  ASSERT_TRUE(combine.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(separate.ConnectableAPI(), pxr::TfToken("outy")));
  combine.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);

  pxr::UsdShadeShader surface = shader("Surface");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector2_surfaceshader")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(combine.ConnectableAPI(), pxr::TfToken("out")));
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
  EXPECT_EQ(read_separate->vector2_inputs.at("in"), make_float2(10.125f, 11.125f));
  EXPECT_TRUE(read_separate->links.empty());

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_separate3_vector3_literal_operand)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/SeparateVector3Literal"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader separate = shader("Separate");
  separate.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_separate3_vector3")));
  separate.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(10.125f, 11.125f, 12.125f));
  for (const char *name : {"outx", "outy", "outz"}) {
    separate.CreateOutput(pxr::TfToken(name), pxr::SdfValueTypeNames->Float);
  }

  pxr::UsdShadeShader combine = shader("Combine");
  combine.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_combine3_vector3")));
  ASSERT_TRUE(combine.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(separate.ConnectableAPI(), pxr::TfToken("outx")));
  ASSERT_TRUE(combine.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(separate.ConnectableAPI(), pxr::TfToken("outy")));
  ASSERT_TRUE(combine.CreateInput(pxr::TfToken("in3"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(separate.ConnectableAPI(), pxr::TfToken("outz")));
  combine.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);

  pxr::UsdShadeShader surface = shader("Surface");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector3_surfaceshader")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(combine.ConnectableAPI(), pxr::TfToken("out")));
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
  EXPECT_EQ(read_separate->vector3_inputs.at("in"), make_float3(10.125f, 11.125f, 12.125f));
  EXPECT_TRUE(read_separate->links.empty());

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_separate3_color3_literal_operand)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/SeparateColor3"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader separate = shader("Separate");
  separate.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_separate3_color3")));
  separate.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.125f, 0.25f, 0.5f));
  for (const char *name : {"outr", "outg", "outb"}) {
    separate.CreateOutput(pxr::TfToken(name), pxr::SdfValueTypeNames->Float);
  }

  pxr::UsdShadeShader combine = shader("Combine");
  combine.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_combine3_color3")));
  ASSERT_TRUE(combine.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(separate.ConnectableAPI(), pxr::TfToken("outr")));
  ASSERT_TRUE(combine.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(separate.ConnectableAPI(), pxr::TfToken("outg")));
  ASSERT_TRUE(combine.CreateInput(pxr::TfToken("in3"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(separate.ConnectableAPI(), pxr::TfToken("outb")));
  combine.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  pxr::UsdShadeShader surface = shader("Surface");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_color3_surfaceshader")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(combine.ConnectableAPI(), pxr::TfToken("out")));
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
  EXPECT_EQ(read_separate->color3_inputs.at("in"), make_float3(0.125f, 0.25f, 0.5f));
  EXPECT_TRUE(read_separate->links.empty());

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_vector4_combine_and_separate_channels)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Vector4Channels"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader surface = shader("OpenPBR");
  pxr::UsdShadeShader vector2_a = shader("Vector2A");
  pxr::UsdShadeShader vector2_b = shader("Vector2B");
  pxr::UsdShadeShader vector3 = shader("Vector3");
  pxr::UsdShadeShader scalar = shader("Scalar");
  pxr::UsdShadeShader combine_vf = shader("CombineVF");
  pxr::UsdShadeShader combine_vv = shader("CombineVV");
  pxr::UsdShadeShader combine4 = shader("Combine4");
  pxr::UsdShadeShader separate_vf = shader("SeparateVF");
  pxr::UsdShadeShader separate_vv = shader("SeparateVV");
  pxr::UsdShadeShader separate4 = shader("Separate4");

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  vector2_a.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector2")));
  vector2_a.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.1f, 0.2f));
  vector2_a.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  vector2_b.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector2")));
  vector2_b.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.3f, 0.4f));
  vector2_b.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  vector3.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector3")));
  vector3.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.5f, 0.6f, 0.7f));
  vector3.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  scalar.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  scalar.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.8f);
  scalar.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);

  combine_vf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_combine2_vector4VF")));
  ASSERT_TRUE(combine_vf.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(vector3.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(combine_vf.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(scalar.ConnectableAPI(), pxr::TfToken("out")));
  combine_vf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
  combine_vv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_combine2_vector4VV")));
  ASSERT_TRUE(combine_vv.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(vector2_a.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(combine_vv.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(vector2_b.ConnectableAPI(), pxr::TfToken("out")));
  combine_vv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
  combine4.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_combine4_vector4")));
  combine4.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).Set(0.9f);
  ASSERT_TRUE(combine4.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(scalar.ConnectableAPI(), pxr::TfToken("out")));
  combine4.CreateInput(pxr::TfToken("in3"), pxr::SdfValueTypeNames->Float).Set(1.1f);
  combine4.CreateInput(pxr::TfToken("in4"), pxr::SdfValueTypeNames->Float).Set(1.2f);
  combine4.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
  separate_vf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_separate4_vector4")));
  ASSERT_TRUE(separate_vf.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(combine_vf.ConnectableAPI(), pxr::TfToken("out")));
  separate_vf.CreateOutput(pxr::TfToken("outx"), pxr::SdfValueTypeNames->Float);
  separate_vf.CreateOutput(pxr::TfToken("outy"), pxr::SdfValueTypeNames->Float);
  separate_vf.CreateOutput(pxr::TfToken("outz"), pxr::SdfValueTypeNames->Float);
  separate_vf.CreateOutput(pxr::TfToken("outw"), pxr::SdfValueTypeNames->Float);
  separate_vv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_separate4_vector4")));
  ASSERT_TRUE(separate_vv.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(combine_vv.ConnectableAPI(), pxr::TfToken("out")));
  separate_vv.CreateOutput(pxr::TfToken("outx"), pxr::SdfValueTypeNames->Float);
  separate_vv.CreateOutput(pxr::TfToken("outy"), pxr::SdfValueTypeNames->Float);
  separate_vv.CreateOutput(pxr::TfToken("outz"), pxr::SdfValueTypeNames->Float);
  separate_vv.CreateOutput(pxr::TfToken("outw"), pxr::SdfValueTypeNames->Float);
  separate4.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_separate4_vector4")));
  ASSERT_TRUE(separate4.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(combine4.ConnectableAPI(), pxr::TfToken("out")));
  separate4.CreateOutput(pxr::TfToken("outx"), pxr::SdfValueTypeNames->Float);
  separate4.CreateOutput(pxr::TfToken("outy"), pxr::SdfValueTypeNames->Float);
  separate4.CreateOutput(pxr::TfToken("outz"), pxr::SdfValueTypeNames->Float);
  separate4.CreateOutput(pxr::TfToken("outw"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_metalness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(separate_vf.ConnectableAPI(), pxr::TfToken("outw")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(separate_vv.ConnectableAPI(), pxr::TfToken("outw")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_ior"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(separate4.ConnectableAPI(), pxr::TfToken("outw")));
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
  ASSERT_NE(find_node("CombineVF"), nullptr);
  ASSERT_NE(find_node("CombineVV"), nullptr);
  ASSERT_NE(find_node("Combine4"), nullptr);
  ASSERT_NE(find_node("SeparateVF"), nullptr);
  ASSERT_NE(find_node("SeparateVV"), nullptr);
  ASSERT_NE(find_node("Separate4"), nullptr);
  EXPECT_EQ(find_node("CombineVF")->nodedef, "ND_combine2_vector4VF");
  EXPECT_EQ(find_node("CombineVV")->nodedef, "ND_combine2_vector4VV");
  EXPECT_EQ(find_node("Combine4")->nodedef, "ND_combine4_vector4");
  EXPECT_EQ(find_node("SeparateVF")->nodedef, "ND_separate4_vector4");
  EXPECT_EQ(find_node("SeparateVV")->nodedef, "ND_separate4_vector4");
  EXPECT_EQ(find_node("Separate4")->nodedef, "ND_separate4_vector4");
  EXPECT_EQ(find_node("SeparateVF")->links.at("in").type, materialx::Type::Vector4);
  EXPECT_EQ(find_node("SeparateVV")->links.at("in").type, materialx::Type::Vector4);
  EXPECT_EQ(find_node("Separate4")->links.at("in").type, materialx::Type::Vector4);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(principled, nullptr);
  ASSERT_NE(principled->input("Roughness")->link, nullptr);
  EXPECT_EQ(principled->input("Roughness")->link->parent->name, "CombineVV.W");
}

TEST(materialx_usdshade_reader, combine_vector4vf_wrong_vector3_roles_reject_transactionally)
{
  for (const auto &role : {pxr::SdfValueTypeNames->Color3f,
                           pxr::SdfValueTypeNames->Normal3f,
                           pxr::SdfValueTypeNames->Point3f}) {
    for (const bool linked : {false, true}) {
      SCOPED_TRACE(role.GetAsToken().GetString());
      SCOPED_TRACE(linked ? "linked" : "literal");
      CombineVFConsumerFixture fixture(role, linked, false);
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
      EXPECT_NE(error.find("ND_combine2_vector4VF requires vector3 input 'in1'"), string::npos);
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
  }
}

TEST(materialx_usdshade_reader, reads_and_lowers_geomprop_place2d_image_extract_chain)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/CoordinateImage"));
  const auto shader = [&](const char *name, const char *id) {
    return pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/CoordinateImage").AppendChild(pxr::TfToken(name)));
  };
  pxr::UsdShadeShader surface = shader("OpenPBR", "ND_open_pbr_surface_surfaceshader");
  pxr::UsdShadeShader geomprop = shader("WorldNormal", "ND_geompropvalue_vector3");
  pxr::UsdShadeShader convert = shader("ToVector2", "ND_convert_vector3_vector2");
  pxr::UsdShadeShader place = shader("Place", "ND_place2d_vector2");
  pxr::UsdShadeShader image = shader("Image", "ND_image_color3");
  pxr::UsdShadeShader extract = shader("Roughness", "ND_extract_color3");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  geomprop.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_vector3")));
  geomprop.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set("Nworld");
  geomprop.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Vector3f)
      .Set(pxr::GfVec3f(0.25f, 0.5f, 0.75f));
  geomprop.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector3_vector2")));
  convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(geomprop.ConnectableAPI(), pxr::TfToken("out")));
  place.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_place2d_vector2")));
  place.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  place.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(0.5f));
  place.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(2.0f));
  place.CreateInput(pxr::TfToken("rotate"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  place.CreateInput(pxr::TfToken("offset"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(0.25f));
  place.CreateInput(pxr::TfToken("operationorder"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  ASSERT_TRUE(place.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  image.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_image_color3")));
  image.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
      .Set(pxr::SdfAssetPath(image_asset.path()));
  image.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(image.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(place.ConnectableAPI(), pxr::TfToken("out")));
  extract.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_color3")));
  extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(1);
  extract.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(image.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_EQ(source.nodes.size(), 6);
  EXPECT_EQ(source.nodes[0].nodedef, "ND_geompropvalue_vector3");
  EXPECT_EQ(source.nodes[0].fallback_vector3_inputs.at("out"),
            make_float3(0.25f, 0.5f, 0.75f));
  EXPECT_EQ(source.nodes[1].nodedef, "ND_convert_vector3_vector2");
  EXPECT_EQ(source.nodes[2].nodedef, "ND_place2d_vector2");
  EXPECT_EQ(source.nodes[3].nodedef, "ND_image_color3");
  EXPECT_EQ(source.nodes[4].nodedef, "ND_extract_color3");
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  bool has_open_pbr = false;
  for (ShaderNode *node : lowered.nodes) {
    has_open_pbr |= node->name == "OpenPBR";
  }
  EXPECT_TRUE(has_open_pbr);

  pxr::UsdShadeShader wrong_type = shader("WrongDefault", "ND_geompropvalue_vector3");
  wrong_type.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_vector3")));
  wrong_type.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set("Nworld");
  wrong_type.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.25f, 0.5f, 0.75f));
  wrong_type.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  ASSERT_TRUE(convert.GetInput(pxr::TfToken("in"))
                  .ConnectToSource(wrong_type.ConnectableAPI(), pxr::TfToken("out")));
  materialx::Graph rejected;
  rejected.nodes.push_back({"sentinel", "unsupported"});
  error.clear();
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &rejected, &error));
  EXPECT_NE(error.find("finite vector3 fallback 'default'"), string::npos);
  ASSERT_EQ(rejected.nodes.size(), 1);
  EXPECT_EQ(rejected.nodes[0].name, "sentinel");
}

TEST(materialx_usdshade_reader, reads_usdtransform2d_as_place2d_lowering)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/UsdTransform"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };

  pxr::UsdShadeShader uv = shader("UV", "ND_geompropvalue_vector2", pxr::SdfValueTypeNames->Float2);
  uv.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set("st");
  pxr::UsdShadeShader transform = shader(
      "UsdTransform", "UsdTransform2d", pxr::SdfValueTypeNames->Float2);
  transform.CreateOutput(pxr::TfToken("result"), pxr::SdfValueTypeNames->Float2);
  ASSERT_TRUE(transform.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  transform.CreateInput(pxr::TfToken("rotation"), pxr::SdfValueTypeNames->Float).Set(45.0f);
  transform.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(2.0f, 3.0f));
  transform.CreateInput(pxr::TfToken("translation"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.5f));
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_transform"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(transform.ConnectableAPI(), pxr::TfToken("result")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  vector<materialx::Link> outputs;
  string error;
  const vector<materialx::SelectedOutput> selected = {
      {transform.GetPath().GetString(), "UsdTransform2d", "result", materialx::Type::Vector2}};
  ASSERT_TRUE(materialx::resolve_manifest_outputs(material, "mtlx", selected, &graph, &outputs, &error))
      << error;
  ASSERT_EQ(outputs.size(), 1u);
  ASSERT_EQ(graph.nodes.size(), 2u);
  const materialx::Node &place = graph.nodes.back();
  EXPECT_EQ(place.nodedef, "ND_place2d_vector2");
  EXPECT_EQ(place.links.at("texcoord").source_node, "UV");
  EXPECT_EQ(place.vector2_inputs.at("pivot"), zero_float2());
  EXPECT_FLOAT_EQ(place.vector2_inputs.at("scale").x, 2.0f);
  EXPECT_FLOAT_EQ(place.vector2_inputs.at("offset").y, 0.5f);
  EXPECT_FLOAT_EQ(place.inputs.at("rotate"), 45.0f);
  EXPECT_FLOAT_EQ(place.inputs.at("operationorder"), 0.0f);
  EXPECT_EQ(outputs[0].source_node, place.name);
  EXPECT_EQ(outputs[0].source_output, "out");
  EXPECT_EQ(outputs[0].type, materialx::Type::Vector2);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  bool found_place = false;
  for (ShaderNode *node : lowered.nodes) {
    found_place |= node->name == "UsdTransform" && dynamic_cast<MixVectorNode *>(node);
  }
  EXPECT_TRUE(found_place);
}

TEST(materialx_usdshade_reader, reads_and_lowers_place2d_linked_controls_and_order)
{
  Place2dFixture fixture;
  const auto geomprop = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type,
                            const char *primvar, const pxr::VtValue &fallback) {
    pxr::UsdShadeShader result = fixture.shader(name, id, type);
    result.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set(string(primvar));
    result.CreateInput(pxr::TfToken("default"), type).Set(fallback);
    return result;
  };
  pxr::UsdShadeShader uv = geomprop("UV", "ND_geompropvalue_vector2", pxr::SdfValueTypeNames->Float2,
                                    "st", pxr::VtValue(pxr::GfVec2f(0.0f)));
  pxr::UsdShadeShader offset = geomprop("Offset", "ND_geompropvalue_vector2",
                                        pxr::SdfValueTypeNames->Float2, "pd_offset",
                                        pxr::VtValue(pxr::GfVec2f(0.1f, -0.2f)));
  pxr::UsdShadeShader angle = geomprop("Angle", "ND_geompropvalue_float",
                                       pxr::SdfValueTypeNames->Float, "pd_rotate",
                                       pxr::VtValue(90.0f));
  pxr::UsdShadeShader order = geomprop("Order", "ND_geompropvalue_integer",
                                       pxr::SdfValueTypeNames->Int, "pd_operationorder",
                                       pxr::VtValue(1));
  ASSERT_TRUE(fixture.place.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(fixture.place.CreateInput(pxr::TfToken("offset"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(offset.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(fixture.place.CreateInput(pxr::TfToken("rotate"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(angle.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(fixture.place.CreateInput(pxr::TfToken("operationorder"), pxr::SdfValueTypeNames->Int)
                  .ConnectToSource(order.ConnectableAPI(), pxr::TfToken("out")));
  fixture.place.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(2.0f, 4.0f));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(fixture.read(&graph, &error)) << error;
  const materialx::Node &place = graph.nodes.back();
  EXPECT_EQ(place.nodedef, "ND_place2d_vector2");
  for (const char *name : {"texcoord", "offset", "rotate", "operationorder"}) {
    EXPECT_TRUE(place.links.count(name)) << name;
  }
  EXPECT_FALSE(place.inputs.count("rotate"));
  EXPECT_FALSE(place.inputs.count("operationorder"));
  EXPECT_EQ(place.vector2_inputs.at("scale"), make_float2(2.0f, 4.0f));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  bool is_srt = false, is_trs = false, srt_or_zero = false;
  for (ShaderNode *node : lowered.nodes) {
    is_srt |= node->name == "Place.order.is_srt";
    is_trs |= node->name == "Place.order.is_trs";
    srt_or_zero |= node->name == "Place.order.srt_or_zero";
  }
  EXPECT_TRUE(is_srt && is_trs && srt_or_zero);
}

TEST(materialx_usdshade_reader, reads_and_lowers_nd_usdtransform2d_linked_and_default_inputs)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/NdUsdTransform"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader transform = shader(
      "Transform", "ND_UsdTransform2d", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_transform"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(transform.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
  const auto read = [&](materialx::Graph *graph, string *error) {
    vector<materialx::Link> outputs;
    const vector<materialx::SelectedOutput> selected = {
        {transform.GetPath().GetString(), "ND_UsdTransform2d", "out", materialx::Type::Vector2}};
    return materialx::resolve_manifest_outputs(material, "mtlx", selected, graph, &outputs, error);
  };
  const auto find = [](const materialx::Graph &graph, const char *nodedef) -> const materialx::Node * {
    for (const materialx::Node &node : graph.nodes) {
      if (node.nodedef == nodedef) {
        return &node;
      }
    }
    return nullptr;
  };

  /* All four inputs omitted: in=(0,0), scale=(1,1), rotation=0, translation=(0,0). */
  {
    materialx::Graph graph;
    string error;
    ASSERT_TRUE(read(&graph, &error)) << error;
    const materialx::Node *divide = find(graph, "ND_divide_vector2");
    const materialx::Node *rotate = find(graph, "ND_rotate2d_vector2");
    const materialx::Node *subtract = find(graph, "ND_subtract_vector2");
    ASSERT_TRUE(divide && rotate && subtract);
    EXPECT_EQ(divide->vector2_inputs.at("in1"), zero_float2());
    EXPECT_EQ(divide->vector2_inputs.at("in2"), make_float2(1.0f, 1.0f));
    EXPECT_FLOAT_EQ(rotate->inputs.at("amount"), 0.0f);
    EXPECT_EQ(subtract->vector2_inputs.at("in2"), zero_float2());
    ShaderGraph lowered;
    EXPECT_TRUE(materialx::lower(graph, &lowered));
  }

  pxr::UsdShadeShader scale = shader("Scale", "ND_geompropvalue_vector2", pxr::SdfValueTypeNames->Float2);
  scale.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set(string("pd_scale"));
  scale.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(2.0f));
  pxr::UsdShadeShader angle = shader("Angle", "ND_geompropvalue_float", pxr::SdfValueTypeNames->Float);
  angle.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set(string("pd_rotation"));
  angle.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Float).Set(30.0f);
  ASSERT_TRUE(transform.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(scale.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(transform.CreateInput(pxr::TfToken("rotation"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(angle.ConnectableAPI(), pxr::TfToken("out")));
  transform.CreateInput(pxr::TfToken("translation"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, -0.5f));
  {
    materialx::Graph graph;
    string error;
    ASSERT_TRUE(read(&graph, &error)) << error;
    const materialx::Node *divide = find(graph, "ND_divide_vector2");
    const materialx::Node *rotate = find(graph, "ND_rotate2d_vector2");
    const materialx::Node *subtract = find(graph, "ND_subtract_vector2");
    ASSERT_TRUE(divide && rotate && subtract);
    EXPECT_TRUE(divide->links.count("in2"));
    EXPECT_TRUE(rotate->links.count("amount"));
    EXPECT_EQ(subtract->links.at("in1").source_node, rotate->name);
    EXPECT_EQ(subtract->vector2_inputs.at("in2"), make_float2(0.25f, -0.5f));
    ShaderGraph lowered;
    EXPECT_TRUE(materialx::lower(graph, &lowered));
  }

  transform.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(0.5f));
  {
    materialx::Graph graph;
    graph.nodes.push_back({"sentinel", "unsupported"});
    string error;
    EXPECT_FALSE(read(&graph, &error));
    EXPECT_NE(error.find("has no declared input 'pivot'"), string::npos) << error;
  }
}

TEST(materialx_usdshade_reader, reads_and_lowers_usdtransform2d_literal_texcoord)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/UsdTransformLiteral"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };

  pxr::UsdShadeShader transform = shader(
      "UsdTransform", "UsdTransform2d", pxr::SdfValueTypeNames->Float2);
  transform.CreateOutput(pxr::TfToken("result"), pxr::SdfValueTypeNames->Float2);
  transform.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.75f));
  transform.CreateInput(pxr::TfToken("rotation"), pxr::SdfValueTypeNames->Float).Set(45.0f);
  transform.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(2.0f, 3.0f));
  transform.CreateInput(pxr::TfToken("translation"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.5f));
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_transform"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(transform.ConnectableAPI(), pxr::TfToken("result")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  vector<materialx::Link> outputs;
  string error;
  const vector<materialx::SelectedOutput> selected = {
      {transform.GetPath().GetString(), "UsdTransform2d", "result", materialx::Type::Vector2}};
  ASSERT_TRUE(materialx::resolve_manifest_outputs(material, "mtlx", selected, &graph, &outputs, &error))
      << error;
  ASSERT_EQ(outputs.size(), 1u);
  ASSERT_EQ(graph.nodes.size(), 1u);
  const materialx::Node &place = graph.nodes.back();
  EXPECT_EQ(place.nodedef, "ND_place2d_vector2");
  EXPECT_TRUE(place.links.empty());
  EXPECT_EQ(place.vector2_inputs.at("texcoord"), make_float2(0.25f, 0.75f));
  EXPECT_FLOAT_EQ(place.inputs.at("rotate"), 45.0f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_linked_combine3_vector3)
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
  pxr::UsdShadeShader third = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Third"));
  pxr::UsdShadeShader combine = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Combine"));
  pxr::UsdShadeShader normalmap = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/NormalMap"));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  for (auto [shader, value] :
       {std::pair{first, 0.25f}, std::pair{second, 0.5f}, std::pair{third, 0.75f}})
  {
    shader.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
    shader.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(value);
    shader.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  }
  combine.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_combine3_vector3")));
  combine.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  ASSERT_TRUE(combine.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(first.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(combine.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(second.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(combine.CreateInput(pxr::TfToken("in3"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(third.ConnectableAPI(), pxr::TfToken("out")));
  normalmap.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_normalmap_float")));
  normalmap.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  ASSERT_TRUE(normalmap.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(combine.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("geometry_normal"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(normalmap.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ASSERT_EQ(graph.nodes.size(), 6);
  const materialx::Node &combine_node = graph.nodes[3];
  EXPECT_EQ(combine_node.name, "Combine");
  EXPECT_EQ(combine_node.nodedef, "ND_combine3_vector3");
  for (const auto &[input, source] :
       {std::pair{"in1", "First"}, std::pair{"in2", "Second"}, std::pair{"in3", "Third"}})
  {
    const materialx::Link &link = combine_node.links.at(input);
    EXPECT_EQ(link.source_node, source);
    EXPECT_EQ(link.source_output, "out");
    EXPECT_EQ(link.type, materialx::Type::Float);
  }
  EXPECT_EQ(graph.nodes[4].links.at("in").source_node, "Combine");
  EXPECT_EQ(graph.nodes[5].links.at("geometry_normal").source_node, "NormalMap");

}

TEST(materialx_usdshade_reader, rejects_wrong_type_combine3_vector3_without_mutating_graph)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);

  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  pxr::UsdShadeShader combine = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Combine"));
  pxr::UsdShadeShader normalmap = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/NormalMap"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  combine.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_combine3_vector3")));
  combine.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  combine.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  combine.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.5f));
  combine.CreateInput(pxr::TfToken("in3"), pxr::SdfValueTypeNames->Float).Set(0.75f);
  normalmap.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_normalmap_float")));
  normalmap.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  ASSERT_TRUE(normalmap.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(combine.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("geometry_normal"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(normalmap.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  graph.nodes.push_back({"sentinel", "unsupported"});
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("requires float inputs"), string::npos) << error;
  ASSERT_EQ(graph.nodes.size(), 1);
  EXPECT_EQ(graph.nodes[0].name, "sentinel");
}

TEST(materialx_usdshade_reader, reads_and_lowers_color3_vector3_component_construction_chain)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/ColorVector"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/ColorVector").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id))); result.CreateOutput(pxr::TfToken("out"), type); return result;
  };
  pxr::UsdShadeShader surface = shader("Surface", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader color = shader("Color", "ND_constant_color3", pxr::SdfValueTypeNames->Color3f);
  color.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f).Set(pxr::GfVec3f(0.2f, 0.4f, 0.6f));
  pxr::UsdShadeShader ctv = shader("ColorToVector", "ND_convert_color3_vector3", pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader vtc = shader("VectorToColor", "ND_convert_vector3_color3", pxr::SdfValueTypeNames->Color3f);
  pxr::UsdShadeShader separate = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/ColorVector/Separate"));
  separate.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_separate3_color3")));
  separate.CreateOutput(pxr::TfToken("outr"), pxr::SdfValueTypeNames->Float);
  separate.CreateOutput(pxr::TfToken("outg"), pxr::SdfValueTypeNames->Float);
  separate.CreateOutput(pxr::TfToken("outb"), pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader combine = shader("Combine", "ND_combine3_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(ctv.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f).ConnectToSource(color.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(vtc.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3).ConnectToSource(ctv.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(separate.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f).ConnectToSource(vtc.ConnectableAPI(), pxr::TfToken("out")));
  for (const auto &[input, output] : {std::pair{"in1", "outr"}, std::pair{"in2", "outg"}, std::pair{"in3", "outb"}})
    ASSERT_TRUE(combine.CreateInput(pxr::TfToken(input), pxr::SdfValueTypeNames->Float).ConnectToSource(separate.ConnectableAPI(), pxr::TfToken(output)));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f).ConnectToSource(combine.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
  materialx::Graph source; string error; ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered; ASSERT_TRUE(materialx::lower(source, &lowered));
  bool found_color_separate = false, found_color_combine = false;
  for (ShaderNode *node : lowered.nodes) { found_color_separate |= dynamic_cast<SeparateColorNode *>(node) != nullptr; found_color_combine |= dynamic_cast<CombineColorNode *>(node) != nullptr; }
  EXPECT_TRUE(found_color_separate); EXPECT_TRUE(found_color_combine);
}

TEST(materialx_usdshade_reader, reads_and_lowers_separate2_vector2_component)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/SeparateVector2"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/SeparateVector2/OpenPBR"));
  pxr::UsdShadeShader x = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/SeparateVector2/X"));
  pxr::UsdShadeShader y = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/SeparateVector2/Y"));
  pxr::UsdShadeShader combine = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/SeparateVector2/Combine"));
  pxr::UsdShadeShader separate = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/SeparateVector2/Separate"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  for (auto [shader, value] : {std::pair{x, 0.2f}, std::pair{y, 0.8f}}) {
    shader.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
    shader.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(value);
    shader.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  }
  combine.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_combine2_vector2")));
  ASSERT_TRUE(combine.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(x.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(combine.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(y.ConnectableAPI(), pxr::TfToken("out")));
  combine.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  separate.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_separate2_vector2")));
  ASSERT_TRUE(separate.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(combine.ConnectableAPI(), pxr::TfToken("out")));
  separate.CreateOutput(pxr::TfToken("outx"), pxr::SdfValueTypeNames->Float);
  separate.CreateOutput(pxr::TfToken("outy"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(separate.ConnectableAPI(), pxr::TfToken("outy")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto it = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
    return node.name == "Separate";
  });
  ASSERT_NE(it, graph.nodes.end());
  EXPECT_EQ(it->nodedef, "ND_separate2_vector2");
  EXPECT_EQ(it->outputs.at("outy"), materialx::Type::Float);
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_separate3_vector3_component)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/SeparateVector3"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/SeparateVector3/OpenPBR"));
  pxr::UsdShadeShader x = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/SeparateVector3/X"));
  pxr::UsdShadeShader y = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/SeparateVector3/Y"));
  pxr::UsdShadeShader z = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/SeparateVector3/Z"));
  pxr::UsdShadeShader combine = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/SeparateVector3/Combine"));
  pxr::UsdShadeShader separate = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/SeparateVector3/Separate"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  for (auto [shader, value] : {std::pair{x, 0.2f}, std::pair{y, 0.5f}, std::pair{z, 0.8f}}) {
    shader.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
    shader.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(value);
    shader.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  }
  combine.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_combine3_vector3")));
  for (const auto &[name, shader] : {std::pair{"in1", x}, std::pair{"in2", y}, std::pair{"in3", z}}) {
    ASSERT_TRUE(combine.CreateInput(pxr::TfToken(name), pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(shader.ConnectableAPI(), pxr::TfToken("out")));
  }
  combine.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  separate.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_separate3_vector3")));
  ASSERT_TRUE(separate.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(combine.ConnectableAPI(), pxr::TfToken("out")));
  for (const char *name : {"outx", "outy", "outz"}) {
    separate.CreateOutput(pxr::TfToken(name), pxr::SdfValueTypeNames->Float);
  }
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(separate.ConnectableAPI(), pxr::TfToken("outy")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto it = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
    return node.name == "Separate";
  });
  ASSERT_NE(it, graph.nodes.end());
  EXPECT_EQ(it->nodedef, "ND_separate3_vector3");
  EXPECT_EQ(it->outputs.at("outy"), materialx::Type::Float);
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, resolves_ordered_multi_output_separate3_into_one_receipt)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/SeparateVector3"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/SeparateVector3/OpenPBR"));
  pxr::UsdShadeShader x = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/SeparateVector3/X"));
  pxr::UsdShadeShader y = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/SeparateVector3/Y"));
  pxr::UsdShadeShader z = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/SeparateVector3/Z"));
  pxr::UsdShadeShader combine = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/SeparateVector3/Combine"));
  pxr::UsdShadeShader separate = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/SeparateVector3/Separate"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  for (auto [shader, value] : {std::pair{x, 0.2f}, std::pair{y, 0.5f}, std::pair{z, 0.8f}}) {
    shader.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
    shader.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(value);
    shader.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  }
  combine.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_combine3_vector3")));
  for (const auto &[name, shader] : {std::pair{"in1", x}, std::pair{"in2", y}, std::pair{"in3", z}}) {
    ASSERT_TRUE(combine.CreateInput(pxr::TfToken(name), pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(shader.ConnectableAPI(), pxr::TfToken("out")));
  }
  combine.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  separate.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_separate3_vector3")));
  ASSERT_TRUE(separate.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(combine.ConnectableAPI(), pxr::TfToken("out")));
  for (const char *name : {"outx", "outy", "outz"}) {
    separate.CreateOutput(pxr::TfToken(name), pxr::SdfValueTypeNames->Float);
  }
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(separate.ConnectableAPI(), pxr::TfToken("outy")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  const string separate_path = "/Looks/SeparateVector3/Separate";
  const vector<materialx::SelectedOutput> selected = {
      {separate_path, "ND_separate3_vector3", "outx", materialx::Type::Float},
      {separate_path, "ND_separate3_vector3", "outy", materialx::Type::Float},
  };
  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  ASSERT_TRUE(materialx::resolve_manifest_outputs(material, "mtlx", selected, &graph, &results, &error))
      << error;
  ASSERT_EQ(results.size(), 2);
  EXPECT_EQ(results[0].type, materialx::Type::Float);
  EXPECT_EQ(results[1].type, materialx::Type::Float);
}

TEST(materialx_usdshade_reader, combine_vector4vf_vector3_roles_preserve_xyz_and_w_consumers)
{
  for (const auto &role : {pxr::SdfValueTypeNames->Float3, pxr::SdfValueTypeNames->Vector3f}) {
    for (const bool linked : {false, true}) {
      for (const bool observe_w : {false, true}) {
        SCOPED_TRACE(role.GetAsToken().GetString());
        SCOPED_TRACE(linked ? "linked" : "literal");
        SCOPED_TRACE(observe_w ? "opaque W consumer" : "opaque XYZ consumer");
        CombineVFConsumerFixture fixture(role, linked, observe_w);
        ASSERT_TRUE(fixture.authored);
        materialx::Graph graph;
        string error;
        ASSERT_TRUE(materialx::read_usdshade_graph(fixture.material, &graph, &error)) << error;
        const auto combine = std::find_if(graph.nodes.begin(), graph.nodes.end(),
            [](const materialx::Node &node) { return node.name == "Combine"; });
        ASSERT_NE(combine, graph.nodes.end());
        EXPECT_EQ(combine->outputs.at("out"), materialx::Type::Vector4);
        if (linked) {
          EXPECT_EQ(combine->links.at("in1").type, materialx::Type::Vector3);
          EXPECT_EQ(combine->links.at("in2").type, materialx::Type::Float);
        }
        else {
          EXPECT_EQ(combine->vector3_inputs.at("in1"), make_float3(10.125f, 11.125f, 12.125f));
          EXPECT_FLOAT_EQ(combine->inputs.at("in2"), -2.5f);
        }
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
        const float3 expected = observe_w ? make_float3(-2.5f) :
                                           make_float3(10.125f, 11.125f, 12.125f);
        EXPECT_EQ(emission->get_color(), expected);
        EXPECT_FLOAT_EQ(emission->get_strength(), 1.0f);
      }
    }
  }
}

TEST(materialx_usdshade_reader, reads_place2d_sdk_defaults_and_integer_operationorder)
{
  Place2dFixture fixture;
  {
    materialx::Graph graph;
    string error;
    ASSERT_TRUE(fixture.read(&graph, &error)) << error;
    const materialx::Node &place = graph.nodes.back();
    EXPECT_EQ(place.vector2_inputs.at("texcoord"), zero_float2());
    EXPECT_EQ(place.vector2_inputs.at("pivot"), zero_float2());
    EXPECT_EQ(place.vector2_inputs.at("scale"), make_float2(1.0f, 1.0f));
    EXPECT_EQ(place.vector2_inputs.at("offset"), zero_float2());
    EXPECT_FLOAT_EQ(place.inputs.at("rotate"), 0.0f);
    EXPECT_FLOAT_EQ(place.inputs.at("operationorder"), 0.0f);
    ShaderGraph lowered;
    EXPECT_TRUE(materialx::lower(graph, &lowered));
  }
  pxr::UsdShadeInput order = fixture.place.CreateInput(pxr::TfToken("operationorder"),
                                                       pxr::SdfValueTypeNames->Int);
  order.Set(1);
  {
    materialx::Graph graph;
    string error;
    ASSERT_TRUE(fixture.read(&graph, &error)) << error;
    EXPECT_FLOAT_EQ(graph.nodes.back().inputs.at("operationorder"), 1.0f);
    ShaderGraph lowered;
    EXPECT_TRUE(materialx::lower(graph, &lowered));
  }
  order.Set(2);
  {
    materialx::Graph graph;
    string error;
    EXPECT_FALSE(fixture.read(&graph, &error));
    EXPECT_NE(error.find("requires integer operationorder 0 or 1"), string::npos) << error;
  }
}

CCL_NAMESPACE_END
