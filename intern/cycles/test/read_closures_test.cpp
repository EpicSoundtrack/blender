/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* CLOSURES+LAMA family reader tests, moved verbatim from
 * materialx_usdshade_reader_test.cpp (phase3m step 13). Suite names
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










/* Two-sided ND_surfacematerial fixture: front/back ND_surface each over one
 * ND_oren_nayar_diffuse_bsdf (red front, blue back). */
struct TwoSidedSurfaceMaterial {
  pxr::UsdStageRefPtr stage;
  pxr::UsdShadeMaterial material;
  pxr::UsdShadeShader surface_material;
  pxr::UsdShadeShader front_surface;
  pxr::UsdShadeShader back_surface;
};

TwoSidedSurfaceMaterial make_two_sided_surface_material()
{
  TwoSidedSurfaceMaterial f;
  f.stage = pxr::UsdStage::CreateInMemory();
  f.material = pxr::UsdShadeMaterial::Define(f.stage, pxr::SdfPath("/Looks/TwoSided"));
  const auto shader = [&](const char *name, const char *id) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        f.stage, pxr::SdfPath(string("/Looks/TwoSided/") + name));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    return result;
  };
  pxr::UsdShadeShader red = shader("RedDiffuse", "ND_oren_nayar_diffuse_bsdf");
  red.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(1.0f, 0.0f, 0.0f));
  pxr::UsdShadeShader blue = shader("BlueDiffuse", "ND_oren_nayar_diffuse_bsdf");
  blue.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.0f, 0.0f, 1.0f));
  f.front_surface = shader("FrontSurface", "ND_surface");
  f.front_surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
      .ConnectToSource(red.ConnectableAPI(), pxr::TfToken("out"));
  f.back_surface = shader("BackSurface", "ND_surface");
  f.back_surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
      .ConnectToSource(blue.ConnectableAPI(), pxr::TfToken("out"));
  f.surface_material = shader("SurfaceMaterial", "ND_surfacematerial");
  f.surface_material.CreateInput(pxr::TfToken("surfaceshader"), pxr::SdfValueTypeNames->Token)
      .ConnectToSource(f.front_surface.ConnectableAPI(), pxr::TfToken("out"));
  f.surface_material
      .CreateInput(pxr::TfToken("backsurfaceshader"), pxr::SdfValueTypeNames->Token)
      .ConnectToSource(f.back_surface.ConnectableAPI(), pxr::TfToken("out"));
  f.material.CreateSurfaceOutput().ConnectToSource(f.surface_material.ConnectableAPI(),
                                                   pxr::TfToken("out"));
  return f;
}

/* Batch 53 (user ruling 2026-11-22 Q9): no Geometry node, no ".geometry"/".side"
 * node and no input driven by a Backfacing output anywhere in the lowered graph. */
void b53_expect_no_backfacing_split(ShaderGraph &graph)
{
  for (ShaderNode *node : graph.nodes) {
    EXPECT_EQ(dynamic_cast<GeometryNode *>(node), nullptr) << node->name;
    EXPECT_EQ(node->name.find(".geometry"), string::npos) << node->name;
    EXPECT_EQ(node->name.find(".side"), string::npos) << node->name;
    for (ShaderInput *input : node->inputs) {
      if (input->link) {
        EXPECT_NE(input->link->name(), ustring("Backfacing")) << node->name;
      }
    }
  }
}

pxr::UsdShadeMaterial multiply_bsdfc_material(const pxr::UsdStageRefPtr &stage,
                                              const bool connected_tint,
                                              const char *leaf_id)
{
  const pxr::SdfPath root("/Looks/MultiplyBsdfC");
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
  const auto shader = [&](const char *name, const char *id) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(stage,
                                                             root.AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    return result;
  };
  pxr::UsdShadeShader leaf = shader("Leaf", leaf_id);
  leaf.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.5f, 0.6f, 0.7f));
  leaf.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float).Set(0.4f);
  leaf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader multiply = shader("Multiply", "ND_multiply_bsdfC");
  multiply.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Token)
      .ConnectToSource(leaf.ConnectableAPI(), pxr::TfToken("out"));
  pxr::UsdShadeInput in2 = multiply.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Color3f);
  if (connected_tint) {
    pxr::UsdShadeShader tint = shader("Tint", "ND_constant_color3");
    tint.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
        .Set(pxr::GfVec3f(0.2f, 0.5f, 0.9f));
    tint.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
    in2.ConnectToSource(tint.ConnectableAPI(), pxr::TfToken("out"));
  }
  else {
    in2.Set(pxr::GfVec3f(0.2f, 0.5f, 0.9f));
  }
  multiply.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader surface = shader("Surface", "ND_surface");
  surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
      .ConnectToSource(multiply.ConnectableAPI(), pxr::TfToken("out"));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                        pxr::TfToken("out"));
  return material;
}

struct Batch3Surface {
  pxr::UsdStageRefPtr stage;
  pxr::UsdShadeMaterial material;
  pxr::UsdShadeShader surface;
  pxr::UsdShadeShader closure;
};

Batch3Surface batch3_surface(const char *closure_id)
{
  Batch3Surface result;
  result.stage = pxr::UsdStage::CreateInMemory();
  result.material = pxr::UsdShadeMaterial::Define(result.stage, pxr::SdfPath("/Looks/Batch3"));
  result.surface = pxr::UsdShadeShader::Define(result.stage, pxr::SdfPath("/Looks/Batch3/Surface"));
  result.closure = pxr::UsdShadeShader::Define(result.stage, pxr::SdfPath("/Looks/Batch3/Closure"));
  result.closure.CreateIdAttr(pxr::VtValue(pxr::TfToken(closure_id)));
  result.closure.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  result.surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
  result.surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
      .ConnectToSource(result.closure.ConnectableAPI(), pxr::TfToken("out"));
  result.surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  result.material.CreateSurfaceOutput(mtlx_render_context)
      .ConnectToSource(result.surface.ConnectableAPI(), pxr::TfToken("out"));
  return result;
}

template<typename T> T *batch3_find(ShaderGraph &graph, const string &name)
{
  for (ShaderNode *node : graph.nodes) {
    if (node->name == name) {
      if (T *typed = dynamic_cast<T *>(node)) {
        return typed;
      }
    }
  }
  return nullptr;
}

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

/* Batch 51 fixtures: chiang_hair_bsdf under a generic <surface>, with caller-supplied
 * roughness/normal wiring, in the importer's USDA shape. */
string b51_chiang_usda(const string &hair_inputs, const string &extra_shaders)
{
  return lineage_material("/Looks/Material/surface.outputs:out",
                          extra_shaders +
                              "  def Shader \"hair\" {\n"
                              "   uniform token info:id = \"ND_chiang_hair_bsdf\"\n" +
                              hair_inputs +
                              "   token outputs:out\n"
                              "  }\n"
                              "  def Shader \"surface\" {\n"
                              "   uniform token info:id = \"ND_surface\"\n"
                              "   token inputs:bsdf.connect = </Looks/Material/hair.outputs:out>\n"
                              "   token outputs:out\n"
                              "  }\n");
}

bool b51_read_usda(const string &usda, materialx::Graph *graph, string *error)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  if (!stage->GetRootLayer()->ImportFromString(usda)) {
    *error = "USDA fixture did not parse";
    return false;
  }
  const pxr::UsdShadeMaterial material(stage->GetPrimAtPath(pxr::SdfPath("/Looks/Material")));
  return material && materialx::read_usdshade_graph(material, graph, error);
}

string b54_material(const string &shaders, const string &terminal_node = "root__srf")
{
  return "#usda 1.0\ndef Scope \"Looks\" {\n def Material \"Material\" {\n"
         "  token outputs:mtlx:surface.connect = </Looks/Material/Root.outputs:surface>\n"
         "  def NodeGraph \"Root\" {\n"
         "   token outputs:surface.connect = </Looks/Material/Root/Nested.outputs:surface>\n"
         "   def NodeGraph \"Nested\" {\n"
         "    token outputs:surface.connect = </Looks/Material/Root/Nested/" +
         terminal_node + ".outputs:out>\n" + shaders +
         "   }\n"
         "  }\n"
         " }\n}\n";
}

const string b54_nested = "/Looks/Material/Root/Nested/";

string b54_generic_surface(const string &bsdf_node)
{
  return "    def Shader \"root__srf\" {\n"
         "     uniform token info:id = \"ND_surface\"\n"
         "     token inputs:bsdf.connect = <" + b54_nested + bsdf_node + ".outputs:out>\n"
         "     token inputs:edf\n"
         "     float inputs:opacity = 1\n"
         "     uniform bool inputs:thin_walled = 0\n"
         "     token outputs:out\n"
         "    }\n";
}

/* b85x P3 E-tiles (r/p3/src): ND_lama_diffuse under a generic <surface>. */
string b54_lama_diffuse_usda(const string &energy, const string &roughness)
{
  return b54_material(
      "    def Shader \"root__under_test\" {\n"
      "     uniform token info:id = \"ND_lama_diffuse\"\n"
      "     color3f inputs:color = (0.8, 0.8, 0.8)\n" +
      energy + "     vector3f inputs:normal\n" + roughness +
      "     token outputs:out\n"
      "    }\n" +
      b54_generic_surface("root__under_test"));
}

TEST(materialx_usdshade_reader, reads_and_lowers_generic_surface_closure_composition)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/GenericSurface"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/GenericSurface/Surface"));
  pxr::UsdShadeShader bsdf = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/GenericSurface/Diffuse"));
  pxr::UsdShadeShader edf = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/GenericSurface/Light"));

  bsdf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_oren_nayar_diffuse_bsdf")));
  bsdf.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.2f, 0.4f, 0.6f));
  bsdf.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float).Set(0.35f);
  bsdf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  edf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_uniform_edf")));
  edf.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(1.0f, 0.5f, 0.25f));
  edf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(bsdf.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("edf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(edf.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateInput(pxr::TfToken("opacity"), pxr::SdfValueTypeNames->Float).Set(0.4f);
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_EQ(source.nodes.size(), 3);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  MaterialXDiffuseBsdfNode *native_bsdf = nullptr;
  EmissionNode *native_edf = nullptr;
  MixClosureNode *opacity_mix = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    native_bsdf = node->name == "Diffuse" ? dynamic_cast<MaterialXDiffuseBsdfNode *>(node) : native_bsdf;
    native_edf = node->name == "Light" ? dynamic_cast<EmissionNode *>(node) : native_edf;
    opacity_mix = node->name == "Surface.opacity" ? dynamic_cast<MixClosureNode *>(node) : opacity_mix;
  }
  ASSERT_NE(native_bsdf, nullptr);
  ASSERT_NE(native_edf, nullptr);
  ASSERT_NE(opacity_mix, nullptr);
  EXPECT_FLOAT_EQ(native_bsdf->get_color().x, 0.2f);
  EXPECT_FLOAT_EQ(native_bsdf->get_roughness(), 0.35f);
  EXPECT_FLOAT_EQ(native_edf->get_strength(), 1.0f);
  EXPECT_EQ(lowered.output()->input("Surface")->link, opacity_mix->output("Closure"));
}

TEST(materialx_usdshade_reader, reads_recursive_generic_surface_bsdf_closure_composition)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/RecursiveSurface"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/RecursiveSurface/Surface"));
  pxr::UsdShadeShader red = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/RecursiveSurface/Red"));
  pxr::UsdShadeShader blue = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/RecursiveSurface/Blue"));
  pxr::UsdShadeShader red_bsdf = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/RecursiveSurface/RedDiffuse"));
  pxr::UsdShadeShader blue_bsdf = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/RecursiveSurface/BlueDiffuse"));
  pxr::UsdShadeShader mixed_bsdf = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/RecursiveSurface/MixedDiffuse"));

  red.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color3")));
  red.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(1.0f, 0.0f, 0.0f));
  red.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  blue.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color3")));
  blue.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.0f, 0.0f, 1.0f));
  blue.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  red_bsdf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_oren_nayar_diffuse_bsdf")));
  ASSERT_TRUE(red_bsdf.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(red.ConnectableAPI(), pxr::TfToken("out")));
  red_bsdf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  blue_bsdf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_oren_nayar_diffuse_bsdf")));
  ASSERT_TRUE(blue_bsdf.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(blue.ConnectableAPI(), pxr::TfToken("out")));
  blue_bsdf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  mixed_bsdf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_mix_bsdf")));
  ASSERT_TRUE(mixed_bsdf.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(red_bsdf.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(mixed_bsdf.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(blue_bsdf.ConnectableAPI(), pxr::TfToken("out")));
  mixed_bsdf.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float).Set(0.75f);
  mixed_bsdf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(mixed_bsdf.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_EQ(source.nodes.size(), 6);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  MixClosureNode *native_mix = nullptr;
  MaterialXDiffuseBsdfNode *native_red = nullptr;
  MaterialXDiffuseBsdfNode *native_blue = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    native_mix = node->name == "MixedDiffuse" ? dynamic_cast<MixClosureNode *>(node) : native_mix;
    native_red = node->name == "RedDiffuse" ? dynamic_cast<MaterialXDiffuseBsdfNode *>(node) : native_red;
    native_blue = node->name == "BlueDiffuse" ? dynamic_cast<MaterialXDiffuseBsdfNode *>(node) : native_blue;
  }
  ASSERT_NE(native_mix, nullptr);
  ASSERT_NE(native_red, nullptr);
  ASSERT_NE(native_blue, nullptr);
  EXPECT_EQ(native_mix->input("Closure1")->link, native_red->output("BSDF"));
  EXPECT_EQ(native_mix->input("Closure2")->link, native_blue->output("BSDF"));
  EXPECT_FLOAT_EQ(native_mix->get_fac(), 0.75f);
  EXPECT_EQ(lowered.output()->input("Surface")->link, native_mix->output("Closure"));
}

TEST(materialx_usdshade_reader, reads_and_lowers_mix_surfaceshader_terminal)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/MixSurfaceShader"));
  pxr::UsdShadeShader mix_surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/MixSurfaceShader/MixSurface"));
  pxr::UsdShadeShader bg_surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/MixSurfaceShader/BackgroundSurface"));
  pxr::UsdShadeShader fg_surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/MixSurfaceShader/ForegroundSurface"));
  pxr::UsdShadeShader red = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/MixSurfaceShader/RedDiffuse"));
  pxr::UsdShadeShader blue = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/MixSurfaceShader/BlueDiffuse"));

  red.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_oren_nayar_diffuse_bsdf")));
  red.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(1.0f, 0.0f, 0.0f));
  red.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  blue.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_oren_nayar_diffuse_bsdf")));
  blue.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.0f, 0.0f, 1.0f));
  blue.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  bg_surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
  ASSERT_TRUE(bg_surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(red.ConnectableAPI(), pxr::TfToken("out")));
  bg_surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  fg_surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
  ASSERT_TRUE(fg_surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(blue.ConnectableAPI(), pxr::TfToken("out")));
  fg_surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  mix_surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_mix_surfaceshader")));
  ASSERT_TRUE(mix_surface.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(bg_surface.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(mix_surface.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(fg_surface.ConnectableAPI(), pxr::TfToken("out")));
  mix_surface.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  mix_surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput().ConnectToSource(
      mix_surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_EQ(source.nodes.size(), 5);
  EXPECT_EQ(source.nodes.back().nodedef, "ND_mix_surfaceshader");

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  MixClosureNode *native_mix = nullptr;
  MaterialXDiffuseBsdfNode *native_red = nullptr;
  MaterialXDiffuseBsdfNode *native_blue = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    native_mix = node->name == "MixSurface" ? dynamic_cast<MixClosureNode *>(node) : native_mix;
    native_red = node->name == "RedDiffuse" ? dynamic_cast<MaterialXDiffuseBsdfNode *>(node) : native_red;
    native_blue = node->name == "BlueDiffuse" ? dynamic_cast<MaterialXDiffuseBsdfNode *>(node) : native_blue;
  }
  ASSERT_NE(native_mix, nullptr);
  ASSERT_NE(native_red, nullptr);
  ASSERT_NE(native_blue, nullptr);
  EXPECT_FLOAT_EQ(native_mix->get_fac(), 0.25f);
  EXPECT_EQ(native_mix->input("Closure1")->link, native_red->output("BSDF"));
  EXPECT_EQ(native_mix->input("Closure2")->link, native_blue->output("BSDF"));
  EXPECT_EQ(lowered.output()->input("Surface")->link, native_mix->output("Closure"));
}

TEST(materialx_usdshade_reader, rejects_non_unit_standard_surface_opacity_in_mix_transactionally)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/MixedStandardOpacity"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath(string("/Looks/MixedStandardOpacity/") + name));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader bg = shader("Background", "ND_standard_surface_surfaceshader",
                                      pxr::SdfValueTypeNames->Token);
  bg.CreateInput(pxr::TfToken("base"), pxr::SdfValueTypeNames->Float).Set(0.4f);
  pxr::UsdShadeShader fg = shader("Foreground", "ND_standard_surface_surfaceshader",
                                      pxr::SdfValueTypeNames->Token);
  fg.CreateInput(pxr::TfToken("base"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  const pxr::UsdShadeInput opacity = fg.CreateInput(pxr::TfToken("opacity"),
                                                     pxr::SdfValueTypeNames->Color3f);
  pxr::UsdShadeShader mix = shader("Mix", "ND_mix_surfaceshader",
                                       pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(mix.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(bg.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(mix.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(fg.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput().ConnectToSource(mix.ConnectableAPI(),
                                                             pxr::TfToken("out")));
  materialx::Graph source;
  source.nodes.push_back({"sentinel", "unsupported"});
  string error;
  ASSERT_TRUE(opacity.Set(pxr::GfVec3f(1.0f, 0.5f, 1.0f)));
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &source, &error));
  EXPECT_NE(error.find("opacity"), string::npos) << error;
  ASSERT_EQ(source.nodes.size(), 1u);
  EXPECT_EQ(source.nodes[0].name, "sentinel");

  pxr::UsdShadeShader white = shader("White", "ND_constant_color3",
                                         pxr::SdfValueTypeNames->Color3f);
  white.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(1.0f, 1.0f, 1.0f));
  ASSERT_TRUE(opacity.ConnectToSource(white.ConnectableAPI(), pxr::TfToken("out")));
  error.clear();
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &source, &error));
  EXPECT_NE(error.find("opacity"), string::npos) << error;
  ASSERT_EQ(source.nodes.size(), 1u);
  EXPECT_EQ(source.nodes[0].name, "sentinel");
}

TEST(materialx_usdshade_reader, reads_and_lowers_lama_surface_terminal)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/LamaSurfaceTerminal"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/LamaSurfaceTerminal/LamaSurface"));
  pxr::UsdShadeShader front = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/LamaSurfaceTerminal/FrontDiffuse"));
  pxr::UsdShadeShader back = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/LamaSurfaceTerminal/BackDiffuse"));

  front.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_lama_diffuse")));
  front.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.8f, 0.1f, 0.1f));
  front.CreateInput(pxr::TfToken("energyCompensation"), pxr::SdfValueTypeNames->Float)
      .Set(0.0f);
  front.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  back.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_lama_diffuse")));
  back.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.1f, 0.1f, 0.8f));
  back.CreateInput(pxr::TfToken("energyCompensation"), pxr::SdfValueTypeNames->Float)
      .Set(0.0f);
  back.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_lama_surface")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("materialFront"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(front.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("materialBack"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(back.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateInput(pxr::TfToken("presence"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput().ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_EQ(source.nodes.size(), 3);
  EXPECT_EQ(source.nodes.back().nodedef, "ND_lama_surface");

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  /* The connected materialBack no longer produces a Geometry.Backfacing split; the
   * front closure shades both faces, as in the MaterialX 1.39.4 OSL/GLSL/MDL back
   * ends. This replaces the former side/geometry assertions. */
  MixClosureNode *presence = nullptr;
  ShaderNode *front_native = nullptr;
  ShaderNode *back_native = nullptr;
  bool has_side = false, has_geometry = false;
  for (ShaderNode *node : lowered.nodes) {
    presence = node->name == "LamaSurface" ? dynamic_cast<MixClosureNode *>(node) : presence;
    has_side = has_side || node->name == "LamaSurface.side";
    has_geometry = has_geometry || dynamic_cast<GeometryNode *>(node) != nullptr;
    front_native = node->name == "FrontDiffuse" ? node : front_native;
    back_native = node->name == "BackDiffuse" ? node : back_native;
  }
  ASSERT_NE(presence, nullptr);
  ASSERT_NE(front_native, nullptr);
  ASSERT_NE(back_native, nullptr);
  EXPECT_FALSE(has_side);
  EXPECT_FALSE(has_geometry);
  EXPECT_EQ(presence->input("Closure2")->link, front_native->output("BSDF"));
  EXPECT_TRUE(back_native->output("BSDF")->links.empty());
  EXPECT_FLOAT_EQ(presence->get_fac(), 0.5f);
  EXPECT_EQ(lowered.output()->input("Surface")->link, presence->output("Closure"));
}

TEST(materialx_usdshade_reader, reads_lama_leaf_mix_add_and_emission_closures)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Lama"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Lama/Surface"));
  pxr::UsdShadeShader diffuse = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Lama/Diffuse"));
  pxr::UsdShadeShader translucent = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Lama/Translucent"));
  pxr::UsdShadeShader mix = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Lama/Mix"));
  pxr::UsdShadeShader add = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Lama/Add"));
  pxr::UsdShadeShader emission = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Lama/Emission"));
  pxr::UsdShadeShader emission2 = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Lama/Emission2"));
  pxr::UsdShadeShader edf_mix = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Lama/EdfMix"));
  pxr::UsdShadeShader edf_add = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Lama/EdfAdd"));

  diffuse.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_lama_diffuse")));
  diffuse.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.2f, 0.3f, 0.4f));
  diffuse.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float).Set(0.6f);
  /* Batch 54: energyCompensation 0 at roughness > 0 (the uncompensated Oren-Nayar lobe) is
   * refused now (b54_lama_diffuse_energy_compensation_zero_refused_when_rough); this
   * combinator test uses the admitted compensated value 1 at the same roughness. */
  diffuse.CreateInput(pxr::TfToken("energyCompensation"), pxr::SdfValueTypeNames->Float)
      .Set(1.0f);
  diffuse.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  translucent.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_lama_translucent")));
  translucent.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.8f, 0.7f, 0.6f));
  translucent.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  mix.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_lama_mix_bsdf")));
  ASSERT_TRUE(mix.CreateInput(pxr::TfToken("material1"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(diffuse.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(mix.CreateInput(pxr::TfToken("material2"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(translucent.ConnectableAPI(), pxr::TfToken("out")));
  mix.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  mix.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  add.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_lama_add_bsdf")));
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("material1"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(mix.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("material2"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(diffuse.ConnectableAPI(), pxr::TfToken("out")));
  add.CreateInput(pxr::TfToken("weight1"), pxr::SdfValueTypeNames->Float).Set(0.9f);
  add.CreateInput(pxr::TfToken("weight2"), pxr::SdfValueTypeNames->Float).Set(0.1f);
  add.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  emission.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_lama_emission")));
  emission.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(1.0f, 0.5f, 0.25f));
  emission.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  emission2.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_lama_emission")));
  emission2.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.25f, 0.5f, 1.0f));
  emission2.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  edf_mix.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_lama_mix_edf")));
  ASSERT_TRUE(edf_mix.CreateInput(pxr::TfToken("material1"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(emission.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(edf_mix.CreateInput(pxr::TfToken("material2"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(emission2.ConnectableAPI(), pxr::TfToken("out")));
  edf_mix.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float).Set(0.4f);
  edf_mix.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  edf_add.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_lama_add_edf")));
  ASSERT_TRUE(edf_add.CreateInput(pxr::TfToken("material1"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(edf_mix.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(edf_add.CreateInput(pxr::TfToken("material2"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(emission.ConnectableAPI(), pxr::TfToken("out")));
  edf_add.CreateInput(pxr::TfToken("weight1"), pxr::SdfValueTypeNames->Float).Set(0.6f);
  edf_add.CreateInput(pxr::TfToken("weight2"), pxr::SdfValueTypeNames->Float).Set(0.2f);
  edf_add.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(add.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("edf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(edf_add.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  MaterialXDiffuseBsdfNode *native_diffuse = nullptr;
  MixClosureNode *native_mix = nullptr;
  AddClosureNode *native_add = nullptr;
  EmissionNode *native_emission = nullptr;
  MixClosureNode *native_edf_mix = nullptr;
  AddClosureNode *native_edf_add = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    native_diffuse = node->name == "Diffuse" ? dynamic_cast<MaterialXDiffuseBsdfNode *>(node) : native_diffuse;
    native_mix = node->name == "Mix" ? dynamic_cast<MixClosureNode *>(node) : native_mix;
    native_add = node->name == "Add" ? dynamic_cast<AddClosureNode *>(node) : native_add;
    native_emission = node->name == "Emission" ? dynamic_cast<EmissionNode *>(node) : native_emission;
    native_edf_mix = node->name == "EdfMix" ? dynamic_cast<MixClosureNode *>(node) : native_edf_mix;
    native_edf_add = node->name == "EdfAdd" ? dynamic_cast<AddClosureNode *>(node) : native_edf_add;
  }
  ASSERT_NE(native_diffuse, nullptr);
  EXPECT_FLOAT_EQ(native_diffuse->get_roughness(), 0.18f);
  ASSERT_NE(native_mix, nullptr);
  EXPECT_FLOAT_EQ(native_mix->get_fac(), 0.25f);
  ASSERT_NE(native_add, nullptr);
  ASSERT_NE(native_emission, nullptr);
  ASSERT_NE(native_edf_mix, nullptr);
  EXPECT_FLOAT_EQ(native_edf_mix->get_fac(), 0.4f);
  ASSERT_NE(native_edf_add, nullptr);
  EXPECT_FLOAT_EQ(native_emission->get_color().x, 1.0f);
}

TEST(materialx_usdshade_reader, reads_and_lowers_multiply_edf_combinators)
{
  /* ND_multiply_edfF/ND_multiply_edfC (pbrlib/pbrlib_defs.mtlx): scale two
   * ND_uniform_edf leaves by a literal float and a literal uniform-channel
   * color3 weight respectively, then combine them with ND_add_edf into the
   * generic <surface> terminal's 'edf' input -- see
   * read_connected_surface_closure()'s multiply_bsdff_id/multiply_bsdfc_id
   * branch (reused generically for the EDF flavor via `expected_kind`) and
   * graph.cpp's multiply_edff_id/multiply_edfc_id lowering. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/EdfMultiply"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/EdfMultiply/Surface"));
  pxr::UsdShadeShader light_a = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/EdfMultiply/LightA"));
  pxr::UsdShadeShader light_b = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/EdfMultiply/LightB"));
  pxr::UsdShadeShader mul_f = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/EdfMultiply/MulF"));
  pxr::UsdShadeShader mul_c = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/EdfMultiply/MulC"));
  pxr::UsdShadeShader edf_add = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/EdfMultiply/EdfAdd"));

  light_a.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_uniform_edf")));
  light_a.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(1.0f, 0.5f, 0.25f));
  light_a.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  light_b.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_uniform_edf")));
  light_b.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.25f, 0.5f, 1.0f));
  light_b.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  mul_f.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_multiply_edfF")));
  ASSERT_TRUE(mul_f.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(light_a.ConnectableAPI(), pxr::TfToken("out")));
  mul_f.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(0.4f);
  mul_f.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  mul_c.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_multiply_edfC")));
  ASSERT_TRUE(mul_c.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(light_b.ConnectableAPI(), pxr::TfToken("out")));
  mul_c.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.3f, 0.3f, 0.3f));
  mul_c.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  edf_add.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_add_edf")));
  ASSERT_TRUE(edf_add.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(mul_f.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(edf_add.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(mul_c.ConnectableAPI(), pxr::TfToken("out")));
  edf_add.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("edf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(edf_add.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));

  MixClosureNode *native_mul_f = nullptr;
  MixClosureNode *native_mul_c = nullptr;
  TransparentBsdfNode *null_f = nullptr;
  TransparentBsdfNode *null_c = nullptr;
  AddClosureNode *native_add = nullptr;
  EmissionNode *native_light_a = nullptr;
  EmissionNode *native_light_b = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    native_mul_f = node->name == "MulF" ? dynamic_cast<MixClosureNode *>(node) : native_mul_f;
    native_mul_c = node->name == "MulC" ? dynamic_cast<MixClosureNode *>(node) : native_mul_c;
    null_f = node->name == "MulF.multiply_null" ? dynamic_cast<TransparentBsdfNode *>(node) :
                                                    null_f;
    null_c = node->name == "MulC.multiply_null" ? dynamic_cast<TransparentBsdfNode *>(node) :
                                                    null_c;
    native_add = node->name == "EdfAdd" ? dynamic_cast<AddClosureNode *>(node) : native_add;
    native_light_a = node->name == "LightA" ? dynamic_cast<EmissionNode *>(node) : native_light_a;
    native_light_b = node->name == "LightB" ? dynamic_cast<EmissionNode *>(node) : native_light_b;
  }
  ASSERT_NE(native_mul_f, nullptr);
  ASSERT_NE(native_mul_c, nullptr);
  ASSERT_NE(null_f, nullptr);
  ASSERT_NE(null_c, nullptr);
  ASSERT_NE(native_add, nullptr);
  ASSERT_NE(native_light_a, nullptr);
  ASSERT_NE(native_light_b, nullptr);
  EXPECT_FLOAT_EQ(native_mul_f->get_fac(), 0.4f);
  EXPECT_FLOAT_EQ(native_mul_c->get_fac(), 0.3f);
  EXPECT_EQ(native_mul_f->input("Closure1")->link, null_f->output("BSDF"));
  EXPECT_EQ(native_mul_f->input("Closure2")->link, native_light_a->output("Emission"));
  EXPECT_EQ(native_mul_c->input("Closure1")->link, null_c->output("BSDF"));
  EXPECT_EQ(native_mul_c->input("Closure2")->link, native_light_b->output("Emission"));
  EXPECT_EQ(native_add->input("Closure1")->link, native_mul_f->output("Closure"));
  EXPECT_EQ(native_add->input("Closure2")->link, native_mul_c->output("Closure"));
  EXPECT_EQ(lowered.output()->input("Surface")->link, native_add->output("Closure"));
}

TEST(materialx_usdshade_reader, reads_and_lowers_generalized_schlick_edf_constant_subset)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/SchlickEdf"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/SchlickEdf/Surface"));
  pxr::UsdShadeShader base = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/SchlickEdf/Base"));
  pxr::UsdShadeShader schlick = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/SchlickEdf/Schlick"));

  base.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_uniform_edf")));
  base.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(1.0f, 0.5f, 0.25f));
  base.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  schlick.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_generalized_schlick_edf")));
  ASSERT_TRUE(schlick.CreateInput(pxr::TfToken("base"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(base.ConnectableAPI(), pxr::TfToken("out")));
  schlick.CreateInput(pxr::TfToken("color0"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.25f, 0.25f, 0.25f));
  schlick.CreateInput(pxr::TfToken("color90"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.25f, 0.25f, 0.25f));
  schlick.CreateInput(pxr::TfToken("exponent"), pxr::SdfValueTypeNames->Float).Set(3.0f);
  schlick.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("edf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(schlick.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_FALSE(source.nodes.empty());
  EXPECT_EQ(source.nodes[source.nodes.size() - 2].nodedef, "ND_generalized_schlick_edf");

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  MixClosureNode *native_schlick = nullptr;
  TransparentBsdfNode *null_bsdf = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    native_schlick = node->name == "Schlick" ? dynamic_cast<MixClosureNode *>(node) :
                                               native_schlick;
    null_bsdf = node->name == "Schlick.directional_null" ?
                    dynamic_cast<TransparentBsdfNode *>(node) :
                    null_bsdf;
  }
  ASSERT_NE(native_schlick, nullptr);
  ASSERT_NE(null_bsdf, nullptr);
  EXPECT_FLOAT_EQ(native_schlick->get_fac(), 0.25f);
}

/* Batch 11: the directional subset over ND_uniform_edf now lowers as an
 * EmissionNode whose color is base.color * mix(color0, color90,
 * pow(clamp(1 - |N.V|), exponent)). */
TEST(materialx_usdshade_reader, lowers_generalized_schlick_edf_directional_over_uniform_edf)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/SchlickEdf"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/SchlickEdf/Surface"));
  pxr::UsdShadeShader base = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/SchlickEdf/Base"));
  pxr::UsdShadeShader schlick = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/SchlickEdf/Schlick"));

  base.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_uniform_edf")));
  base.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  schlick.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_generalized_schlick_edf")));
  ASSERT_TRUE(schlick.CreateInput(pxr::TfToken("base"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(base.ConnectableAPI(), pxr::TfToken("out")));
  schlick.CreateInput(pxr::TfToken("color0"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.1f, 0.1f, 0.1f));
  schlick.CreateInput(pxr::TfToken("color90"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.9f, 0.9f, 0.9f));
  schlick.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("edf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(schlick.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered, &error)) << error;
  EmissionNode *emission = nullptr;
  MixNode *factor = nullptr;
  MathNode *power = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    emission = node->name == "Schlick" ? dynamic_cast<EmissionNode *>(node) : emission;
    factor = node->name == "Schlick.schlick_factor" ? dynamic_cast<MixNode *>(node) : factor;
    power = node->name == "Schlick.schlick_power" ? dynamic_cast<MathNode *>(node) : power;
  }
  ASSERT_NE(emission, nullptr);
  ASSERT_NE(factor, nullptr);
  ASSERT_NE(power, nullptr);
  ASSERT_NE(emission->input("Color")->link, nullptr);
  EXPECT_EQ(factor->get_color1(), make_float3(0.1f, 0.1f, 0.1f));
  EXPECT_EQ(factor->get_color2(), make_float3(0.9f, 0.9f, 0.9f));
  EXPECT_FLOAT_EQ(power->get_value2(), 5.0f);
  EXPECT_FALSE(factor->get_use_clamp());
}

/* Batch 51: energyCompensation 1 is admitted now (b51_reads_lama_diffuse_default_energy_
 * compensation); a fractional blend is still refused without mutating the graph. */
TEST(materialx_usdshade_reader, rejects_lama_diffuse_fractional_energy_compensation_without_mutation)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/LamaRejected"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/LamaRejected/Surface"));
  pxr::UsdShadeShader diffuse = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/LamaRejected/Diffuse"));

  diffuse.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_lama_diffuse")));
  diffuse.CreateInput(pxr::TfToken("energyCompensation"), pxr::SdfValueTypeNames->Float)
      .Set(0.5f);
  diffuse.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(diffuse.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  graph.has_volume = true;
  graph.volume_absorption.value = make_float3(42.0f, 0.0f, 0.0f);
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("energyCompensation must be 0 or 1"), string::npos) << error;
  EXPECT_TRUE(graph.has_volume);
  EXPECT_FLOAT_EQ(graph.volume_absorption.value.x, 42.0f);
}

TEST(materialx_usdshade_reader, reads_lama_conductor_scientific_isotropic_defaults)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/LamaConductor"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/LamaConductor/Surface"));
  pxr::UsdShadeShader conductor = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/LamaConductor/Conductor"));

  conductor.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_lama_conductor")));
  conductor.CreateInput(pxr::TfToken("fresnelMode"), pxr::SdfValueTypeNames->Int).Set(1);
  conductor.CreateInput(pxr::TfToken("IOR"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.2f, 0.4f, 1.4f));
  conductor.CreateInput(pxr::TfToken("extinction"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(3.4f, 2.3f, 1.7f));
  conductor.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  conductor.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(conductor.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  MaterialXMetallicBsdfNode *native_conductor = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    native_conductor = node->name == "Conductor" ? dynamic_cast<MaterialXMetallicBsdfNode *>(node) : native_conductor;
  }
  ASSERT_NE(native_conductor, nullptr);
  EXPECT_EQ(native_conductor->get_fresnel_type(), CLOSURE_BSDF_PHYSICAL_CONDUCTOR);
  EXPECT_FLOAT_EQ(native_conductor->get_ior().x, 0.2f);
  EXPECT_FLOAT_EQ(native_conductor->get_k().y, 2.3f);
  EXPECT_FLOAT_EQ(native_conductor->get_roughness(), 0.5f);
}

TEST(materialx_usdshade_reader, reads_lama_conductor_scientific_pbr26_tint_and_anisotropy)
{
  /* The literal controls match the unchanged ND_lama_conductor PBR26 fixture.
   * fresnelMode=1 selects the Scientific IOR/extinction defaults; the authored
   * artistic reflectivity and edgeColor must not replace them. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/LamaConductorPbr26"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/LamaConductorPbr26/Surface"));
  pxr::UsdShadeShader conductor = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/LamaConductorPbr26/Conductor"));
  conductor.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_lama_conductor")));
  conductor.CreateInput(pxr::TfToken("fresnelMode"), pxr::SdfValueTypeNames->Int).Set(1);
  conductor.CreateInput(pxr::TfToken("tint"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.72f, 0.12f, 0.04f));
  conductor.CreateInput(pxr::TfToken("reflectivity"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.92f, 0.55f, 0.12f));
  conductor.CreateInput(pxr::TfToken("edgeColor"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.2f, 0.65f, 1.0f));
  /* The public MaterialX importer authors vector3f for these defaulted inputs. */
  conductor.CreateInput(pxr::TfToken("IOR"), pxr::SdfValueTypeNames->Vector3f)
      .Set(pxr::GfVec3f(0.18f, 0.42f, 1.37f));
  conductor.CreateInput(pxr::TfToken("extinction"), pxr::SdfValueTypeNames->Vector3f)
      .Set(pxr::GfVec3f(3.42f, 2.35f, 1.77f));
  conductor.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float).Set(0.24f);
  conductor.CreateInput(pxr::TfToken("anisotropy"), pxr::SdfValueTypeNames->Float).Set(0.35f);
  conductor.CreateInput(pxr::TfToken("anisotropyRotation"), pxr::SdfValueTypeNames->Float)
      .Set(0.2f);
  conductor.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(conductor.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const materialx::Node *read_conductor = nullptr;
  for (const materialx::Node &node : source.nodes) {
    read_conductor = node.nodedef == "ND_lama_conductor" ? &node : read_conductor;
  }
  ASSERT_NE(read_conductor, nullptr);
  EXPECT_FLOAT_EQ(read_conductor->color3_inputs.at("tint").x, 0.72f);
  EXPECT_FLOAT_EQ(read_conductor->color3_inputs.at("tint").y, 0.12f);
  EXPECT_FLOAT_EQ(read_conductor->vector2_inputs.at("roughness").x, 0.0576f);
  EXPECT_NEAR(read_conductor->vector2_inputs.at("roughness").y, 0.256036f, 1e-6f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  MaterialXMetallicBsdfNode *native_conductor = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    native_conductor = node->name == "Conductor" ? dynamic_cast<MaterialXMetallicBsdfNode *>(node) :
                                                    native_conductor;
  }
  ASSERT_NE(native_conductor, nullptr);
  EXPECT_EQ(native_conductor->get_fresnel_type(), CLOSURE_BSDF_PHYSICAL_CONDUCTOR);
  EXPECT_FLOAT_EQ(native_conductor->get_tint().x, 0.72f);
  EXPECT_FLOAT_EQ(native_conductor->get_tint().y, 0.12f);
  EXPECT_FLOAT_EQ(native_conductor->get_tint().z, 0.04f);
  EXPECT_FLOAT_EQ(native_conductor->get_ior().x, 0.180000007153f);
  EXPECT_FLOAT_EQ(native_conductor->get_k().y, 2.35f);
  EXPECT_NEAR(native_conductor->get_roughness(), 0.3484824242f, 1e-6f);
  EXPECT_NEAR(native_conductor->get_anisotropy(), 0.8611462624f, 1e-6f);
  EXPECT_NEAR(native_conductor->get_rotation(), 0.2f, 1e-6f);
}

TEST(materialx_usdshade_reader, reads_lama_conductor_artistic_via_artistic_ior_conversion)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/LamaConductorArtistic"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/LamaConductorArtistic/Surface"));
  pxr::UsdShadeShader reflectivity = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/LamaConductorArtistic/Reflectivity"));
  pxr::UsdShadeShader conductor = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/LamaConductorArtistic/Conductor"));

  reflectivity.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color3")));
  reflectivity.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.25f, 0.36f, 0.49f));
  reflectivity.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  conductor.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_lama_conductor")));
  conductor.CreateInput(pxr::TfToken("fresnelMode"), pxr::SdfValueTypeNames->Int).Set(0);
  ASSERT_TRUE(conductor.CreateInput(pxr::TfToken("reflectivity"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(reflectivity.ConnectableAPI(), pxr::TfToken("out")));
  conductor.CreateInput(pxr::TfToken("edgeColor"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.2f, 0.5f, 0.8f));
  conductor.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  conductor.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(conductor.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;

  const materialx::Node *artistic = nullptr;
  const materialx::Node *read_conductor = nullptr;
  for (const materialx::Node &node : source.nodes) {
    artistic = node.nodedef == "ND_artistic_ior" ? &node : artistic;
    read_conductor = node.nodedef == "ND_lama_conductor" ? &node : read_conductor;
  }
  ASSERT_NE(artistic, nullptr);
  EXPECT_EQ(artistic->links.at("reflectivity").type, materialx::Type::Color3);
  EXPECT_EQ(artistic->outputs.at("ior"), materialx::Type::Color3);
  EXPECT_EQ(artistic->outputs.at("extinction"), materialx::Type::Color3);
  ASSERT_NE(read_conductor, nullptr);
  EXPECT_EQ(read_conductor->links.at("ior").source_node, artistic->name);
  EXPECT_EQ(read_conductor->links.at("ior").source_output, "ior");
  EXPECT_EQ(read_conductor->links.at("extinction").source_node, artistic->name);
  EXPECT_EQ(read_conductor->links.at("extinction").source_output, "extinction");

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  MaterialXMetallicBsdfNode *native_conductor = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    native_conductor = node->name == "Conductor" ? dynamic_cast<MaterialXMetallicBsdfNode *>(node) : native_conductor;
  }
  ASSERT_NE(native_conductor, nullptr);
  ASSERT_NE(native_conductor->input("IOR")->link, nullptr);
  ASSERT_NE(native_conductor->input("Extinction")->link, nullptr);
}

TEST(materialx_usdshade_reader, reads_dielectric_original_candidate_anisotropic_rt)
{
  /* Existing original candidate literals. This catches admission-only fixes that
   * discard the two physical alpha axes or the SDK tangent-frame rotation. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/OriginalAnisotropic"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/OriginalAnisotropic/Surface"));
  pxr::UsdShadeShader bsdf = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/OriginalAnisotropic/Original"));
  bsdf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_dielectric_bsdf")));
  bsdf.CreateInput(pxr::TfToken("weight"), pxr::SdfValueTypeNames->Float).Set(.9f);
  bsdf.CreateInput(pxr::TfToken("ior"), pxr::SdfValueTypeNames->Float).Set(1.46f);
  bsdf.CreateInput(pxr::TfToken("thinfilm_thickness"), pxr::SdfValueTypeNames->Float).Set(360.0f);
  bsdf.CreateInput(pxr::TfToken("thinfilm_ior"), pxr::SdfValueTypeNames->Float).Set(1.38f);
  bsdf.CreateInput(pxr::TfToken("tint"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(.04f, .24f, .82f));
  bsdf.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(.18f, .28f));
  bsdf.CreateInput(pxr::TfToken("distribution"), pxr::SdfValueTypeNames->String)
      .Set(std::string("ggx"));
  bsdf.CreateInput(pxr::TfToken("scatter_mode"), pxr::SdfValueTypeNames->String)
      .Set(std::string("RT"));
  bsdf.CreateInput(pxr::TfToken("tangent"), pxr::SdfValueTypeNames->Vector3f)
      .SetSdrMetadataByKey(pxr::TfToken("defaultgeomprop"), "Tworld");
  bsdf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(bsdf.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const auto original = std::find_if(source.nodes.begin(), source.nodes.end(),
      [](const materialx::Node &node) { return node.name == "Original"; });
  ASSERT_NE(original, source.nodes.end());
  ASSERT_TRUE(original->vector2_inputs.contains("roughness"));
  EXPECT_NEAR(original->vector2_inputs.at("roughness").x, .18f, 1e-7f);
  EXPECT_NEAR(original->vector2_inputs.at("roughness").y, .28f, 1e-7f);
  EXPECT_FLOAT_EQ(original->inputs.at("thinfilm_thickness"), 360.0f);
  EXPECT_FLOAT_EQ(original->inputs.at("thinfilm_ior"), 1.38f);
  ASSERT_TRUE(materialx::validate(source));
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered, &error)) << error;
  MaterialXGlassBsdfNode *glass = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    glass = node->name == "Original" ? dynamic_cast<MaterialXGlassBsdfNode *>(node) : glass;
  }
  ASSERT_NE(glass, nullptr);
  EXPECT_EQ(glass->get_distribution(), CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID);
  EXPECT_FLOAT_EQ(glass->get_IOR(), 1.46f);
  EXPECT_FLOAT_EQ(glass->get_thin_film_thickness(), 360.0f);
  EXPECT_FLOAT_EQ(glass->get_thin_film_ior(), 1.38f);
  ASSERT_NE(glass->input("Alpha X"), nullptr);
  ASSERT_NE(glass->input("Alpha Y"), nullptr);
  ASSERT_NE(glass->input("Rotation"), nullptr);
  ASSERT_NE(glass->input("Tangent"), nullptr);
  EXPECT_NEAR(glass->get_float(glass->input("Alpha X")->socket_type), .18f, 1e-7f);
  EXPECT_NEAR(glass->get_float(glass->input("Alpha Y")->socket_type), .28f, 1e-7f);
  EXPECT_NEAR(glass->get_float(glass->input("Rotation")->socket_type), 0.0f, 1e-6f);
  ASSERT_NE(glass->input("Tangent")->link, nullptr);
  EXPECT_NE(dynamic_cast<TangentNode *>(glass->input("Tangent")->link->parent), nullptr);
  EXPECT_NEAR(glass->get_color().x, .036f, 1e-7f);
  EXPECT_NEAR(glass->get_color().y, .216f, 1e-7f);
  EXPECT_NEAR(glass->get_color().z, .738f, 1e-7f);
}

TEST(materialx_usdshade_reader, reads_lama_iridescence_original_candidate_anisotropic_controls)
{
  /* Existing original candidate literals. This catches admission-only fixes that
   * discard the two physical alpha axes or the SDK tangent-frame rotation. */
  struct Case { float roughness, anisotropy, x, y; };
  for (const Case c : {Case{.16f, .25f, .0256f, .1369f},
                       Case{.16f, -.25f, .0256f, .0144f},
                       Case{.6f, .25f, .36f, .49f},
                       Case{0.0f, 1.0f, .000001f, 1.0f}}) {
  SCOPED_TRACE(c.roughness);
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/OriginalAnisotropic"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/OriginalAnisotropic/Surface"));
  pxr::UsdShadeShader bsdf = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/OriginalAnisotropic/Original"));
  bsdf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_lama_iridescence")));
  bsdf.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float).Set(c.roughness);
  bsdf.CreateInput(pxr::TfToken("anisotropy"), pxr::SdfValueTypeNames->Float).Set(c.anisotropy);
  bsdf.CreateInput(pxr::TfToken("anisotropyRotation"), pxr::SdfValueTypeNames->Float).Set(.18f);
  bsdf.CreateInput(pxr::TfToken("relativeFilmThickness"), pxr::SdfValueTypeNames->Float).Set(.58f);
  bsdf.CreateInput(pxr::TfToken("minFilmThickness"), pxr::SdfValueTypeNames->Float).Set(380.0f);
  bsdf.CreateInput(pxr::TfToken("maxFilmThickness"), pxr::SdfValueTypeNames->Float).Set(780.0f);
  bsdf.CreateInput(pxr::TfToken("filmIOR"), pxr::SdfValueTypeNames->Float).Set(1.32f);
  bsdf.CreateInput(pxr::TfToken("anisotropyDirection"), pxr::SdfValueTypeNames->Vector3f)
      .SetSdrMetadataByKey(pxr::TfToken("defaultgeomprop"), "Tworld");
  bsdf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(bsdf.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const auto original = std::find_if(source.nodes.begin(), source.nodes.end(),
      [](const materialx::Node &node) { return node.name == "Original"; });
  ASSERT_NE(original, source.nodes.end());
  ASSERT_TRUE(original->vector2_inputs.contains("roughness"));
  EXPECT_NEAR(original->vector2_inputs.at("roughness").x, c.x, 1e-7f);
  EXPECT_NEAR(original->vector2_inputs.at("roughness").y, c.y, 1e-7f);
  EXPECT_FLOAT_EQ(original->inputs.at("thinfilm_thickness"), 612.0f);
  EXPECT_FLOAT_EQ(original->inputs.at("thinfilm_ior"), 1.32f);
  ASSERT_TRUE(materialx::validate(source));
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered, &error)) << error;
  MaterialXGlassBsdfNode *glass = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    glass = node->name == "Original" ? dynamic_cast<MaterialXGlassBsdfNode *>(node) : glass;
  }
  ASSERT_NE(glass, nullptr);
  EXPECT_EQ(glass->get_distribution(), CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID);
  EXPECT_FLOAT_EQ(glass->get_IOR(), 1.0f);
  EXPECT_FLOAT_EQ(glass->get_thin_film_thickness(), 612.0f);
  EXPECT_FLOAT_EQ(glass->get_thin_film_ior(), 1.32f);
  ASSERT_NE(glass->input("Alpha X"), nullptr);
  ASSERT_NE(glass->input("Alpha Y"), nullptr);
  ASSERT_NE(glass->input("Rotation"), nullptr);
  ASSERT_NE(glass->input("Tangent"), nullptr);
  EXPECT_NEAR(glass->get_float(glass->input("Alpha X")->socket_type), c.x, 1e-7f);
  EXPECT_NEAR(glass->get_float(glass->input("Alpha Y")->socket_type), c.y, 1e-7f);
  EXPECT_NEAR(glass->get_float(glass->input("Rotation")->socket_type), .18f, 1e-6f);
  if (c.x != c.y) {
    ASSERT_NE(glass->input("Tangent")->link, nullptr);
    EXPECT_NE(dynamic_cast<TangentNode *>(glass->input("Tangent")->link->parent), nullptr);
  }
  else { EXPECT_EQ(glass->input("Tangent")->link, nullptr); }
  EXPECT_EQ(glass->get_color(), one_float3());
  }
}

TEST(materialx_usdshade_reader, reads_lama_iridescence_isotropic_defaults)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/LamaIridescence"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/LamaIridescence/Surface"));
  pxr::UsdShadeShader iridescence = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/LamaIridescence/Iridescence"));

  iridescence.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_lama_iridescence")));
  iridescence.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float).Set(0.2f);
  iridescence.CreateInput(pxr::TfToken("relativeFilmThickness"), pxr::SdfValueTypeNames->Float)
      .Set(0.25f);
  iridescence.CreateInput(pxr::TfToken("minFilmThickness"), pxr::SdfValueTypeNames->Float)
      .Set(100.0f);
  iridescence.CreateInput(pxr::TfToken("maxFilmThickness"), pxr::SdfValueTypeNames->Float)
      .Set(500.0f);
  iridescence.CreateInput(pxr::TfToken("filmIOR"), pxr::SdfValueTypeNames->Float).Set(1.4f);
  iridescence.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(iridescence.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const auto ir_node = std::find_if(
      source.nodes.begin(), source.nodes.end(), [](const materialx::Node &node) {
        return node.name == "Iridescence";
      });
  ASSERT_NE(ir_node, source.nodes.end());
  ASSERT_TRUE(ir_node->vector2_inputs.contains("roughness"));
  EXPECT_FLOAT_EQ(ir_node->vector2_inputs.at("roughness").x, 0.04f);
  EXPECT_FLOAT_EQ(ir_node->vector2_inputs.at("roughness").y, 0.04f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  MaterialXGlassBsdfNode *native_glass = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    native_glass = node->name == "Iridescence" ? dynamic_cast<MaterialXGlassBsdfNode *>(node) : native_glass;
  }
  ASSERT_NE(native_glass, nullptr);
  EXPECT_FLOAT_EQ(native_glass->get_IOR(), 1.0f);
  EXPECT_FLOAT_EQ(native_glass->get_roughness(), 0.2f);
  EXPECT_FLOAT_EQ(native_glass->get_thin_film_thickness(), 200.0f);
  EXPECT_FLOAT_EQ(native_glass->get_thin_film_ior(), 1.4f);
}

TEST(materialx_usdshade_reader, reads_lama_iridescence_roughness_floor_and_one_bounds)
{
  const std::vector<std::tuple<float, float, float>> cases = {
      {0.0f, 1.0e-6f, 0.001f}, {1.0f, 1.0f, 1.0f}};
  for (const auto &[usd_roughness, expected_alpha, expected_glass] : cases) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/LamaIridescenceBounds"));
    pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/LamaIridescenceBounds/Surface"));
    pxr::UsdShadeShader iridescence = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/LamaIridescenceBounds/Iridescence"));

    iridescence.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_lama_iridescence")));
    iridescence.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float)
        .Set(usd_roughness);
    iridescence.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
                    .ConnectToSource(iridescence.ConnectableAPI(), pxr::TfToken("out")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(material.CreateSurfaceOutput()
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph source;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
    const auto ir_node = std::find_if(
        source.nodes.begin(), source.nodes.end(), [](const materialx::Node &node) {
          return node.name == "Iridescence";
        });
    ASSERT_NE(ir_node, source.nodes.end());
    ASSERT_TRUE(ir_node->vector2_inputs.contains("roughness"));
    EXPECT_EQ(ir_node->vector2_inputs.at("roughness"),
              make_float2(expected_alpha, expected_alpha));

    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(source, &lowered, &error)) << error;
    MaterialXGlassBsdfNode *native_glass = nullptr;
    for (ShaderNode *node : lowered.nodes) {
      native_glass = node->name == "Iridescence" ? dynamic_cast<MaterialXGlassBsdfNode *>(node) :
                                                   native_glass;
    }
    ASSERT_NE(native_glass, nullptr);
    EXPECT_FLOAT_EQ(native_glass->get_roughness(), expected_glass);
  }
}

TEST(materialx_usdshade_reader, rejects_lama_conductor_connected_tint_without_mutation)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/LamaConductorTint"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/LamaConductorTint/Surface"));
  pxr::UsdShadeShader conductor = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/LamaConductorTint/Conductor"));
  pxr::UsdShadeShader tint = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/LamaConductorTint/Tint"));
  tint.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color3")));
  tint.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.5f, 1.0f, 1.0f));
  tint.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  conductor.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_lama_conductor")));
  conductor.CreateInput(pxr::TfToken("fresnelMode"), pxr::SdfValueTypeNames->Int).Set(1);
  ASSERT_TRUE(conductor.CreateInput(pxr::TfToken("tint"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(tint.ConnectableAPI(), pxr::TfToken("out")));
  conductor.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(conductor.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  graph.has_volume = true;
  graph.volume_absorption.value = make_float3(42.0f, 0.0f, 0.0f);
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("tint"), string::npos) << error;
  EXPECT_TRUE(graph.has_volume);
  EXPECT_FLOAT_EQ(graph.volume_absorption.value.x, 42.0f);
}

TEST(materialx_usdshade_reader, reads_lama_sheen_as_native_sheen_bsdf)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/LamaSheen"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/LamaSheen/Surface"));
  pxr::UsdShadeShader sheen = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/LamaSheen/Sheen"));

  sheen.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_lama_sheen")));
  sheen.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.7f, 0.6f, 0.5f));
  sheen.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float).Set(0.4f);
  // The public MaterialX importer declares defaultgeomprop=Nworld without a value.
  sheen.CreateInput(pxr::TfToken("normal"), pxr::SdfValueTypeNames->Vector3f);
  sheen.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(sheen.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  SheenBsdfNode *native_sheen = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    native_sheen = node->name == "Sheen" ? dynamic_cast<SheenBsdfNode *>(node) : native_sheen;
  }
  ASSERT_NE(native_sheen, nullptr);
  EXPECT_EQ(native_sheen->get_color(), make_float3(0.7f, 0.6f, 0.5f));
  /* pow(0.9 * 0.4 + 0.1, 2) = 0.2116, then the Conty-Kulla -> microfiber
   * remap 0.7019 + 0.0859 * ln(0.2116) of LAMA's mode-less sheen_bsdf leaf. */
  EXPECT_NEAR(native_sheen->get_roughness(), 0.568492f, 1e-5f);
}

TEST(materialx_usdshade_reader, rejects_unsupported_lama_physical_nodes_without_mutation)
{
  const auto expect_rejected = [](const pxr::TfToken &shader_id, const string &needle) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/UnsupportedLama"));
    pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/UnsupportedLama/Surface"));
    pxr::UsdShadeShader bsdf = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/UnsupportedLama/Bsdf"));

    bsdf.CreateIdAttr(pxr::VtValue(shader_id));
    bsdf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
                    .ConnectToSource(bsdf.ConnectableAPI(), pxr::TfToken("out")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(material.CreateSurfaceOutput()
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph graph;
    graph.has_volume = true;
    graph.volume_absorption.value = make_float3(42.0f, 0.0f, 0.0f);
    string error;
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
    EXPECT_NE(error.find(needle), string::npos) << error;
    EXPECT_TRUE(graph.has_volume);
    EXPECT_FLOAT_EQ(graph.volume_absorption.value.x, 42.0f);
  };

  expect_rejected(pxr::TfToken("ND_lama_dielectric"), "ND_lama_dielectric");
  expect_rejected(pxr::TfToken("ND_lama_generalized_schlick"), "ND_lama_generalized_schlick");
  expect_rejected(pxr::TfToken("ND_lama_layer_bsdf"), "ND_lama_layer_bsdf");
}

TEST(materialx_usdshade_reader, admits_generic_surface_dielectric_bsdf_defaults_to_rt_boundary)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/UnknownSurface"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/UnknownSurface/Surface"));
  pxr::UsdShadeShader bsdf = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/UnknownSurface/Dielectric"));

  bsdf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_dielectric_bsdf")));
  bsdf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(bsdf.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  graph.has_volume = true;
  graph.volume_absorption.value = make_float3(42.0f, 0.0f, 0.0f);
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ASSERT_EQ(graph.nodes.size(), 2);
  EXPECT_EQ(graph.nodes[0].nodedef, "ND_dielectric_bsdf");
  EXPECT_EQ(graph.nodes[1].nodedef, "ND_surface");
}

TEST(materialx_usdshade_reader, rejects_surfacematerial_back_surface_with_unmixable_operands)
{
  /* A connected backsurfaceshader is lowered as a Backfacing closure split
   * whose operands use the ND_mix_surfaceshader operand reader. Batch 36:
   * OpenPBR is a mixable operand only at unit geometry_opacity, so a
   * partially transparent OpenPBR front is still refused explicitly (naming
   * the operand) instead of dropping the back or its opacity. The unit-opacity
   * case is two_sided_surfacematerial_admits_unit_opacity_open_pbr. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/BackSurfaceMaterial"));
  pxr::UsdShadeShader surface_material = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/BackSurfaceMaterial/SurfaceMaterial"));
  pxr::UsdShadeShader front = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/BackSurfaceMaterial/Front"));
  pxr::UsdShadeShader back = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/BackSurfaceMaterial/Back"));

  front.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  front.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  front.CreateInput(pxr::TfToken("geometry_opacity"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  front.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  back.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  back.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  back.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  surface_material.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surfacematerial")));
  ASSERT_TRUE(surface_material.CreateInput(pxr::TfToken("surfaceshader"),
                                           pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(front.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface_material.CreateInput(pxr::TfToken("backsurfaceshader"),
                                           pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(back.ConnectableAPI(), pxr::TfToken("out")));
  surface_material.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput().ConnectToSource(
      surface_material.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &source, &error));
  EXPECT_NE(error.find("ND_surfacematerial surfaceshader: "), string::npos) << error;
  EXPECT_NE(error.find("OpenPBR geometry_opacity"), string::npos) << error;
  EXPECT_TRUE(source.nodes.empty());
}

TEST(materialx_usdshade_reader, lowers_surfacematerial_back_surface_front_on_both_faces)
{
  /* MaterialX 1.39 ND_surfacematerial with a connected backsurfaceshader.
   * The former Backfacing split assertions are replaced:
   * the front surfaceshader drives Surface on both faces, matching genosl/genglsl/
   * genmsl (back never emitted) and genmdl/OVRTX (back only when thin_walled).
   * The back operand is still read and lowered but feeds nothing; displacement is
   * unchanged. (ND_lama_surface materialBack likewise: Q8.) */
  TwoSidedSurfaceMaterial f = make_two_sided_surface_material();
  pxr::UsdShadeShader displacement = pxr::UsdShadeShader::Define(
      f.stage, pxr::SdfPath("/Looks/TwoSided/Displacement"));
  displacement.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_displacement_float")));
  displacement.CreateInput(pxr::TfToken("displacement"), pxr::SdfValueTypeNames->Float)
      .Set(0.125f);
  displacement.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(f.surface_material
                  .CreateInput(pxr::TfToken("displacementshader"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(displacement.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(f.material, &source, &error)) << error;
  ASSERT_EQ(source.nodes.size(), 5);
  const materialx::Node &two_sided = source.nodes.back();
  EXPECT_EQ(two_sided.nodedef, "ND_surfacematerial");
  ASSERT_TRUE(two_sided.links.contains("surfaceshader"));
  ASSERT_TRUE(two_sided.links.contains("backsurfaceshader"));
  EXPECT_TRUE(source.has_displacement);
  EXPECT_FLOAT_EQ(source.displacement.value, 0.125f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  b53_expect_no_backfacing_split(lowered);
  MaterialXDiffuseBsdfNode *red = nullptr;
  MaterialXDiffuseBsdfNode *blue = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    EXPECT_EQ(dynamic_cast<MixClosureNode *>(node), nullptr) << node->name;
    red = node->name == "RedDiffuse" ? dynamic_cast<MaterialXDiffuseBsdfNode *>(node) : red;
    blue = node->name == "BlueDiffuse" ? dynamic_cast<MaterialXDiffuseBsdfNode *>(node) : blue;
  }
  ASSERT_NE(red, nullptr);
  ASSERT_NE(blue, nullptr);
  EXPECT_EQ(lowered.output()->input("Surface")->link, red->output("BSDF"));
  EXPECT_TRUE(blue->output("BSDF")->links.empty());
  EXPECT_NE(lowered.output()->input("Displacement")->link, nullptr);
}

TEST(materialx_usdshade_reader, surfacematerial_back_surface_contract_refusals)
{
  {
    /* Non-unit opacity on an operand: same restriction as mix_surfaceshader. */
    TwoSidedSurfaceMaterial f = make_two_sided_surface_material();
    f.back_surface.CreateInput(pxr::TfToken("opacity"), pxr::SdfValueTypeNames->Float).Set(0.5f);
    materialx::Graph source;
    string error;
    EXPECT_FALSE(materialx::read_usdshade_graph(f.material, &source, &error));
    EXPECT_NE(error.find("ND_surfacematerial backsurfaceshader: "), string::npos) << error;
    EXPECT_TRUE(source.nodes.empty());
  }
  {
    /* Back connected but front empty: not lowered (no silent one-sided). */
    TwoSidedSurfaceMaterial f = make_two_sided_surface_material();
    f.surface_material.GetInput(pxr::TfToken("surfaceshader")).ClearSources();
    materialx::Graph source;
    string error;
    EXPECT_FALSE(materialx::read_usdshade_graph(f.material, &source, &error));
    EXPECT_NE(error.find("requires a connected 'surfaceshader'"), string::npos) << error;
  }
  {
    /* Unknown surfacematerial input still fails closed. */
    TwoSidedSurfaceMaterial f = make_two_sided_surface_material();
    f.surface_material.CreateInput(pxr::TfToken("bogus"), pxr::SdfValueTypeNames->Float).Set(1.0f);
    materialx::Graph source;
    string error;
    EXPECT_FALSE(materialx::read_usdshade_graph(f.material, &source, &error));
    EXPECT_NE(error.find("ND_surfacematerial has no direct Cycles equivalent: bogus"),
              string::npos)
        << error;
  }
  {
    /* validate() rejects a two-sided IR node missing its back link. */
    TwoSidedSurfaceMaterial f = make_two_sided_surface_material();
    materialx::Graph source;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(f.material, &source, &error)) << error;
    source.nodes.back().links.erase("backsurfaceshader");
    EXPECT_FALSE(materialx::validate(source));
  }
}

/* A two-sided emission graph (front uniform_edf
 * (0.4,0.1,0.6), back (0.1,0.6,0.3)): both faces emit the FRONT colour,
 * because no MaterialX 1.39.4 reference back end renders the back surface
 * (see the surfacematerial lowering comment in graph.cpp). */
TEST(materialx_usdshade_reader, b53_surfacematerial_two_sided_emission_front_on_both_faces)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TwoSidedEmission"));
  const auto shader = [&](const char *name, const char *id) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    return result;
  };
  pxr::UsdShadeShader front_edf = shader("FrontEdf", "ND_uniform_edf");
  front_edf.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.4f, 0.1f, 0.6f));
  pxr::UsdShadeShader back_edf = shader("BackEdf", "ND_uniform_edf");
  back_edf.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.1f, 0.6f, 0.3f));
  pxr::UsdShadeShader front = shader("FrontSurface", "ND_surface");
  ASSERT_TRUE(front.CreateInput(pxr::TfToken("edf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(front_edf.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader back = shader("BackSurface", "ND_surface");
  ASSERT_TRUE(back.CreateInput(pxr::TfToken("edf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(back_edf.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader surface_material = shader("SurfaceMaterial", "ND_surfacematerial");
  ASSERT_TRUE(surface_material
                  .CreateInput(pxr::TfToken("surfaceshader"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(front.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface_material
                  .CreateInput(pxr::TfToken("backsurfaceshader"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(back.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput().ConnectToSource(surface_material.ConnectableAPI(),
                                                             pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_EQ(source.nodes.back().nodedef, "ND_surfacematerial");
  ASSERT_TRUE(materialx::validate(source));
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered, &error)) << error;
  b53_expect_no_backfacing_split(lowered);
  EmissionNode *front_emission = nullptr;
  EmissionNode *back_emission = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    EXPECT_EQ(dynamic_cast<MixClosureNode *>(node), nullptr) << node->name;
    front_emission = node->name == "FrontEdf" ? dynamic_cast<EmissionNode *>(node) :
                                                front_emission;
    back_emission = node->name == "BackEdf" ? dynamic_cast<EmissionNode *>(node) :
                                              back_emission;
  }
  ASSERT_NE(front_emission, nullptr);
  ASSERT_NE(back_emission, nullptr);
  EXPECT_EQ(front_emission->get_color(), make_float3(0.4f, 0.1f, 0.6f));
  EXPECT_EQ(back_emission->get_color(), make_float3(0.1f, 0.6f, 0.3f));
  EXPECT_EQ(lowered.output()->input("Surface")->link, front_emission->output("Emission"));
  EXPECT_TRUE(back_emission->output("Emission")->links.empty());
}

/* Batch 53: the back operand is no longer rendered but is still validated: an
 * invalid back refuses the whole graph and lower() leaves the target untouched. */
TEST(materialx_usdshade_reader, b53_surfacematerial_invalid_back_is_still_refused)
{
  TwoSidedSurfaceMaterial f = make_two_sided_surface_material();
  materialx::Graph valid;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(f.material, &valid, &error)) << error;
  ASSERT_TRUE(materialx::validate(valid)); /* positive control */
  const auto node_index = [](const materialx::Graph &graph, const char *name) {
    for (size_t i = 0; i < graph.nodes.size(); i++) {
      if (graph.nodes[i].name == name) {
        return int(i);
      }
    }
    return -1;
  };
  ASSERT_GE(node_index(valid, "BackSurface"), 0);

  for (int variant = 0; variant < 4; variant++) {
    SCOPED_TRACE(variant);
    materialx::Graph source = valid;
    ASSERT_EQ(source.nodes.back().nodedef, "ND_surfacematerial");
    switch (variant) {
      case 0: /* back link to a missing node */
        source.nodes.back().links.at("backsurfaceshader").source_node = "MissingBack";
        break;
      case 1: /* back link typed BSDF */
        source.nodes.back().links.at("backsurfaceshader").type = materialx::Type::BSDF;
        break;
      case 2: /* back ND_surface with non-unit opacity */
        source.nodes[node_index(source, "BackSurface")].inputs["opacity"] = 0.5f;
        break;
      case 3: /* back ND_surface removed from the graph */
        source.nodes.erase(source.nodes.begin() + node_index(source, "BackSurface"));
        break;
    }
    EXPECT_FALSE(materialx::validate(source));

    ShaderGraph graph;
    EmissionNode *sentinel = graph.create_node<EmissionNode>();
    graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
    const size_t original_node_count = graph.nodes.size();
    ShaderOutput *const original_surface_link = graph.output()->input("Surface")->link;
    EXPECT_FALSE(materialx::lower(source, &graph));
    EXPECT_EQ(graph.nodes.size(), original_node_count);
    EXPECT_EQ(graph.output()->input("Surface")->link, original_surface_link);
  }
}

/* Standalone pbrlib closure leaves used as generic ND_surface inputs. These
 * tests exercise the reader's admission gate (surface_closure_kind() /
 * read_connected_surface_closure()) plus real Cycles lowering for the already
 * validated closure nodes in graph.cpp. */
TEST(materialx_usdshade_reader, rejects_conductor_authored_tint_without_mutation)
{
  for (const bool linked : {false, true}) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/InvalidConductor"));
    pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/InvalidConductor/Surface"));
    pxr::UsdShadeShader conductor = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/InvalidConductor/Conductor"));
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    conductor.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_conductor_bsdf")));
    pxr::UsdShadeInput tint = conductor.CreateInput(pxr::TfToken("tint"),
                                                    pxr::SdfValueTypeNames->Color3f);
    if (linked) {
      pxr::UsdShadeShader constant = pxr::UsdShadeShader::Define(
          stage, pxr::SdfPath("/Looks/InvalidConductor/Tint"));
      constant.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color3")));
      constant.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
          .Set(pxr::GfVec3f(0.5f, 0.75f, 1.0f));
      constant.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
      ASSERT_TRUE(tint.ConnectToSource(constant.ConnectableAPI(), pxr::TfToken("out")));
    }
    else {
      tint.Set(pxr::GfVec3f(0.5f, 0.75f, 1.0f));
    }
    conductor.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
                    .ConnectToSource(conductor.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph graph;
    graph.has_volume = true;
    graph.volume_absorption.value = make_float3(42.0f, 0.0f, 0.0f);
    string error;
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error)) << linked;
    EXPECT_NE(error.find("ND_conductor_bsdf has no direct Cycles equivalent: tint"),
              string::npos) << linked << ": " << error;
    EXPECT_TRUE(graph.has_volume);
    EXPECT_FLOAT_EQ(graph.volume_absorption.value.x, 42.0f);
    EXPECT_TRUE(graph.nodes.empty());
  }
}

TEST(materialx_usdshade_reader, reads_and_lowers_generic_surface_requested_bsdf_leaf_subset)
{
  const struct Case {
    const char *id;
    const char *expected_type;
  } cases[] = {
      {"ND_translucent_bsdf", "translucent_bsdf"},
      {"ND_subsurface_bsdf", "materialx_subsurface_scattering"},
      {"ND_conductor_bsdf", "materialx_metallic_bsdf"},
      {"ND_dielectric_bsdf", "materialx_glass_bsdf"},
  };

  for (const Case &c : cases) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage) << c.id;
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/TestMaterial"));
    pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/TestMaterial/Surface"));
    pxr::UsdShadeShader bsdf = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/TestMaterial/Closure"));

    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    bsdf.CreateIdAttr(pxr::VtValue(pxr::TfToken(c.id)));
    bsdf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

    if (string(c.id) == "ND_translucent_bsdf") {
      bsdf.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
          .Set(pxr::GfVec3f(0.25f, 0.5f, 0.75f));
    }
    else if (string(c.id) == "ND_subsurface_bsdf") {
      bsdf.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
          .Set(pxr::GfVec3f(0.4f, 0.3f, 0.2f));
      bsdf.CreateInput(pxr::TfToken("radius"), pxr::SdfValueTypeNames->Color3f)
          .Set(pxr::GfVec3f(1.0f, 0.5f, 0.25f));
      bsdf.CreateInput(pxr::TfToken("anisotropy"), pxr::SdfValueTypeNames->Float).Set(0.15f);
    }
    else if (string(c.id) == "ND_conductor_bsdf") {
      bsdf.CreateInput(pxr::TfToken("ior"), pxr::SdfValueTypeNames->Color3f)
          .Set(pxr::GfVec3f(0.2f, 0.4f, 1.4f));
      bsdf.CreateInput(pxr::TfToken("extinction"), pxr::SdfValueTypeNames->Color3f)
          .Set(pxr::GfVec3f(3.4f, 2.3f, 1.7f));
      bsdf.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float2)
          .Set(pxr::GfVec2f(0.2f, 0.2f));
    }
    else if (string(c.id) == "ND_dielectric_bsdf") {
      bsdf.CreateInput(pxr::TfToken("scatter_mode"), pxr::SdfValueTypeNames->String)
          .Set(string("RT"));
      bsdf.CreateInput(pxr::TfToken("ior"), pxr::SdfValueTypeNames->Float).Set(1.45f);
      bsdf.CreateInput(pxr::TfToken("tint"), pxr::SdfValueTypeNames->Color3f)
          .Set(pxr::GfVec3f(0.9f, 0.95f, 1.0f));
      bsdf.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float2)
          .Set(pxr::GfVec2f(0.03f, 0.03f));
    }

    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
                    .ConnectToSource(bsdf.ConnectableAPI(), pxr::TfToken("out")))
        << c.id;
    const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")))
        << c.id;

    materialx::Graph source;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << c.id << ": " << error;
    ASSERT_EQ(source.nodes.size(), 2) << c.id;
    EXPECT_EQ(source.nodes[0].nodedef, c.id);
    EXPECT_EQ(source.nodes[0].outputs.at("out"), materialx::Type::SurfaceShader);
    EXPECT_EQ(source.nodes[1].nodedef, "ND_surface");

    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(source, &lowered)) << c.id;
    bool found_native = false;
    for (ShaderNode *node : lowered.nodes) {
      found_native |= node->name == "Closure" && node->type->name == c.expected_type;
    }
    EXPECT_TRUE(found_native) << c.id;
    ASSERT_NE(lowered.output()->input("Surface")->link, nullptr) << c.id;
  }
}

TEST(materialx_usdshade_reader, burley_full_reader_defaults_and_invalid_values)
{
  ColorSpaceManager::init_fallback_config();
  Stats stats;
  Profiler profiler;
  unique_ptr<Device> device = Device::create(DeviceInfo(), stats, profiler, true);
  Scene scene(SceneParams(), device.get());
  const auto create_material = [](const pxr::UsdStageRefPtr &stage) {
    const auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/Material"));
    auto bsdf = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/Material/Closure"));
    bsdf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_burley_diffuse_bsdf")));
    bsdf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    auto surface = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/Material/Surface"));
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
        .ConnectToSource(bsdf.ConnectableAPI(), pxr::TfToken("out"));
    material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
        .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out"));
    return material;
  };
  for (bool declared : {false, true}) {
    const auto stage = pxr::UsdStage::CreateInMemory();
    const auto material = create_material(stage);
    auto bsdf = pxr::UsdShadeShader(stage->GetPrimAtPath(pxr::SdfPath("/Looks/Material/Closure")));
    if (declared) {
      bsdf.CreateInput(pxr::TfToken("weight"), pxr::SdfValueTypeNames->Float);
      bsdf.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float);
      bsdf.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f);
      bsdf.CreateInput(pxr::TfToken("normal"), pxr::SdfValueTypeNames->Float3);
    }
    materialx::Graph source;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(source, &lowered));
    MaterialXDiffuseBsdfNode *native = nullptr;
    for (ShaderNode *node : lowered.nodes) {
      if (node->name == "Closure") { native = dynamic_cast<MaterialXDiffuseBsdfNode *>(node); }
    }
    ASSERT_NE(native, nullptr);
    EXPECT_EQ(native->get_method(), CLOSURE_BSDF_BURLEY_ID);
    EXPECT_FLOAT_EQ(native->get_closure_weight(), 1.0f);
    EXPECT_FLOAT_EQ(native->get_roughness(), 0.0f);
    const float3 color = native->get_color();
    EXPECT_FLOAT_EQ(color.x, 0.18f);
    EXPECT_FLOAT_EQ(color.y, 0.18f);
    EXPECT_FLOAT_EQ(color.z, 0.18f);
    lowered.finalize(&scene);
    ShaderInput *normal = native->input("Normal");
    ASSERT_NE(normal, nullptr);
    ASSERT_NE(normal->link, nullptr);
    EXPECT_EQ(normal->link->parent->type->name, "geometry");
    EXPECT_EQ(normal->link->name(), "Normal");
  }
  for (const char *port : {"weight", "roughness", "color", "normal"}) {
    for (int invalid : {0, 1, 2}) {
      const auto stage = pxr::UsdStage::CreateInMemory();
      const auto material = create_material(stage);
      auto bsdf = pxr::UsdShadeShader(stage->GetPrimAtPath(pxr::SdfPath("/Looks/Material/Closure")));
      const bool scalar = string(port) == "weight" || string(port) == "roughness";
      const pxr::SdfValueTypeName type = invalid == 0 ? pxr::SdfValueTypeNames->String :
          scalar ? pxr::SdfValueTypeNames->Float :
          string(port) == "color" ? pxr::SdfValueTypeNames->Color3f : pxr::SdfValueTypeNames->Float3;
      auto input = bsdf.CreateInput(pxr::TfToken(port), type);
      if (invalid == 1) { input.GetAttr().Block(); }
      if (invalid == 2) {
        const float nonfinite = std::numeric_limits<float>::infinity();
        if (scalar) { input.Set(nonfinite); }
        else { input.Set(pxr::GfVec3f(nonfinite, 0.0f, 0.0f)); }
      }
      materialx::Graph source;
      string error;
      EXPECT_FALSE(materialx::read_usdshade_graph(material, &source, &error))
          << port << " invalid mode " << invalid;
      EXPECT_FALSE(error.empty());
    }
  }
}

TEST(materialx_usdshade_reader, burley_full_reader_four_links)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Surface"));
  pxr::UsdShadeShader bsdf = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Closure"));
  pxr::UsdShadeShader weight = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Weight"));
  pxr::UsdShadeShader albedo = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Albedo"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  bsdf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_burley_diffuse_bsdf")));
  bsdf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  weight.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  weight.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  weight.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  albedo.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color3")));
  albedo.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.5f, 0.4f, 0.3f));
  albedo.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(bsdf.CreateInput(pxr::TfToken("weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(weight.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(bsdf.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(albedo.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(bsdf.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader roughness = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/TestMaterial/Roughness"));
  roughness.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  roughness.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.75f);
  roughness.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(bsdf.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(roughness.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader normal = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/TestMaterial/Normal"));
  normal.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector3")));
  normal.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(0.0f, 0.0f, 1.0f));
  normal.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  ASSERT_TRUE(bsdf.CreateInput(pxr::TfToken("normal"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(normal.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const materialx::Node *closure = nullptr;
  for (const materialx::Node &node : source.nodes) {
    closure = node.name == "Closure" ? &node : closure;
  }
  ASSERT_NE(closure, nullptr);
  ASSERT_EQ(closure->links.count("weight"), 1);
  ASSERT_EQ(closure->links.count("color"), 1);
  EXPECT_EQ(closure->outputs.at("out"), materialx::Type::SurfaceShader);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  MaterialXDiffuseBsdfNode *sss = nullptr;
  ShaderNode *value = nullptr;
  ShaderNode *color = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    sss = node->name == "Closure" ? dynamic_cast<MaterialXDiffuseBsdfNode *>(node) : sss;
    value = node->name == "Weight" ? node : value;
    color = node->name == "Albedo" ? node : color;
  }
  ASSERT_NE(sss, nullptr);
  ASSERT_NE(value, nullptr);
  ASSERT_NE(color, nullptr);
  ShaderInput *closure_weight = sss->input("ClosureWeight");
  ASSERT_NE(closure_weight, nullptr);
  EXPECT_EQ(closure_weight->link, value->output("Value"));
  EXPECT_EQ(sss->input("Color")->link, color->output("Color"));
  ASSERT_NE(sss->input("Roughness")->link, nullptr);
  EXPECT_EQ(sss->input("Roughness")->link->parent->name, "Roughness");
  ASSERT_NE(sss->input("Normal")->link, nullptr);
  ShaderNode *normal_convert = sss->input("Normal")->link->parent;
  ASSERT_EQ(normal_convert->type->name, "convert_vector_to_normal");
  ShaderInput *normal_vector = normal_convert->input("value_vector");
  ASSERT_NE(normal_vector, nullptr);
  ASSERT_NE(normal_vector->link, nullptr);
  EXPECT_EQ(normal_vector->link->parent->name, "Normal");
  ASSERT_NE(lowered.output()->input("Surface")->link, nullptr);
}

TEST(materialx_usdshade_reader, direct_subsurface_preserves_linked_weight_and_color)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Surface"));
  pxr::UsdShadeShader bsdf = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Closure"));
  pxr::UsdShadeShader weight = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Weight"));
  pxr::UsdShadeShader albedo = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Albedo"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  bsdf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_subsurface_bsdf")));
  bsdf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  weight.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  weight.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  weight.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  albedo.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color3")));
  albedo.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.5f, 0.4f, 0.3f));
  albedo.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(bsdf.CreateInput(pxr::TfToken("weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(weight.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(bsdf.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(albedo.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(bsdf.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const materialx::Node *closure = nullptr;
  for (const materialx::Node &node : source.nodes) {
    closure = node.name == "Closure" ? &node : closure;
  }
  ASSERT_NE(closure, nullptr);
  ASSERT_EQ(closure->links.count("weight"), 1);
  ASSERT_EQ(closure->links.count("color"), 1);
  EXPECT_EQ(closure->outputs.at("out"), materialx::Type::SurfaceShader);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  MaterialXSubsurfaceScatteringNode *sss = nullptr;
  ShaderNode *value = nullptr;
  ShaderNode *color = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    sss = node->name == "Closure" ? dynamic_cast<MaterialXSubsurfaceScatteringNode *>(node) : sss;
    value = node->name == "Weight" ? node : value;
    color = node->name == "Albedo" ? node : color;
  }
  ASSERT_NE(sss, nullptr);
  ASSERT_NE(value, nullptr);
  ASSERT_NE(color, nullptr);
  ShaderInput *closure_weight = sss->input("ClosureWeight");
  ASSERT_NE(closure_weight, nullptr);
  EXPECT_EQ(closure_weight->link, value->output("Value"));
  EXPECT_EQ(sss->input("Color")->link, color->output("Color"));
  ASSERT_NE(lowered.output()->input("Surface")->link, nullptr);
}

/* Batch 15 (next-subsurface-current585 L_NORMAL_Z): a literal world-space
 * normal on an ND_surface closure is seeded into the closure's Normal socket
 * through a constant vector; it used to be rejected by validate(). */
TEST(materialx_usdshade_reader, surface_closure_literal_normal_is_seeded)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Surface"));
  pxr::UsdShadeShader bsdf = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Closure"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  bsdf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_subsurface_bsdf")));
  bsdf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  bsdf.CreateInput(pxr::TfToken("weight"), pxr::SdfValueTypeNames->Float).Set(0.9f);
  bsdf.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.72f, 0.12f, 0.04f));
  bsdf.CreateInput(pxr::TfToken("radius"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(1.0f, 0.35f, 0.15f));
  bsdf.CreateInput(pxr::TfToken("anisotropy"), pxr::SdfValueTypeNames->Float).Set(0.12f);
  bsdf.CreateInput(pxr::TfToken("normal"), pxr::SdfValueTypeNames->Vector3f)
      .Set(pxr::GfVec3f(0.0f, 0.0f, 1.0f));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(bsdf.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered;
  string lower_error;
  ASSERT_TRUE(materialx::lower(source, &lowered, &lower_error)) << lower_error;
  MaterialXSubsurfaceScatteringNode *sss = nullptr;
  VectorMathNode *normal = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    sss = node->name == "Closure" ? dynamic_cast<MaterialXSubsurfaceScatteringNode *>(node) : sss;
    normal = node->name == "Closure.normal" ? dynamic_cast<VectorMathNode *>(node) : normal;
  }
  ASSERT_NE(sss, nullptr);
  ASSERT_NE(normal, nullptr);
  EXPECT_EQ(normal->get_vector1(), make_float3(0.0f, 0.0f, 1.0f));
  /* Cycles may insert its own vector->normal convert between the two. */
  const ShaderOutput *normal_link = sss->input("Normal")->link;
  ASSERT_NE(normal_link, nullptr);
  if (normal_link != normal->output("Vector")) {
    ASSERT_EQ(normal_link->parent->inputs.size(), 1);
    EXPECT_EQ(normal_link->parent->inputs[0]->link, normal->output("Vector"));
  }

  /* A literal tangent on a closure without a Tangent role stays rejected. */
  materialx::Graph tangent = source;
  for (materialx::Node &node : tangent.nodes) {
    if (node.name == "Closure") {
      node.vector3_inputs["tangent"] = make_float3(1.0f, 0.0f, 0.0f);
    }
  }
  ShaderGraph rejected;
  EXPECT_FALSE(materialx::lower(tangent, &rejected));
}

TEST(materialx_usdshade_reader, reads_and_lowers_generic_surface_sheen_zeltner)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Surface"));
  pxr::UsdShadeShader bsdf = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Sheen"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  bsdf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_sheen_bsdf")));
  bsdf.CreateInput(pxr::TfToken("mode"), pxr::SdfValueTypeNames->String).Set(string("zeltner"));
  bsdf.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.2f, 0.3f, 0.4f));
  bsdf.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float).Set(0.6f);
  bsdf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(bsdf.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_EQ(source.nodes[0].nodedef, "ND_sheen_bsdf");

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  SheenBsdfNode *sheen = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    sheen = node->name == "Sheen" ? dynamic_cast<SheenBsdfNode *>(node) : sheen;
  }
  ASSERT_NE(sheen, nullptr);
  EXPECT_EQ(sheen->get_distribution(), CLOSURE_BSDF_SHEEN_ID);
  EXPECT_FLOAT_EQ(sheen->get_roughness(), 0.6f);
}

TEST(materialx_usdshade_reader, reads_and_lowers_chiang_hair_bsdf_honest_subset)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Surface"));
  pxr::UsdShadeShader bsdf = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/ChiangHair"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  bsdf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_chiang_hair_bsdf")));
  bsdf.CreateInput(pxr::TfToken("roughness_R"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.09f, 0.2f));
  bsdf.CreateInput(pxr::TfToken("roughness_TT"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.0225f, 0.2f));
  bsdf.CreateInput(pxr::TfToken("roughness_TRT"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.36f, 0.2f));
  bsdf.CreateInput(pxr::TfToken("absorption_coefficient"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.2f, 0.3f, 0.4f));
  bsdf.CreateInput(pxr::TfToken("ior"), pxr::SdfValueTypeNames->Float).Set(1.6f);
  bsdf.CreateInput(pxr::TfToken("cuticle_angle"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  bsdf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(bsdf.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_FALSE(source.nodes.empty());
  ASSERT_EQ(source.nodes.back().nodedef, "ND_surface");

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  PrincipledHairBsdfNode *hair = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    hair = node->name == "ChiangHair" ? dynamic_cast<PrincipledHairBsdfNode *>(node) : hair;
  }
  ASSERT_NE(hair, nullptr);
  EXPECT_EQ(hair->get_model(), NODE_PRINCIPLED_HAIR_CHIANG);
  EXPECT_EQ(hair->get_parametrization(), NODE_PRINCIPLED_HAIR_DIRECT_ABSORPTION);
  EXPECT_EQ(hair->get_absorption_coefficient(), make_float3(0.2f, 0.3f, 0.4f));
}

TEST(materialx_usdshade_reader, reads_but_rejects_chiang_hair_divergent_per_lobe_roughness)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Surface"));
  pxr::UsdShadeShader bsdf = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/ChiangHair"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  bsdf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_chiang_hair_bsdf")));
  bsdf.CreateInput(pxr::TfToken("roughness_R"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.09f, 0.2f));
  bsdf.CreateInput(pxr::TfToken("roughness_TT"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.04f, 0.2f));
  bsdf.CreateInput(pxr::TfToken("roughness_TRT"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.36f, 0.2f));
  bsdf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(bsdf.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_EQ(source.nodes.size(), 2);
  EXPECT_EQ(source.nodes[0].name, "ChiangHair");
  EXPECT_EQ(source.nodes[0].nodedef, "ND_chiang_hair_bsdf");
  EXPECT_FALSE(materialx::validate(source));
}

TEST(materialx_usdshade_reader, reads_lama_conductor_sdk_signed_anisotropy_alpha_literals)
{
  /* Installed SDK NG_lama_conductor: delta=(a>=0)?(1-r):r,
   * alpha_y=max(clamp(r+a*delta,0,1)^2,1e-6). Literal expected
   * values are independent of the reader implementation. */
  struct Case { float roughness, anisotropy, x, y; };
  for (const Case c : {Case{.24f,.35f,.0576f,.256036f},
                      Case{.24f,-.35f,.0576f,.024336f},
                      Case{.6f,.35f,.36f,.5476f},
                      Case{.6f,-.35f,.36f,.1521f},
                      Case{0.f,1.f,.000001f,1.f}}) {
    SCOPED_TRACE(testing::Message() << c.roughness << ":" << c.anisotropy);
    const auto stage=pxr::UsdStage::CreateInMemory();
    const auto material=pxr::UsdShadeMaterial::Define(stage,pxr::SdfPath("/Looks/Signed"));
    auto surface=pxr::UsdShadeShader::Define(stage,pxr::SdfPath("/Looks/Signed/Surface"));
    auto bsdf=pxr::UsdShadeShader::Define(stage,pxr::SdfPath("/Looks/Signed/Conductor"));
    bsdf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_lama_conductor")));
    bsdf.CreateInput(pxr::TfToken("fresnelMode"),pxr::SdfValueTypeNames->Int).Set(1);
    bsdf.CreateInput(pxr::TfToken("roughness"),pxr::SdfValueTypeNames->Float).Set(c.roughness);
    bsdf.CreateInput(pxr::TfToken("anisotropy"),pxr::SdfValueTypeNames->Float).Set(c.anisotropy);
    bsdf.CreateOutput(pxr::TfToken("out"),pxr::SdfValueTypeNames->Token);
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("bsdf"),pxr::SdfValueTypeNames->Token)
                    .ConnectToSource(bsdf.ConnectableAPI(),pxr::TfToken("out")));
    surface.CreateOutput(pxr::TfToken("out"),pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(),pxr::TfToken("out")));
    materialx::Graph source; string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material,&source,&error)) << error;
    const auto original=std::find_if(source.nodes.begin(),source.nodes.end(),
        [](const materialx::Node &node){ return node.name=="Conductor"; });
    ASSERT_NE(original,source.nodes.end());
    ASSERT_TRUE(original->vector2_inputs.contains("roughness"));
    EXPECT_NEAR(original->vector2_inputs.at("roughness").x,c.x,1e-7f);
    EXPECT_NEAR(original->vector2_inputs.at("roughness").y,c.y,1e-7f);
  }
}

TEST(materialx_usdshade_reader, reads_lama_sdk_anisotropy_zero_half_and_boundary_alpha_literals)
{
  /* SDK mx_ifgreatereq_float compares anisotropy >= 0, selecting 1-r or r.
   * The two frozen Lama graphs use the same signed delta. Literal expected
   * axes catch the old r<=.5 / anisotropy-squared branch and endpoint errors. */
  struct Case {
    float roughness, anisotropy, alpha_x, alpha_y;
  };
  const Case cases[] = {
      {.16f, 0.0f, .0256f, .0256f},
      {.24f, 0.0f, .0576f, .0576f},
      {.5f, .35f, .25f, .455625f},
      {.5f, -.35f, .25f, .105625f},
      {.5f, 0.0f, .25f, .25f},
      {.6f, .25f, .36f, .49f},
      {.6f, -.35f, .36f, .1521f},
      {.6f, 0.0f, .36f, .36f},
      {.24f, 1.0f, .0576f, 1.0f},
      {.24f, -1.0f, .0576f, 1.0e-6f},
      {0.0f, -1.0f, 1.0e-6f, 1.0e-6f},
      {0.0f, 0.0f, 1.0e-6f, 1.0e-6f},
      {1.0f, 1.0f, 1.0f, 1.0f},
      {1.0f, -1.0f, 1.0f, 1.0e-6f},
      {1.0f, 0.0f, 1.0f, 1.0f}};
  for (const char *nodedef : {"ND_lama_conductor", "ND_lama_iridescence"}) {
    for (const Case &c : cases) {
      SCOPED_TRACE(testing::Message() << nodedef << ":" << c.roughness << ":"
                                     << c.anisotropy);
      const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
      ASSERT_TRUE(stage);
      const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
          stage, pxr::SdfPath("/Looks/LamaSdkAlpha"));
      pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
          stage, pxr::SdfPath("/Looks/LamaSdkAlpha/Surface"));
      pxr::UsdShadeShader bsdf = pxr::UsdShadeShader::Define(
          stage, pxr::SdfPath("/Looks/LamaSdkAlpha/Original"));
      bsdf.CreateIdAttr(pxr::VtValue(pxr::TfToken(nodedef)));
      if (string(nodedef) == "ND_lama_conductor") {
        bsdf.CreateInput(pxr::TfToken("fresnelMode"), pxr::SdfValueTypeNames->Int).Set(1);
      }
      bsdf.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float)
          .Set(c.roughness);
      bsdf.CreateInput(pxr::TfToken("anisotropy"), pxr::SdfValueTypeNames->Float)
          .Set(c.anisotropy);
      bsdf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
      surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
      ASSERT_TRUE(surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
                      .ConnectToSource(bsdf.ConnectableAPI(), pxr::TfToken("out")));
      surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
      ASSERT_TRUE(material.CreateSurfaceOutput().ConnectToSource(
          surface.ConnectableAPI(), pxr::TfToken("out")));
      materialx::Graph source;
      string error;
      ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
      const auto original = std::find_if(
          source.nodes.begin(), source.nodes.end(), [](const materialx::Node &node) {
            return node.name == "Original";
          });
      ASSERT_NE(original, source.nodes.end());
      ASSERT_TRUE(original->vector2_inputs.contains("roughness"));
      EXPECT_NEAR(original->vector2_inputs.at("roughness").x, c.alpha_x, 1e-7f);
      EXPECT_NEAR(original->vector2_inputs.at("roughness").y, c.alpha_y, 1e-7f);
      /* Reader endpoints do not claim admission through the separate native
       * conductor 10:1 alpha-ratio limit. */
    }
  }
}

TEST(materialx_usdshade_reader, reads_and_lowers_sheen_bsdf_conty_kulla_and_default_mode)
{
  /* Cycles previously refused ND_sheen_bsdf's default mode. Both an
   * explicit "conty_kulla" and an unauthored mode now lower to the microfiber
   * sheen approximation through the real USDShade reader, with the
   * energy-matched Conty-Kulla -> microfiber roughness remap. */
  for (const bool explicit_mode : {true, false}) {
    SCOPED_TRACE(explicit_mode);
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/ContyKulla"));
    pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/ContyKulla/Surface"));
    pxr::UsdShadeShader bsdf = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/ContyKulla/Sheen"));
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    bsdf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_sheen_bsdf")));
    if (explicit_mode) {
      bsdf.CreateInput(pxr::TfToken("mode"), pxr::SdfValueTypeNames->String)
          .Set(string("conty_kulla"));
    }
    bsdf.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
        .Set(pxr::GfVec3f(0.2f, 0.3f, 0.4f));
    bsdf.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float).Set(0.6f);
    bsdf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
                    .ConnectToSource(bsdf.ConnectableAPI(), pxr::TfToken("out")));
    const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph source;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(source, &lowered, &error)) << error;
    SheenBsdfNode *sheen = nullptr;
    for (ShaderNode *node : lowered.nodes) {
      sheen = sheen ? sheen : dynamic_cast<SheenBsdfNode *>(node);
    }
    ASSERT_NE(sheen, nullptr);
    EXPECT_EQ(sheen->get_distribution(), CLOSURE_BSDF_SHEEN_ID);
    EXPECT_NEAR(sheen->get_roughness(), 0.658020f, 1e-5f); /* 0.7019 + 0.0859 * ln(0.6) */
  }
}

TEST(materialx_usdshade_reader, multiply_bsdfc_non_uniform_tint_lowers_per_channel)
{
  for (const char *leaf_id : {"ND_oren_nayar_diffuse_bsdf", "ND_burley_diffuse_bsdf"}) {
    for (const bool connected : {false, true}) {
      SCOPED_TRACE(leaf_id);
      SCOPED_TRACE(connected);
      const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
      const pxr::UsdShadeMaterial material = multiply_bsdfc_material(stage, connected, leaf_id);
      materialx::Graph graph;
      string error;
      ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
      ShaderGraph lowered;
      ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;

      std::array<MaterialXDiffuseBsdfNode *, 3> channels = {nullptr, nullptr, nullptr};
      for (ShaderNode *node : lowered.nodes) {
        for (int c = 0; c < 3; c++) {
          if (node->name == "Multiply.channel" + std::to_string(c)) {
            channels[size_t(c)] = dynamic_cast<MaterialXDiffuseBsdfNode *>(node);
          }
        }
      }
      const float tint[3] = {0.2f, 0.5f, 0.9f};
      const float color[3] = {0.5f, 0.6f, 0.7f};
      for (int c = 0; c < 3; c++) {
        SCOPED_TRACE(c);
        MaterialXDiffuseBsdfNode *channel = channels[size_t(c)];
        ASSERT_NE(channel, nullptr);
        /* Colour masked to channel c, roughness and method unchanged. */
        const float3 masked = channel->get_color();
        EXPECT_FLOAT_EQ(c == 0 ? masked.x : c == 1 ? masked.y : masked.z, color[c]);
        EXPECT_EQ((c == 0 ? 0.0f : masked.x) + (c == 1 ? 0.0f : masked.y) +
                      (c == 2 ? 0.0f : masked.z),
                  0.0f);
        EXPECT_FLOAT_EQ(channel->get_roughness(), 0.4f);
        if (connected) {
          ShaderOutput *weight = channel->input("ClosureWeight")->link;
          ASSERT_NE(weight, nullptr);
          EXPECT_NE(dynamic_cast<SeparateColorNode *>(weight->parent), nullptr);
          EXPECT_EQ(string(weight->name().c_str()), c == 0 ? "Red" : c == 1 ? "Green" : "Blue");
        }
        else {
          EXPECT_FLOAT_EQ(channel->get_closure_weight(), tint[c]);
          EXPECT_EQ(channel->input("ClosureWeight")->link, nullptr);
        }
      }
    }
  }
}

TEST(materialx_usdshade_reader, multiply_bsdfc_non_uniform_tint_requires_diffuse_leaf)
{
  /* Leaves with no unclamped per-closure weight socket keep failing closed. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  const pxr::UsdShadeMaterial material = multiply_bsdfc_material(stage, false, "ND_translucent_bsdf");
  pxr::UsdShadeShader(stage->GetPrimAtPath(pxr::SdfPath("/Looks/MultiplyBsdfC/Leaf")))
      .GetPrim()
      .RemoveProperty(pxr::TfToken("inputs:roughness"));
  materialx::Graph graph;
  string error;
  const bool read = materialx::read_usdshade_graph(material, &graph, &error);
  if (read) {
    ShaderGraph lowered;
    EXPECT_FALSE(materialx::lower(graph, &lowered, &error));
  }
  EXPECT_FALSE(error.empty());
}

TEST(materialx_usdshade_reader, batch3_thin_walled_translucent_lowers_to_translucent)
{
  Batch3Surface s = batch3_surface("ND_translucent_bsdf");
  s.closure.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.8f, 0.6f, 0.4f));
  s.surface.CreateInput(pxr::TfToken("thin_walled"), pxr::SdfValueTypeNames->Bool).Set(true);

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(s.material, &source, &error)) << error;
  ASSERT_TRUE(materialx::validate(source));
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  TranslucentBsdfNode *translucent = batch3_find<TranslucentBsdfNode>(lowered, "Closure");
  ASSERT_NE(translucent, nullptr);
  EXPECT_FLOAT_EQ(translucent->get_color().x, 0.8f);
  EXPECT_FLOAT_EQ(translucent->get_color().z, 0.4f);
}

TEST(materialx_usdshade_reader, batch3_thin_walled_still_rejects_refracting_dielectric)
{
  Batch3Surface s = batch3_surface("ND_dielectric_bsdf");
  s.closure.CreateInput(pxr::TfToken("scatter_mode"), pxr::SdfValueTypeNames->String)
      .Set(std::string("RT"));
  s.surface.CreateInput(pxr::TfToken("thin_walled"), pxr::SdfValueTypeNames->Bool).Set(true);

  materialx::Graph source;
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(s.material, &source, &error));
  EXPECT_NE(error.find("thin_walled"), string::npos) << error;
}

TEST(materialx_graph, batch3_thin_walled_validate_rejects_subsurface_tree)
{
  materialx::Node sss;
  sss.name = "Sss";
  sss.nodedef = "ND_subsurface_bsdf";
  sss.outputs["out"] = materialx::Type::SurfaceShader;
  materialx::Node translucent;
  translucent.name = "Translucent";
  translucent.nodedef = "ND_translucent_bsdf";
  translucent.outputs["out"] = materialx::Type::SurfaceShader;
  materialx::Node surface;
  surface.name = "Surface";
  surface.nodedef = "ND_surface";
  surface.int_inputs["thin_walled"] = 1;
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  surface.links["bsdf"] = {"Translucent", "out", materialx::Type::SurfaceShader};
  EXPECT_TRUE(materialx::validate({{translucent, surface}}));
  surface.links["bsdf"] = {"Sss", "out", materialx::Type::SurfaceShader};
  EXPECT_FALSE(materialx::validate({{sss, surface}}));
}

TEST(materialx_usdshade_reader, batch3_oren_nayar_energy_compensation_lowers_to_cycles_oren_nayar)
{
  Batch3Surface s = batch3_surface("ND_oren_nayar_diffuse_bsdf");
  s.closure.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.8f, 0.8f, 0.8f));
  s.closure.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  s.closure.CreateInput(pxr::TfToken("energy_compensation"), pxr::SdfValueTypeNames->Bool)
      .Set(true);

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(s.material, &source, &error)) << error;
  ASSERT_TRUE(materialx::validate(source));
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  MaterialXDiffuseBsdfNode *diffuse = batch3_find<MaterialXDiffuseBsdfNode>(lowered, "Closure");
  ASSERT_NE(diffuse, nullptr);
  EXPECT_FLOAT_EQ(diffuse->get_roughness(), 0.5f);
  EXPECT_FLOAT_EQ(diffuse->get_color().y, 0.8f);
}

TEST(materialx_usdshade_reader, batch3_generalized_schlick_lowers_to_f82_tint_conductor)
{
  Batch3Surface s = batch3_surface("ND_generalized_schlick_bsdf");
  s.closure.CreateInput(pxr::TfToken("color0"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.9f, 0.6f, 0.3f));
  s.closure.CreateInput(pxr::TfToken("color82"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.5f, 0.75f, 1.0f));
  s.closure.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.4f, 0.4f));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(s.material, &source, &error)) << error;
  ASSERT_TRUE(materialx::validate(source));
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  MaterialXMetallicBsdfNode *metallic = batch3_find<MaterialXMetallicBsdfNode>(lowered, "Closure");
  ASSERT_NE(metallic, nullptr);
  EXPECT_EQ(metallic->get_fresnel_type(), CLOSURE_BSDF_F82_CONDUCTOR);
  EXPECT_EQ(metallic->get_distribution(), CLOSURE_BSDF_MICROFACET_MULTI_GGX_ID);
  EXPECT_FLOAT_EQ(metallic->get_color().x, 0.9f);
  EXPECT_FLOAT_EQ(metallic->get_color().z, 0.3f);
  EXPECT_FLOAT_EQ(metallic->get_edge_tint().x, 0.5f);
  EXPECT_FLOAT_EQ(metallic->get_edge_tint().y, 0.75f);
  EXPECT_FLOAT_EQ(metallic->get_alpha_x(), 0.4f);
  EXPECT_FLOAT_EQ(metallic->get_alpha_y(), 0.4f);
}

TEST(materialx_usdshade_reader, batch3_generalized_schlick_weight_mixes_with_null_closure)
{
  Batch3Surface s = batch3_surface("ND_generalized_schlick_bsdf");
  s.closure.CreateInput(pxr::TfToken("weight"), pxr::SdfValueTypeNames->Float).Set(0.25f);

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(s.material, &source, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  MaterialXMetallicBsdfNode *metallic = batch3_find<MaterialXMetallicBsdfNode>(lowered, "Closure.weighted_metallic");
  ASSERT_NE(metallic, nullptr);
  EXPECT_FLOAT_EQ(metallic->get_color().x, 1.0f);
  EXPECT_FLOAT_EQ(metallic->get_edge_tint().x, 1.0f);
  MixClosureNode *mix = batch3_find<MixClosureNode>(lowered, "Closure");
  ASSERT_NE(mix, nullptr);
  EXPECT_FLOAT_EQ(mix->get_fac(), 0.25f);
}

TEST(materialx_graph, batch3_generalized_schlick_rejects_non_f82_subset)
{
  materialx::Node schlick;
  schlick.name = "Schlick";
  schlick.nodedef = "ND_generalized_schlick_bsdf";
  schlick.outputs["out"] = materialx::Type::SurfaceShader;
  materialx::Node surface;
  surface.name = "Surface";
  surface.nodedef = "ND_surface";
  surface.links["bsdf"] = {"Schlick", "out", materialx::Type::SurfaceShader};
  surface.outputs["out"] = materialx::Type::SurfaceShader;
  EXPECT_TRUE(materialx::validate({{schlick, surface}}));

  const auto rejects = [&](const std::function<void(materialx::Node &)> &edit) {
    materialx::Node bad = schlick;
    edit(bad);
    return !materialx::validate({{bad, surface}});
  };
  EXPECT_TRUE(rejects([](materialx::Node &n) { n.color3_inputs["color90"] = make_float3(0.5f, 1, 1); }));
  EXPECT_TRUE(rejects([](materialx::Node &n) { n.inputs["exponent"] = 4.0f; }));
  EXPECT_TRUE(rejects([](materialx::Node &n) { n.string_inputs["scatter_mode"] = "RT"; }));
  EXPECT_TRUE(rejects([](materialx::Node &n) { n.inputs["thinfilm_thickness"] = 500.0f; }));
  EXPECT_TRUE(rejects([](materialx::Node &n) { n.color3_inputs["color0"] = make_float3(1.5f, 0, 0); }));
  EXPECT_TRUE(rejects([](materialx::Node &n) { n.inputs["weight"] = 2.0f; }));
  EXPECT_TRUE(rejects([](materialx::Node &n) {
    n.links["color0"] = {"Surface", "out", materialx::Type::Color3};
  }));
  /* The BSDF-typed flavor is not lowered (only the ND_surface closure path is). */
  EXPECT_TRUE(rejects([](materialx::Node &n) { n.outputs["out"] = materialx::Type::BSDF; }));
}

TEST(materialx_usdshade_reader, batch3_chiang_hair_default_roughness_lowers_approximately)
{
  Batch3Surface s = batch3_surface("ND_chiang_hair_bsdf");
  s.closure.CreateInput(pxr::TfToken("tint_R"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(1.0f, 1.0f, 1.0f));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(s.material, &source, &error)) << error;
  ASSERT_TRUE(materialx::validate(source));
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  PrincipledHairBsdfNode *hair = batch3_find<PrincipledHairBsdfNode>(lowered, "Closure");
  ASSERT_NE(hair, nullptr);
  EXPECT_EQ(hair->get_model(), NODE_PRINCIPLED_HAIR_CHIANG);
  EXPECT_GT(hair->get_roughness(), 0.0f);
  EXPECT_GT(hair->get_radial_roughness(), 0.0f);
}

TEST(materialx_usdshade_reader, batch3_chiang_hair_still_rejects_non_white_lobe_tint)
{
  /* Cycles' Chiang closure has no per-lobe tint. */
  Batch3Surface s = batch3_surface("ND_chiang_hair_bsdf");
  s.closure.CreateInput(pxr::TfToken("tint_R"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.1f, 0.1f, 0.1f));

  materialx::Graph source;
  string error;
  const bool read = materialx::read_usdshade_graph(s.material, &source, &error);
  EXPECT_FALSE(read && materialx::validate(source));
}

TEST(materialx_usdshade_reader, batch3_chiang_hair_explicit_default_roughness_triple_lowers)
{
  /* Shape the add-on's MaterialX->USD conversion actually authors. */
  Batch3Surface s = batch3_surface("ND_chiang_hair_bsdf");
  s.closure.CreateInput(pxr::TfToken("roughness_R"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.1f, 0.1f));
  s.closure.CreateInput(pxr::TfToken("roughness_TT"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.05f, 0.05f));
  s.closure.CreateInput(pxr::TfToken("roughness_TRT"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.2f, 0.2f));
  s.closure.CreateInput(pxr::TfToken("ior"), pxr::SdfValueTypeNames->Float).Set(1.55f);
  s.closure.CreateInput(pxr::TfToken("cuticle_angle"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  s.closure.CreateInput(pxr::TfToken("absorption_coefficient"), pxr::SdfValueTypeNames->Vector3f)
      .Set(pxr::GfVec3f(0.0f, 0.0f, 0.0f));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(s.material, &source, &error)) << error;
  ASSERT_TRUE(materialx::validate(source));
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  ASSERT_NE(batch3_find<PrincipledHairBsdfNode>(lowered, "Closure"), nullptr);

  /* A non-default triple off the Cycles ratios is still refused. */
  s.closure.GetInput(pxr::TfToken("roughness_TT")).Set(pxr::GfVec2f(0.06f, 0.05f));
  materialx::Graph off;
  const bool read = materialx::read_usdshade_graph(s.material, &off, &error);
  EXPECT_FALSE(read && materialx::validate(off));
}

/* ND_lama_sss: some exporters declare every
 * nodedef input, including an UNVALUED "uniform string inputs:sssSubset";
 * that is the default "" and must not be refused as a non-default value. A
 * valued non-empty subset is still refused. */
TEST(materialx_usdshade_reader, lama_sss_unvalued_subset_is_default)
{
  for (const int mode : {0, 1, 2}) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/LamaSSS"));
    pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/LamaSSS/Surface"));
    pxr::UsdShadeShader sss = pxr::UsdShadeShader::Define(stage,
                                                          pxr::SdfPath("/Looks/LamaSSS/SSS"));
    sss.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_lama_sss")));
    sss.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
        .Set(pxr::GfVec3f(0.2f, 0.2f, 0.2f));
    sss.CreateInput(pxr::TfToken("sssRadius"), pxr::SdfValueTypeNames->Color3f)
        .Set(pxr::GfVec3f(0.1f, 0.1f, 0.1f));
    sss.CreateInput(pxr::TfToken("sssScale"), pxr::SdfValueTypeNames->Float).Set(1.0f);
    sss.CreateInput(pxr::TfToken("sssUnitLength"), pxr::SdfValueTypeNames->Float).Set(0.00328f);
    sss.CreateInput(pxr::TfToken("sssIOR"), pxr::SdfValueTypeNames->Float).Set(1.0f);
    sss.CreateInput(pxr::TfToken("sssMode"), pxr::SdfValueTypeNames->Int).Set(0);
    pxr::UsdShadeInput subset = sss.CreateInput(pxr::TfToken("sssSubset"),
                                                pxr::SdfValueTypeNames->String);
    if (mode == 1) {
      subset.Set(string(""));
    }
    else if (mode == 2) {
      subset.Set(string("subsetA"));
    }
    sss.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
                    .ConnectToSource(sss.ConnectableAPI(), pxr::TfToken("out")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(material.CreateSurfaceOutput()
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
    materialx::Graph graph;
    string error;
    const bool read = materialx::read_usdshade_graph(material, &graph, &error);
    if (mode == 2) {
      EXPECT_FALSE(read);
      EXPECT_NE(error.find("sssSubset"), string::npos) << error;
      continue;
    }
    ASSERT_TRUE(read) << mode << ": " << error;
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
    MaterialXSubsurfaceScatteringNode *bssrdf = nullptr;
    for (ShaderNode *node : lowered.nodes) {
      if (auto *candidate = dynamic_cast<MaterialXSubsurfaceScatteringNode *>(node)) {
        bssrdf = candidate;
      }
    }
    ASSERT_NE(bssrdf, nullptr);
    EXPECT_FLOAT_EQ(bssrdf->get_scale(), 1.0f);
    EXPECT_FLOAT_EQ(bssrdf->get_radius().x, 0.1f * 0.00328f);
    EXPECT_EQ(bssrdf->get_color(), make_float3(0.2f, 0.2f, 0.2f));
  }
}

/* Batch 36: a two-sided ND_surfacematerial with OpenPBR front and back
 * (the retained next-surfacematerial-current585-v1 back-surface graph shape) is
 * admitted; a non-unit or linked back geometry_opacity and an unsupported
 * non-default OpenPBR input stay refused.
 * The former MixClosure(Fac = Backfacing)
 * assertions are replaced -- the FRONT Principled (base_weight 1) drives Surface
 * on both faces; the back Principled (base_weight 0.5) is lowered but unconnected. */
TEST(materialx_usdshade_reader, two_sided_surfacematerial_admits_unit_opacity_open_pbr)
{
  for (const int variant : {0, 1, 2, 3, 4}) {
    /* 0: retained shape; 1: back geometry_opacity = 1.0 literal (admitted);
     * 2: back geometry_opacity = 0.5 (refused); 3: back geometry_opacity
     * linked (refused); 4: back transmission_weight = 0.5 (refused). */
    SCOPED_TRACE(variant);
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/BackSurfaceMaterial"));
    const auto shader = [&](const char *name) {
      return pxr::UsdShadeShader::Define(stage,
                                         material.GetPath().AppendChild(pxr::TfToken(name)));
    };
    pxr::UsdShadeShader front = shader("Front");
    front.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    front.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(1.0f);
    front.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    pxr::UsdShadeShader back = shader("Back");
    back.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    back.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(0.5f);
    back.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    if (variant == 1 || variant == 2) {
      back.CreateInput(pxr::TfToken("geometry_opacity"), pxr::SdfValueTypeNames->Float)
          .Set(variant == 1 ? 1.0f : 0.5f);
    }
    if (variant == 3) {
      pxr::UsdShadeShader value = shader("Opacity");
      value.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
      value.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(1.0f);
      value.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
      ASSERT_TRUE(back.CreateInput(pxr::TfToken("geometry_opacity"), pxr::SdfValueTypeNames->Float)
                      .ConnectToSource(value.ConnectableAPI(), pxr::TfToken("out")));
    }
    if (variant == 4) {
      back.CreateInput(pxr::TfToken("transmission_weight"), pxr::SdfValueTypeNames->Float)
          .Set(0.5f);
    }
    pxr::UsdShadeShader surface_material = shader("SurfaceMaterial");
    surface_material.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surfacematerial")));
    ASSERT_TRUE(surface_material
                    .CreateInput(pxr::TfToken("surfaceshader"), pxr::SdfValueTypeNames->Token)
                    .ConnectToSource(front.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(surface_material
                    .CreateInput(pxr::TfToken("backsurfaceshader"), pxr::SdfValueTypeNames->Token)
                    .ConnectToSource(back.ConnectableAPI(), pxr::TfToken("out")));
    surface_material.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(material.CreateSurfaceOutput().ConnectToSource(surface_material.ConnectableAPI(),
                                                               pxr::TfToken("out")));

    materialx::Graph graph;
    string error;
    const bool read = materialx::read_usdshade_graph(material, &graph, &error);
    if (variant >= 2) {
      EXPECT_FALSE(read);
      EXPECT_NE(error.find("ND_surfacematerial backsurfaceshader"), string::npos) << error;
      EXPECT_TRUE(graph.nodes.empty());
      continue;
    }
    ASSERT_TRUE(read) << error;
    ASSERT_TRUE(materialx::validate(graph));
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
    b53_expect_no_backfacing_split(lowered);
    PrincipledBsdfNode *front_bsdf = nullptr;
    PrincipledBsdfNode *back_bsdf = nullptr;
    int principled = 0;
    for (ShaderNode *node : lowered.nodes) {
      EXPECT_EQ(dynamic_cast<MixClosureNode *>(node), nullptr) << node->name;
      if (auto *bsdf = dynamic_cast<PrincipledBsdfNode *>(node)) {
        principled++;
        front_bsdf = node->name == "Front" ? bsdf : front_bsdf;
        back_bsdf = node->name == "Back" ? bsdf : back_bsdf;
      }
    }
    EXPECT_EQ(principled, 2);
    ASSERT_NE(front_bsdf, nullptr);
    ASSERT_NE(back_bsdf, nullptr);
    EXPECT_FLOAT_EQ(back_bsdf->get_alpha(), 1.0f);
    ShaderInput *surface = lowered.output()->input("Surface");
    ASSERT_NE(surface->link, nullptr);
    EXPECT_EQ(surface->link->parent, front_bsdf);
    for (ShaderOutput *output : back_bsdf->outputs) {
      EXPECT_TRUE(output->links.empty()) << output->name();
    }
  }
}

/* Batch 36: OpenPBR is also a registered unit-opacity ND_mix_surfaceshader
 * operand (the same operand reader). */
TEST(materialx_usdshade_reader, mix_surfaceshader_admits_unit_opacity_open_pbr_operands)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/MixOpenPBR"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };
  pxr::UsdShadeShader fg = shader("Fg");
  fg.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  fg.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(1.0f, 0.0f, 0.0f));
  fg.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader bg = shader("Bg");
  bg.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  bg.CreateInput(pxr::TfToken("base_metalness"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  bg.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader mix = shader("Mix");
  mix.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_mix_surfaceshader")));
  ASSERT_TRUE(mix.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(fg.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(mix.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(bg.ConnectableAPI(), pxr::TfToken("out")));
  mix.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  mix.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(mix.ConnectableAPI(),
                                                                    pxr::TfToken("out")));
  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ASSERT_TRUE(materialx::validate(graph));
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
  ShaderInput *surface = lowered.output()->input("Surface");
  ASSERT_NE(surface->link, nullptr);
  auto *mix_node = dynamic_cast<MixClosureNode *>(surface->link->parent);
  ASSERT_NE(mix_node, nullptr);
  EXPECT_FLOAT_EQ(mix_node->get_fac(), 0.25f);
  auto *bg_bsdf = dynamic_cast<PrincipledBsdfNode *>(mix_node->input("Closure1")->link->parent);
  auto *fg_bsdf = dynamic_cast<PrincipledBsdfNode *>(mix_node->input("Closure2")->link->parent);
  ASSERT_NE(bg_bsdf, nullptr);
  ASSERT_NE(fg_bsdf, nullptr);
  EXPECT_FLOAT_EQ(bg_bsdf->get_metallic(), 1.0f);
  EXPECT_EQ(fg_bsdf->get_base_color(), make_float3(1.0f, 0.0f, 0.0f));
}

/* Batch 51 item 1 (findings chiang-hair-curves-20261122 B4): a linked chiang `normal`
 * is refused by name in the reader (Cycles' Principled Hair BSDF has no Normal input)
 * instead of reaching lower(), where it was connected to a null socket. */
TEST(materialx_usdshade_reader, b51_rejects_chiang_hair_linked_normal_by_name)
{
  const string usda = b51_chiang_usda(
      "   float3 inputs:normal.connect = </Looks/Material/n.outputs:out>\n",
      "  def Shader \"n\" {\n"
      "   uniform token info:id = \"ND_constant_vector3\"\n"
      "   float3 inputs:value = (0, 0, 1)\n"
      "   float3 outputs:out\n"
      "  }\n");
  materialx::Graph graph;
  string error;
  EXPECT_FALSE(b51_read_usda(usda, &graph, &error));
  EXPECT_NE(error.find("ND_chiang_hair_bsdf"), string::npos) << error;
  EXPECT_NE(error.find("normal"), string::npos) << error;
  EXPECT_NE(error.find("Normal input"), string::npos) << error;
}

/* Batch 51 item 4: the importer writes the ND_lama_diffuse nodedef default
 * energyCompensation = 1.0. It (and an unauthored value) now reads and lowers to the
 * compensated Oren-Nayar closure; a fractional value is still refused by name. */
TEST(materialx_usdshade_reader, b51_reads_lama_diffuse_default_energy_compensation)
{
  for (const string energy : {string("   float inputs:energyCompensation = 1\n"), string()}) {
    const string usda = lineage_material(
        "/Looks/Material/surface.outputs:out",
        "  def Shader \"diffuse\" {\n"
        "   uniform token info:id = \"ND_lama_diffuse\"\n"
        "   color3f inputs:color = (0.4, 0.2, 0.1)\n"
        "   float inputs:roughness = 0.6\n" +
            energy +
            "   token outputs:out\n"
            "  }\n"
            "  def Shader \"surface\" {\n"
            "   uniform token info:id = \"ND_surface\"\n"
            "   token inputs:bsdf.connect = </Looks/Material/diffuse.outputs:out>\n"
            "   token outputs:out\n"
            "  }\n");
    ShaderGraph lowered;
    string error;
    ASSERT_TRUE(lineage_lower_usda(usda, &lowered, &error)) << energy << error;
    MaterialXDiffuseBsdfNode *diffuse = dynamic_cast<MaterialXDiffuseBsdfNode *>(
        lineage_find(lowered, "diffuse"));
    ASSERT_NE(diffuse, nullptr) << energy;
    EXPECT_FLOAT_EQ(diffuse->get_roughness(), 0.18f) << energy;
    EXPECT_FLOAT_EQ(diffuse->get_color().x, 0.4f) << energy;
  }
  const string fractional = lineage_material(
      "/Looks/Material/surface.outputs:out",
      "  def Shader \"diffuse\" {\n"
      "   uniform token info:id = \"ND_lama_diffuse\"\n"
      "   float inputs:energyCompensation = 0.5\n"
      "   token outputs:out\n"
      "  }\n"
      "  def Shader \"surface\" {\n"
      "   uniform token info:id = \"ND_surface\"\n"
      "   token inputs:bsdf.connect = </Looks/Material/diffuse.outputs:out>\n"
      "   token outputs:out\n"
      "  }\n");
  materialx::Graph graph;
  string error;
  EXPECT_FALSE(b51_read_usda(fractional, &graph, &error));
  EXPECT_NE(error.find("energyCompensation"), string::npos) << error;
}

/* Batch 54 item 5 (b85x P3 E2 == E4): ND_lama_diffuse energyCompensation 0 selects
 * MaterialX 1.39.4's uncompensated oren_nayar_diffuse_bsdf (bxdf/lama/lama_diffuse.mtlx
 * mix bg). Cycles has only the compensated Oren-Nayar closure (kernel/closure/
 * bsdf_oren_nayar.h always adds the multi-scatter term), so 0 at roughness > 0 lowered to
 * the compensated lobe -- refused by name now. At roughness 0 both MaterialX lobes are
 * Lambert and Cycles also dispatches to Lambert, so 0 stays exact and admitted (the
 * certified q8ec0 contracts all use the unauthored roughness 0). */
TEST(materialx_usdshade_reader, b54_lama_diffuse_energy_compensation_zero_refused_when_rough)
{
  for (const char *roughness : {"1", "0.6", "0.001"}) {
    SCOPED_TRACE(roughness);
    materialx::Graph graph;
    string error;
    EXPECT_FALSE(b51_read_usda(
        b54_lama_diffuse_usda("     uniform float inputs:energyCompensation = 0\n",
                              string("     float inputs:roughness = ") + roughness + "\n"),
        &graph,
        &error));
    EXPECT_NE(error.find("ND_lama_diffuse"), string::npos) << error;
    EXPECT_NE(error.find("energyCompensation"), string::npos) << error;
    EXPECT_NE(error.find("uncompensated"), string::npos) << error;
    EXPECT_TRUE(graph.nodes.empty());
  }
  /* Roughness 0 (authored, or unauthored = nodedef default 0) and compensation 1 lower. */
  struct Case {
    string energy, roughness;
    float expected_roughness;
  };
  const Case admitted[] = {
      {"     uniform float inputs:energyCompensation = 0\n", "     float inputs:roughness = 0\n", 0.0f},
      {"     uniform float inputs:energyCompensation = 0\n", "", 0.0f},
      {"     uniform float inputs:energyCompensation = 1\n", "     float inputs:roughness = 1\n", 0.5f},
      {"", "     float inputs:roughness = 1\n", 0.5f},
  };
  for (const Case &c : admitted) {
    SCOPED_TRACE(c.energy + c.roughness);
    ShaderGraph lowered;
    string error;
    ASSERT_TRUE(lineage_lower_usda(b54_lama_diffuse_usda(c.energy, c.roughness), &lowered, &error))
        << error;
    MaterialXDiffuseBsdfNode *diffuse = dynamic_cast<MaterialXDiffuseBsdfNode *>(
        lineage_find(lowered, "root__under_test"));
    ASSERT_NE(diffuse, nullptr);
    EXPECT_FLOAT_EQ(diffuse->get_roughness(), c.expected_roughness);
  }
}

CCL_NAMESPACE_END
