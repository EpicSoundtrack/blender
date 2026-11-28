/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* SURFACE MODELS family reader tests, moved verbatim from
 * materialx_usdshade_reader_test.cpp (phase3n step 14). Two of the
 * repository reference-expected failures live here (the exact
 * translation passthrough pair) and keep failing under their
 * unchanged printed names. Suite names are unchanged so the
 * fail-set names stay stable. */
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










struct GltfSheenStage {
  pxr::UsdStageRefPtr stage;
  pxr::UsdShadeMaterial material;
  pxr::UsdShadeShader translate;
  pxr::UsdShadeShader gltf;
};

GltfSheenStage gltf_sheen_stage(const bool with_translate)
{
  GltfSheenStage s;
  s.stage = pxr::UsdStage::CreateInMemory();
  s.material = pxr::UsdShadeMaterial::Define(s.stage, pxr::SdfPath("/Looks/SheenMat"));
  s.gltf = pxr::UsdShadeShader::Define(s.stage, pxr::SdfPath("/Looks/SheenMat/g"));
  s.gltf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_gltf_pbr_surfaceshader")));
  s.gltf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  if (with_translate) {
    s.translate = pxr::UsdShadeShader::Define(s.stage, pxr::SdfPath("/Looks/SheenMat/t"));
    s.translate.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_standard_surface_to_gltf_pbr")));
    s.translate.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
        .Set(pxr::GfVec3f(0.8f, 0.6f, 0.4f));
    s.translate.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
        .Set(0.36f);
    s.translate.CreateInput(pxr::TfToken("sheen_color"), pxr::SdfValueTypeNames->Color3f)
        .Set(pxr::GfVec3f(1.0f, 1.0f, 1.0f));
    s.translate.CreateInput(pxr::TfToken("sheen_roughness"), pxr::SdfValueTypeNames->Float)
        .Set(0.3f);
    for (const char *name : {"base_color_out", "sheen_color_out"}) {
      s.translate.CreateOutput(pxr::TfToken(name), pxr::SdfValueTypeNames->Color3f);
    }
    for (const char *name : {"metallic_out", "roughness_out", "sheen_roughness_out"}) {
      s.translate.CreateOutput(pxr::TfToken(name), pxr::SdfValueTypeNames->Float);
    }
    for (const auto &[input, output, type] :
         {std::tuple{"base_color", "base_color_out", pxr::SdfValueTypeNames->Color3f},
          std::tuple{"metallic", "metallic_out", pxr::SdfValueTypeNames->Float},
          std::tuple{"roughness", "roughness_out", pxr::SdfValueTypeNames->Float},
          std::tuple{"sheen_color", "sheen_color_out", pxr::SdfValueTypeNames->Color3f}})
    {
      EXPECT_TRUE(s.gltf.CreateInput(pxr::TfToken(input), type)
                      .ConnectToSource(s.translate.ConnectableAPI(), pxr::TfToken(output)));
    }
  }
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  EXPECT_TRUE(s.material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(s.gltf.ConnectableAPI(), pxr::TfToken("out")));
  return s;
}

PrincipledBsdfNode *gltf_sheen_principled(ShaderGraph &graph)
{
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (auto *p = dynamic_cast<PrincipledBsdfNode *>(node)) {
      EXPECT_EQ(principled, nullptr);
      principled = p;
    }
  }
  return principled;
}

struct StandardSurfaceGeometryFixture {
  pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Material"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Material/Surface"));

  StandardSurfaceGeometryFixture()
  {
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_standard_surface_surfaceshader")));
    surface.CreateInput(pxr::TfToken("base"), pxr::SdfValueTypeNames->Float).Set(0.9f);
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
        .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out"));
  }
};

const char *ss_scalar_fields[] = {"sheen", "coat", "transmission", "specular_roughness"};

const char *ss_scalar_versions[] = {"ND_standard_surface_surfaceshader",
                                    "ND_standard_surface_surfaceshader_100"};

float ss_scalar_default(const string &name)
{
  return name == "specular_roughness" ? 0.2f : 0.0f;
}

void ss_scalar_reject(const pxr::UsdShadeMaterial &material)
{
  materialx::Graph graph;
  graph.nodes.push_back({"sentinel", "unsupported"});
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_FALSE(error.empty());
  ASSERT_EQ(graph.nodes.size(), 1u);
  EXPECT_EQ(graph.nodes[0].name, "sentinel");
}

pxr::UsdShadeOutput ss_scalar_source(StandardSurfaceGeometryFixture &fixture, const float value)
{
  auto source = pxr::UsdShadeShader::Define(fixture.stage, pxr::SdfPath("/Material/Value"));
  source.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  source.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(value);
  return source.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
}

void ss_scalar_exact_fixture(const size_t index)
{
  const auto &fixture = materialx_standard_surface_scalar_fixtures::fixtures[index];
  ASSERT_EQ(materialx_sha256_string(fixture.usda), fixture.sha256);
  const auto stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage->GetRootLayer()->ImportFromString(fixture.usda));
  const auto material = pxr::UsdShadeMaterial(
      stage->GetPrimAtPath(pxr::SdfPath("/Looks/Material")));
  materialx::Graph parsed;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &parsed, &error)) << error;
  ASSERT_EQ(parsed.nodes.size(), 1u);
  for (const char *name : ss_scalar_fields) {
    ASSERT_TRUE(parsed.nodes[0].inputs.contains(name)) << name;
    EXPECT_FLOAT_EQ(parsed.nodes[0].inputs.at(name), ss_scalar_default(name)) << name;
  }
  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(parsed, &graph, &error)) << error;
  int principled_count = 0;
  for (ShaderNode *node : graph.nodes) {
    if (auto *principled = dynamic_cast<PrincipledBsdfNode *>(node)) {
      ++principled_count;
      EXPECT_FLOAT_EQ(principled->get_roughness(), 0.2f);
      /* The standard_surface coat is Principled's native coat layer. */
      EXPECT_FLOAT_EQ(principled->get_coat_weight(), 0.0f);
    }
    if (auto *sheen = dynamic_cast<SheenBsdfNode *>(node)) {
      EXPECT_EQ(sheen->get_color(), zero_float3());
    }
    EXPECT_EQ(dynamic_cast<GlossyBsdfNode *>(node), nullptr);
    if (auto *mix = dynamic_cast<MixClosureNode *>(node)) {
      EXPECT_FLOAT_EQ(mix->get_fac(), 0.0f);
    }
  }
  EXPECT_EQ(principled_count, 1);
}

static bool lineage_lower_usda(const string &usda, ShaderGraph *lowered, string *error)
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

static bool b51_read_usda(const string &usda, materialx::Graph *graph, string *error)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  if (!stage->GetRootLayer()->ImportFromString(usda)) {
    *error = "USDA fixture did not parse";
    return false;
  }
  const pxr::UsdShadeMaterial material(stage->GetPrimAtPath(pxr::SdfPath("/Looks/Material")));
  return material && materialx::read_usdshade_graph(material, graph, error);
}

static string b54_material(const string &shaders, const string &terminal_node = "root__srf")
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

class AnisotropyStrengthFoldGraph : public ShaderGraph {
 public:
  void fold_constants()
  {
    constant_fold(nullptr);
  }
};

struct B54Scene {
  Stats stats;
  Profiler profiler;
  unique_ptr<Device> device;
  unique_ptr<Scene> scene;
  B54Scene()
  {
    ColorSpaceManager::init_fallback_config();
    device = Device::create(DeviceInfo(), stats, profiler, true);
    scene = std::make_unique<Scene>(SceneParams(), device.get());
  }
};

string b54_gltf_usda(const string &extra, const string &sheen_roughness = "0")
{
  return b54_material(
      "    def Shader \"root__n\" {\n"
      "     uniform token info:id = \"ND_gltf_pbr_surfaceshader\"\n"
      "     color3f inputs:base_color = (0.8, 0.8, 0.8)\n"
      "     float inputs:metallic = 0\n"
      "     float inputs:roughness = 0.5\n"
      "     float inputs:clearcoat = 0\n"
      "     float inputs:clearcoat_roughness = 0\n"
      "     color3f inputs:emissive = (0, 0, 0)\n"
      "     uniform float inputs:emissive_strength = 1\n"
      "     float inputs:occlusion = 1\n"
      "     float inputs:transmission = 0\n"
      "     float inputs:specular = 1\n"
      "     color3f inputs:specular_color = (1, 1, 1)\n"
      "     uniform float inputs:ior = 1.5\n"
      "     float inputs:alpha = 1\n"
      "     uniform int inputs:alpha_mode = 0\n"
      "     uniform float inputs:alpha_cutoff = 0.5\n"
      "     float inputs:iridescence = 0\n"
      "     float inputs:anisotropy_strength = 0\n"
      "     float inputs:anisotropy_rotation = 0\n" +
          (sheen_roughness.empty() ? string() :
                                     "     float inputs:sheen_roughness = " + sheen_roughness + "\n") +
          extra +
          "     token outputs:out\n"
          "    }\n",
      "root__n");
}

string b54_gltf_geometry_ports(const string &normal,
                               const string &tangent = "",
                               const string &clearcoat_normal = "")
{
  return "     vector3f inputs:normal" + normal + "\n"
         "     vector3f inputs:tangent" + tangent + "\n"
         "     vector3f inputs:clearcoat_normal" + clearcoat_normal + "\n";
}

PrincipledBsdfNode *b54_find_principled(ShaderGraph &graph)
{
  PrincipledBsdfNode *found = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (auto *candidate = dynamic_cast<PrincipledBsdfNode *>(node)) {
      if (found != nullptr) {
        return nullptr;
      }
      found = candidate;
    }
  }
  return found;
}

std::optional<float3> b54_folded_normal(ShaderInput *input)
{
  if (input->link != nullptr || !input->constant_folded_in) {
    return std::nullopt;
  }
  return input->parent->get_float3(input->socket_type);
}

TEST(materialx_usdshade_reader, reads_exact_translation_nodedef_passthrough_float_outputs)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TranslationPassthrough"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TranslationPassthrough/OpenPBR"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  struct Case {
    const char *name;
    const char *nodedef;
    const char *input_name;
    const char *output_name;
    const char *surface_input;
    float value;
  };
  const Case cases[] = {
      {"OpenPBRToStandard", "ND_open_pbr_surface_to_standard_surface", "base_weight", "base_out", "base_weight", 0.25f},
      {"StandardToUsd", "ND_standard_surface_to_UsdPreviewSurface", "specular_roughness", "roughness_out", "specular_roughness", 0.35f},
      {"StandardToGltf", "ND_standard_surface_to_gltf_pbr", "metalness", "metallic_out", "base_metalness", 0.45f},
      {"StandardToOpenPBR", "ND_standard_surface_to_open_pbr_surface", "emission", "emission_luminance_out", "emission_luminance", 0.55f}};
  for (const Case &item : cases) {
    pxr::UsdShadeShader shader = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath(string("/Looks/TranslationPassthrough/") + item.name));
    shader.CreateIdAttr(pxr::VtValue(pxr::TfToken(item.nodedef)));
    shader.CreateInput(pxr::TfToken(item.input_name), pxr::SdfValueTypeNames->Float).Set(item.value);
    shader.CreateOutput(pxr::TfToken(item.output_name), pxr::SdfValueTypeNames->Float);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken(item.surface_input), pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(shader.ConnectableAPI(), pxr::TfToken(item.output_name)));
  }
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  for (const Case &item : cases) {
    const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const materialx::Node &node) {
      return node.name == item.name;
    });
    ASSERT_NE(found, graph.nodes.end()) << item.name;
    EXPECT_EQ(found->nodedef, item.nodedef);
    EXPECT_FLOAT_EQ(found->inputs.at(item.input_name), item.value);
    EXPECT_EQ(found->outputs.at(item.output_name), materialx::Type::Float);
  }

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, rejects_computed_translation_nodedef_output)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/BadTranslation"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/BadTranslation/OpenPBR"));
  pxr::UsdShadeShader translate = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/BadTranslation/Translate"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  translate.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_standard_surface_to_gltf_pbr")));
  translate.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.8f, 0.6f, 0.4f));
  translate.CreateOutput(pxr::TfToken("base_color_out"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(translate.ConnectableAPI(), pxr::TfToken("base_color_out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("not an exact supported translation passthrough"), string::npos) << error;
}

TEST(materialx_usdshade_reader, reads_open_pbr_opacity_and_emission_literals)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);

  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateInput(pxr::TfToken("geometry_opacity"), pxr::SdfValueTypeNames->Float).Set(0.35f);
  surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.25f, 0.5f, 1.0f));
  surface.CreateInput(pxr::TfToken("emission_luminance"), pxr::SdfValueTypeNames->Float).Set(3.0f);
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  ASSERT_EQ(graph.nodes.size(), 1);
  const materialx::Node &open_pbr = graph.nodes[0];
  EXPECT_FLOAT_EQ(open_pbr.inputs.at("geometry_opacity"), 0.35f);
  EXPECT_FLOAT_EQ(open_pbr.color3_inputs.at("emission_color").x, 0.25f);
  EXPECT_FLOAT_EQ(open_pbr.color3_inputs.at("emission_color").y, 0.5f);
  EXPECT_FLOAT_EQ(open_pbr.color3_inputs.at("emission_color").z, 1.0f);
  EXPECT_FLOAT_EQ(open_pbr.inputs.at("emission_luminance"), 3.0f);
}

TEST(materialx_usdshade_reader, reads_open_pbr_base_diffuse_roughness_literal)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);

  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateInput(pxr::TfToken("base_diffuse_roughness"), pxr::SdfValueTypeNames->Float)
      .Set(0.0f);
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  ASSERT_EQ(graph.nodes.size(), 1);
  const materialx::Node &open_pbr = graph.nodes[0];
  EXPECT_EQ(open_pbr.nodedef, "ND_open_pbr_surface_surfaceshader");
  EXPECT_FLOAT_EQ(open_pbr.inputs.at("base_diffuse_roughness"), 0.0f);
}

TEST(materialx_usdshade_reader, rejects_non_equivalent_open_pbr_coat_input_without_mutation)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateInput(pxr::TfToken("coat_weight"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  surface.CreateInput(pxr::TfToken("coat_darkening"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  graph.nodes.push_back({"sentinel", "unsupported"});
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("no direct Cycles equivalent"), string::npos) << error;
  ASSERT_EQ(graph.nodes.size(), 1);
  EXPECT_EQ(graph.nodes[0].name, "sentinel");
}

TEST(materialx_usdshade_reader, reads_open_pbr_base_color_literal)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);

  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.02f, 0.8f, 0.08f));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  ASSERT_EQ(graph.nodes.size(), 1);
  const float3 base_color = graph.nodes[0].color3_inputs.at("base_color");
  EXPECT_FLOAT_EQ(base_color.x, 0.02f);
  EXPECT_FLOAT_EQ(base_color.y, 0.8f);
  EXPECT_FLOAT_EQ(base_color.z, 0.08f);
}

TEST(materialx_usdshade_reader, reads_open_pbr_primary_scalar_literals)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);

  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(0.8f);
  surface.CreateInput(pxr::TfToken("base_metalness"), pxr::SdfValueTypeNames->Float).Set(0.2f);
  surface.CreateInput(pxr::TfToken("specular_ior"), pxr::SdfValueTypeNames->Float).Set(1.45f);
  surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
      .Set(0.35f);
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  ASSERT_EQ(graph.nodes.size(), 1);
  const materialx::Node &open_pbr = graph.nodes[0];
  EXPECT_FLOAT_EQ(open_pbr.inputs.at("base_weight"), 0.8f);
  EXPECT_FLOAT_EQ(open_pbr.inputs.at("base_metalness"), 0.2f);
  EXPECT_FLOAT_EQ(open_pbr.inputs.at("specular_ior"), 1.45f);
  EXPECT_FLOAT_EQ(open_pbr.inputs.at("specular_roughness"), 0.35f);
}

/* Real MaterialX libraries/bxdf/open_pbr_surface.mtlx nodedef
 * ND_open_pbr_anisotropy, reached through read_vector2_output() and then
 * extracted into OpenPBR specular_roughness so this exercises the reader and
 * graph lowerer end-to-end. */
TEST(materialx_usdshade_reader, reads_and_lowers_open_pbr_anisotropy)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/OpenPBRAnisotropy"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/OpenPBRAnisotropy").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader anisotropy = shader(
      "Anisotropy", "ND_open_pbr_anisotropy", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader roughness_source = shader(
      "RoughnessSource", "ND_constant_float", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader extract = shader(
      "ExtractAlphaX", "ND_extract_vector2", pxr::SdfValueTypeNames->Float);

  roughness_source.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  ASSERT_TRUE(anisotropy.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(roughness_source.ConnectableAPI(), pxr::TfToken("out")));
  anisotropy.CreateInput(pxr::TfToken("anisotropy"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
  ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(anisotropy.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));

  bool has_aniso_invert = false;
  bool has_alpha_x = false;
  bool has_constant_source = false;
  for (ShaderNode *node : lowered.nodes) {
    has_aniso_invert |= node->name == "Anisotropy.aniso_invert";
    has_alpha_x |= node->name == "Anisotropy.alpha_x";
    has_constant_source |= node->name == "RoughnessSource";
  }
  EXPECT_TRUE(has_aniso_invert);
  EXPECT_TRUE(has_alpha_x);
  EXPECT_TRUE(has_constant_source);
}

TEST(materialx_usdshade_reader, rejects_open_pbr_anisotropy_with_non_float_input)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/OpenPBRAnisotropyBad"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/OpenPBRAnisotropyBad").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader anisotropy = shader(
      "Anisotropy", "ND_open_pbr_anisotropy", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader extract = shader(
      "ExtractAlphaX", "ND_extract_vector2", pxr::SdfValueTypeNames->Float);
  anisotropy.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.5f, 0.5f));
  anisotropy.CreateInput(pxr::TfToken("anisotropy"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
  ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(anisotropy.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &source, &error));
  EXPECT_NE(error.find("ND_open_pbr_anisotropy requires float input 'roughness'"), string::npos)
      << error;
}

TEST(materialx_usdshade_reader, reads_nested_mix_of_unit_opacity_standard_surfaces)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/MixedStandard"));
  const auto shader = [&](const char *name, const char *id) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath(string("/Looks/MixedStandard/") + name));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    return result;
  };
  pxr::UsdShadeShader grout = shader("Grout", "ND_standard_surface_surfaceshader");
  grout.CreateInput(pxr::TfToken("base"), pxr::SdfValueTypeNames->Float).Set(0.3f);
  pxr::UsdShadeShader tile = shader("Tile", "ND_standard_surface_surfaceshader_100");
  tile.CreateInput(pxr::TfToken("coat"), pxr::SdfValueTypeNames->Float).Set(0.4f);
  pxr::UsdShadeShader edging = shader("Edging", "ND_standard_surface_surfaceshader");
  edging.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.2f, 0.3f, 0.4f));
  edging.CreateInput(pxr::TfToken("opacity"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(1.0f, 1.0f, 1.0f));
  pxr::UsdShadeShader inner = shader("InnerMix", "ND_mix_surfaceshader");
  ASSERT_TRUE(inner.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(grout.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(inner.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(tile.ConnectableAPI(), pxr::TfToken("out")));
  inner.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  pxr::UsdShadeShader outer = shader("OuterMix", "ND_mix_surfaceshader");
  ASSERT_TRUE(outer.CreateInput(pxr::TfToken("bg"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(inner.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(outer.CreateInput(pxr::TfToken("fg"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(edging.ConnectableAPI(), pxr::TfToken("out")));
  outer.CreateInput(pxr::TfToken("mix"), pxr::SdfValueTypeNames->Float).Set(0.75f);
  ASSERT_TRUE(material.CreateSurfaceOutput().ConnectToSource(
      outer.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_EQ(source.nodes.size(), 5u);
  EXPECT_EQ(source.nodes.back().name, "OuterMix");
  EXPECT_EQ(source.nodes.back().links.at("bg").source_node, "InnerMix");
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered, &error)) << error;
  MixClosureNode *native_inner = nullptr;
  MixClosureNode *native_outer = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    native_inner = node->name == "InnerMix" ? dynamic_cast<MixClosureNode *>(node) : native_inner;
    native_outer = node->name == "OuterMix" ? dynamic_cast<MixClosureNode *>(node) : native_outer;
  }
  ASSERT_NE(native_inner, nullptr);
  ASSERT_NE(native_outer, nullptr);
  EXPECT_EQ(native_outer->input("Closure1")->link, native_inner->output("Closure"));
  EXPECT_EQ(lowered.output()->input("Surface")->link, native_outer->output("Closure"));

  pxr::UsdShadeShader normalmap = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/MixedStandard/SharedNormal"));
  normalmap.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_normalmap_float")));
  normalmap.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Vector3f)
      .Set(pxr::GfVec3f(0.5f, 0.5f, 1.0f));
  normalmap.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Vector3f);
  ASSERT_TRUE(grout.CreateInput(pxr::TfToken("normal"), pxr::SdfValueTypeNames->Vector3f)
                  .ConnectToSource(normalmap.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(tile.CreateInput(pxr::TfToken("normal"), pxr::SdfValueTypeNames->Vector3f)
                  .ConnectToSource(normalmap.ConnectableAPI(), pxr::TfToken("out")));
  materialx::Graph shared_normal_source;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &shared_normal_source, &error)) << error;
  EXPECT_EQ(std::count_if(shared_normal_source.nodes.begin(),
                          shared_normal_source.nodes.end(),
                          [](const materialx::Node &node) {
                            return node.nodedef == "ND_normalmap_float";
                          }),
            1);
}

TEST(materialx_usdshade_reader, admits_standard_surface_and_rejects_unrepresentable_inputs)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/StdSurface"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/StdSurface/Standard"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_standard_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  surface.CreateInput(pxr::TfToken("base"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.5f, 0.25f, 0.125f));
  surface.CreateInput(pxr::TfToken("opacity"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.2f, 0.4f, 0.6f));

  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_EQ(source.nodes.size(), 1);
  EXPECT_EQ(source.nodes[0].nodedef, "ND_standard_surface_surfaceshader");
  EXPECT_FLOAT_EQ(source.nodes[0].inputs.at("base"), 0.25f);
  EXPECT_EQ(source.nodes[0].color3_inputs.at("base_color"), make_float3(0.5f, 0.25f, 0.125f));
  EXPECT_EQ(source.nodes[0].color3_inputs.at("opacity"), make_float3(0.2f, 0.4f, 0.6f));

  surface.CreateInput(pxr::TfToken("transmission_depth"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  source.nodes.clear();
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &source, &error));
  EXPECT_NE(error.find("standard_surface positive transmission_depth requires active transmission"),
            string::npos)
      << error;
  EXPECT_TRUE(source.nodes.empty());
}

TEST(materialx_usdshade_reader, standard_surface_positive_depth_refuses_authored_volume_terminal)
{
  const auto stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/DeepAndVolume"));
  auto surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/DeepAndVolume/Standard"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_standard_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  surface.CreateInput(pxr::TfToken("transmission"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  surface.CreateInput(pxr::TfToken("transmission_depth"), pxr::SdfValueTypeNames->Float)
      .Set(0.02f);
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
  auto vdf = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/DeepAndVolume/VDF"));
  vdf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_absorption_vdf")));
  vdf.CreateInput(pxr::TfToken("absorption"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.2f, 0.3f, 0.4f));
  vdf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  auto volume = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/DeepAndVolume/Volume"));
  volume.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_volume")));
  ASSERT_TRUE(volume.CreateInput(pxr::TfToken("vdf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(vdf.ConnectableAPI(), pxr::TfToken("out")));
  volume.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateVolumeOutput(pxr::TfToken("mtlx"))
                  .ConnectToSource(volume.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph parsed;
  parsed.has_volume = true;
  parsed.volume_absorption.value = make_float3(42.0f, 0.0f, 0.0f);
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &parsed, &error));
  EXPECT_NE(error.find("positive transmission_depth cannot be combined with an authored volume terminal"),
            string::npos) << error;
  EXPECT_TRUE(parsed.has_volume);
  EXPECT_EQ(parsed.volume_absorption.value, make_float3(42.0f, 0.0f, 0.0f));
  EXPECT_TRUE(parsed.nodes.empty());
}

TEST(materialx_usdshade_reader, reads_countertop_coat_affect_color_with_linked_base)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Countertop"));
  pxr::UsdShadeShader color = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Countertop/TileColor"));
  color.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color3")));
  color.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.75f, -0.25f, 0.5f));
  color.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Countertop/Tile"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_standard_surface_surfaceshader_100")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateInput(pxr::TfToken("coat"), pxr::SdfValueTypeNames->Float).Set(0.7f);
  surface.CreateInput(pxr::TfToken("coat_affect_color"), pxr::SdfValueTypeNames->Float)
      .Set(0.3300000131f);
  ASSERT_TRUE(material.CreateSurfaceOutput().ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_EQ(source.nodes.size(), 2);
  EXPECT_EQ(source.nodes[1].inputs.at("coat_affect_color"), 0.3300000131f);
  EXPECT_FLOAT_EQ(source.nodes[1].inputs.at("coat"), 0.7f);
  EXPECT_TRUE(source.nodes[1].links.contains("base_color"));
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered, &error)) << error;
  PrincipledBsdfNode *base = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    if (auto *principled = dynamic_cast<PrincipledBsdfNode *>(node)) base = principled;
  }
  ASSERT_NE(base, nullptr);
  ASSERT_NE(base->input("Base Color")->link, nullptr);
  ShaderOutput *color_output = base->input("Base Color")->link;
  if (auto *convert = dynamic_cast<ConvertNode *>(color_output->parent)) {
    color_output = convert->inputs[0]->link;
  }
  ASSERT_NE(color_output, nullptr);
  auto *power = dynamic_cast<VectorMathNode *>(color_output->parent);
  ASSERT_NE(power, nullptr);
  EXPECT_EQ(power->get_math_type(), NODE_VECTOR_MATH_POWER);
}

TEST(materialx_usdshade_reader, rejects_coat_affect_color_without_proven_lobe_semantics)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/CoatBoundary"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/CoatBoundary/Surface"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_standard_surface_surfaceshader_100")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  surface.CreateInput(pxr::TfToken("coat"), pxr::SdfValueTypeNames->Float).Set(0.7f);
  surface.CreateInput(pxr::TfToken("coat_affect_color"), pxr::SdfValueTypeNames->Float)
      .Set(0.33f);
  ASSERT_TRUE(material.CreateSurfaceOutput().ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  surface.CreateInput(pxr::TfToken("metalness"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &source, &error));
  EXPECT_NE(error.find("coat_affect_color"), string::npos) << error;
  EXPECT_TRUE(source.nodes.empty());
  surface.GetInput(pxr::TfToken("metalness")).Set(0.0f);
  surface.CreateInput(pxr::TfToken("subsurface"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &source, &error));
  EXPECT_NE(error.find("coat_affect_color"), string::npos) << error;
  EXPECT_TRUE(source.nodes.empty());
  surface.GetInput(pxr::TfToken("subsurface")).Set(0.0f);
  pxr::UsdShadeShader linked_coat = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/CoatBoundary/LinkedCoat"));
  linked_coat.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  linked_coat.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.7f);
  linked_coat.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.GetInput(pxr::TfToken("coat"))
                  .ConnectToSource(linked_coat.ConnectableAPI(), pxr::TfToken("out")));
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &source, &error));
  EXPECT_NE(error.find("coat_affect_color"), string::npos) << error;
  EXPECT_TRUE(source.nodes.empty());
}

TEST(materialx_usdshade_reader, admits_surface_nodedef_that_declares_inherit_from_open_pbr)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Inherited"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Inherited/Custom"));
  /* A custom, versioned NodeDef whose own info:id differs from OpenPBR's,
   * but which explicitly declares (Task 3 NodeDefProvider, single-hop)
   * that it inherits from it. */
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_studio_open_pbr_surface_v2_surfaceshader")));
  surface.GetPrim()
      .CreateAttribute(pxr::TfToken("info:mtlx:inherit"), pxr::SdfValueTypeNames->String)
      .Set(string("ND_open_pbr_surface_surfaceshader"));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(1.0f);

  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_EQ(source.nodes.size(), 1);
  /* Repaired to the canonical NodeDef identity for the existing lowerer. */
  EXPECT_EQ(source.nodes[0].nodedef, "ND_open_pbr_surface_surfaceshader");
}

TEST(materialx_usdshade_reader, admits_surface_unlit_and_reads_literal_inputs)
{
  /* Real ND_surface_unlit admission and field reading -- the
   * five inputs and their literal values come straight from the bundled
   * libraries/stdlib/stdlib_defs.mtlx nodedef; surface_unlit is not an
   * OpenPBR synonym and gets its own Node.nodedef. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Unlit"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface_unlit")));
  surface.CreateInput(pxr::TfToken("emission"), pxr::SdfValueTypeNames->Float).Set(2.0f);
  surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
  surface.CreateInput(pxr::TfToken("transmission"), pxr::SdfValueTypeNames->Float).Set(0.4f);
  surface.CreateInput(pxr::TfToken("transmission_color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.9f, 0.8f, 0.7f));
  surface.CreateInput(pxr::TfToken("opacity"), pxr::SdfValueTypeNames->Float).Set(0.6f);
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  ASSERT_EQ(graph.nodes.size(), 1);
  const materialx::Node &unlit = graph.nodes[0];
  EXPECT_EQ(unlit.nodedef, "ND_surface_unlit");
  EXPECT_FLOAT_EQ(unlit.inputs.at("emission"), 2.0f);
  EXPECT_EQ(unlit.color3_inputs.at("emission_color"), make_float3(0.1f, 0.2f, 0.3f));
  EXPECT_FLOAT_EQ(unlit.inputs.at("transmission"), 0.4f);
  EXPECT_EQ(unlit.color3_inputs.at("transmission_color"), make_float3(0.9f, 0.8f, 0.7f));
  EXPECT_FLOAT_EQ(unlit.inputs.at("opacity"), 0.6f);
}

TEST(materialx_usdshade_reader, admits_surface_unlit_with_no_authored_inputs_defaulting_via_lower)
{
  /* Authoring zero inputs is valid MaterialX (every ND_surface_unlit input
   * has a real nodedef default) but the existing has_supported_input gate
   * (shared with OpenPBR) still requires at least one authored input on the
   * USD shader prim itself -- mirrors the pre-existing OpenPBR behavior,
   * not a new restriction introduced here. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Unlit"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface_unlit")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("surface_unlit has no supported inputs"), string::npos) << error;
}

TEST(materialx_usdshade_reader, rejects_unsupported_surface_unlit_input)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Unlit"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface_unlit")));
  surface.CreateInput(pxr::TfToken("emission"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  /* Not a real ND_surface_unlit input -- OpenPBR's field name, authored on
   * a surface_unlit shader by mistake. */
  surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.5f));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("surface_unlit input has no direct Cycles equivalent: base_color"),
            string::npos)
      << error;
}

TEST(materialx_usdshade_reader, admits_usd_preview_surface_and_reads_literal_inputs)
{
  /* Real ND_UsdPreviewSurface_surfaceshader admission -- field names and
   * values come straight from the bundled
   * libraries/bxdf/usd_preview_surface.mtlx nodedef's real 14 inputs; the
   * seven read here are the subset with a real Cycles Principled BSDF
   * equivalent in this delivery phase. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Preview"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_UsdPreviewSurface_surfaceshader")));
  surface.CreateInput(pxr::TfToken("diffuseColor"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.5f, 0.4f, 0.3f));
  surface.CreateInput(pxr::TfToken("metallic"), pxr::SdfValueTypeNames->Float).Set(0.7f);
  surface.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  surface.CreateInput(pxr::TfToken("clearcoat"), pxr::SdfValueTypeNames->Float).Set(0.3f);
  surface.CreateInput(pxr::TfToken("clearcoatRoughness"), pxr::SdfValueTypeNames->Float)
      .Set(0.1f);
  surface.CreateInput(pxr::TfToken("ior"), pxr::SdfValueTypeNames->Float).Set(1.4f);
  surface.CreateInput(pxr::TfToken("emissiveColor"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.2f, 0.1f, 0.05f));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  ASSERT_EQ(graph.nodes.size(), 1);
  const materialx::Node &preview = graph.nodes[0];
  EXPECT_EQ(preview.nodedef, "ND_UsdPreviewSurface_surfaceshader");
  EXPECT_EQ(preview.color3_inputs.at("diffuseColor"), make_float3(0.5f, 0.4f, 0.3f));
  EXPECT_FLOAT_EQ(preview.inputs.at("metallic"), 0.7f);
  EXPECT_FLOAT_EQ(preview.inputs.at("roughness"), 0.25f);
  EXPECT_FLOAT_EQ(preview.inputs.at("clearcoat"), 0.3f);
  EXPECT_FLOAT_EQ(preview.inputs.at("clearcoatRoughness"), 0.1f);
  EXPECT_FLOAT_EQ(preview.inputs.at("ior"), 1.4f);
  EXPECT_EQ(preview.color3_inputs.at("emissiveColor"), make_float3(0.2f, 0.1f, 0.05f));
}

TEST(materialx_usdshade_reader, admits_usd_preview_surface_with_no_authored_inputs)
{
  /* Unlike OpenPBR/surface_unlit, a bare-default UsdPreviewSurface (zero
   * authored inputs) is still a real, meaningful, renderable surface --
   * has_supported_input is forced true rather than requiring at least one
   * authored core field. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Preview"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_UsdPreviewSurface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ASSERT_EQ(graph.nodes.size(), 1);
  EXPECT_EQ(graph.nodes[0].nodedef, "ND_UsdPreviewSurface_surfaceshader");
  EXPECT_TRUE(graph.nodes[0].inputs.empty());
  EXPECT_TRUE(graph.nodes[0].color3_inputs.empty());
}

TEST(materialx_usdshade_reader, rejects_usd_preview_surface_with_connected_normal_input)
{
  /* normal has no literal "value" comparison issue here (it does declare
   * one, (0,0,1)) -- but a connected source would require the reference's
   * scale/bias/normalmap tangent-space decode chain, which is out of scope
   * in this delivery phase; rejected rather than silently wired raw. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Preview"));
  pxr::UsdShadeShader normal_source = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Normal"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_UsdPreviewSurface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  normal_source.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector3")));
  normal_source.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.0f, 0.0f, 1.0f));
  normal_source.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("normal"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(normal_source.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("UsdPreviewSurface normal"), string::npos) << error;
  EXPECT_TRUE(graph.nodes.empty());
}

TEST(materialx_usdshade_reader, lowers_usd_preview_surface_specular_workflow_onto_principled_f0)
{
  /* useSpecularWorkflow=1: generalized_schlick(color0 = specularColor,
   * color90 = 1) over Lambert diffuse. Lowered onto Principled's dielectric
   * specular with F0 = 0.04 * specular_tint = specularColor (approximate
   * angular falloff); metallic is ignored by the reference graph. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Preview"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_UsdPreviewSurface_surfaceshader")));
  surface.CreateInput(pxr::TfToken("diffuseColor"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.8f, 0.8f, 0.8f));
  surface.CreateInput(pxr::TfToken("useSpecularWorkflow"), pxr::SdfValueTypeNames->Int).Set(1);
  surface.CreateInput(pxr::TfToken("specularColor"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.04f, 0.08f, 0.5f));
  surface.CreateInput(pxr::TfToken("metallic"), pxr::SdfValueTypeNames->Float).Set(0.7f);
  surface.CreateInput(pxr::TfToken("ior"), pxr::SdfValueTypeNames->Float).Set(1.3f);
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ASSERT_TRUE(materialx::validate(graph));
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    if (auto *p = dynamic_cast<PrincipledBsdfNode *>(node)) {
      principled = p;
    }
  }
  ASSERT_NE(principled, nullptr);
  EXPECT_FLOAT_EQ(principled->get_metallic(), 0.0f);
  EXPECT_FLOAT_EQ(principled->get_ior(), 1.5f);
  EXPECT_FLOAT_EQ(principled->get_coat_ior(), 1.3f);
  EXPECT_FLOAT_EQ(principled->get_specular_ior_level(), 0.5f);
  EXPECT_NEAR(principled->get_specular_tint().x, 1.0f, 1e-6f);
  EXPECT_NEAR(principled->get_specular_tint().y, 2.0f, 1e-6f);
  EXPECT_NEAR(principled->get_specular_tint().z, 12.5f, 1e-5f);
  EXPECT_FLOAT_EQ(principled->get_base_color().x, 0.8f);

  /* Validate stays authoritative: a stray int or a missing specularColor fails. */
  materialx::Graph tampered = graph;
  tampered.nodes.back().color3_inputs.erase("specularColor");
  EXPECT_FALSE(materialx::validate(tampered));
}

TEST(materialx_usdshade_reader, rejects_usd_preview_surface_bad_specular_workflow_values)
{
  for (int variant = 0; variant < 2; variant++) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/TestMaterial"));
    pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/TestMaterial/Preview"));
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_UsdPreviewSurface_surfaceshader")));
    surface.CreateInput(pxr::TfToken("useSpecularWorkflow"), pxr::SdfValueTypeNames->Int)
        .Set(variant == 0 ? 2 : 1);
    if (variant == 1) {
      surface.CreateInput(pxr::TfToken("specularColor"), pxr::SdfValueTypeNames->Color3f)
          .Set(pxr::GfVec3f(-0.1f, 0.0f, 0.0f));
    }
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(material.CreateSurfaceOutput()
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph graph;
    string error;
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
    EXPECT_NE(error.find("UsdPreviewSurface"), string::npos) << error;
    EXPECT_TRUE(graph.nodes.empty());
  }
}

TEST(materialx_usdshade_reader, rejects_unsupported_usd_preview_surface_input)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Preview"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_UsdPreviewSurface_surfaceshader")));
  surface.CreateInput(pxr::TfToken("metallic"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  /* Not a real ND_UsdPreviewSurface_surfaceshader input -- gltf_pbr's field
   * name, authored on a UsdPreviewSurface shader by mistake. */
  surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.5f));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("UsdPreviewSurface input has no direct Cycles equivalent: base_color"),
            string::npos)
      << error;
}

TEST(materialx_usdshade_reader, admits_gltf_pbr_and_reads_literal_inputs)
{
  /* Real ND_gltf_pbr_surfaceshader admission -- field names and values
   * come straight from the bundled libraries/bxdf/gltf_pbr.mtlx nodedef's
   * real 24 inputs; the eight read here are the subset with a real Cycles
   * Principled BSDF equivalent in this delivery phase. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Gltf"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_gltf_pbr_surfaceshader")));
  surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.6f, 0.5f, 0.4f));
  surface.CreateInput(pxr::TfToken("metallic"), pxr::SdfValueTypeNames->Float).Set(0.8f);
  surface.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float).Set(0.35f);
  surface.CreateInput(pxr::TfToken("clearcoat"), pxr::SdfValueTypeNames->Float).Set(0.2f);
  surface.CreateInput(pxr::TfToken("clearcoat_roughness"), pxr::SdfValueTypeNames->Float)
      .Set(0.05f);
  surface.CreateInput(pxr::TfToken("ior"), pxr::SdfValueTypeNames->Float).Set(1.45f);
  surface.CreateInput(pxr::TfToken("emissive"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.3f, 0.2f, 0.1f));
  surface.CreateInput(pxr::TfToken("emissive_strength"), pxr::SdfValueTypeNames->Float).Set(2.5f);
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  ASSERT_EQ(graph.nodes.size(), 1);
  const materialx::Node &gltf = graph.nodes[0];
  EXPECT_EQ(gltf.nodedef, "ND_gltf_pbr_surfaceshader");
  EXPECT_EQ(gltf.color3_inputs.at("base_color"), make_float3(0.6f, 0.5f, 0.4f));
  EXPECT_FLOAT_EQ(gltf.inputs.at("metallic"), 0.8f);
  EXPECT_FLOAT_EQ(gltf.inputs.at("roughness"), 0.35f);
  EXPECT_FLOAT_EQ(gltf.inputs.at("clearcoat"), 0.2f);
  EXPECT_FLOAT_EQ(gltf.inputs.at("clearcoat_roughness"), 0.05f);
  EXPECT_FLOAT_EQ(gltf.inputs.at("ior"), 1.45f);
  EXPECT_EQ(gltf.color3_inputs.at("emissive"), make_float3(0.3f, 0.2f, 0.1f));
  EXPECT_FLOAT_EQ(gltf.inputs.at("emissive_strength"), 2.5f);
}

TEST(materialx_usdshade_reader, admits_gltf_pbr_with_dead_volume_inputs_at_any_value)
{
  /* thickness/attenuation_distance/attenuation_color feed a volume closure
   * the real reference nodegraph never wires to this nodedef's "out"
   * surfaceshader output -- authoring them at a wildly non-default value
   * must still admit cleanly. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Gltf"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_gltf_pbr_surfaceshader")));
  surface.CreateInput(pxr::TfToken("metallic"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  surface.CreateInput(pxr::TfToken("thickness"), pxr::SdfValueTypeNames->Float).Set(5.0f);
  surface.CreateInput(pxr::TfToken("attenuation_distance"), pxr::SdfValueTypeNames->Float)
      .Set(2.0f);
  surface.CreateInput(pxr::TfToken("attenuation_color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ASSERT_EQ(graph.nodes.size(), 1);
  EXPECT_EQ(graph.nodes[0].nodedef, "ND_gltf_pbr_surfaceshader");
}

TEST(materialx_usdshade_reader, rejects_gltf_pbr_with_non_default_transmission)
{
  /* transmission mixes in a dielectric transmission_bsdf in the reference
   * nodegraph -- no faithful Cycles Principled equivalent yet. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Gltf"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_gltf_pbr_surfaceshader")));
  surface.CreateInput(pxr::TfToken("transmission"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("gltf_pbr transmission"), string::npos) << error;
  EXPECT_TRUE(graph.nodes.empty());
}

TEST(materialx_usdshade_reader, rejects_unsupported_gltf_pbr_input)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Gltf"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_gltf_pbr_surfaceshader")));
  surface.CreateInput(pxr::TfToken("metallic"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  /* Not a real ND_gltf_pbr_surfaceshader input -- UsdPreviewSurface's field
   * name, authored on a gltf_pbr shader by mistake. */
  surface.CreateInput(pxr::TfToken("diffuseColor"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.5f));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("gltf_pbr input has no direct Cycles equivalent: diffuseColor"),
            string::npos)
      << error;
}

TEST(materialx_usdshade_reader, admits_gltf_pbr_literal_sheen_and_lowers_principled_sheen)
{
  /* Measured (2026-11): literal sheen_color / sheen_roughness are read (no longer
   * refused) and lower onto Principled sheen: Weight 1, Tint = sheen_color,
   * Roughness = 0.7019 + 0.0859 * ln(max(0.5^2, 0.005)) = 0.582817. */
  GltfSheenStage s = gltf_sheen_stage(false);
  s.gltf.CreateInput(pxr::TfToken("sheen_color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.3f, 0.2f, 0.1f));
  s.gltf.CreateInput(pxr::TfToken("sheen_roughness"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  s.gltf.CreateInput(pxr::TfToken("clearcoat"), pxr::SdfValueTypeNames->Float).Set(0.0f);

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(s.material, &source, &error)) << error;
  ASSERT_EQ(source.nodes.size(), 1);
  EXPECT_EQ(source.nodes[0].color3_inputs.at("sheen_color"), make_float3(0.3f, 0.2f, 0.1f));
  EXPECT_FLOAT_EQ(source.nodes[0].inputs.at("sheen_roughness"), 0.5f);
  ASSERT_TRUE(materialx::validate(source));
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  PrincipledBsdfNode *principled = gltf_sheen_principled(lowered);
  ASSERT_NE(principled, nullptr);
  EXPECT_FLOAT_EQ(principled->get_sheen_weight(), 1.0f);
  EXPECT_EQ(principled->get_sheen_tint(), make_float3(0.3f, 0.2f, 0.1f));
  EXPECT_NEAR(principled->get_sheen_roughness(), 0.582817f, 1e-5f);
}

TEST(materialx_usdshade_reader, admits_gltf_pbr_zero_sheen_with_clearcoat)
{
  /* Measured (2026-11): a literal zero sheen_color is no sheen, so a clearcoat beside
   * it raises no layer-order question; sheen_roughness alone is inert. */
  GltfSheenStage s = gltf_sheen_stage(false);
  s.gltf.CreateInput(pxr::TfToken("sheen_color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.0f, 0.0f, 0.0f));
  s.gltf.CreateInput(pxr::TfToken("sheen_roughness"), pxr::SdfValueTypeNames->Float).Set(0.8f);
  s.gltf.CreateInput(pxr::TfToken("clearcoat"), pxr::SdfValueTypeNames->Float).Set(0.4f);
  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(s.material, &source, &error)) << error;
  ASSERT_TRUE(materialx::validate(source));
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  PrincipledBsdfNode *principled = gltf_sheen_principled(lowered);
  ASSERT_NE(principled, nullptr);
  EXPECT_EQ(principled->get_sheen_weight(), 0.0f);
  EXPECT_FLOAT_EQ(principled->get_coat_weight(), 0.4f);
}

TEST(materialx_usdshade_reader, admits_gltf_pbr_inert_sheen_roughness_when_sheen_is_off)
{
  /* Review finding (2026-11): with sheen off, sheen_roughness stays inert and is not
   * read, so even a connected or valueless one admits as before; with sheen
   * active the same connected roughness is read. */
  for (const bool active : {false, true}) {
    SCOPED_TRACE(active);
    GltfSheenStage s = gltf_sheen_stage(true);
    ASSERT_TRUE(s.gltf.GetPrim().RemoveProperty(pxr::TfToken("inputs:sheen_color")));
    s.gltf.CreateInput(pxr::TfToken("sheen_color"), pxr::SdfValueTypeNames->Color3f)
        .Set(active ? pxr::GfVec3f(0.2f, 0.2f, 0.2f) : pxr::GfVec3f(0.0f, 0.0f, 0.0f));
    ASSERT_TRUE(
        s.gltf.CreateInput(pxr::TfToken("sheen_roughness"), pxr::SdfValueTypeNames->Float)
            .ConnectToSource(s.translate.ConnectableAPI(), pxr::TfToken("sheen_roughness_out")));
    materialx::Graph source;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(s.material, &source, &error)) << error;
    ASSERT_TRUE(materialx::validate(source));
    const materialx::Node *gltf = nullptr;
    for (const materialx::Node &node : source.nodes) {
      gltf = node.nodedef == "ND_gltf_pbr_surfaceshader" ? &node : gltf;
    }
    ASSERT_NE(gltf, nullptr);
    EXPECT_EQ(gltf->links.contains("sheen_roughness"), active);
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(source, &lowered));
    PrincipledBsdfNode *principled = gltf_sheen_principled(lowered);
    ASSERT_NE(principled, nullptr);
    EXPECT_EQ(principled->get_sheen_weight(), active ? 1.0f : 0.0f);
    EXPECT_EQ(principled->input("Sheen Roughness")->link != nullptr, active);
  }
  {
    /* Valueless sheen_roughness declaration with sheen off. */
    GltfSheenStage s = gltf_sheen_stage(false);
    s.gltf.CreateInput(pxr::TfToken("sheen_roughness"), pxr::SdfValueTypeNames->Float);
    materialx::Graph source;
    string error;
    EXPECT_TRUE(materialx::read_usdshade_graph(s.material, &source, &error)) << error;
  }
}

TEST(materialx_usdshade_reader, rejects_gltf_pbr_sheen_with_clearcoat_naming_layer_order)
{
  /* Review decision (2026-11): active sheen with a non-zero or connected
   * clearcoat is refused (reference: clearcoat over sheen over base;
   * Principled: sheen above the coat), with a message naming the layer
   * order, and the output graph is left untouched. */
  for (const bool connected_sheen : {false, true}) {
    for (const bool connected_clearcoat : {false, true}) {
      SCOPED_TRACE(std::to_string(connected_sheen) + "/" + std::to_string(connected_clearcoat));
      GltfSheenStage s = gltf_sheen_stage(connected_sheen || connected_clearcoat);
      if (!connected_sheen) {
        if (s.translate) {
          ASSERT_TRUE(s.gltf.GetPrim().RemoveProperty(pxr::TfToken("inputs:sheen_color")));
        }
        s.gltf.CreateInput(pxr::TfToken("sheen_color"), pxr::SdfValueTypeNames->Color3f)
            .Set(pxr::GfVec3f(0.0f, 0.0f, 0.02f));
      }
      if (connected_clearcoat) {
        s.translate.CreateOutput(pxr::TfToken("clearcoat_out"), pxr::SdfValueTypeNames->Float);
        ASSERT_TRUE(
            s.gltf.CreateInput(pxr::TfToken("clearcoat"), pxr::SdfValueTypeNames->Float)
                .ConnectToSource(s.translate.ConnectableAPI(), pxr::TfToken("clearcoat_out")));
      }
      else {
        s.gltf.CreateInput(pxr::TfToken("clearcoat"), pxr::SdfValueTypeNames->Float).Set(0.3f);
      }
      materialx::Graph graph;
      string error;
      EXPECT_FALSE(materialx::read_usdshade_graph(s.material, &graph, &error));
      EXPECT_NE(error.find("gltf_pbr sheen_color with clearcoat"), string::npos) << error;
      EXPECT_NE(error.find("clearcoat over sheen over base"), string::npos) << error;
      EXPECT_NE(error.find("sheen above the coat"), string::npos) << error;
      EXPECT_TRUE(graph.nodes.empty());
    }
  }
}

TEST(materialx_usdshade_reader, admits_gltf_pbr_active_sheen_with_active_emission)
{
  /* Literal or connected emissive x active or inactive sheen x
   * literal-0 emissive_strength. The earlier refusal of active sheen with
   * active emission is removed: Principled attenuates emission by the sheen
   * layer (the reference does not), but the measured dimming
   * (sheen 0.846-0.981 at 0 and 60 degrees,
   * measured on a native Principled diagnostic, not a lowered gltf_pbr graph)
   * is inside the 0.5-2x band. Every combination now reads, validates and
   * lowers, and active sheen reaches Principled together with the emission. */
  for (const bool connected_emissive : {false, true}) {
    for (const bool sheen_active : {false, true}) {
      for (const bool zero_strength : {false, true}) {
        SCOPED_TRACE(std::to_string(connected_emissive) + "/" + std::to_string(sheen_active) +
                     "/" + std::to_string(zero_strength));
        GltfSheenStage s = gltf_sheen_stage(connected_emissive);
        if (connected_emissive) {
          /* Literal sheen below, so drop the translated sheen link. */
          ASSERT_TRUE(s.gltf.GetPrim().RemoveProperty(pxr::TfToken("inputs:sheen_color")));
          s.translate.CreateInput(pxr::TfToken("emission"), pxr::SdfValueTypeNames->Float)
              .Set(1.0f);
          s.translate.CreateOutput(pxr::TfToken("emissive_out"),
                                   pxr::SdfValueTypeNames->Color3f);
          ASSERT_TRUE(
              s.gltf.CreateInput(pxr::TfToken("emissive"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(s.translate.ConnectableAPI(), pxr::TfToken("emissive_out")));
        }
        else {
          s.gltf.CreateInput(pxr::TfToken("emissive"), pxr::SdfValueTypeNames->Color3f)
              .Set(pxr::GfVec3f(0.4f, 0.3f, 0.2f));
        }
        s.gltf.CreateInput(pxr::TfToken("sheen_color"), pxr::SdfValueTypeNames->Color3f)
            .Set(sheen_active ? pxr::GfVec3f(0.3f, 0.2f, 0.1f) : pxr::GfVec3f(0.0f, 0.0f, 0.0f));
        if (zero_strength) {
          s.gltf.CreateInput(pxr::TfToken("emissive_strength"), pxr::SdfValueTypeNames->Float)
              .Set(0.0f);
        }
        materialx::Graph graph;
        string error;
        ASSERT_TRUE(materialx::read_usdshade_graph(s.material, &graph, &error)) << error;
        EXPECT_TRUE(materialx::validate(graph));
        ShaderGraph shader_graph;
        ASSERT_TRUE(materialx::lower(graph, &shader_graph));
        PrincipledBsdfNode *principled = nullptr;
        for (ShaderNode *node : shader_graph.nodes) {
          principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
        }
        ASSERT_NE(principled, nullptr);
        EXPECT_FLOAT_EQ(principled->get_sheen_weight(), sheen_active ? 1.0f : 0.0f);
        if (connected_emissive) {
          EXPECT_NE(principled->input("Emission Color")->link, nullptr);
        }
        else {
          EXPECT_EQ(principled->get_emission_color(), make_float3(0.4f, 0.3f, 0.2f));
        }
        EXPECT_FLOAT_EQ(principled->get_emission_strength(), zero_strength ? 0.0f : 1.0f);
      }
    }
  }
  /* With active literal sheen: zero, negative-channel and positive emissive,
   * with a literal or connected emissive_strength (here the translation's
   * metallic_out), are all admitted; an earlier revision refused the negative-channel and
   * the connected-strength cases. */
  struct Case {
    const char *name;
    pxr::GfVec3f emissive;
    bool linked_strength;
  };
  for (const Case &c : {Case{"zero emissive", pxr::GfVec3f(0.0f, 0.0f, 0.0f), false},
                        Case{"negative emissive", pxr::GfVec3f(-0.1f, 0.0f, 0.0f), false},
                        Case{"linked strength", pxr::GfVec3f(0.4f, 0.3f, 0.2f), true},
                        Case{"zero emissive, linked strength",
                             pxr::GfVec3f(0.0f, 0.0f, 0.0f),
                             true}})
  {
    SCOPED_TRACE(c.name);
    GltfSheenStage s = gltf_sheen_stage(c.linked_strength);
    if (c.linked_strength) {
      ASSERT_TRUE(s.gltf.GetPrim().RemoveProperty(pxr::TfToken("inputs:sheen_color")));
      ASSERT_TRUE(
          s.gltf.CreateInput(pxr::TfToken("emissive_strength"), pxr::SdfValueTypeNames->Float)
              .ConnectToSource(s.translate.ConnectableAPI(), pxr::TfToken("metallic_out")));
    }
    s.gltf.CreateInput(pxr::TfToken("sheen_color"), pxr::SdfValueTypeNames->Color3f)
        .Set(pxr::GfVec3f(0.3f, 0.2f, 0.1f));
    s.gltf.CreateInput(pxr::TfToken("emissive"), pxr::SdfValueTypeNames->Color3f)
        .Set(c.emissive);
    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(s.material, &graph, &error)) << error;
    EXPECT_TRUE(materialx::validate(graph));
    ShaderGraph shader_graph;
    EXPECT_TRUE(materialx::lower(graph, &shader_graph));
  }
}

TEST(materialx_usdshade_reader, batch50_standard_surface_to_gltf_pbr_sheen_color_feeds_gltf_sheen)
{
  /* b80x W0/W01/W5 shape: gltf_pbr sheen_color <- standard_surface_to_gltf_pbr
   * sheen_color_out (= sheen_color * sheen), clearcoat literal 0. Connected
   * sheen is active even when the translated value is 0 (W0): Principled
   * then gets a zero tint, i.e. no sheen closure at render time. Connected
   * sheen_roughness <- sheen_roughness_out is squared and remapped. */
  for (const float sheen : {0.0f, 0.01f, 5.0f}) {
    for (const bool connected_roughness : {false, true}) {
      SCOPED_TRACE(std::to_string(sheen) + (connected_roughness ? " linked sr" : " default sr"));
      GltfSheenStage s = gltf_sheen_stage(true);
      s.translate.CreateInput(pxr::TfToken("sheen"), pxr::SdfValueTypeNames->Float).Set(sheen);
      s.gltf.CreateInput(pxr::TfToken("clearcoat"), pxr::SdfValueTypeNames->Float).Set(0.0f);
      if (connected_roughness) {
        ASSERT_TRUE(s.gltf.CreateInput(pxr::TfToken("sheen_roughness"),
                                       pxr::SdfValueTypeNames->Float)
                        .ConnectToSource(s.translate.ConnectableAPI(),
                                         pxr::TfToken("sheen_roughness_out")));
      }
      materialx::Graph source;
      string error;
      ASSERT_TRUE(materialx::read_usdshade_graph(s.material, &source, &error)) << error;
      ASSERT_TRUE(materialx::validate(source));
      ShaderGraph lowered;
      ASSERT_TRUE(materialx::lower(source, &lowered));
      PrincipledBsdfNode *principled = gltf_sheen_principled(lowered);
      ASSERT_NE(principled, nullptr);
      EXPECT_FLOAT_EQ(principled->get_sheen_weight(), 1.0f);
      EXPECT_NE(principled->input("Sheen Tint")->link, nullptr);
      EXPECT_NE(principled->input("Base Color")->link, nullptr);
      EXPECT_FLOAT_EQ(principled->get_coat_weight(), 0.0f);
      if (connected_roughness) {
        const ShaderOutput *link = principled->input("Sheen Roughness")->link;
        ASSERT_NE(link, nullptr);
        EXPECT_NE(link->parent->name.find("gltf_sheen.conty_kulla_microfiber_roughness"),
                  string::npos)
            << link->parent->name.string();
        bool squared = false;
        for (ShaderNode *node : lowered.nodes) {
          if (auto *math = dynamic_cast<MathNode *>(node)) {
            if (math->name.find("gltf_sheen_roughness_sq") != string::npos) {
              squared = math->get_math_type() == NODE_MATH_MULTIPLY &&
                        math->input("Value1")->link != nullptr &&
                        math->input("Value1")->link == math->input("Value2")->link;
            }
          }
        }
        EXPECT_TRUE(squared);
      }
      else {
        EXPECT_EQ(principled->input("Sheen Roughness")->link, nullptr);
        /* gltf default sheen_roughness 0 -> floor 0.005 -> 0.246775. */
        EXPECT_NEAR(principled->get_sheen_roughness(), 0.246775f, 1e-5f);
      }
    }
  }
}

TEST(materialx_usdshade_reader, admits_unsupported_openpbr_inputs_at_declared_defaults)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/OpenPBRUnsupportedDefaults"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader surface = shader("OpenPBR");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  surface.CreateInput(pxr::TfToken("specular_weight"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  surface.CreateInput(pxr::TfToken("specular_color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(1.0f, 1.0f, 1.0f));
  surface.CreateInput(pxr::TfToken("specular_roughness_anisotropy"),
                      pxr::SdfValueTypeNames->Float)
      .Set(0.0f);
  surface.CreateInput(pxr::TfToken("transmission_weight"), pxr::SdfValueTypeNames->Float)
      .Set(0.0f);
  surface.CreateInput(pxr::TfToken("transmission_color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(1.0f, 1.0f, 1.0f));
  surface.CreateInput(pxr::TfToken("transmission_depth"), pxr::SdfValueTypeNames->Float)
      .Set(0.0f);
  surface.CreateInput(pxr::TfToken("transmission_scatter"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.0f, 0.0f, 0.0f));
  surface.CreateInput(pxr::TfToken("transmission_scatter_anisotropy"),
                      pxr::SdfValueTypeNames->Float)
      .Set(0.0f);
  surface.CreateInput(pxr::TfToken("transmission_dispersion_scale"),
                      pxr::SdfValueTypeNames->Float)
      .Set(0.0f);
  surface.CreateInput(pxr::TfToken("transmission_dispersion_abbe_number"),
                      pxr::SdfValueTypeNames->Float)
      .Set(20.0f);
  surface.CreateInput(pxr::TfToken("subsurface_weight"), pxr::SdfValueTypeNames->Float)
      .Set(0.0f);
  surface.CreateInput(pxr::TfToken("subsurface_color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.8f, 0.8f, 0.8f));
  surface.CreateInput(pxr::TfToken("subsurface_radius"), pxr::SdfValueTypeNames->Float)
      .Set(1.0f);
  surface.CreateInput(pxr::TfToken("subsurface_radius_scale"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(1.0f, 0.5f, 0.25f));
  surface.CreateInput(pxr::TfToken("subsurface_scatter_anisotropy"),
                      pxr::SdfValueTypeNames->Float)
      .Set(0.0f);
  surface.CreateInput(pxr::TfToken("coat_roughness_anisotropy"), pxr::SdfValueTypeNames->Float)
      .Set(0.0f);
  surface.CreateInput(pxr::TfToken("coat_darkening"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  surface.CreateInput(pxr::TfToken("thin_film_weight"), pxr::SdfValueTypeNames->Float)
      .Set(0.0f);
  surface.CreateInput(pxr::TfToken("thin_film_thickness"), pxr::SdfValueTypeNames->Float)
      .Set(0.5f);
  surface.CreateInput(pxr::TfToken("thin_film_ior"), pxr::SdfValueTypeNames->Float).Set(1.4f);
  surface.CreateInput(pxr::TfToken("geometry_thin_walled"), pxr::SdfValueTypeNames->Bool)
      .Set(false);
  surface.CreateInput(pxr::TfToken("geometry_tangent"), pxr::SdfValueTypeNames->Float3);
  surface.CreateInput(pxr::TfToken("geometry_coat_tangent"), pxr::SdfValueTypeNames->Float3);
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, rejects_unsupported_openpbr_inputs_off_declared_default)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/OpenPBROffDefaultUnsupported"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, material.GetPath().AppendChild(pxr::TfToken("OpenPBR")));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  surface.CreateInput(pxr::TfToken("coat_darkening"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  graph.nodes.push_back({"sentinel", "unsupported"});
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("OpenPBR input has no direct Cycles equivalent: coat_darkening"),
            string::npos)
      << error;
  ASSERT_EQ(graph.nodes.size(), 1u);
  EXPECT_EQ(graph.nodes[0].name, "sentinel");
}

TEST(materialx_usdshade_reader, rejects_unsupported_openpbr_inputs_with_nonfinite_default)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/OpenPBRNonfiniteUnsupported"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, material.GetPath().AppendChild(pxr::TfToken("OpenPBR")));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  surface.CreateInput(pxr::TfToken("coat_darkening"), pxr::SdfValueTypeNames->Float)
      .Set(std::numeric_limits<float>::quiet_NaN());
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  graph.nodes.push_back({"sentinel", "unsupported"});
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("OpenPBR input has no direct Cycles equivalent: coat_darkening"),
            string::npos)
      << error;
  ASSERT_EQ(graph.nodes.size(), 1u);
  EXPECT_EQ(graph.nodes[0].name, "sentinel");
}

TEST(materialx_usdshade_reader, openpbr_unvalued_normal_ports_keep_geometry_defaults)
{
  for (const auto &type : {pxr::SdfValueTypeNames->Float3, pxr::SdfValueTypeNames->Vector3f}) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    const auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/Material"));
    auto surface = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/Material/Surface"));
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(1.0f);
    surface.CreateInput(pxr::TfToken("geometry_normal"), type);
    surface.CreateInput(pxr::TfToken("geometry_coat_normal"), type);
    surface.CreateInput(pxr::TfToken("geometry_tangent"), type);
    surface.CreateInput(pxr::TfToken("geometry_coat_tangent"), type);
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
  }
}

TEST(materialx_usdshade_reader, openpbr_explicit_zero_normal_is_not_an_implicit_default)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  const auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/Material"));
  auto surface = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/Material/Surface"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  surface.CreateInput(pxr::TfToken("geometry_normal"), pxr::SdfValueTypeNames->Vector3f)
      .Set(pxr::GfVec3f(0.0f));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
  materialx::Graph graph;
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("geometry_normal"), string::npos);
}

TEST(materialx_usdshade_reader, standard_surface_unvalued_geometry_ports_keep_defaults)
{
  for (const auto &type : {pxr::SdfValueTypeNames->Float3, pxr::SdfValueTypeNames->Vector3f}) {
    StandardSurfaceGeometryFixture fixture;
    for (const char *name : {"normal", "coat_normal", "tangent"}) {
      fixture.surface.CreateInput(pxr::TfToken(name), type)
          .SetSdrMetadataByKey(pxr::TfToken("defaultgeomprop"),
                              string(name) == "tangent" ? "Tworld" : "Nworld");
    }
    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(fixture.material, &graph, &error)) << error;
    ASSERT_EQ(graph.nodes.size(), 1u);
    EXPECT_TRUE(graph.nodes[0].vector3_inputs.empty());
    EXPECT_TRUE(graph.nodes[0].links.empty());
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
  }
}

TEST(materialx_usdshade_reader, standard_surface_explicit_geometry_vectors_are_preserved)
{
  for (const auto &type : {pxr::SdfValueTypeNames->Float3, pxr::SdfValueTypeNames->Vector3f}) {
    for (const pxr::GfVec3f value : {pxr::GfVec3f(0.0f), pxr::GfVec3f(0.0f, 0.0f, 1.0f)}) {
      StandardSurfaceGeometryFixture fixture;
      for (const char *name : {"normal", "coat_normal", "tangent"}) {
        fixture.surface.CreateInput(pxr::TfToken(name), type).Set(value);
      }
      materialx::Graph graph;
      string error;
      ASSERT_TRUE(materialx::read_usdshade_graph(fixture.material, &graph, &error)) << error;
      ASSERT_EQ(graph.nodes.size(), 1u);
      for (const char *name : {"normal", "coat_normal", "tangent"}) {
        ASSERT_TRUE(graph.nodes[0].vector3_inputs.contains(name));
        EXPECT_EQ(graph.nodes[0].vector3_inputs.at(name), make_float3(value[0], value[1], value[2]));
      }
      ShaderGraph lowered;
      ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
    }
  }
}

TEST(materialx_usdshade_reader, standard_surface_malformed_geometry_ports_reject_transactionally)
{
  for (const auto &type : {pxr::SdfValueTypeNames->Float3, pxr::SdfValueTypeNames->Vector3f}) {
    for (const char *name : {"normal", "coat_normal", "tangent"}) {
      for (const string &kind : {"blocked", "sample_only", "sample_with_default",
                                "dangling", "dangling_with_default"}) {
        SCOPED_TRACE(string(name) + ":" + kind + ":" + type.GetAsToken().GetString());
        StandardSurfaceGeometryFixture fixture;
        const auto input = fixture.surface.CreateInput(pxr::TfToken(name), type);
        if (kind == "blocked") {
          input.GetAttr().Block();
        }
        else if (kind == "sample_only" || kind == "sample_with_default") {
          input.Set(pxr::GfVec3f(0.0f, 0.0f, 1.0f), pxr::UsdTimeCode(1.0));
          if (kind == "sample_with_default") {
            input.Set(pxr::GfVec3f(0.0f, 1.0f, 0.0f));
          }
        }
        else {
          input.GetAttr().SetConnections({pxr::SdfPath("/Missing.outputs:out")});
          if (kind == "dangling_with_default") {
            input.Set(pxr::GfVec3f(0.0f, 0.0f, 1.0f));
          }
        }
        materialx::Graph graph;
        graph.nodes.push_back({"sentinel", "unsupported"});
        string error;
        EXPECT_FALSE(materialx::read_usdshade_graph(fixture.material, &graph, &error));
        EXPECT_FALSE(error.empty());
        ASSERT_EQ(graph.nodes.size(), 1u);
        EXPECT_EQ(graph.nodes[0].name, "sentinel");
      }
    }
  }
}

TEST(materialx_usdshade_reader, standard_surface_composed_disconnect_retains_defaults_and_literals)
{
  for (const auto &type : {pxr::SdfValueTypeNames->Float3, pxr::SdfValueTypeNames->Vector3f}) {
    for (const bool has_literal : {false, true}) {
      StandardSurfaceGeometryFixture fixture;
      for (const char *name : {"normal", "coat_normal", "tangent"}) {
        const auto input = fixture.surface.CreateInput(pxr::TfToken(name), type);
        /* A stronger disconnect must hide even an unusable weaker endpoint. */
        input.GetAttr().SetConnections({pxr::SdfPath("/Missing.outputs:out")});
        if (has_literal) {
          input.Set(pxr::GfVec3f(0.0f, 0.0f, 1.0f));
        }
      }
      fixture.stage->SetEditTarget(fixture.stage->GetSessionLayer());
      for (const char *name : {"normal", "coat_normal", "tangent"}) {
        const auto input = fixture.surface.GetInput(pxr::TfToken(name));
        ASSERT_TRUE(input.DisconnectSource());
        EXPECT_TRUE(input.GetAttr().HasAuthoredConnections());
        pxr::SdfPathVector connections;
        input.GetAttr().GetConnections(&connections);
        EXPECT_TRUE(connections.empty());
      }
      materialx::Graph graph;
      string error;
      ASSERT_TRUE(materialx::read_usdshade_graph(fixture.material, &graph, &error)) << error;
      ASSERT_EQ(graph.nodes.size(), 1u);
      EXPECT_TRUE(graph.nodes[0].links.empty());
      EXPECT_EQ(graph.nodes[0].vector3_inputs.size(), has_literal ? 3u : 0u);
      if (has_literal) {
        for (const char *name : {"normal", "coat_normal", "tangent"}) {
          EXPECT_EQ(graph.nodes[0].vector3_inputs.at(name), make_float3(0.0f, 0.0f, 1.0f));
        }
      }
      ShaderGraph lowered;
      ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
    }
  }
}

TEST(materialx_usdshade_reader, standard_surface_wrong_geometry_types_reject_transactionally)
{
  for (const auto &type : {pxr::SdfValueTypeNames->Float, pxr::SdfValueTypeNames->Color3f,
                           pxr::SdfValueTypeNames->String}) {
    for (const char *name : {"normal", "coat_normal", "tangent"}) {
      StandardSurfaceGeometryFixture fixture;
      fixture.surface.CreateInput(pxr::TfToken(name), type);
      materialx::Graph graph;
      graph.nodes.push_back({"sentinel", "unsupported"});
      string error;
      EXPECT_FALSE(materialx::read_usdshade_graph(fixture.material, &graph, &error));
      EXPECT_NE(error.find(name), string::npos) << error;
      ASSERT_EQ(graph.nodes.size(), 1u);
      EXPECT_EQ(graph.nodes[0].name, "sentinel");
    }
  }
}

TEST(materialx_usdshade_reader, standard_surface_actual_imported_nested_graph_lowers)
{
  /* Exact canonical USDA from the public two-material .mtlx import regression.
   * Retains real typed ports, defaults, metadata and NodeGraph forwarding;
   * no shader replacement or canonical rewriting to fit the reader. */
  const char *usda =
      R"MTLX_CANONICAL(#usda 1.0

def Scope "Looks"
{
    def Material "Material"
    {
        token outputs:mtlx:surface.connect = </Looks/Material/Root.outputs:surface>

        def NodeGraph "Root"
        {
            token outputs:surface (
                customData = {
                    string materialXType = "surfaceshader"
                }
            )
            token outputs:surface.connect = </Looks/Material/Root/Nested.outputs:surface>

            def NodeGraph "Nested"
            {
                color3f outputs:NG_mask__mask_color (
                    customData = {
                        string materialXType = "color3"
                    }
                )
                color3f outputs:NG_mask__mask_color.connect = </Looks/Material/Root/Nested/NG_mask__tint.outputs:out>
                color3f outputs:NG_surface__nested_color (
                    customData = {
                        string materialXType = "color3"
                    }
                )
                color3f outputs:NG_surface__nested_color.connect = </Looks/Material/Root/Nested/NG_surface__tinted_mix.outputs:out>
                token outputs:root__RootMaterial_surfaceshader (
                    customData = {
                        string materialXType = "surfaceshader"
                    }
                )
                token outputs:root__RootMaterial_surfaceshader.connect = </Looks/Material/Root/Nested/root__root_surface.outputs:out>
                token outputs:root__SecondRootMaterial_surfaceshader (
                    customData = {
                        string materialXType = "surfaceshader"
                    }
                )
                token outputs:root__SecondRootMaterial_surfaceshader.connect = </Looks/Material/Root/Nested/root__root_surface.outputs:out>
                token outputs:surface (
                    customData = {
                        string materialXType = "surfaceshader"
                    }
                )
                token outputs:surface.connect = </Looks/Material/Root/Nested/root__root_surface.outputs:out>

                def Shader "NG_mask__tint" (
                    customData = {
                        string materialXNodeDef = "ND_constant_color3"
                    }
                )
                {
                    uniform token info:id = "ND_constant_color3"
                    color3f inputs:value = (0.05, 0.1, 0.15)
                    color3f outputs:out
                }

                def Shader "NG_surface__tint" (
                    customData = {
                        string materialXNodeDef = "ND_constant_color3"
                    }
                )
                {
                    uniform token info:id = "ND_constant_color3"
                    color3f inputs:value = (0.2, 0.4, 0.6)
                    color3f outputs:out
                }

                def Shader "NG_surface__tinted_mix" (
                    customData = {
                        string materialXNodeDef = "ND_mix_color3"
                    }
                )
                {
                    uniform token info:id = "ND_mix_color3"
                    color3f inputs:bg.connect = </Looks/Material/Root/Nested.outputs:NG_mask__mask_color>
                    color3f inputs:fg.connect = </Looks/Material/Root/Nested/NG_surface__tint.outputs:out>
                    float inputs:mix = 0.5 (
                        sdrMetadata = {
                            string uisoftmax = "1.0"
                            string uisoftmin = "0.0"
                        }
                    )
                    color3f outputs:out
                }

                def Shader "root__root_surface" (
                    customData = {
                        string materialXNodeDef = "ND_standard_surface_surfaceshader"
                    }
                )
                {
                    uniform token info:id = "ND_standard_surface_surfaceshader"
                    float inputs:base = 0.9 (
                        sdrMetadata = {
                            string uifolder = "Base"
                            string uimax = "1.0"
                            string uimin = "0.0"
                            string uiname = "Base"
                        }
                    )
                    color3f inputs:base_color (
                        sdrMetadata = {
                            string uifolder = "Base"
                            string uimax = "1,1,1"
                            string uimin = "0,0,0"
                            string uiname = "Base Color"
                        }
                    )
                    color3f inputs:base_color.connect = </Looks/Material/Root/Nested.outputs:NG_surface__nested_color>
                    float inputs:coat = 0 (
                        sdrMetadata = {
                            string uifolder = "Coat"
                            string uimax = "1.0"
                            string uimin = "0.0"
                            string uiname = "Coat"
                        }
                    )
                    float inputs:coat_affect_color = 0 (
                        sdrMetadata = {
                            string uiadvanced = "true"
                            string uifolder = "Coat"
                            string uimax = "1"
                            string uimin = "0"
                            string uiname = "Coat Affect Color"
                        }
                    )
                    float inputs:coat_affect_roughness = 0 (
                        sdrMetadata = {
                            string uiadvanced = "true"
                            string uifolder = "Coat"
                            string uimax = "1"
                            string uimin = "0"
                            string uiname = "Coat Affect Roughness"
                        }
                    )
                    float inputs:coat_anisotropy = 0 (
          )MTLX_CANONICAL"
      R"MTLX_CANONICAL(              sdrMetadata = {
                            string uiadvanced = "true"
                            string uifolder = "Coat"
                            string uimax = "1.0"
                            string uimin = "0.0"
                            string uiname = "Coat Anisotropy"
                        }
                    )
                    color3f inputs:coat_color = (1, 1, 1) (
                        sdrMetadata = {
                            string uifolder = "Coat"
                            string uimax = "1,1,1"
                            string uimin = "0,0,0"
                            string uiname = "Coat Color"
                        }
                    )
                    float inputs:coat_IOR = 1.5 (
                        sdrMetadata = {
                            string uifolder = "Coat"
                            string uimin = "0.0"
                            string uiname = "Coat Index of Refraction"
                            string uisoftmax = "3.0"
                            string uisoftmin = "1.0"
                        }
                    )
                    vector3f inputs:coat_normal (
                        sdrMetadata = {
                            string defaultgeomprop = "Nworld"
                            string uifolder = "Coat"
                            string uiname = "Coat normal"
                        }
                    )
                    float inputs:coat_rotation = 0 (
                        sdrMetadata = {
                            string uiadvanced = "true"
                            string uifolder = "Coat"
                            string uimax = "1.0"
                            string uimin = "0.0"
                            string uiname = "Coat Rotation"
                        }
                    )
                    float inputs:coat_roughness = 0.1 (
                        sdrMetadata = {
                            string uifolder = "Coat"
                            string uimax = "1.0"
                            string uimin = "0.0"
                            string uiname = "Coat Roughness"
                        }
                    )
                    float inputs:diffuse_roughness = 0 (
                        sdrMetadata = {
                            string uiadvanced = "true"
                            string uifolder = "Base"
                            string uimax = "1.0"
                            string uimin = "0.0"
                            string uiname = "Diffuse Roughness"
                        }
                    )
                    float inputs:emission = 0 (
                        sdrMetadata = {
                            string uifolder = "Emission"
                            string uimin = "0.0"
                            string uiname = "Emission"
                            string uisoftmax = "1.0"
                        }
                    )
                    color3f inputs:emission_color = (1, 1, 1) (
                        sdrMetadata = {
                            string uifolder = "Emission"
                            string uimax = "1,1,1"
                            string uimin = "0,0,0"
                            string uiname = "Emission Color"
                        }
                    )
                    float inputs:metalness = 0 (
                        sdrMetadata = {
                            string uifolder = "Base"
                            string uimax = "1.0"
                            string uimin = "0.0"
                            string uiname = "Metalness"
                        }
                    )
                    vector3f inputs:normal (
                        sdrMetadata = {
                            string defaultgeomprop = "Nworld"
                            string uifolder = "Geometry"
                            string uiname = "Normal"
                        }
                    )
                    color3f inputs:opacity = (1, 1, 1) (
                        sdrMetadata = {
                            string uifolder = "Geometry"
                            string uimax = "1,1,1"
                            string uimin = "0,0,0"
                            string uiname = "Opacity"
                        }
                    )
                    float inputs:sheen = 0 (
                        sdrMetadata = {
                            string uiadvanced = "true"
                            string uifolder = "Sheen"
                            string uimax = "1.0"
                            string uimin = "0.0"
                            string uiname = "Sheen"
                        }
                    )
                    color3f inputs:sheen_color = (1, 1, 1) (
                        sdrMetadata = {
                            string uiadvanced = "true"
                            string uifolder = "Sheen"
                            string uimax = "1,1,1"
                            string uimin = "0,0,0"
                            string uiname = "Sheen Color"
                        }
                    )
                    float inputs:sheen_roughness = 0.3 (
                        sdrMetadata = {
                            string uiadvanced = "true"
                            string uifolder = "Sheen"
                            string uimax = "1.0"
                            string uimin = "0.0"
                            string uiname = "Sheen Roughness"
                        }
                    )
                    float inputs:specular = 0.35 (
                        sdrMetadata = {
                            string uifolder = "Specular"
                            string uimax = "1.0"
                            string uimin = "0.0"
                            string uiname = "Specular"
                        }
                    )
                    float inputs:specular_anisotropy = 0 (
                        sdr)MTLX_CANONICAL"
      R"MTLX_CANONICAL(Metadata = {
                            string uiadvanced = "true"
                            string uifolder = "Specular"
                            string uimax = "1.0"
                            string uimin = "0.0"
                            string uiname = "Specular Anisotropy"
                        }
                    )
                    color3f inputs:specular_color = (1, 1, 1) (
                        sdrMetadata = {
                            string uifolder = "Specular"
                            string uimax = "1,1,1"
                            string uimin = "0,0,0"
                            string uiname = "Specular Color"
                        }
                    )
                    float inputs:specular_IOR = 1.5 (
                        sdrMetadata = {
                            string uifolder = "Specular"
                            string uimin = "0.0"
                            string uiname = "Index of Refraction"
                            string uisoftmax = "3.0"
                            string uisoftmin = "1.0"
                        }
                    )
                    float inputs:specular_rotation = 0 (
                        sdrMetadata = {
                            string uiadvanced = "true"
                            string uifolder = "Specular"
                            string uimax = "1.0"
                            string uimin = "0.0"
                            string uiname = "Specular Rotation"
                        }
                    )
                    float inputs:specular_roughness = 0.2 (
                        sdrMetadata = {
                            string uifolder = "Specular"
                            string uimax = "1.0"
                            string uimin = "0.0"
                            string uiname = "Specular Roughness"
                        }
                    )
                    float inputs:subsurface = 0 (
                        sdrMetadata = {
                            string uiadvanced = "true"
                            string uifolder = "Subsurface"
                            string uimax = "1.0"
                            string uimin = "0.0"
                            string uiname = "Subsurface"
                        }
                    )
                    float inputs:subsurface_anisotropy = 0 (
                        sdrMetadata = {
                            string uiadvanced = "true"
                            string uifolder = "Subsurface"
                            string uimax = "1.0"
                            string uimin = "-1.0"
                            string uiname = "Subsurface Anisotropy"
                        }
                    )
                    color3f inputs:subsurface_color = (1, 1, 1) (
                        sdrMetadata = {
                            string uiadvanced = "true"
                            string uifolder = "Subsurface"
                            string uimax = "1,1,1"
                            string uimin = "0,0,0"
                            string uiname = "Subsurface Color"
                        }
                    )
                    color3f inputs:subsurface_radius = (1, 1, 1) (
                        sdrMetadata = {
                            string uiadvanced = "true"
                            string uifolder = "Subsurface"
                            string uimax = "1,1,1"
                            string uimin = "0,0,0"
                            string uiname = "Subsurface Radius"
                        }
                    )
                    float inputs:subsurface_scale = 1 (
                        sdrMetadata = {
                            string uiadvanced = "true"
                            string uifolder = "Subsurface"
                            string uimin = "0.0"
                            string uiname = "Subsurface Scale"
                            string uisoftmax = "10.0"
                        }
                    )
                    vector3f inputs:tangent (
                        sdrMetadata = {
                            string defaultgeomprop = "Tworld"
                            string uifolder = "Geometry"
                            string uiname = "Tangent Input"
                        }
                    )
                    float inputs:thin_film_IOR = 1.5 (
                        sdrMetadata = {
                            string uiadvanced = "true"
                            string uifolder = "Thin Film"
                            string uimin = "0.0"
                            string uiname = "Thin Film Index of Refraction"
                            string uisoftmax = "3.0"
                            string uisoftmin = "1.0"
                        }
                    )
                    float inputs:thin_film_thickness = 0 (
                        sdrMetadata = {
                            string uiadvanced = "true"
                            string uifolder = "Thin Film"
                            string uimin = "0.0"
                            string uiname = "Thin Film Thickness"
                            string uisoftmax = "2000.0"
                        }
                    )
                    bool inputs:thin_walled = 0 (
                        sdrMetadata = {
                            string uiadvanced = "true"
                            string uifolder = "Geometry"
                            string uiname = "Thin Walled"
                        }
                    )
                    float inputs:transmission = 0 (
                        sdrMetadata = {
                            string uiadvanced = "true"
                            string uifolder = "Transmission"
                            string uimax = "1.0"
                            string uimin = "0.0"
                            string uiname = "Transmission"
                        }
                    )
   )MTLX_CANONICAL"
      R"MTLX_CANONICAL(                 color3f inputs:transmission_color = (1, 1, 1) (
                        sdrMetadata = {
                            string uiadvanced = "true"
                            string uifolder = "Transmission"
                            string uimax = "1,1,1"
                            string uimin = "0,0,0"
                            string uiname = "Transmission Color"
                        }
                    )
                    float inputs:transmission_depth = 0 (
                        sdrMetadata = {
                            string uiadvanced = "true"
                            string uifolder = "Transmission"
                            string uimin = "0.0"
                            string uiname = "Transmission Depth"
                            string uisoftmax = "100.0"
                        }
                    )
                    float inputs:transmission_dispersion = 0 (
                        sdrMetadata = {
                            string uiadvanced = "true"
                            string uifolder = "Transmission"
                            string uimin = "0.0"
                            string uiname = "Transmission Dispersion"
                            string uisoftmax = "100.0"
                        }
                    )
                    float inputs:transmission_extra_roughness = 0 (
                        sdrMetadata = {
                            string uiadvanced = "true"
                            string uifolder = "Transmission"
                            string uimax = "1.0"
                            string uimin = "-1.0"
                            string uiname = "Transmission Roughness"
                            string uisoftmin = "0.0"
                        }
                    )
                    color3f inputs:transmission_scatter = (0, 0, 0) (
                        sdrMetadata = {
                            string uiadvanced = "true"
                            string uifolder = "Transmission"
                            string uimax = "1,1,1"
                            string uimin = "0,0,0"
                            string uiname = "Transmission Scatter"
                        }
                    )
                    float inputs:transmission_scatter_anisotropy = 0 (
                        sdrMetadata = {
                            string uiadvanced = "true"
                            string uifolder = "Transmission"
                            string uimax = "1.0"
                            string uimin = "0.0"
                            string uiname = "Transmission Anisotropy"
                        }
                    )
                    token outputs:out
                }
            }
        }
    }
}

def "World"
{
    def Mesh "BindingTarget" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {
        rel material:binding = </Looks/Material>
    }
}

)MTLX_CANONICAL";
  const auto stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage->GetRootLayer()->ImportFromString(string(usda)));
  const auto material = pxr::UsdShadeMaterial(stage->GetPrimAtPath(pxr::SdfPath("/Looks/Material")));
  ASSERT_TRUE(material);
  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  EXPECT_EQ(graph.nodes.size(), 4u);
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
}

TEST(materialx_usdshade_reader, standard_surface_declared_unvalued_four_scalars_use_sdk_defaults)
{
  for (const char *version : ss_scalar_versions) {
    StandardSurfaceGeometryFixture fixture;
    fixture.surface.CreateIdAttr(pxr::VtValue(pxr::TfToken(version)));
    for (const char *name : ss_scalar_fields) {
      fixture.surface.CreateInput(pxr::TfToken(name), pxr::SdfValueTypeNames->Float);
    }
    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(fixture.material, &graph, &error)) << error;
    ASSERT_EQ(graph.nodes.size(), 1u);
    EXPECT_FLOAT_EQ(graph.nodes[0].inputs.at("base"), 0.9f);
    for (const char *name : ss_scalar_fields) {
      ASSERT_TRUE(graph.nodes[0].inputs.contains(name)) << name;
      EXPECT_FLOAT_EQ(graph.nodes[0].inputs.at(name), ss_scalar_default(name));
    }
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
  }
}

TEST(materialx_usdshade_reader, standard_surface_four_scalar_explicit_and_linked_values_preserved)
{
  for (const char *version : ss_scalar_versions) {
    for (const char *name : ss_scalar_fields) {
      for (const float value : {0.0f, 0.4f}) {
        for (const bool connected : {false, true}) {
          StandardSurfaceGeometryFixture fixture;
          fixture.surface.CreateIdAttr(pxr::VtValue(pxr::TfToken(version)));
          auto input = fixture.surface.CreateInput(pxr::TfToken(name),
                                                   pxr::SdfValueTypeNames->Float);
          input.Set(value);
          if (connected) {
            ASSERT_TRUE(input.ConnectToSource(ss_scalar_source(fixture, value)));
          }
          materialx::Graph graph;
          string error;
          ASSERT_TRUE(materialx::read_usdshade_graph(fixture.material, &graph, &error)) << error;
          const auto &surface = graph.nodes.back();
          if (connected) {
            ASSERT_TRUE(surface.links.contains(name));
            ASSERT_EQ(graph.nodes.size(), 2u);
            EXPECT_FLOAT_EQ(graph.nodes[0].inputs.at("value"), value);
            EXPECT_FALSE(surface.inputs.contains(name));
          }
          else {
            EXPECT_FLOAT_EQ(surface.inputs.at(name), value);
          }
          ShaderGraph lowered;
          ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
        }
      }
    }
  }
}

TEST(materialx_usdshade_reader,
     standard_surface_four_scalar_malformed_values_reject_transactionally)
{
  for (const char *version : ss_scalar_versions) {
    for (const char *name : ss_scalar_fields) {
      for (const string &mode : {"blocked",
                                 "sample",
                                 "sample_default",
                                 "dangling",
                                 "dangling_default",
                                 "multiple_default"})
      {
        SCOPED_TRACE(string(version) + ":" + name + ":" + mode);
        StandardSurfaceGeometryFixture fixture;
        fixture.surface.CreateIdAttr(pxr::VtValue(pxr::TfToken(version)));
        auto input = fixture.surface.CreateInput(pxr::TfToken(name),
                                                 pxr::SdfValueTypeNames->Float);
        if (mode == "blocked") {
          input.GetAttr().Block();
        }
        else if (mode == "sample" || mode == "sample_default") {
          input.Set(0.4f, pxr::UsdTimeCode(1.0));
          if (mode == "sample_default") {
            input.Set(0.2f);
          }
        }
        else {
          pxr::SdfPathVector sources = {pxr::SdfPath("/Missing.outputs:out")};
          if (mode == "multiple_default") {
            sources.insert(sources.begin(), ss_scalar_source(fixture, 0.4f).GetAttr().GetPath());
          }
          ASSERT_TRUE(input.GetAttr().SetConnections(sources));
          if (mode == "dangling_default" || mode == "multiple_default") {
            input.Set(0.2f);
          }
        }
        ss_scalar_reject(fixture.material);
      }
    }
  }
}

TEST(materialx_usdshade_reader, standard_surface_four_scalar_wrong_types_reject)
{
  for (const auto &type : {pxr::SdfValueTypeNames->Double,
                           pxr::SdfValueTypeNames->Int,
                           pxr::SdfValueTypeNames->Color3f})
  {
    for (const char *name : ss_scalar_fields) {
      StandardSurfaceGeometryFixture fixture;
      fixture.surface.CreateInput(pxr::TfToken(name), type);
      ss_scalar_reject(fixture.material);
    }
  }
}

TEST(materialx_usdshade_reader,
     standard_surface_four_scalar_composed_disconnect_uses_default_or_literal)
{
  for (const char *version : ss_scalar_versions) {
    for (const bool literal : {false, true}) {
      StandardSurfaceGeometryFixture fixture;
      fixture.surface.CreateIdAttr(pxr::VtValue(pxr::TfToken(version)));
      for (const char *name : ss_scalar_fields) {
        auto input = fixture.surface.CreateInput(pxr::TfToken(name),
                                                 pxr::SdfValueTypeNames->Float);
        input.GetAttr().SetConnections({pxr::SdfPath("/Missing.outputs:out")});
        if (literal) {
          input.Set(0.4f);
        }
      }
      fixture.stage->SetEditTarget(fixture.stage->GetSessionLayer());
      for (const char *name : ss_scalar_fields) {
        auto input = fixture.surface.GetInput(pxr::TfToken(name));
        ASSERT_TRUE(input.DisconnectSource());
        pxr::SdfPathVector paths;
        input.GetAttr().GetConnections(&paths);
        ASSERT_TRUE(paths.empty());
      }
      materialx::Graph graph;
      string error;
      ASSERT_TRUE(materialx::read_usdshade_graph(fixture.material, &graph, &error)) << error;
      ASSERT_EQ(graph.nodes.size(), 1u);
      for (const char *name : ss_scalar_fields) {
        EXPECT_FLOAT_EQ(graph.nodes[0].inputs.at(name), literal ? 0.4f : ss_scalar_default(name));
      }
      ShaderGraph lowered;
      ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
    }
  }
}

TEST(materialx_usdshade_reader, standard_surface_defaults_extend_known_fields_only)
{
  for (const char *version : ss_scalar_versions) {
    StandardSurfaceGeometryFixture fixture;
    fixture.surface.CreateIdAttr(pxr::VtValue(pxr::TfToken(version)));
    ASSERT_TRUE(fixture.surface.GetPrim().RemoveProperty(pxr::TfToken("inputs:base")));
    fixture.surface.CreateInput(pxr::TfToken("specular"), pxr::SdfValueTypeNames->Float).Set(1.0f);
    const float base = string(version) == "ND_standard_surface_surfaceshader_100" ? 0.8f : 1.0f;
    for (const bool declared : {false, true}) {
      if (declared) {
        for (const char *name : {"base", "sheen_roughness", "coat_roughness", "specular_IOR"}) {
          fixture.surface.CreateInput(pxr::TfToken(name), pxr::SdfValueTypeNames->Float);
        }
        fixture.surface.CreateInput(pxr::TfToken("sheen_color"), pxr::SdfValueTypeNames->Color3f);
      }
      materialx::Graph graph;
      string error;
      ASSERT_TRUE(materialx::read_usdshade_graph(fixture.material, &graph, &error)) << error;
      const auto &node = graph.nodes.back();
      for (const char *name : ss_scalar_fields) {
        EXPECT_FLOAT_EQ(node.inputs.at(name), ss_scalar_default(name));
      }
      EXPECT_FLOAT_EQ(node.inputs.at("base"), base);
      EXPECT_FLOAT_EQ(node.inputs.at("sheen_roughness"), 0.3f);
      EXPECT_FLOAT_EQ(node.inputs.at("coat_roughness"), 0.1f);
      EXPECT_FLOAT_EQ(node.inputs.at("specular_IOR"), 1.5f);
      EXPECT_EQ(node.color3_inputs.at("sheen_color"), one_float3());
    }
    // Default completion does not authorize unknown or nondefault restricted inputs.
    fixture.surface.CreateInput(pxr::TfToken("unknown_surface_input"),
                                pxr::SdfValueTypeNames->Float);
    ss_scalar_reject(fixture.material);
    ASSERT_TRUE(
        fixture.surface.GetPrim().RemoveProperty(pxr::TfToken("inputs:unknown_surface_input")));
    fixture.surface.CreateInput(pxr::TfToken("transmission_depth"), pxr::SdfValueTypeNames->Float)
        .Set(0.5f);
    ss_scalar_reject(fixture.material);
  }
}

TEST(materialx_usdshade_reader, standard_surface_scalar_fallback_leaves_other_models_unchanged)
{
  const std::pair<const char *, const char *> cases[] = {
      {"ND_open_pbr_surface_surfaceshader", "base_weight"},
      {"ND_disney_principled", "sheen"},
      {"ND_gltf_pbr_surfaceshader", "roughness"}};
  for (const auto &[id, name] : cases) {
    const auto stage = pxr::UsdStage::CreateInMemory();
    const auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Material"));
    auto surface = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Material/Surface"));
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    auto input = surface.CreateInput(pxr::TfToken(name), pxr::SdfValueTypeNames->Float);
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
    ss_scalar_reject(material);
    input.Set(0.4f);
    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << id << ":" << error;
    EXPECT_FLOAT_EQ(graph.nodes.back().inputs.at(name), 0.4f);
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << id << ":" << error;
  }
}

TEST(materialx_usdshade_reader, standard_surface_exact_canonical_unvalued_weights_lowers)
{
  ss_scalar_exact_fixture(0);
}

TEST(materialx_usdshade_reader, standard_surface_exact_canonical_unvalued_roughness_lowers)
{
  ss_scalar_exact_fixture(1);
}

TEST(materialx_usdshade_reader, standard_surface_exact_canonical_authored_defaults_control)
{
  ss_scalar_exact_fixture(2);
}

TEST(materialx_usdshade_reader, batch3_standard_surface_to_gltf_pbr_feeds_gltf_pbr)
{
  /* closureq8r2 fixture shape: gltf_pbr base_color/metallic/roughness wired
   * to standard_surface_to_gltf_pbr's computed outputs. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Q8Mat"));
  pxr::UsdShadeShader translate = pxr::UsdShadeShader::Define(stage,
                                                              pxr::SdfPath("/Looks/Q8Mat/t"));
  pxr::UsdShadeShader gltf = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/Q8Mat/g"));
  translate.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_standard_surface_to_gltf_pbr")));
  translate.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.8f, 0.6f, 0.4f));
  translate.CreateInput(pxr::TfToken("base"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  translate.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
      .Set(0.36f);
  translate.CreateOutput(pxr::TfToken("base_color_out"), pxr::SdfValueTypeNames->Color3f);
  translate.CreateOutput(pxr::TfToken("metallic_out"), pxr::SdfValueTypeNames->Float);
  translate.CreateOutput(pxr::TfToken("roughness_out"), pxr::SdfValueTypeNames->Float);
  gltf.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_gltf_pbr_surfaceshader")));
  gltf.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(gltf.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(translate.ConnectableAPI(), pxr::TfToken("base_color_out")));
  ASSERT_TRUE(gltf.CreateInput(pxr::TfToken("metallic"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(translate.ConnectableAPI(), pxr::TfToken("metallic_out")));
  ASSERT_TRUE(gltf.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(translate.ConnectableAPI(), pxr::TfToken("roughness_out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(gltf.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_TRUE(materialx::validate(source));
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
}

TEST(materialx_usdshade_reader, batch3_usd_preview_surface_accepts_vector3f_default_normal)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Preview"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_UsdPreviewSurface_surfaceshader")));
  surface.CreateInput(pxr::TfToken("normal"), pxr::SdfValueTypeNames->Vector3f)
      .Set(pxr::GfVec3f(0.0f, 0.0f, 1.0f));
  surface.CreateInput(pxr::TfToken("useSpecularWorkflow"), pxr::SdfValueTypeNames->Int).Set(1);
  surface.CreateInput(pxr::TfToken("specularColor"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.04f, 0.04f, 0.04f));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ASSERT_TRUE(materialx::validate(graph));

  /* A non-default vector3f normal is still refused. */
  surface.GetInput(pxr::TfToken("normal")).Set(pxr::GfVec3f(0.0f, 1.0f, 0.0f));
  materialx::Graph tilted;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &tilted, &error));
  EXPECT_NE(error.find("UsdPreviewSurface normal"), string::npos) << error;
}

/* The real reader expansion of
 * ND_standard_surface_to_gltf_pbr. With specular_roughness = 1 and default
 * anisotropy, roughness_anisotropy gives outy = 1, so denumerator = 1 - outy = 0,
 * anisotropy = sqrt(0 / 0) = NaN, and ifgreatereq(0, 0, in1 = 0, in2 = NaN)
 * must select in1 = 0. The Mix-based select leaked 0 * NaN = NaN (the GPU lane
 * read mask 0,0,0). D0 (all defaults) is the finite control: in2 = sqrt(0/0.96). */
TEST(materialx_usdshade_reader, gltf_pbr_anisotropy_strength_zero_denominator_selects_zero)
{
  for (const bool boundary : {true, false}) {
    SCOPED_TRACE(boundary ? "L2 specular_roughness=1 (1-outy == 0)" : "D0 defaults");
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/GltfAnisotropy"));
    const auto shader = [&](const char *name, const char *id) {
      pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
          stage, material.GetPath().AppendChild(pxr::TfToken(name)));
      result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      return result;
    };
    pxr::UsdShadeShader translate = shader("Translate", "ND_standard_surface_to_gltf_pbr");
    if (boundary) {
      ASSERT_TRUE(translate
                      .CreateInput(pxr::TfToken("specular_roughness"),
                                   pxr::SdfValueTypeNames->Float)
                      .Set(1.0f));
    }
    translate.CreateOutput(pxr::TfToken("anisotropy_strength_out"),
                           pxr::SdfValueTypeNames->Float);
    pxr::UsdShadeShader observed = shader("Observed", "ND_convert_float_color3");
    observed.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
    ASSERT_TRUE(observed.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(translate.ConnectableAPI(),
                                     pxr::TfToken("anisotropy_strength_out")));
    pxr::UsdShadeShader surface = shader("Surface", "ND_surface_unlit");
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission"), pxr::SdfValueTypeNames->Float)
                    .Set(1.0f));
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("opacity"), pxr::SdfValueTypeNames->Float)
                    .Set(1.0f));
    ASSERT_TRUE(surface
                    .CreateInput(pxr::TfToken("emission_color"),
                                 pxr::SdfValueTypeNames->Color3f)
                    .ConnectToSource(observed.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
    const auto select = std::find_if(graph.nodes.begin(), graph.nodes.end(),
                                     [](const materialx::Node &node) {
                                       return node.nodedef == "ND_ifgreatereq_float";
                                     });
    ASSERT_NE(select, graph.nodes.end());
    EXPECT_TRUE(std::any_of(graph.nodes.begin(), graph.nodes.end(),
                            [](const materialx::Node &node) {
                              return node.nodedef == "ND_divide_float";
                            }));
    AnisotropyStrengthFoldGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
    EmissionNode *emission = nullptr;
    for (ShaderNode *node : lowered.nodes) {
      if (auto *candidate = dynamic_cast<EmissionNode *>(node)) {
        ASSERT_EQ(emission, nullptr);
        emission = candidate;
      }
    }
    ASSERT_NE(emission, nullptr);
    lowered.fold_constants();
    ASSERT_EQ(emission->input("Color")->link, nullptr);
    const float3 color = emission->get_color();
    for (const float channel : {color.x, color.y, color.z}) {
      EXPECT_TRUE(std::isfinite(channel)) << channel;
      EXPECT_EQ(std::bit_cast<uint32_t>(channel), std::bit_cast<uint32_t>(0.0f)) << channel;
    }
  }
}

/* A literal gltf_pbr normal was admitted and
 * ignored (the Principled Normal fell back to the shading normal; render changed <2%).
 * MaterialX 1.39.4 bxdf/gltf_pbr.mtlx wires `normal` (Nworld, world space) into every base
 * and sheen BSDF and `clearcoat_normal` into the clearcoat BSDF; Cycles' Principled Normal
 * and Coat Normal are world-space shading normals, so a unit literal is seeded on each. */
TEST(materialx_usdshade_reader, b54_gltf_pbr_literal_normals_reach_principled)
{
  B54Scene scene;
  struct Case {
    const char *label;
    string ports;
    const char *socket;
    float3 expected;
  };
  const Case cases[] = {
      {"normal", b54_gltf_geometry_ports(" = (0.6, 0, 0.8)"), "Normal",
       make_float3(0.6f, 0.0f, 0.8f)},
      {"clearcoat_normal", b54_gltf_geometry_ports("", "", " = (0.6, 0, 0.8)"), "Coat Normal",
       make_float3(0.6f, 0.0f, 0.8f)},
  };
  for (const Case &c : cases) {
    SCOPED_TRACE(c.label);
    ShaderGraph lowered;
    string error;
    ASSERT_TRUE(lineage_lower_usda(b54_gltf_usda(c.ports), &lowered, &error)) << error;
    PrincipledBsdfNode *principled = b54_find_principled(lowered);
    ASSERT_NE(principled, nullptr);
    lowered.finalize(scene.scene.get());
    const std::optional<float3> folded = b54_folded_normal(principled->input(c.socket));
    ASSERT_TRUE(folded.has_value()) << "literal " << c.label << " was dropped";
    EXPECT_NEAR(folded->x, c.expected.x, 1e-6f);
    EXPECT_NEAR(folded->y, c.expected.y, 1e-6f);
    EXPECT_NEAR(folded->z, c.expected.z, 1e-6f);
    /* The other normal socket keeps the geometry normal. */
    const char *other = string(c.socket) == "Normal" ? "Coat Normal" : "Normal";
    EXPECT_FALSE(b54_folded_normal(principled->input(other)).has_value()) << other;
  }
  /* Control: declared, unvalued ports keep Nworld (the shading normal). */
  ShaderGraph lowered;
  string error;
  ASSERT_TRUE(lineage_lower_usda(b54_gltf_usda(b54_gltf_geometry_ports("")), &lowered, &error))
      << error;
  PrincipledBsdfNode *principled = b54_find_principled(lowered);
  ASSERT_NE(principled, nullptr);
  lowered.finalize(scene.scene.get());
  EXPECT_FALSE(b54_folded_normal(principled->input("Normal")).has_value());
  EXPECT_FALSE(b54_folded_normal(principled->input("Coat Normal")).has_value());
}

/* Literals the seeding cannot represent faithfully stay refused by name: Cycles
 * normalizes a closure normal, MaterialX 1.39.4 gltf_pbr does not, so only a unit
 * vector is admitted; zero and non-finite have no direction at all. */
TEST(materialx_usdshade_reader, b54_gltf_pbr_refuses_non_unit_literal_normals_by_name)
{
  for (const char *port : {"normal", "clearcoat_normal"}) {
    for (const char *value : {" = (0, 0, 0)", " = (0, 0, 2)", " = (0.5, 0, 0.5)", " = (inf, 0, 1)"})
    {
      SCOPED_TRACE(string(port) + value);
      const string ports = string(port) == "normal" ? b54_gltf_geometry_ports(value) :
                                                      b54_gltf_geometry_ports("", "", value);
      materialx::Graph graph;
      string error;
      EXPECT_FALSE(b51_read_usda(b54_gltf_usda(ports), &graph, &error));
      EXPECT_NE(error.find(string("gltf_pbr ") + port), string::npos) << error;
      EXPECT_TRUE(graph.nodes.empty());
    }
  }
}

/* NOT a lowering defect (measured render delta -0.24%). MaterialX
 * 1.39.4 gltf_pbr feeds `tangent` only to microfacet lobes whose roughness_uv is isotropic
 * while anisotropy_strength is 0 (the reader pins it to that default), so the reference is
 * tangent-independent; the reader admits the literal and Cycles never receives it. The
 * lowered graphs with and without the literal are identical; the measured difference is
 * between two tile positions, not two graphs. */
TEST(materialx_usdshade_reader, b54_gltf_pbr_literal_tangent_is_inert_and_not_lowered)
{
  const auto lower_signature = [](const string &usda, string *signature) {
    ShaderGraph lowered;
    string error;
    if (!lineage_lower_usda(usda, &lowered, &error)) {
      *signature = "ERROR " + error;
      return;
    }
    PrincipledBsdfNode *principled = b54_find_principled(lowered);
    ASSERT_NE(principled, nullptr);
    EXPECT_EQ(principled->get_anisotropic(), 0.0f);
    EXPECT_EQ(principled->input("Tangent")->link, nullptr);
    std::vector<string> names;
    for (ShaderNode *node : lowered.nodes) {
      names.push_back(string(node->type->name.c_str()) + ":" + node->name.string());
    }
    std::sort(names.begin(), names.end());
    for (const string &name : names) {
      *signature += name + ";";
    }
  };
  string without, with;
  lower_signature(b54_gltf_usda(b54_gltf_geometry_ports("")), &without);
  lower_signature(b54_gltf_usda(b54_gltf_geometry_ports("", " = (0, 1, 0)")), &with);
  EXPECT_EQ(with, without);
  EXPECT_EQ(without.find("ERROR"), string::npos) << without;
}

/* NOT reproduced at graph level (measured render delta -0.49%). The
 * importer authors the nodedef default sheen_roughness = 0 for the unauthored source, so
 * both render columns carried byte-identical canonical USDA (sha256 502aa5842fea... in g3 and
 * s3). Pin that an absent and an authored 0 lower to the same Principled sheen. */
TEST(materialx_usdshade_reader, b54_gltf_pbr_sheen_roughness_default_equals_authored_zero)
{
  const string sheen = "     color3f inputs:sheen_color = (1, 1, 1)\n";
  float roughness[2] = {-1.0f, -1.0f};
  float weight[2] = {-1.0f, -1.0f};
  int index = 0;
  for (const string authored : {string(), string("0")}) {
    ShaderGraph lowered;
    string error;
    ASSERT_TRUE(lineage_lower_usda(b54_gltf_usda(sheen, authored), &lowered, &error)) << error;
    PrincipledBsdfNode *principled = b54_find_principled(lowered);
    ASSERT_NE(principled, nullptr);
    EXPECT_EQ(principled->input("Sheen Roughness")->link, nullptr);
    roughness[index] = principled->get_sheen_roughness();
    weight[index] = principled->get_sheen_weight();
    index++;
  }
  EXPECT_EQ(roughness[0], roughness[1]);
  EXPECT_EQ(weight[0], 1.0f);
  EXPECT_EQ(weight[1], 1.0f);
}

CCL_NAMESPACE_END
