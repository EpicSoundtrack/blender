/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* SHADING-UTIL family reader tests, moved verbatim from
 * materialx_usdshade_reader_test.cpp (phase 3.1 step-16 test
 * carve-out). The lineage and chiang-hair fixture islands are
 * copied (the god TU keeps its originals; read_closures_test.cpp /
 * read_surface_test.cpp carry their own copies) inside anonymous
 * namespaces. Suite names are unchanged so printed test names stay
 * stable. */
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










/* Helper island copied from materialx_usdshade_reader_test.cpp (which keeps its
 * original); anonymous namespace keeps this copy internal-linkage. */
namespace {
/* Refused-at-Sync cases that an earlier
 * revision of this reader accepted. Each fixture mirrors the shape of a retained imported
 * USDA document reduced to the node under test. */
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
}  // namespace

/* Helper island copied from materialx_usdshade_reader_test.cpp (which keeps its
 * original); anonymous namespace keeps this copy internal-linkage. */
namespace {
namespace {
/* Fixtures: chiang_hair_bsdf under a generic <surface>, with caller-supplied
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

string b51_chiang_roughness_shader(const string &inputs)
{
  return "  def Shader \"rough\" {\n"
         "   uniform token info:id = \"ND_chiang_hair_roughness\"\n" +
         inputs +
         "   float2 outputs:roughness_R\n"
         "   float2 outputs:roughness_TT\n"
         "   float2 outputs:roughness_TRT\n"
         "  }\n";
}

const string b51_linked_roughness_triple =
    "   float2 inputs:roughness_R.connect = </Looks/Material/rough.outputs:roughness_R>\n"
    "   float2 inputs:roughness_TT.connect = </Looks/Material/rough.outputs:roughness_TT>\n"
    "   float2 inputs:roughness_TRT.connect = </Looks/Material/rough.outputs:roughness_TRT>\n";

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

PrincipledHairBsdfNode *b51_find_hair(ShaderGraph &graph)
{
  return dynamic_cast<PrincipledHairBsdfNode *>(lineage_find(graph, "hair"));
}
}  // namespace
}  // namespace

/* Helper island copied from materialx_usdshade_reader_test.cpp (which keeps its
 * original); anonymous namespace keeps this copy internal-linkage. */
namespace {
/* Fixtures: the importer's canonical USDA shape (Material -> Root -> Nested
 * NodeGraph outputs, shaders named root__<node>, every nodedef input declared and
 * literal defaults authored), as retained from a 2026-11-22 GPU-lane
 * USDA readback. */
namespace {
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

/* chiang_hair_absorption_from_color -> chiang_hair_bsdf
 * absorption_coefficient, every other chiang input at its authored nodedef default. */
string b54_chiang_absorption_usda(const float color, const float azimuthal_roughness)
{
  const string c = std::to_string(color);
  return b54_material(
      "    def Shader \"root__absorb\" {\n"
      "     uniform token info:id = \"ND_chiang_hair_absorption_from_color\"\n"
      "     float inputs:azimuthal_roughness = " + std::to_string(azimuthal_roughness) + "\n"
      "     color3f inputs:color = (" + c + ", " + c + ", " + c + ")\n"
      "     vector3f outputs:absorption\n"
      "    }\n"
      "    def Shader \"root__n\" {\n"
      "     uniform token info:id = \"ND_chiang_hair_bsdf\"\n"
      "     vector3f inputs:absorption_coefficient.connect = <" + b54_nested +
      "root__absorb.outputs:absorption>\n"
      "     float inputs:cuticle_angle = 0.5\n"
      "     vector3f inputs:curve_direction\n"
      "     float inputs:ior = 1.55\n"
      "     vector3f inputs:normal\n"
      "     float2 inputs:roughness_R = (0.1, 0.1)\n"
      "     float2 inputs:roughness_TRT = (0.2, 0.2)\n"
      "     float2 inputs:roughness_TT = (0.05, 0.05)\n"
      "     color3f inputs:tint_R = (1, 1, 1)\n"
      "     color3f inputs:tint_TRT = (1, 1, 1)\n"
      "     color3f inputs:tint_TT = (1, 1, 1)\n"
      "     token outputs:out\n"
      "    }\n" +
      b54_generic_surface("root__n"));
}

/* MaterialX 1.39.4 pbrlib/genglsl/mx_chiang_hair_bsdf.glsl
 * mx_chiang_hair_absorption_from_color. */
float b54_chiang_absorption_reference(const float color, const float b)
{
  const float b2 = b * b, b3 = b2 * b, b4 = b3 * b, b5 = b4 * b;
  const float b_fac = 5.969f - 0.215f * b + 2.532f * b2 - 10.73f * b3 + 5.574f * b4 +
                      0.245f * b5;
  const float sigma = std::log(std::min(std::max(color, 0.001f), 1.0f)) / b_fac;
  return sigma * sigma;
}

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
}  // namespace
}  // namespace

TEST(materialx_usdshade_reader, reads_npr_facingratio_float)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader view = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/ViewDirection"));
  view.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_viewdirection_vector3")));
  view.CreateInput(pxr::TfToken("space"), pxr::SdfValueTypeNames->String).Set("world");
  view.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);

  pxr::UsdShadeShader facing = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Facing"));
  facing.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_facingratio_float")));
  ASSERT_TRUE(facing.CreateInput(pxr::TfToken("viewdirection"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(view.ConnectableAPI(), pxr::TfToken("out")));
  facing.CreateInput(pxr::TfToken("normal"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.0f, 0.0f, 1.0f));
  facing.CreateInput(pxr::TfToken("faceforward"), pxr::SdfValueTypeNames->Bool).Set(true);
  facing.CreateInput(pxr::TfToken("invert"), pxr::SdfValueTypeNames->Bool).Set(false);
  facing.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(facing.ConnectableAPI(), pxr::TfToken("out")));

  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  const materialx::Node *read_facing = nullptr;
  const materialx::Node *read_view = nullptr;
  for (const materialx::Node &node : graph.nodes) {
    read_facing = node.nodedef == "ND_facingratio_float" ? &node : read_facing;
    read_view = node.nodedef == "ND_viewdirection_vector3" ? &node : read_view;
  }
  ASSERT_NE(read_facing, nullptr);
  ASSERT_NE(read_view, nullptr);
  EXPECT_EQ(read_facing->links.at("viewdirection").source_node, read_view->name);
  EXPECT_EQ(read_facing->vector3_inputs.at("normal"), make_float3(0.0f, 0.0f, 1.0f));
  EXPECT_EQ(read_facing->int_inputs.at("faceforward"), 1);
  EXPECT_EQ(read_facing->int_inputs.at("invert"), 0);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_npr_gooch_shade_literal_controls)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Gooch"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader gooch = shader("GoochNode");
  gooch.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_gooch_shade")));
  gooch.CreateInput(pxr::TfToken("warm_color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.8f, 0.7f, 0.4f));
  gooch.CreateInput(pxr::TfToken("cool_color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.2f, 0.3f, 0.9f));
  gooch.CreateInput(pxr::TfToken("specular_intensity"), pxr::SdfValueTypeNames->Float)
      .Set(0.5f);
  gooch.CreateInput(pxr::TfToken("shininess"), pxr::SdfValueTypeNames->Float).Set(32.0f);
  gooch.CreateInput(pxr::TfToken("light_direction"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(1.0f, -0.5f, -0.5f));
  gooch.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  pxr::UsdShadeShader surface = shader("OpenPBR");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(gooch.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
    return node.nodedef == "ND_gooch_shade";
  });
  ASSERT_NE(found, graph.nodes.end());
  EXPECT_EQ(found->color3_inputs.at("warm_color"), make_float3(0.8f, 0.7f, 0.4f));
  EXPECT_EQ(found->color3_inputs.at("cool_color"), make_float3(0.2f, 0.3f, 0.9f));
  EXPECT_EQ(found->vector3_inputs.at("light_direction"), make_float3(1.0f, -0.5f, -0.5f));
  EXPECT_FLOAT_EQ(found->inputs.at("specular_intensity"), 0.5f);
  EXPECT_FLOAT_EQ(found->inputs.at("shininess"), 32.0f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_chiang_hair_roughness_named_vector2_outputs)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader surface = shader("OpenPBR");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader longitudinal = shader("Longitudinal");
  longitudinal.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  longitudinal.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  longitudinal.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);

  pxr::UsdShadeShader roughness = shader("HairRoughness");
  roughness.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_chiang_hair_roughness")));
  ASSERT_TRUE(roughness.CreateInput(pxr::TfToken("longitudinal"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(longitudinal.ConnectableAPI(), pxr::TfToken("out")));
  roughness.CreateInput(pxr::TfToken("azimuthal"), pxr::SdfValueTypeNames->Float).Set(0.35f);
  roughness.CreateInput(pxr::TfToken("scale_TT"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  roughness.CreateInput(pxr::TfToken("scale_TRT"), pxr::SdfValueTypeNames->Float).Set(2.0f);
  roughness.CreateOutput(pxr::TfToken("roughness_R"), pxr::SdfValueTypeNames->Float2);
  roughness.CreateOutput(pxr::TfToken("roughness_TT"), pxr::SdfValueTypeNames->Float2);
  roughness.CreateOutput(pxr::TfToken("roughness_TRT"), pxr::SdfValueTypeNames->Float2);

  pxr::UsdShadeShader extract = shader("ExtractRoughnessX");
  extract.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_vector2")));
  ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(roughness.ConnectableAPI(), pxr::TfToken("roughness_TRT")));
  extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
  extract.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));

  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  const materialx::Node *read_roughness = nullptr;
  const materialx::Node *read_extract = nullptr;
  for (const materialx::Node &node : graph.nodes) {
    read_roughness = node.nodedef == "ND_chiang_hair_roughness" ? &node : read_roughness;
    read_extract = node.nodedef == "ND_extract_vector2" ? &node : read_extract;
  }
  ASSERT_NE(read_roughness, nullptr);
  ASSERT_NE(read_extract, nullptr);
  EXPECT_TRUE(read_roughness->links.contains("longitudinal"));
  EXPECT_FLOAT_EQ(read_roughness->inputs.at("azimuthal"), 0.35f);
  EXPECT_FLOAT_EQ(read_roughness->inputs.at("scale_TT"), 0.5f);
  EXPECT_FLOAT_EQ(read_roughness->inputs.at("scale_TRT"), 2.0f);
  EXPECT_EQ(read_extract->links.at("in").source_output, "roughness_TRT");

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_pbr_remainder_artistic_ior_and_deon_melanin_nodes)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/PbrRemainder"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  /* Real pbrlib_defs.mtlx PBR helper nodedefs:
   * - ND_artistic_ior(reflectivity, edge_color) -> color3 ior/extinction;
   * - ND_deon_hair_absorption_from_melanin(...) -> vector3 absorption. */
  pxr::UsdShadeShader reflectivity = shader("Reflectivity");
  reflectivity.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color3")));
  reflectivity.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.25f, 0.36f, 0.49f));
  reflectivity.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  pxr::UsdShadeShader artistic = shader("ArtisticIOR");
  artistic.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_artistic_ior")));
  ASSERT_TRUE(artistic.CreateInput(pxr::TfToken("reflectivity"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(reflectivity.ConnectableAPI(), pxr::TfToken("out")));
  artistic.CreateInput(pxr::TfToken("edge_color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.2f, 0.5f, 0.8f));
  artistic.CreateOutput(pxr::TfToken("ior"), pxr::SdfValueTypeNames->Color3f);
  artistic.CreateOutput(pxr::TfToken("extinction"), pxr::SdfValueTypeNames->Color3f);

  pxr::UsdShadeShader conductor = shader("Conductor");
  conductor.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_conductor_bsdf")));
  ASSERT_TRUE(conductor.CreateInput(pxr::TfToken("ior"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(artistic.ConnectableAPI(), pxr::TfToken("ior")));
  ASSERT_TRUE(conductor.CreateInput(pxr::TfToken("extinction"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(artistic.ConnectableAPI(), pxr::TfToken("extinction")));
  conductor.CreateInput(pxr::TfToken("weight"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  conductor.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(0.05f, 0.05f));
  conductor.CreateInput(pxr::TfToken("thinfilm_thickness"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  conductor.CreateInput(pxr::TfToken("thinfilm_ior"), pxr::SdfValueTypeNames->Float).Set(1.5f);
  conductor.CreateInput(pxr::TfToken("distribution"), pxr::SdfValueTypeNames->String).Set("ggx");
  conductor.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader concentration = shader("Concentration");
  concentration.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  concentration.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  concentration.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);

  pxr::UsdShadeShader melanin = shader("MelaninAbsorption");
  melanin.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_deon_hair_absorption_from_melanin")));
  ASSERT_TRUE(melanin.CreateInput(pxr::TfToken("melanin_concentration"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(concentration.ConnectableAPI(), pxr::TfToken("out")));
  melanin.CreateInput(pxr::TfToken("melanin_redness"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  melanin.CreateInput(pxr::TfToken("eumelanin_color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.657704f, 0.498077f, 0.254107f));
  melanin.CreateInput(pxr::TfToken("pheomelanin_color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.829444f, 0.67032f, 0.349938f));
  melanin.CreateOutput(pxr::TfToken("absorption"), pxr::SdfValueTypeNames->Float3);
  ASSERT_TRUE(conductor.CreateInput(pxr::TfToken("normal"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(melanin.ConnectableAPI(), pxr::TfToken("absorption")));

  pxr::UsdShadeShader generic = shader("Surface");
  generic.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
  ASSERT_TRUE(generic.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
                  .ConnectToSource(conductor.ConnectableAPI(), pxr::TfToken("out")));
  generic.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(generic.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  const materialx::Node *read_artistic = nullptr;
  const materialx::Node *read_melanin = nullptr;
  for (const materialx::Node &node : graph.nodes) {
    read_artistic = node.nodedef == "ND_artistic_ior" ? &node : read_artistic;
    read_melanin = node.nodedef == "ND_deon_hair_absorption_from_melanin" ? &node : read_melanin;
  }
  ASSERT_NE(read_artistic, nullptr);
  EXPECT_EQ(read_artistic->links.at("reflectivity").type, materialx::Type::Color3);
  EXPECT_EQ(read_artistic->outputs.at("ior"), materialx::Type::Color3);
  EXPECT_EQ(read_artistic->outputs.at("extinction"), materialx::Type::Color3);
  ASSERT_NE(read_melanin, nullptr);
  EXPECT_EQ(read_melanin->links.at("melanin_concentration").type, materialx::Type::Float);
  EXPECT_FLOAT_EQ(read_melanin->inputs.at("melanin_redness"), 0.5f);
  EXPECT_EQ(read_melanin->outputs.at("absorption"), materialx::Type::Vector3);

  ASSERT_TRUE(materialx::validate(graph));
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));

  /* The public SDK uses the Vector3f role for the same connected output. */
  ASSERT_TRUE(melanin.GetPrim().RemoveProperty(pxr::TfToken("outputs:absorption")));
  melanin.CreateOutput(pxr::TfToken("absorption"), pxr::SdfValueTypeNames->Vector3f);
  materialx::Graph canonical_graph;
  error.clear();
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &canonical_graph, &error)) << error;
  ASSERT_TRUE(materialx::validate(canonical_graph));
  ShaderGraph canonical_lowered;
  ASSERT_TRUE(materialx::lower(canonical_graph, &canonical_lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_blackbody_color3)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader temperature = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Temperature"));
  temperature.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  temperature.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(4100.0f);
  temperature.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);

  pxr::UsdShadeShader blackbody = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Blackbody"));
  blackbody.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_blackbody")));
  ASSERT_TRUE(blackbody.CreateInput(pxr::TfToken("temperature"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(temperature.ConnectableAPI(), pxr::TfToken("out")));
  blackbody.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(blackbody.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;

  const materialx::Node *read_blackbody = nullptr;
  for (const materialx::Node &node : graph.nodes) {
    read_blackbody = node.nodedef == "ND_blackbody" ? &node : read_blackbody;
  }
  ASSERT_NE(read_blackbody, nullptr);
  EXPECT_FLOAT_EQ(read_blackbody->inputs.at("temperature"), 4100.0f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  MaterialXBlackbodyNode *native_blackbody = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    native_blackbody = node->name == "Blackbody" ? dynamic_cast<MaterialXBlackbodyNode *>(node) :
                                                   native_blackbody;
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(native_blackbody, nullptr);
  EXPECT_FLOAT_EQ(native_blackbody->get_temperature(), 4100.0f);
  EXPECT_EQ(native_blackbody->input("Temperature")->link, nullptr);
  ASSERT_NE(principled, nullptr);
  EXPECT_EQ(principled->input("Base Color")->link, native_blackbody->output("Color"));
}

/* Real MaterialX pbrlib/pbrlib_defs.mtlx nodedefs ND_roughness_anisotropy /
 * ND_glossiness_anisotropy -- see usdshade_reader.cpp's roughness_anisotropy_id
 * declaration comment (and graph.cpp's matching one) for the full
 * mx_roughness_anisotropy.osl / pbrlib_ng.mtlx citation. Reached end-to-end
 * the same way the invert_vector2/smoothstep_vector2 tests above reach a
 * vector2 producer: ND_extract_vector2 recurses through read_vector2_output(),
 * so this exercises the real reader dispatch, not just graph.cpp's lower(). */
TEST(materialx_usdshade_reader, reads_and_lowers_roughness_and_glossiness_anisotropy)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/RoughnessAnisotropy"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/RoughnessAnisotropy").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader roughness = shader(
      "Roughness", "ND_roughness_anisotropy", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader glossiness = shader(
      "Glossiness", "ND_glossiness_anisotropy", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader anisotropy_source = shader(
      "AnisotropySource", "ND_constant_float", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader extract_roughness = shader(
      "ExtractRoughness", "ND_extract_vector2", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader extract_glossiness = shader(
      "ExtractGlossiness", "ND_extract_vector2", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader sum = shader("Sum", "ND_add_float", pxr::SdfValueTypeNames->Float);

  roughness.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  anisotropy_source.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.6f);
  ASSERT_TRUE(roughness.CreateInput(pxr::TfToken("anisotropy"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(anisotropy_source.ConnectableAPI(), pxr::TfToken("out")));
  glossiness.CreateInput(pxr::TfToken("glossiness"), pxr::SdfValueTypeNames->Float).Set(0.75f);
  glossiness.CreateInput(pxr::TfToken("anisotropy"), pxr::SdfValueTypeNames->Float).Set(0.3f);
  extract_roughness.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
  extract_glossiness.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(1);
  ASSERT_TRUE(extract_roughness.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(roughness.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(extract_glossiness.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(glossiness.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(sum.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract_roughness.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(sum.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract_glossiness.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(sum.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));

  bool has_roughness_sqr = false, has_invert1 = false, has_anisotropy_clamped = false;
  for (ShaderNode *node : lowered.nodes) {
    has_roughness_sqr |= node->name == "Roughness.roughness_sqr";
    has_invert1 |= node->name == "Glossiness.invert1";
    has_anisotropy_clamped |= node->name == "Glossiness.anisotropy_clamped";
  }
  EXPECT_TRUE(has_roughness_sqr);
  EXPECT_TRUE(has_invert1);
  EXPECT_TRUE(has_anisotropy_clamped);
}

TEST(materialx_usdshade_reader, rejects_roughness_anisotropy_with_non_float_input)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/RoughnessAnisotropyBad"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/RoughnessAnisotropyBad").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader roughness = shader(
      "Roughness", "ND_roughness_anisotropy", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader extract = shader(
      "Extract", "ND_extract_vector2", pxr::SdfValueTypeNames->Float);
  /* 'roughness' authored as a vector2 instead of the real nodedef's float --
   * must fail closed, not silently truncate. */
  roughness.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.5f, 0.5f));
  roughness.CreateInput(pxr::TfToken("anisotropy"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
  ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(roughness.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &source, &error));
}

/* Real MaterialX pbrlib/pbrlib_defs.mtlx nodedef ND_roughness_dual -- see
 * usdshade_reader.cpp's roughness_dual_id declaration comment (and
 * graph.cpp's matching one) for the full mx_roughness_dual.osl citation.
 * Covers both the connected-source and literal-vector2 'roughness' input
 * forms, each with a roughness.y value on a different side of the real
 * runtime sentinel (< 0.0), reached end-to-end through read_usdshade_graph
 * + lower() the same way reads_and_lowers_roughness_and_glossiness_anisotropy
 * does above. */
TEST(materialx_usdshade_reader, reads_and_lowers_roughness_dual_both_sentinel_and_normal_branches)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/RoughnessDual"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/RoughnessDual").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  /* Literal 'roughness' with roughness.y < 0.0 -- the sentinel branch. */
  pxr::UsdShadeShader dual_sentinel = shader(
      "DualSentinel", "ND_roughness_dual", pxr::SdfValueTypeNames->Float2);
  /* Connected 'roughness' with roughness.y >= 0.0 -- the normal branch. */
  pxr::UsdShadeShader dual_normal = shader(
      "DualNormal", "ND_roughness_dual", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader roughness_source = shader(
      "RoughnessSource", "ND_combine2_vector2", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader extract_sentinel = shader(
      "ExtractSentinel", "ND_extract_vector2", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader extract_normal = shader(
      "ExtractNormal", "ND_extract_vector2", pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader sum = shader("Sum", "ND_add_float", pxr::SdfValueTypeNames->Float);

  dual_sentinel.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.5f, -1.0f));

  roughness_source.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).Set(0.4f);
  roughness_source.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(0.3f);
  ASSERT_TRUE(dual_normal.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(roughness_source.ConnectableAPI(), pxr::TfToken("out")));

  extract_sentinel.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(1);
  extract_normal.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
  ASSERT_TRUE(extract_sentinel.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(dual_sentinel.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(extract_normal.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(dual_normal.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(sum.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract_sentinel.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(sum.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract_normal.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(sum.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));

  bool has_sentinel_condition = false, has_normal_condition = false, has_normal_separate = false;
  for (ShaderNode *node : lowered.nodes) {
    has_sentinel_condition |= node->name == "DualSentinel.condition";
    has_normal_condition |= node->name == "DualNormal.condition";
    has_normal_separate |= node->name == "DualNormal.separate";
  }
  EXPECT_TRUE(has_sentinel_condition);
  EXPECT_TRUE(has_normal_condition);
  EXPECT_TRUE(has_normal_separate);
}

/* Real MaterialX pbrlib/pbrlib_defs.mtlx nodedef
 * ND_chiang_hair_absorption_from_color exposes a vector3 output named
 * 'absorption' rather than the usual 'out'. This routes that output through
 * ND_convert_vector3_color3 into OpenPBR so read_vector3_output() has to
 * accept the real named output and graph.cpp has to lower its arithmetic. */
TEST(materialx_usdshade_reader, reads_and_lowers_chiang_hair_absorption_from_color)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ChiangHairAbsorption"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/ChiangHairAbsorption").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader absorption = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/ChiangHairAbsorption/HairAbsorption"));
  absorption.CreateIdAttr(
      pxr::VtValue(pxr::TfToken("ND_chiang_hair_absorption_from_color")));
  absorption.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.7f, 0.4f, 0.2f));
  absorption.CreateInput(pxr::TfToken("azimuthal_roughness"), pxr::SdfValueTypeNames->Float)
      .Set(0.25f);
  absorption.CreateOutput(pxr::TfToken("absorption"), pxr::SdfValueTypeNames->Float3);

  pxr::UsdShadeShader as_color = shader(
      "AsColor", "ND_convert_vector3_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(as_color.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(absorption.ConnectableAPI(), pxr::TfToken("absorption")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(as_color.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));

  bool has_b_fac = false;
  bool has_blue_square = false;
  bool has_converter = false;
  for (ShaderNode *node : lowered.nodes) {
    has_b_fac |= node->name == "HairAbsorption.b_fac";
    has_blue_square |= node->name == "HairAbsorption.Blue.square";
    has_converter |= node->name == "AsColor";
  }
  EXPECT_TRUE(has_b_fac);
  EXPECT_TRUE(has_blue_square);
  EXPECT_TRUE(has_converter);
}

/* The transport authors the 'absorption' output as vector3f
 * (chiang-absorption20-p75832-v4 c2 tiles were 0/8); accept it like the
 * deon_hair_absorption_from_melanin reader already does, and still refuse
 * a non-vector3 output. */
TEST(materialx_usdshade_reader, chiang_hair_absorption_accepts_vector3f_output)
{
  for (const bool vector3f : {true, false}) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::SdfPath root("/Looks/ChiangVector3f");
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
    pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(stage, root.AppendChild(pxr::TfToken("OpenPBR")));
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    pxr::UsdShadeShader absorption = pxr::UsdShadeShader::Define(
        stage, root.AppendChild(pxr::TfToken("HairAbsorption")));
    absorption.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_chiang_hair_absorption_from_color")));
    absorption.CreateInput(pxr::TfToken("color"), pxr::SdfValueTypeNames->Color3f)
        .Set(pxr::GfVec3f(0.7f, 0.4f, 0.2f));
    absorption.CreateInput(pxr::TfToken("azimuthal_roughness"), pxr::SdfValueTypeNames->Float)
        .Set(0.25f);
    absorption.CreateOutput(pxr::TfToken("absorption"), vector3f ? pxr::SdfValueTypeNames->Vector3f :
                                                                   pxr::SdfValueTypeNames->Color3f);
    pxr::UsdShadeShader extract = pxr::UsdShadeShader::Define(stage, root.AppendChild(pxr::TfToken("Extract")));
    extract.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_vector3")));
    extract.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
    extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(2);
    ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Vector3f)
                    .ConnectToSource(absorption.ConnectableAPI(), pxr::TfToken("absorption")));
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
    materialx::Graph source;
    string error;
    if (!vector3f) {
      EXPECT_FALSE(materialx::read_usdshade_graph(material, &source, &error));
      continue;
    }
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(source, &lowered));
    bool has_blue_square = false;
    for (ShaderNode *node : lowered.nodes) {
      has_blue_square |= node->name == "HairAbsorption.Blue.square";
    }
    EXPECT_TRUE(has_blue_square);
  }
}

TEST(materialx_usdshade_reader, rejects_roughness_dual_with_non_vector2_input)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/RoughnessDualBad"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/RoughnessDualBad").AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader dual = shader(
      "Dual", "ND_roughness_dual", pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader extract = shader(
      "Extract", "ND_extract_vector2", pxr::SdfValueTypeNames->Float);
  /* 'roughness' authored as a plain float instead of the real nodedef's
   * vector2 -- must fail closed, not silently coerce. */
  dual.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
  ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(dual.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &source, &error));
}

/* A linked scale_TT/scale_TRT on ND_chiang_hair_roughness was refused with
 * "requires literal finite float input 'scale_TRT'"; the NodeDef declares both
 * as ordinary float inputs, so a connected source must resolve. */
TEST(materialx_usdshade_reader, lineage_chiang_hair_roughness_linked_scale_trt_and_tt)
{
  for (const char *linked : {"scale_TRT", "scale_TT"}) {
    const string other = string(linked) == "scale_TRT" ? "scale_TT" : "scale_TRT";
    const string output = string(linked) == "scale_TRT" ? "roughness_TRT" : "roughness_TT";
    const string usda = lineage_material(
        "/Looks/Material/convert.outputs:out",
        "  def Shader \"scale\" {\n"
        "   uniform token info:id = \"ND_constant_float\"\n"
        "   float inputs:value = 2\n"
        "   float outputs:out\n"
        "  }\n"
        "  def Shader \"hair\" {\n"
        "   uniform token info:id = \"ND_chiang_hair_roughness\"\n"
        "   float inputs:longitudinal = 0.1\n"
        "   float inputs:azimuthal = 0.2\n"
        "   float inputs:" + other + " = 0.5\n"
        "   float inputs:" + linked + " = 2\n"
        "   float inputs:" + linked + ".connect = </Looks/Material/scale.outputs:out>\n"
        "   float2 outputs:roughness_R\n"
        "   float2 outputs:roughness_TT\n"
        "   float2 outputs:roughness_TRT\n"
        "  }\n"
        "  def Shader \"convert\" {\n"
        "   uniform token info:id = \"ND_convert_vector2_surfaceshader\"\n"
        "   float2 inputs:in.connect = </Looks/Material/hair.outputs:" + output + ">\n"
        "   token outputs:out\n"
        "  }\n");
    ShaderGraph lowered;
    string error;
    ASSERT_TRUE(lineage_lower_usda(usda, &lowered, &error)) << linked << ": " << error;
    MathNode *linked_sq = dynamic_cast<MathNode *>(lineage_find(lowered, "." + output + ".scale_sq"));
    ASSERT_NE(linked_sq, nullptr) << linked;
    ASSERT_NE(linked_sq->input("Value1")->link, nullptr) << linked;
    EXPECT_EQ(linked_sq->input("Value1")->link, linked_sq->input("Value2")->link) << linked;
    const string other_output = output == "roughness_TRT" ? "roughness_TT" : "roughness_TRT";
    MathNode *literal_sq = dynamic_cast<MathNode *>(
        lineage_find(lowered, "." + other_output + ".scale_sq"));
    ASSERT_NE(literal_sq, nullptr) << linked;
    EXPECT_EQ(literal_sq->input("Value1")->link, nullptr) << linked;
    EXPECT_FLOAT_EQ(literal_sq->get_value1(), 0.5f) << linked;
  }
}

/* A document authoring ND_gooch_shade light_direction as vector3f was refused
 * with "requires literal finite vector3 input 'light_direction'" (vector3f is
 * a valid USD spelling of the MaterialX vector3 input), and the linked-five
 * case was refused on a linked warm_color. */
TEST(materialx_usdshade_reader, lineage_gooch_shade_vector3f_light_and_linked_controls)
{
  const string gooch_head =
      "  def Shader \"gooch\" {\n"
      "   uniform token info:id = \"ND_gooch_shade\"\n"
      "   color3f inputs:cool_color = (0.2, 0.3, 0.9)\n"
      "   float inputs:shininess = 32\n"
      "   float inputs:specular_intensity = 0.5\n";
  const string consumer =
      "   color3f outputs:out\n"
      "  }\n"
      "  def Shader \"convert\" {\n"
      "   uniform token info:id = \"ND_convert_color3_surfaceshader\"\n"
      "   color3f inputs:in.connect = </Looks/Material/gooch.outputs:out>\n"
      "   token outputs:out\n"
      "  }\n";
  {
    const string usda = lineage_material("/Looks/Material/convert.outputs:out",
                                         gooch_head +
                                             "   vector3f inputs:light_direction = (1, -0.5, -0.5)\n"
                                             "   color3f inputs:warm_color = (0.8, 0.7, 0.4)\n" +
                                             consumer);
    ShaderGraph lowered;
    string error;
    ASSERT_TRUE(lineage_lower_usda(usda, &lowered, &error)) << error;
    VectorMathNode *light = dynamic_cast<VectorMathNode *>(lineage_find(lowered, ".unit_lightdir"));
    ASSERT_NE(light, nullptr);
    EXPECT_EQ(light->get_vector1(), make_float3(1.0f, -0.5f, -0.5f));
    EXPECT_EQ(light->input("Vector1")->link, nullptr);
  }
  {
    const string usda = lineage_material(
        "/Looks/Material/convert.outputs:out",
        "  def Shader \"warm\" {\n"
        "   uniform token info:id = \"ND_constant_color3\"\n"
        "   color3f inputs:value = (0.8, 0.7, 0.4)\n"
        "   color3f outputs:out\n"
        "  }\n"
        "  def Shader \"light\" {\n"
        "   uniform token info:id = \"ND_constant_vector3\"\n"
        "   vector3f inputs:value = (1, -0.5, -0.5)\n"
        "   vector3f outputs:out\n"
        "  }\n" +
            gooch_head +
            "   vector3f inputs:light_direction.connect = </Looks/Material/light.outputs:out>\n"
            "   color3f inputs:warm_color.connect = </Looks/Material/warm.outputs:out>\n" +
            consumer);
    ShaderGraph lowered;
    string error;
    ASSERT_TRUE(lineage_lower_usda(usda, &lowered, &error)) << error;
    ShaderNode *light = lineage_find(lowered, ".unit_lightdir");
    ShaderNode *diffuse = lineage_find(lowered, ".diffuse");
    ASSERT_NE(light, nullptr);
    ASSERT_NE(diffuse, nullptr);
    EXPECT_NE(light->input("Vector1")->link, nullptr);
    EXPECT_NE(diffuse->input("Color1")->link, nullptr);
    EXPECT_EQ(diffuse->input("Color2")->link, nullptr);
  }
}

/* Facingratio: vector3f inputs, implicit Vworld/Nworld
 * context, and a connected boolean invert/faceforward. */
TEST(materialx_usdshade_reader, facingratio_reads_vector3f_implicit_context_and_boolean_links)
{
  for (const char *linked : {"invert", "faceforward"}) {
    SCOPED_TRACE(linked);
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/Facing"));
    const auto shader = [&](const char *name) {
      return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    };
    pxr::UsdShadeShader flag = shader("Flag");
    flag.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_boolean")));
    flag.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set(string("facing_flag"));
    flag.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Bool).Set(false);
    flag.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Bool);
    pxr::UsdShadeShader facing = shader("Facing");
    facing.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_facingratio_float")));
    facing.CreateInput(pxr::TfToken("viewdirection"), pxr::SdfValueTypeNames->Vector3f);
    facing.CreateInput(pxr::TfToken("normal"), pxr::SdfValueTypeNames->Vector3f);
    const string other = string(linked) == "invert" ? "faceforward" : "invert";
    facing.CreateInput(pxr::TfToken(other), pxr::SdfValueTypeNames->Bool).Set(other == "faceforward");
    ASSERT_TRUE(facing.CreateInput(pxr::TfToken(linked), pxr::SdfValueTypeNames->Bool)
                    .ConnectToSource(flag.ConnectableAPI(), pxr::TfToken("out")));
    facing.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
    pxr::UsdShadeShader surface = shader("OpenPBR");
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(facing.ConnectableAPI(), pxr::TfToken("out")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                      pxr::TfToken("out")));
    materialx::Graph source;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
    const auto read = std::find_if(source.nodes.begin(), source.nodes.end(), [](const auto &node) {
      return node.nodedef == "ND_facingratio_float";
    });
    ASSERT_NE(read, source.nodes.end());
    ASSERT_TRUE(read->links.contains(linked));
    EXPECT_EQ(read->links.at(linked).type, materialx::Type::Boolean);
    EXPECT_EQ(read->int_inputs.at(other), other == "faceforward" ? 1 : 0);
    for (const char *vector : {"viewdirection", "normal"}) {
      ASSERT_TRUE(read->links.contains(vector)) << vector;
      const auto producer = std::find_if(source.nodes.begin(), source.nodes.end(), [&](const auto &node) {
        return node.name == read->links.at(vector).source_node;
      });
      ASSERT_NE(producer, source.nodes.end());
      EXPECT_EQ(producer->nodedef,
                string(vector) == "viewdirection" ? "ND_viewdirection_vector3" : "ND_normal_vector3");
      EXPECT_EQ(producer->string_inputs.at("space"), "world");
    }
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(source, &lowered, &error)) << error;
    std::unordered_map<string, ShaderNode *> by_name;
    for (ShaderNode *node : lowered.nodes) {
      by_name[node->name.string()] = node;
    }
    const string prefix = read->name + "." + linked;
    ASSERT_TRUE(by_name.contains(prefix + ".sel_true"));
    ShaderNode *selected = by_name.at(prefix + ".sel_true");
    ASSERT_NE(selected->input("Value2")->link, nullptr);
    ASSERT_NE(by_name.at(prefix + ".not_b")->input("Value2")->link, nullptr);
    EXPECT_EQ(selected->input("Value2")->link, by_name.at(prefix + ".not_b")->input("Value2")->link);
  }
}

/* roughness_R/TT/TRT linked from the matching outputs
 * of one ND_chiang_hair_roughness with the default scale_TT 0.5 / scale_TRT 2.0 are
 * Cycles' fixed TT = 0.25 v / TRT = 4 v ratios with one shared s
 * (bsdf_principled_hair_chiang.h), so the longitudinal/azimuthal controls lower to
 * Roughness/Radial Roughness exactly while every lobe stays inside MaterialX's
 * [0.001, 1] clamp. */
TEST(materialx_usdshade_reader, b51_reads_and_lowers_chiang_hair_roughness_default_scales)
{
  struct Case {
    string inputs;
    float longitudinal, azimuthal;
  };
  const Case cases[] = {
      {"   float inputs:longitudinal = 0.3\n   float inputs:azimuthal = 0.4\n"
       "   float inputs:scale_TT = 0.5\n   float inputs:scale_TRT = 2\n",
       0.3f,
       0.4f},
      /* Unauthored controls take the nodedef defaults 0.1 / 0.2 / 0.5 / 2.0. */
      {"", 0.1f, 0.2f},
  };
  for (const Case &c : cases) {
    const string usda = b51_chiang_usda(
        b51_linked_roughness_triple +
            "   float3 inputs:absorption_coefficient = (0.2, 0.3, 0.4)\n"
            "   float inputs:ior = 1.6\n",
        b51_chiang_roughness_shader(c.inputs));
    ShaderGraph lowered;
    string error;
    ASSERT_TRUE(lineage_lower_usda(usda, &lowered, &error)) << c.longitudinal << ": " << error;
    PrincipledHairBsdfNode *hair = b51_find_hair(lowered);
    ASSERT_NE(hair, nullptr);
    EXPECT_EQ(hair->get_model(), NODE_PRINCIPLED_HAIR_CHIANG);
    EXPECT_EQ(hair->get_parametrization(), NODE_PRINCIPLED_HAIR_DIRECT_ABSORPTION);
    EXPECT_NEAR(hair->get_roughness(), c.longitudinal, 2e-5f);
    EXPECT_NEAR(hair->get_radial_roughness(), c.azimuthal, 2e-5f);
    EXPECT_FLOAT_EQ(hair->get_coat(), 0.0f);
    EXPECT_FLOAT_EQ(hair->get_ior(), 1.6f);
    for (ShaderInput *input : hair->inputs) {
      EXPECT_EQ(input->link, nullptr) << input->name();
    }
  }
}

/* Everything outside the exact subset stays refused by name: non-default scales,
 * per-lobe variance outside MaterialX's [0.001, 1] clamp (Cycles does not clamp 4 v or
 * s, nor floor 0.25 v), linked controls, crossed or partial wiring. */
TEST(materialx_usdshade_reader, b51_rejects_chiang_hair_roughness_outside_exact_subset)
{
  struct Case {
    const char *label;
    string rough_inputs;
    string hair_inputs;
    string extra;
    const char *needle;
  };
  const string triple = b51_linked_roughness_triple;
  const Case cases[] = {
      {"scale_TT 0.6", "   float inputs:scale_TT = 0.6\n", triple, "", "scale_TT"},
      {"scale_TRT 3", "   float inputs:scale_TRT = 3\n", triple, "", "scale_TRT"},
      {"TRT variance > 1", "   float inputs:longitudinal = 0.6\n", triple, "", "[0.001, 1]"},
      {"TT variance < 0.001", "   float inputs:longitudinal = 0.05\n", triple, "", "[0.001, 1]"},
      {"azimuthal s > 1", "   float inputs:azimuthal = 0.9\n", triple, "", "[0.001, 1]"},
      {"linked longitudinal",
       "   float inputs:longitudinal.connect = </Looks/Material/lr.outputs:out>\n",
       triple,
       "  def Shader \"lr\" {\n   uniform token info:id = \"ND_constant_float\"\n"
       "   float inputs:value = 0.3\n   float outputs:out\n  }\n",
       "literal"},
      {"crossed outputs",
       "",
       "   float2 inputs:roughness_R.connect = </Looks/Material/rough.outputs:roughness_R>\n"
       "   float2 inputs:roughness_TT.connect = </Looks/Material/rough.outputs:roughness_TRT>\n"
       "   float2 inputs:roughness_TRT.connect = </Looks/Material/rough.outputs:roughness_TT>\n",
       "",
       "roughness_TT"},
      {"partial wiring",
       "",
       "   float2 inputs:roughness_R.connect = </Looks/Material/rough.outputs:roughness_R>\n"
       "   float2 inputs:roughness_TT = (0.05, 0.05)\n"
       "   float2 inputs:roughness_TRT = (0.2, 0.2)\n",
       "",
       "all three"},
  };
  for (const Case &c : cases) {
    const string usda = b51_chiang_usda(c.hair_inputs,
                                        c.extra + b51_chiang_roughness_shader(c.rough_inputs));
    materialx::Graph graph;
    string error;
    EXPECT_FALSE(b51_read_usda(usda, &graph, &error)) << c.label;
    EXPECT_NE(error.find("ND_chiang_hair_roughness"), string::npos) << c.label << ": " << error;
    EXPECT_NE(error.find(c.needle), string::npos) << c.label << ": " << error;
  }
}

/* Absorption linked from ND_chiang_hair_absorption_from_color
 * must reach the Principled Hair "Absorption Coefficient" -- a GPU render regression showed
 * color 0.9 and color 0.2 rendering identically, i.e. as if the link were dropped. */
TEST(materialx_usdshade_reader, b54_chiang_hair_linked_absorption_from_color_reaches_closure)
{
  B54Scene scene;
  for (const float color : {0.2f, 0.9f}) {
    SCOPED_TRACE(color);
    ShaderGraph lowered;
    string error;
    ASSERT_TRUE(lineage_lower_usda(b54_chiang_absorption_usda(color, 0.3f), &lowered, &error))
        << error;
    PrincipledHairBsdfNode *hair = nullptr;
    for (ShaderNode *node : lowered.nodes) {
      if (auto *candidate = dynamic_cast<PrincipledHairBsdfNode *>(node)) {
        ASSERT_EQ(hair, nullptr);
        hair = candidate;
      }
    }
    ASSERT_NE(hair, nullptr);
    EXPECT_EQ(hair->get_parametrization(), NODE_PRINCIPLED_HAIR_DIRECT_ABSORPTION);
    ASSERT_NE(hair->input("Absorption Coefficient")->link, nullptr);
    ASSERT_NE(lowered.output()->input("Surface")->link, nullptr);
    lowered.finalize(scene.scene.get());
    /* After the real finalize the constant chain is folded into the socket; the folded
     * value must be MaterialX's sigma^2, not the unauthored default 0. */
    ShaderInput *absorption = hair->input("Absorption Coefficient");
    ASSERT_TRUE(absorption->link == nullptr) << "constant chain should fold";
    const float expected = b54_chiang_absorption_reference(color, 0.3f);
    const float3 value = hair->get_absorption_coefficient();
    EXPECT_NEAR(value.x, expected, 1e-5f);
    EXPECT_NEAR(value.y, expected, 1e-5f);
    EXPECT_NEAR(value.z, expected, 1e-5f);
    EXPECT_GT(value.x, 0.0f);
  }
}

CCL_NAMESPACE_END
