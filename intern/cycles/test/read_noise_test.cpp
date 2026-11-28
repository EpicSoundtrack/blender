/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "testing/testing.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/value.h>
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

CCL_NAMESPACE_BEGIN

/* Shared reader-test scaffolding copied file-locally from
 * materialx_usdshade_reader_test.cpp (the originals stay there for the
 * image/texture and randomfloat/randomcolor tests): the TemporaryImage
 * asset helper and the statistical read-and-lower driver. */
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

/* Statistical procedural families (cellnoise, worleynoise, unifiednoise,
 * randomfloat, randomcolor): their math is judged statistically, so these
 * tests pin LOWERING ACCEPTANCE of the contract classes the noise sweep
 * refused: omitted (D) or typed-but-unvalued coordinates and controls,
 * constant-driven controls (K) and varying controls (V). */
namespace {

enum class ControlMode { Literal, Constant, Varying };

struct StatisticalControl {
  const char *name;
  pxr::SdfValueTypeName type;
  ControlMode mode;
  pxr::VtValue value;
};

struct StatisticalResult {
  bool read = false;
  bool lowered = false;
  string error;
  materialx::Graph graph;
  std::unordered_map<string, ShaderNode *> lowered_nodes;
  std::unique_ptr<ShaderGraph> shader_graph;
};

const char *terminal_for(const pxr::SdfValueTypeName &type)
{
  if (type == pxr::SdfValueTypeNames->Float) {
    return "ND_convert_float_surfaceshader";
  }
  if (type == pxr::SdfValueTypeNames->Float2) {
    return "ND_convert_vector2_surfaceshader";
  }
  if (type == pxr::SdfValueTypeNames->Color3f) {
    return "ND_convert_color3_surfaceshader";
  }
  return "ND_convert_vector3_surfaceshader";
}

StatisticalResult read_and_lower_statistical(const char *nodedef,
                                             const pxr::SdfValueTypeName &output_type,
                                             const std::vector<StatisticalControl> &controls,
                                             const char *unvalued_input = nullptr,
                                             const pxr::SdfValueTypeName &unvalued_type = {})
{
  StatisticalResult result;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  const pxr::SdfPath root("/Looks/Statistical");
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
  const auto shader = [&](const string &name, const char *id, const pxr::SdfValueTypeName &type) {
    auto node = pxr::UsdShadeShader::Define(stage, root.AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };
  pxr::UsdShadeShader node = shader("Procedural", nodedef, output_type);
  for (const StatisticalControl &control : controls) {
    const pxr::UsdShadeInput input = node.CreateInput(pxr::TfToken(control.name), control.type);
    if (control.mode == ControlMode::Literal) {
      input.Set(control.value);
      continue;
    }
    pxr::UsdShadeShader source;
    if (control.mode == ControlMode::Varying) {
      const char *id = control.type == pxr::SdfValueTypeNames->Float2 ?
                           "ND_geompropvalue_vector2" :
                       control.type == pxr::SdfValueTypeNames->Vector3f ||
                               control.type == pxr::SdfValueTypeNames->Float3 ?
                           "ND_geompropvalue_vector3" :
                           "ND_geompropvalue_float";
      source = shader(string("Primvar_") + control.name, id, control.type);
      source.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String)
          .Set(string("nzx_v"));
      if (string(id) == "ND_geompropvalue_vector3") {
        /* A vector3 primvar read needs an authored fallback. */
        source.CreateInput(pxr::TfToken("default"), control.type).Set(pxr::GfVec3f(0.0f));
      }
    }
    else {
      const char *id = control.type == pxr::SdfValueTypeNames->Int    ? "ND_constant_integer" :
                       control.type == pxr::SdfValueTypeNames->Bool   ? "ND_constant_boolean" :
                       control.type == pxr::SdfValueTypeNames->Float2 ? "ND_constant_vector2" :
                       control.type == pxr::SdfValueTypeNames->Float  ? "ND_constant_float" :
                                                                        "ND_constant_vector3";
      source = shader(string("K_") + control.name, id, control.type);
      source.CreateInput(pxr::TfToken("value"), control.type).Set(control.value);
    }
    input.ConnectToSource(source.ConnectableAPI(), pxr::TfToken("out"));
  }
  if (unvalued_input) {
    node.CreateInput(pxr::TfToken(unvalued_input), unvalued_type);
  }
  pxr::UsdShadeShader surface = shader("Surface", terminal_for(output_type),
                                       pxr::SdfValueTypeNames->Token);
  surface.CreateInput(pxr::TfToken("in"), output_type)
      .ConnectToSource(node.ConnectableAPI(), pxr::TfToken("out"));
  material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
      .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out"));
  result.read = materialx::read_usdshade_graph(material, &result.graph, &result.error);
  if (!result.read) {
    return result;
  }
  result.shader_graph = std::make_unique<ShaderGraph>();
  result.lowered = materialx::lower(result.graph, result.shader_graph.get(), &result.error);
  for (ShaderNode *lowered : result.shader_graph->nodes) {
    result.lowered_nodes[string(lowered->name.c_str())] = lowered;
  }
  return result;
}

const materialx::Node *find_ir_node(const materialx::Graph &graph, const char *name)
{
  for (const materialx::Node &node : graph.nodes) {
    if (node.name == name) {
      return &node;
    }
  }
  return nullptr;
}

}  // namespace

/* Procedural control contracts for the native noise/fractal families.
 * MaterialX lets every control (amplitude, pivot, octaves, lacunarity,
 * diminish) be a literal, a connection (constant or varying) or omitted, and
 * gives texcoord defaultgeomprop=UV0 / position defaultgeomprop=Pobject.
 * A rendered sweep showed literals match the exact
 * CPU reference while Cycles refused every connected (K), varying (V) and
 * omitted-coordinate (D) contract. */
namespace {

enum class NoiseContract { Literal, Constant, Varying, Defaulted, UnvaluedTyped };

struct NoiseFamilyTypes {
  pxr::SdfValueTypeName output;
  pxr::SdfValueTypeName amplitude;
  const char *terminal;
};

NoiseFamilyTypes noise_family_types(const string &nodedef)
{
  const bool scalar = nodedef.find("FA") != string::npos || nodedef.find("_float") != string::npos;
  if (nodedef.find("_float") != string::npos) {
    return {pxr::SdfValueTypeNames->Float, pxr::SdfValueTypeNames->Float,
            "ND_convert_float_surfaceshader"};
  }
  if (nodedef.find("_color3") != string::npos) {
    return {pxr::SdfValueTypeNames->Color3f,
            scalar ? pxr::SdfValueTypeNames->Float : pxr::SdfValueTypeNames->Vector3f,
            "ND_convert_color3_surfaceshader"};
  }
  if (nodedef.find("_color4") != string::npos) {
    return {pxr::SdfValueTypeNames->Color4f,
            scalar ? pxr::SdfValueTypeNames->Float : pxr::SdfValueTypeNames->Float4,
            "ND_convert_color4_surfaceshader"};
  }
  if (nodedef.find("_vector2") != string::npos) {
    return {pxr::SdfValueTypeNames->Float2,
            scalar ? pxr::SdfValueTypeNames->Float : pxr::SdfValueTypeNames->Float2,
            "ND_convert_vector2_surfaceshader"};
  }
  if (nodedef.find("_vector3") != string::npos) {
    return {pxr::SdfValueTypeNames->Vector3f,
            scalar ? pxr::SdfValueTypeNames->Float : pxr::SdfValueTypeNames->Vector3f,
            "ND_convert_vector3_surfaceshader"};
  }
  return {pxr::SdfValueTypeNames->Float4,
          scalar ? pxr::SdfValueTypeNames->Float : pxr::SdfValueTypeNames->Float4,
          "ND_convert_vector4_surfaceshader"};
}

const char *constant_id_for(const pxr::SdfValueTypeName &type)
{
  if (type == pxr::SdfValueTypeNames->Float) {
    return "ND_constant_float";
  }
  if (type == pxr::SdfValueTypeNames->Float2) {
    return "ND_constant_vector2";
  }
  if (type == pxr::SdfValueTypeNames->Float4) {
    return "ND_constant_vector4";
  }
  return "ND_constant_vector3";
}

void set_amplitude_value(const pxr::UsdShadeInput &input, const pxr::SdfValueTypeName &type)
{
  if (type == pxr::SdfValueTypeNames->Float) {
    input.Set(0.75f);
  }
  else if (type == pxr::SdfValueTypeNames->Float2) {
    input.Set(pxr::GfVec2f(0.5f, 0.75f));
  }
  else if (type == pxr::SdfValueTypeNames->Float4) {
    input.Set(pxr::GfVec4f(0.5f, 0.75f, 1.25f, 0.9f));
  }
  else {
    input.Set(pxr::GfVec3f(0.5f, 0.75f, 1.25f));
  }
}

/* Authors one noise/fractal node under test in `contract`, reads and lowers
 * it, and checks every control is either seeded (literal) or wired (link). */
void expect_noise_contract_lowers(const string &nodedef, const NoiseContract contract)
{
  SCOPED_TRACE(nodedef + " contract " + std::to_string(int(contract)));
  const bool fractal = nodedef.find("fractal") != string::npos;
  const bool is_3d = nodedef.find("3d") != string::npos;
  const NoiseFamilyTypes types = noise_family_types(nodedef);
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::SdfPath root("/Looks/NoiseContract");
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    auto node = pxr::UsdShadeShader::Define(stage, root.AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };
  pxr::UsdShadeShader noise = shader("Noise", nodedef.c_str(), types.output);
  const auto control = [&](const char *name,
                           const pxr::SdfValueTypeName &type,
                           const std::function<void(const pxr::UsdShadeInput &)> &literal) {
    const pxr::UsdShadeInput input = noise.CreateInput(pxr::TfToken(name), type);
    const bool varying = contract == NoiseContract::Varying &&
                         string(name) == (fractal ? "lacunarity" : "pivot");
    if (contract == NoiseContract::Constant || varying) {
      const string source_name = string(varying ? "Primvar_" : "K_") + name;
      pxr::UsdShadeShader source;
      if (varying) {
        source = shader(source_name.c_str(), "ND_geompropvalue_float", type);
        source.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String)
            .Set(string("nzx_v"));
      }
      else {
        source = shader(source_name.c_str(),
                        type == pxr::SdfValueTypeNames->Int ? "ND_constant_integer" :
                                                              constant_id_for(type),
                        type);
        literal(source.CreateInput(pxr::TfToken("value"), type));
      }
      ASSERT_TRUE(input.ConnectToSource(source.ConnectableAPI(), pxr::TfToken("out")));
    }
    else {
      literal(input);
    }
  };
  if (contract != NoiseContract::Defaulted && contract != NoiseContract::UnvaluedTyped) {
    control("amplitude", types.amplitude, [&](const pxr::UsdShadeInput &input) {
      set_amplitude_value(input, types.amplitude);
    });
    if (fractal) {
      control("octaves", pxr::SdfValueTypeNames->Int,
              [](const pxr::UsdShadeInput &input) { input.Set(2); });
      control("lacunarity", pxr::SdfValueTypeNames->Float,
              [](const pxr::UsdShadeInput &input) { input.Set(1.5f); });
      control("diminish", pxr::SdfValueTypeNames->Float,
              [](const pxr::UsdShadeInput &input) { input.Set(0.8f); });
    }
    else {
      control("pivot", pxr::SdfValueTypeNames->Float,
              [](const pxr::UsdShadeInput &input) { input.Set(0.25f); });
    }
    pxr::UsdShadeShader coordinate = is_3d ?
        shader("Coordinate", "ND_position_vector3", pxr::SdfValueTypeNames->Vector3f) :
        shader("Coordinate", "ND_texcoord_vector2", pxr::SdfValueTypeNames->Float2);
    ASSERT_TRUE(noise
                    .CreateInput(pxr::TfToken(is_3d ? "position" : "texcoord"),
                                 is_3d ? pxr::SdfValueTypeNames->Vector3f :
                                         pxr::SdfValueTypeNames->Float2)
                    .ConnectToSource(coordinate.ConnectableAPI(), pxr::TfToken("out")));
  }
  else if (contract == NoiseContract::UnvaluedTyped) {
    /* The canonical export spelling of an omitted coordinate: a typed port
     * with neither value nor connection. */
    noise.CreateInput(pxr::TfToken(is_3d ? "position" : "texcoord"),
                      is_3d ? pxr::SdfValueTypeNames->Vector3f : pxr::SdfValueTypeNames->Float2);
    noise.CreateInput(pxr::TfToken("amplitude"), types.amplitude);
  }
  pxr::UsdShadeShader surface = shader("Surface", types.terminal, pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("in"), types.output)
                  .ConnectToSource(noise.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const auto &node) {
    return node.name == "Noise";
  });
  ASSERT_NE(found, graph.nodes.end());
  const materialx::Link &coordinate_link = found->links.at(is_3d ? "position" : "texcoord");
  const auto coordinate = std::find_if(
      graph.nodes.begin(), graph.nodes.end(), [&](const auto &node) {
        return node.name == coordinate_link.source_node;
      });
  ASSERT_NE(coordinate, graph.nodes.end());
  if (contract == NoiseContract::Defaulted || contract == NoiseContract::UnvaluedTyped) {
    /* MaterialX defaults: UV0 / Pobject and the NodeDef control values. */
    if (is_3d) {
      EXPECT_EQ(coordinate->nodedef, "ND_position_vector3");
      EXPECT_EQ(coordinate->string_inputs.at("space"), "object");
    }
    else {
      EXPECT_EQ(coordinate->nodedef, "ND_geompropvalue_vector2");
      EXPECT_EQ(coordinate->string_inputs.at("geomprop"), "");
    }
    if (fractal) {
      EXPECT_EQ(found->int_inputs.at("octaves"), 3);
      EXPECT_EQ(found->inputs.at("lacunarity"), 2.0f);
      EXPECT_EQ(found->inputs.at("diminish"), 0.5f);
    }
    else {
      EXPECT_EQ(found->inputs.at("pivot"), 0.0f);
    }
  }
  if (contract == NoiseContract::Constant) {
    EXPECT_TRUE(found->links.contains("amplitude"));
    EXPECT_TRUE(found->links.contains(fractal ? "octaves" : "pivot"));
  }

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
  int noise_textures = 0;
  for (ShaderNode *node : lowered.nodes) {
    const string name = node->name.c_str();
    if (name.rfind("Noise", 0) != 0 || name.find(".texcoord") != string::npos ||
        name.find(".position") != string::npos)
    {
      continue;
    }
    if (auto *texture = dynamic_cast<MaterialXNoiseNode *>(node)) {
      ++noise_textures;
      EXPECT_EQ(texture->get_dimensions(), is_3d ? 3 : 2) << name;
      EXPECT_NE(texture->input("Vector")->link, nullptr) << name;
      if (fractal) {
        const bool linked = contract == NoiseContract::Constant;
        EXPECT_EQ(texture->input("Detail")->link != nullptr, linked) << name;
        EXPECT_EQ(texture->input("Roughness")->link != nullptr, linked) << name;
        EXPECT_EQ(texture->input("Lacunarity")->link != nullptr,
                  linked || contract == NoiseContract::Varying)
            << name;
        if (contract == NoiseContract::Literal) {
          EXPECT_EQ(texture->get_detail(), 1.0f) << name;
          EXPECT_EQ(texture->get_lacunarity(), 1.5f) << name;
          EXPECT_EQ(texture->get_roughness(), 0.8f) << name;
        }
      }
      continue;
    }
    if (name.find(".octaves.detail") != string::npos) {
      EXPECT_NE(node->input("Value1")->link, nullptr) << name;
      continue;
    }
    /* Amplitude multiplies and pivot adds: wired exactly when connected. */
    const bool pivot_node = !fractal && name.find("amplitude") == string::npos;
    const bool expect_link = contract == NoiseContract::Constant ||
                             (contract == NoiseContract::Varying && pivot_node);
    for (const char *socket : {"Value2", "Color2"}) {
      if (ShaderInput *input = node->input(socket)) {
        if (dynamic_cast<MathNode *>(node) || dynamic_cast<MixNode *>(node)) {
          EXPECT_EQ(input->link != nullptr, expect_link) << name << "." << socket;
        }
      }
    }
  }
  EXPECT_EQ(noise_textures,
            1 + int(types.output == pxr::SdfValueTypeNames->Color4f ||
                    types.output == pxr::SdfValueTypeNames->Float4));
}

}  // namespace

TEST(materialx_usdshade_reader, reads_and_lowers_unifiednoise_with_literal_coordinates)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/LiteralUnifiedNoise"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };
  const auto set_common_inputs = [](pxr::UsdShadeShader &node) {
    node.CreateInput(pxr::TfToken("jitter"), pxr::SdfValueTypeNames->Float).Set(1.0f);
    node.CreateInput(pxr::TfToken("outmin"), pxr::SdfValueTypeNames->Float).Set(0.2f);
    node.CreateInput(pxr::TfToken("outmax"), pxr::SdfValueTypeNames->Float).Set(0.8f);
    node.CreateInput(pxr::TfToken("clampoutput"), pxr::SdfValueTypeNames->Bool).Set(true);
    node.CreateInput(pxr::TfToken("octaves"), pxr::SdfValueTypeNames->Int).Set(4);
    node.CreateInput(pxr::TfToken("lacunarity"), pxr::SdfValueTypeNames->Float).Set(2.5f);
    node.CreateInput(pxr::TfToken("diminish"), pxr::SdfValueTypeNames->Float).Set(0.375f);
    node.CreateInput(pxr::TfToken("type"), pxr::SdfValueTypeNames->Int).Set(0);
    node.CreateInput(pxr::TfToken("style"), pxr::SdfValueTypeNames->Int).Set(0);
  };

  pxr::UsdShadeShader noise2d = shader(
      "Noise2D", "ND_unifiednoise2d_float", pxr::SdfValueTypeNames->Float);
  noise2d.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.125f, 0.875f));
  noise2d.CreateInput(pxr::TfToken("freq"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(2.0f, 3.0f));
  noise2d.CreateInput(pxr::TfToken("offset"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.5f));
  set_common_inputs(noise2d);

  pxr::UsdShadeShader noise3d = shader(
      "Noise3D", "ND_unifiednoise3d_float", pxr::SdfValueTypeNames->Float);
  noise3d.CreateInput(pxr::TfToken("position"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.25f, 0.5f, 0.75f));
  noise3d.CreateInput(pxr::TfToken("freq"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(2.0f, 3.0f, 4.0f));
  noise3d.CreateInput(pxr::TfToken("offset"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.25f, 0.5f, 0.75f));
  set_common_inputs(noise3d);

  pxr::UsdShadeShader sum = shader("Sum", "ND_add_float", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(sum.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(noise2d.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(sum.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(noise3d.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(sum.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;

  const materialx::Node *read_noise2d = nullptr;
  const materialx::Node *read_noise3d = nullptr;
  for (const materialx::Node &node : source.nodes) {
    read_noise2d = node.name == "Noise2D" ? &node : read_noise2d;
    read_noise3d = node.name == "Noise3D" ? &node : read_noise3d;
  }
  ASSERT_NE(read_noise2d, nullptr);
  ASSERT_NE(read_noise3d, nullptr);
  EXPECT_EQ(read_noise2d->vector2_inputs.at("texcoord"), make_float2(0.125f, 0.875f));
  EXPECT_FALSE(read_noise2d->links.contains("texcoord"));
  EXPECT_EQ(read_noise3d->vector3_inputs.at("position"), make_float3(0.25f, 0.5f, 0.75f));
  EXPECT_FALSE(read_noise3d->links.contains("position"));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_unifiednoise_literal_type_branches)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/UnifiedNoise"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    auto node = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/UnifiedNoise").AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };

  pxr::UsdShadeShader texcoord = shader(
      "Texcoord", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
  texcoord.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.75f));
  pxr::UsdShadeShader position = shader(
      "Position", "ND_constant_vector3", pxr::SdfValueTypeNames->Float3);
  position.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));

  pxr::UsdShadeShader unified2d = shader(
      "Unified2D", "ND_unifiednoise2d_float", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(unified2d.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(texcoord.ConnectableAPI(), pxr::TfToken("out")));
  unified2d.CreateInput(pxr::TfToken("freq"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(2.0f, 3.0f));
  unified2d.CreateInput(pxr::TfToken("offset"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.5f));

  pxr::UsdShadeShader unified3d = shader(
      "Unified3D", "ND_unifiednoise3d_float", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(unified3d.CreateInput(pxr::TfToken("position"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(position.ConnectableAPI(), pxr::TfToken("out")));
  unified3d.CreateInput(pxr::TfToken("freq"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(2.0f, 3.0f, 4.0f));
  unified3d.CreateInput(pxr::TfToken("offset"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.25f, 0.5f, 0.75f));

  for (pxr::UsdShadeShader node : {unified2d, unified3d}) {
    node.CreateInput(pxr::TfToken("jitter"), pxr::SdfValueTypeNames->Float).Set(1.0f);
    node.CreateInput(pxr::TfToken("outmin"), pxr::SdfValueTypeNames->Float).Set(0.2f);
    node.CreateInput(pxr::TfToken("outmax"), pxr::SdfValueTypeNames->Float).Set(0.8f);
    node.CreateInput(pxr::TfToken("clampoutput"), pxr::SdfValueTypeNames->Bool).Set(true);
    node.CreateInput(pxr::TfToken("octaves"), pxr::SdfValueTypeNames->Int).Set(4);
    node.CreateInput(pxr::TfToken("lacunarity"), pxr::SdfValueTypeNames->Float).Set(2.5f);
    node.CreateInput(pxr::TfToken("diminish"), pxr::SdfValueTypeNames->Float).Set(0.375f);
    node.CreateInput(pxr::TfToken("style"), pxr::SdfValueTypeNames->Int).Set(0);
  }
  unified2d.CreateInput(pxr::TfToken("type"), pxr::SdfValueTypeNames->Int).Set(2);
  unified3d.CreateInput(pxr::TfToken("type"), pxr::SdfValueTypeNames->Int).Set(3);

  pxr::UsdShadeShader add = shader("Add", "ND_add_float", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(unified2d.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(unified3d.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(add.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  int unified_ranges = 0;
  bool saw_worley = false;
  bool saw_fractal = false;
  for (ShaderNode *node : lowered.nodes) {
    if (auto *range = dynamic_cast<MapRangeNode *>(node); node->name == "Unified2D" || node->name == "Unified3D") {
      ASSERT_NE(range, nullptr);
      EXPECT_EQ(range->get_range_type(), NODE_MAP_RANGE_LINEAR);
      unified_ranges++;
    }
    if (auto *voronoi = dynamic_cast<MaterialXWorleyNode *>(node)) {
      saw_worley |= node->name == "Unified2D.worley" && voronoi->get_dimensions() == 2;
    }
    if (auto *noise = dynamic_cast<MaterialXNoiseNode *>(node)) {
      saw_fractal |= node->name == "Unified3D.fractal" && noise->get_dimensions() == 3 &&
                     noise->get_type() == NODE_NOISE_FBM;
    }
  }
  EXPECT_EQ(unified_ranges, 2);
  EXPECT_TRUE(saw_worley);
  EXPECT_TRUE(saw_fractal);
}

TEST(materialx_usdshade_reader, reads_and_lowers_noise3d_contract_forms)
{
  const pxr::UsdStageRefPtr stage=pxr::UsdStage::CreateInMemory(); ASSERT_TRUE(stage); const pxr::UsdShadeMaterial material=pxr::UsdShadeMaterial::Define(stage,pxr::SdfPath("/Looks/Noise3D"));
  const auto shader=[&](const char *name,const char *id,const pxr::SdfValueTypeName &type){ auto node=pxr::UsdShadeShader::Define(stage,pxr::SdfPath("/Looks/Noise3D").AppendChild(pxr::TfToken(name))); node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id))); node.CreateOutput(pxr::TfToken("out"),type); return node; };
  auto position=shader("Position","ND_constant_vector3",pxr::SdfValueTypeNames->Float3); position.CreateInput(pxr::TfToken("value"),pxr::SdfValueTypeNames->Float3).Set(pxr::GfVec3f(0.1f,0.2f,0.3f));
  auto scalar=shader("Scalar","ND_noise3d_float",pxr::SdfValueTypeNames->Float); auto color=shader("Color","ND_noise3d_color3",pxr::SdfValueTypeNames->Color3f); auto fa=shader("FA","ND_noise3d_color3FA",pxr::SdfValueTypeNames->Color3f);
  for (pxr::UsdShadeShader node : {scalar,color,fa}) { node.CreateInput(pxr::TfToken("pivot"),pxr::SdfValueTypeNames->Float).Set(0.25f); ASSERT_TRUE(node.CreateInput(pxr::TfToken("position"),pxr::SdfValueTypeNames->Float3).ConnectToSource(position.ConnectableAPI(),pxr::TfToken("out"))); }
  scalar.CreateInput(pxr::TfToken("amplitude"),pxr::SdfValueTypeNames->Float).Set(0.5f); color.CreateInput(pxr::TfToken("amplitude"),pxr::SdfValueTypeNames->Vector3f).Set(pxr::GfVec3f(0.5f,0.75f,1.0f)); fa.CreateInput(pxr::TfToken("amplitude"),pxr::SdfValueTypeNames->Float).Set(0.5f);
  ASSERT_TRUE(fa.CreateInput(pxr::TfToken("position"),pxr::SdfValueTypeNames->Float3).ConnectToSource(position.ConnectableAPI(),pxr::TfToken("out")));
  auto add=shader("Add","ND_add_color3",pxr::SdfValueTypeNames->Color3f); ASSERT_TRUE(add.CreateInput(pxr::TfToken("in1"),pxr::SdfValueTypeNames->Color3f).ConnectToSource(color.ConnectableAPI(),pxr::TfToken("out"))); ASSERT_TRUE(add.CreateInput(pxr::TfToken("in2"),pxr::SdfValueTypeNames->Color3f).ConnectToSource(fa.ConnectableAPI(),pxr::TfToken("out")));
  auto surface=pxr::UsdShadeShader::Define(stage,pxr::SdfPath("/Looks/Noise3D/OpenPBR")); surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader"))); surface.CreateOutput(pxr::TfToken("out"),pxr::SdfValueTypeNames->Token); ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"),pxr::SdfValueTypeNames->Float).ConnectToSource(scalar.ConnectableAPI(),pxr::TfToken("out"))); ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"),pxr::SdfValueTypeNames->Color3f).ConnectToSource(fa.ConnectableAPI(),pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"),pxr::SdfValueTypeNames->Color3f).ConnectToSource(add.ConnectableAPI(),pxr::TfToken("out")));
  const pxr::TfToken context("mtlx",pxr::TfToken::Immortal); ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),pxr::TfToken("out")));
  materialx::Graph source; string error; ASSERT_TRUE(materialx::read_usdshade_graph(material,&source,&error))<<error;
  const auto color_node = std::find_if(source.nodes.begin(), source.nodes.end(),
                                       [](const materialx::Node &node) { return node.name == "Color"; });
  ASSERT_NE(color_node, source.nodes.end());
  EXPECT_EQ(color_node->vector3_inputs.at("amplitude"), make_float3(0.5f, 0.75f, 1.0f));
  ShaderGraph lowered; ASSERT_TRUE(materialx::lower(source,&lowered)); int noise_count=0; for(ShaderNode *node:lowered.nodes) if(const auto *noise=dynamic_cast<MaterialXNoiseNode *>(node)){ EXPECT_EQ(noise->get_dimensions(),3); noise_count++; } EXPECT_EQ(noise_count,3);
}

TEST(materialx_usdshade_reader, noise3d_color3_amplitude_type_and_finite_contract)
{
  for (int case_index = 0; case_index < 7; ++case_index) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/Noise3DColor3"));
    const auto shader = [&](const char *name, const char *id,
                            const pxr::SdfValueTypeName &type) {
      auto node = pxr::UsdShadeShader::Define(
          stage, pxr::SdfPath("/Looks/Noise3DColor3").AppendChild(pxr::TfToken(name)));
      node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      node.CreateOutput(pxr::TfToken("out"), type);
      return node;
    };
    pxr::UsdShadeShader position = shader(
        "Position", "ND_constant_vector3", pxr::SdfValueTypeNames->Vector3f);
    position.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Vector3f)
        .Set(pxr::GfVec3f(0.25f, 0.5f, 0.75f));
    pxr::UsdShadeShader noise = shader(
        "Noise", "ND_noise3d_color3", pxr::SdfValueTypeNames->Color3f);
    const auto amplitude_type = case_index == 0 ? pxr::SdfValueTypeNames->Float3 :
                                case_index == 1 ? pxr::SdfValueTypeNames->Color3f :
                                case_index == 2 ? pxr::SdfValueTypeNames->Float :
                                case_index == 3 ? pxr::SdfValueTypeNames->Float2 :
                                                  pxr::SdfValueTypeNames->Vector3f;
    const pxr::UsdShadeInput amplitude = noise.CreateInput(pxr::TfToken("amplitude"),
                                                           amplitude_type);
    if (case_index == 2) {
      ASSERT_TRUE(amplitude.Set(0.5f));
    }
    else if (case_index == 3) {
      ASSERT_TRUE(amplitude.Set(pxr::GfVec2f(0.5f, 0.75f)));
    }
    else if (case_index == 6) {
      pxr::UsdShadeShader vector = shader(
          "Vector", "ND_constant_vector3", pxr::SdfValueTypeNames->Vector3f);
      vector.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Vector3f)
          .Set(pxr::GfVec3f(0.5f, 0.75f, 1.0f));
      ASSERT_TRUE(amplitude.ConnectToSource(vector.ConnectableAPI(), pxr::TfToken("out")));
    }
    else {
      const float first = case_index == 4 ? std::numeric_limits<float>::quiet_NaN() :
                          case_index == 5 ? std::numeric_limits<float>::infinity() : 0.5f;
      ASSERT_TRUE(amplitude.Set(pxr::GfVec3f(first, 0.75f, 1.0f)));
    }
    noise.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float).Set(0.25f);
    ASSERT_TRUE(noise.CreateInput(pxr::TfToken("position"), pxr::SdfValueTypeNames->Vector3f)
                    .ConnectToSource(position.ConnectableAPI(), pxr::TfToken("out")));
    pxr::UsdShadeShader surface = shader(
        "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                    .ConnectToSource(noise.ConnectableAPI(), pxr::TfToken("out")));
    const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
        surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph graph;
    graph.nodes.push_back({"sentinel", "unsupported"});
    string error;
    if (case_index == 0 || case_index == 6) {
      /* A connected vector3 amplitude is valid MaterialX and lowers through
       * a per-node link (case 6); only mistyped/non-finite literals fail. */
      ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
      const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(),
                                     [](const materialx::Node &node) { return node.name == "Noise"; });
      ASSERT_NE(found, graph.nodes.end());
      if (case_index == 0) {
        EXPECT_EQ(found->vector3_inputs.at("amplitude"), make_float3(0.5f, 0.75f, 1.0f));
      }
      else {
        EXPECT_FALSE(found->vector3_inputs.contains("amplitude"));
        EXPECT_EQ(found->links.at("amplitude").type, materialx::Type::Vector3);
      }
    }
    else {
      EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error)) << case_index;
      EXPECT_NE(error.find("vector3 input 'amplitude'"), string::npos)
          << case_index << ": " << error;
      ASSERT_EQ(graph.nodes.size(), 1u);
      EXPECT_EQ(graph.nodes[0].name, "sentinel");
    }
  }
}

TEST(materialx_usdshade_reader, reads_canonical_noise2d_vector3_uv_surface_graph)
{
  const auto stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/Noise2DVector3"));
  const auto shader = [&](const char *name, const char *id,
                          const pxr::SdfValueTypeName &type) {
    auto node = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/Noise2DVector3").AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };
  auto uv = shader("UV", "ND_texcoord_vector2", pxr::SdfValueTypeNames->Float2);
  auto noise = shader("Noise", "ND_noise2d_vector3", pxr::SdfValueTypeNames->Vector3f);
  noise.CreateInput(pxr::TfToken("amplitude"), pxr::SdfValueTypeNames->Vector3f)
      .Set(pxr::GfVec3f(1.0f, 1.0f, 1.0f));
  noise.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  ASSERT_TRUE(noise.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  auto terminal = shader(
      "Terminal", "ND_convert_vector3_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(terminal.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Vector3f)
                  .ConnectToSource(noise.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      terminal.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(),
                                  [](const materialx::Node &node) { return node.name == "Noise"; });
  ASSERT_NE(found, graph.nodes.end());
  EXPECT_EQ(found->vector3_inputs.at("amplitude"), make_float3(1.0f, 1.0f, 1.0f));
  EXPECT_EQ(found->links.at("texcoord").type, materialx::Type::Vector2);
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
}

TEST(materialx_usdshade_reader, reads_canonical_noise3d_vector3_world_surface_graph)
{
  const auto stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const auto material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Noise3DVector3"));
  const auto shader = [&](const char *name, const char *id,
                          const pxr::SdfValueTypeName &type) {
    auto node = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/Noise3DVector3").AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };
  auto position = shader("Position", "ND_position_vector3", pxr::SdfValueTypeNames->Vector3f);
  position.CreateInput(pxr::TfToken("space"), pxr::SdfValueTypeNames->String)
      .Set(string("world"));
  auto noise = shader("Noise", "ND_noise3d_vector3", pxr::SdfValueTypeNames->Vector3f);
  noise.CreateInput(pxr::TfToken("amplitude"), pxr::SdfValueTypeNames->Vector3f)
      .Set(pxr::GfVec3f(1.0f, 1.0f, 1.0f));
  noise.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  ASSERT_TRUE(noise.CreateInput(pxr::TfToken("position"), pxr::SdfValueTypeNames->Vector3f)
                  .ConnectToSource(position.ConnectableAPI(), pxr::TfToken("out")));
  auto terminal = shader(
      "Terminal", "ND_convert_vector3_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(terminal.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Vector3f)
                  .ConnectToSource(noise.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      terminal.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(),
                                  [](const materialx::Node &node) { return node.name == "Noise"; });
  ASSERT_NE(found, graph.nodes.end());
  EXPECT_EQ(found->vector3_inputs.at("amplitude"), make_float3(1.0f, 1.0f, 1.0f));
  EXPECT_EQ(found->links.at("position").type, materialx::Type::Vector3);
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
}

TEST(materialx_usdshade_reader, reads_linked_float_noise_controls_and_rejects_fractal_pivot)
{
  const auto stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/FloatNoiseControls"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    auto node = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/FloatNoiseControls").AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };
  auto uv = shader("UV", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
  uv.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(0.1f, 0.2f));
  auto position = shader("Position", "ND_constant_vector3", pxr::SdfValueTypeNames->Float3);
  position.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
  auto a = shader("A", "ND_constant_float", pxr::SdfValueTypeNames->Float);
  a.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  auto b = shader("B", "ND_constant_float", pxr::SdfValueTypeNames->Float);
  b.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  auto control = shader("Dynamic", "ND_add_float", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(control.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(a.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(control.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(b.ConnectableAPI(), pxr::TfToken("out")));

  auto noise2d = shader("Noise2D", "ND_noise2d_float", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(noise2d.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(noise2d.CreateInput(pxr::TfToken("amplitude"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(control.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(noise2d.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(control.ConnectableAPI(), pxr::TfToken("out")));
  const auto fractal = [&](const char *name, const char *id, const pxr::UsdShadeShader &coord,
                           const char *coord_input, const pxr::SdfValueTypeName &coord_type) {
    auto node = shader(name, id, pxr::SdfValueTypeNames->Float);
    EXPECT_TRUE(node.CreateInput(pxr::TfToken(coord_input), coord_type)
                    .ConnectToSource(coord.ConnectableAPI(), pxr::TfToken("out")));
    EXPECT_TRUE(node.CreateInput(pxr::TfToken("amplitude"), pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(control.ConnectableAPI(), pxr::TfToken("out")));
    node.CreateInput(pxr::TfToken("octaves"), pxr::SdfValueTypeNames->Int).Set(4);
    node.CreateInput(pxr::TfToken("lacunarity"), pxr::SdfValueTypeNames->Float).Set(2.0f);
    node.CreateInput(pxr::TfToken("diminish"), pxr::SdfValueTypeNames->Float).Set(0.5f);
    return node;
  };
  auto fractal2d = fractal("Fractal2D", "ND_fractal2d_float", uv, "texcoord",
                           pxr::SdfValueTypeNames->Float2);
  auto fractal3d = fractal("Fractal3D", "ND_fractal3d_float", position, "position",
                           pxr::SdfValueTypeNames->Float3);
  auto sum1 = shader("Sum1", "ND_add_float", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(sum1.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(noise2d.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(sum1.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(fractal2d.ConnectableAPI(), pxr::TfToken("out")));
  auto sum2 = shader("Sum2", "ND_add_float", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(sum2.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(sum1.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(sum2.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(fractal3d.ConnectableAPI(), pxr::TfToken("out")));
  auto surface = shader("Surface", "ND_open_pbr_surface_surfaceshader",
                        pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(sum2.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto find = [&](const char *name) {
    return std::find_if(graph.nodes.begin(), graph.nodes.end(),
                        [&](const materialx::Node &node) { return node.name == name; });
  };
  const auto read_noise = find("Noise2D");
  const auto read_fractal2d = find("Fractal2D");
  const auto read_fractal3d = find("Fractal3D");
  ASSERT_NE(read_noise, graph.nodes.end());
  ASSERT_NE(read_fractal2d, graph.nodes.end());
  ASSERT_NE(read_fractal3d, graph.nodes.end());
  EXPECT_EQ(read_noise->links.at("amplitude").source_node, "Dynamic");
  EXPECT_EQ(read_noise->links.at("pivot").source_node, "Dynamic");
  EXPECT_EQ(read_fractal2d->links.at("amplitude").source_node, "Dynamic");
  EXPECT_EQ(read_fractal3d->links.at("amplitude").source_node, "Dynamic");
  EXPECT_FALSE(read_noise->inputs.contains("amplitude"));
  EXPECT_FALSE(read_fractal2d->inputs.contains("amplitude"));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
  std::unordered_map<string, ShaderNode *> lowered_nodes;
  for (ShaderNode *node : lowered.nodes) {
    lowered_nodes[string(node->name.c_str())] = node;
  }
  auto *dynamic = dynamic_cast<MathNode *>(lowered_nodes.at("Dynamic"));
  ASSERT_NE(dynamic, nullptr);
  for (const char *name : {"Noise2D", "Fractal2D", "Fractal3D"}) {
    const string multiply_name = string(name) == "Noise2D" ? string(name) + ".amplitude" : name;
    auto *multiply = dynamic_cast<MathNode *>(lowered_nodes.at(multiply_name));
    ASSERT_NE(multiply, nullptr) << name;
    EXPECT_EQ(multiply->get_math_type(), NODE_MATH_MULTIPLY);
    EXPECT_EQ(multiply->input("Value2")->link, dynamic->output("Value")) << name;
    ASSERT_NE(multiply->input("Value1")->link, nullptr) << name;
    EXPECT_EQ(multiply->input("Value1")->link->parent->name, string(name) + ".noise") << name;
  }
  auto *noise_pivot = dynamic_cast<MathNode *>(lowered_nodes.at("Noise2D"));
  ASSERT_NE(noise_pivot, nullptr);
  EXPECT_EQ(noise_pivot->input("Value2")->link, dynamic->output("Value"));

  materialx::Graph unchanged;
  unchanged.nodes.push_back({"sentinel", "unsupported"});
  ASSERT_TRUE(fractal2d.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(control.ConnectableAPI(), pxr::TfToken("out")));
  error.clear();
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &unchanged, &error));
  EXPECT_NE(error.find("unsupported input 'pivot'"), string::npos) << error;
  ASSERT_EQ(unchanged.nodes.size(), 1);
  EXPECT_EQ(unchanged.nodes.front().name, "sentinel");
  fractal2d.GetInput(pxr::TfToken("pivot")).DisconnectSource();
  noise2d.GetInput(pxr::TfToken("amplitude")).GetAttr().SetTypeName(pxr::SdfValueTypeNames->Float3);
  error.clear();
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &unchanged, &error));
  EXPECT_NE(error.find("amplitude"), string::npos) << error;
  ASSERT_EQ(unchanged.nodes.size(), 1);
  EXPECT_EQ(unchanged.nodes.front().name, "sentinel");
}

TEST(materialx_usdshade_reader, reads_linked_tile_noise_and_remap_scalar_controls)
{
  const auto stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/TileControls"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    auto node = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/TileControls").AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };
  auto position = shader("Position", "ND_constant_vector3", pxr::SdfValueTypeNames->Float3);
  position.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
  auto scalar = shader("Scalar", "ND_multiply_float", pxr::SdfValueTypeNames->Float);
  scalar.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  scalar.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  auto high = shader("High", "ND_multiply_float", pxr::SdfValueTypeNames->Float);
  high.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float).Set(0.75f);
  high.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  auto remap = shader("Remap", "ND_remap_float", pxr::SdfValueTypeNames->Float);
  remap.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  remap.CreateInput(pxr::TfToken("inlow"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  ASSERT_TRUE(remap.GetInput(pxr::TfToken("inlow")).ConnectToSource(
      scalar.ConnectableAPI(), pxr::TfToken("out")));
  remap.CreateInput(pxr::TfToken("inhigh"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  ASSERT_TRUE(remap.GetInput(pxr::TfToken("inhigh")).ConnectToSource(
      high.ConnectableAPI(), pxr::TfToken("out")));
  remap.CreateInput(pxr::TfToken("outlow"), pxr::SdfValueTypeNames->Float).Set(-0.8f);
  ASSERT_TRUE(remap.CreateInput(pxr::TfToken("outhigh"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(high.ConnectableAPI(), pxr::TfToken("out")));
  auto noise = shader("Noise", "ND_noise3d_float", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(noise.CreateInput(pxr::TfToken("position"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(position.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(noise.CreateInput(pxr::TfToken("amplitude"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(remap.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(noise.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(scalar.ConnectableAPI(), pxr::TfToken("out")));
  auto surface = shader("Surface", "ND_open_pbr_surface_surfaceshader",
                        pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"),
                                  pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(noise.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto find = [&](const char *name) {
    return std::find_if(graph.nodes.begin(), graph.nodes.end(),
                        [&](const materialx::Node &node) { return node.name == name; });
  };
  const auto read_noise = find("Noise");
  const auto read_remap = find("Remap");
  ASSERT_NE(read_noise, graph.nodes.end());
  ASSERT_NE(read_remap, graph.nodes.end());
  EXPECT_EQ(read_noise->links.at("amplitude").source_node, "Remap");
  EXPECT_EQ(read_noise->links.at("pivot").source_node, "Scalar");
  EXPECT_EQ(read_remap->links.at("inlow").source_node, "Scalar");
  EXPECT_EQ(read_remap->links.at("inhigh").source_node, "High");
  EXPECT_EQ(read_remap->links.at("outhigh").source_node, "High");
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));

  materialx::Graph unchanged;
  unchanged.nodes.push_back({"sentinel", "unsupported"});
  remap.GetInput(pxr::TfToken("outhigh")).GetAttr().SetTypeName(
      pxr::SdfValueTypeNames->Float3);
  error.clear();
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &unchanged, &error));
  EXPECT_NE(error.find("outhigh"), string::npos) << error;
  ASSERT_EQ(unchanged.nodes.size(), 1);
  EXPECT_EQ(unchanged.nodes[0].name, "sentinel");
  remap.GetInput(pxr::TfToken("outhigh")).GetAttr().SetTypeName(pxr::SdfValueTypeNames->Float);
  noise.GetInput(pxr::TfToken("pivot")).GetAttr().SetTypeName(pxr::SdfValueTypeNames->Float3);
  error.clear();
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &unchanged, &error));
  EXPECT_NE(error.find("pivot"), string::npos) << error;
  ASSERT_EQ(unchanged.nodes.size(), 1);
  EXPECT_EQ(unchanged.nodes[0].name, "sentinel");
}

/* ND_noise2d_color3 (the non-FA, vector3-amplitude variant) previously fell through
 * read_color_output's dispatcher straight to its "requires a supported color3 node" error:
 * ND_noise2d_color3FA (identity-only amplitude/pivot) and ND_noise3d_color3/color3FA were
 * each wired up individually, but the plain ND_noise2d_color3 case (literal vector3
 * amplitude, literal float pivot, connected vector2 texcoord) was never added. */
TEST(materialx_usdshade_reader, reads_and_lowers_noise2d_color3)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Noise2DColor3"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    auto node = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/Noise2DColor3").AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };
  pxr::UsdShadeShader texcoord = shader(
      "Texcoord", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
  texcoord.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.75f));
  pxr::UsdShadeShader noise = shader(
      "Noise2D", "ND_noise2d_color3", pxr::SdfValueTypeNames->Color3f);
  noise.CreateInput(pxr::TfToken("amplitude"), pxr::SdfValueTypeNames->Vector3f)
      .Set(pxr::GfVec3f(0.5f, 0.75f, 1.0f));
  noise.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  ASSERT_TRUE(noise.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(texcoord.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(noise.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const auto found = std::find_if(
      source.nodes.begin(), source.nodes.end(), [](const materialx::Node &n) { return n.name == "Noise2D"; });
  ASSERT_NE(found, source.nodes.end());
  EXPECT_EQ(found->nodedef, "ND_noise2d_color3");
  EXPECT_EQ(found->outputs.at("out"), materialx::Type::Color3);
  EXPECT_EQ(found->vector3_inputs.at("amplitude"), make_float3(0.5f, 0.75f, 1.0f));
  EXPECT_EQ(found->inputs.at("pivot"), 0.25f);
  EXPECT_EQ(found->links.at("texcoord").type, materialx::Type::Vector2);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  int noise_count = 0;
  for (ShaderNode *node : lowered.nodes) {
    if (const auto *noise_node = dynamic_cast<MaterialXNoiseNode *>(node)) {
      EXPECT_EQ(noise_node->get_dimensions(), 2);
      ++noise_count;
    }
  }
  EXPECT_EQ(noise_count, 1);
}

TEST(materialx_usdshade_reader, noise2d_color3_rejects_wrong_amplitude_and_reads_linked)
{
  for (int case_index = 0; case_index < 4; ++case_index) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/Noise2DColor3"));
    const auto shader = [&](const char *name, const char *id,
                            const pxr::SdfValueTypeName &type) {
      auto node = pxr::UsdShadeShader::Define(
          stage, pxr::SdfPath("/Looks/Noise2DColor3").AppendChild(pxr::TfToken(name)));
      node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      node.CreateOutput(pxr::TfToken("out"), type);
      return node;
    };
    pxr::UsdShadeShader texcoord = shader(
        "Texcoord", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
    texcoord.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.25f, 0.75f));
    pxr::UsdShadeShader noise = shader(
        "Noise2D", "ND_noise2d_color3", pxr::SdfValueTypeNames->Color3f);
    const auto amplitude_type = case_index == 0 ? pxr::SdfValueTypeNames->Color3f :
                                case_index == 1 ? pxr::SdfValueTypeNames->Float :
                                case_index == 2 ? pxr::SdfValueTypeNames->Float2 :
                                                  pxr::SdfValueTypeNames->Vector3f;
    const pxr::UsdShadeInput amplitude = noise.CreateInput(pxr::TfToken("amplitude"),
                                                           amplitude_type);
    if (case_index == 0) {
      ASSERT_TRUE(amplitude.Set(pxr::GfVec3f(0.5f, 0.75f, 1.0f)));
    }
    else if (case_index == 1) {
      ASSERT_TRUE(amplitude.Set(0.5f));
    }
    else if (case_index == 2) {
      ASSERT_TRUE(amplitude.Set(pxr::GfVec2f(0.5f, 0.75f)));
    }
    else {
      pxr::UsdShadeShader vector = shader(
          "Vector", "ND_constant_vector3", pxr::SdfValueTypeNames->Vector3f);
      vector.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Vector3f)
          .Set(pxr::GfVec3f(0.5f, 0.75f, 1.0f));
      ASSERT_TRUE(amplitude.ConnectToSource(vector.ConnectableAPI(), pxr::TfToken("out")));
    }
    noise.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float).Set(0.25f);
    ASSERT_TRUE(noise.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                    .ConnectToSource(texcoord.ConnectableAPI(), pxr::TfToken("out")));
    pxr::UsdShadeShader surface = shader(
        "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                    .ConnectToSource(noise.ConnectableAPI(), pxr::TfToken("out")));
    const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
        surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph graph;
    graph.nodes.push_back({"sentinel", "unsupported"});
    string error;
    if (case_index == 3) {
      /* Connected vector3 amplitude: accepted as a link. */
      ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
      const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(),
                                     [](const materialx::Node &node) { return node.name == "Noise2D"; });
      ASSERT_NE(found, graph.nodes.end());
      EXPECT_EQ(found->links.at("amplitude").type, materialx::Type::Vector3);
      continue;
    }
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error)) << case_index;
    EXPECT_NE(error.find("vector3 input 'amplitude'"), string::npos)
        << case_index << ": " << error;
    ASSERT_EQ(graph.nodes.size(), 1u);
    EXPECT_EQ(graph.nodes[0].name, "sentinel");
  }
}

/* ND_noise2d_vector2[FA] and ND_noise3d_vector2[FA] previously fell through
 * read_vector2_output's dispatcher: only the fractal2d/fractal3d families were wired into
 * the generic native-noise-or-fractal block there (the outer guard tested
 * is_native_fractal2d_family/is_native_fractal3d_family and excluded the plain noise
 * families), even though read_native_noise_or_fractal_parameters() and the vector2 output
 * type check already handled noise and fractal generically once reached. */
TEST(materialx_usdshade_reader, reads_and_lowers_noise2d_and_noise3d_vector2_forms)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/NoiseVector2"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    auto node = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/NoiseVector2").AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };
  pxr::UsdShadeShader texcoord = shader(
      "Texcoord", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
  texcoord.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.1f, 0.2f));
  pxr::UsdShadeShader position = shader(
      "Position", "ND_constant_vector3", pxr::SdfValueTypeNames->Float3);
  position.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));

  pxr::UsdShadeShader n2d = shader("N2D", "ND_noise2d_vector2", pxr::SdfValueTypeNames->Float2);
  n2d.CreateInput(pxr::TfToken("amplitude"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.5f, 0.75f));
  n2d.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  ASSERT_TRUE(n2d.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(texcoord.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader n2dfa = shader(
      "N2DFA", "ND_noise2d_vector2FA", pxr::SdfValueTypeNames->Float2);
  n2dfa.CreateInput(pxr::TfToken("amplitude"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  n2dfa.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  ASSERT_TRUE(n2dfa.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(texcoord.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader n3d = shader("N3D", "ND_noise3d_vector2", pxr::SdfValueTypeNames->Float2);
  n3d.CreateInput(pxr::TfToken("amplitude"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.5f));
  n3d.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  ASSERT_TRUE(n3d.CreateInput(pxr::TfToken("position"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(position.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader n3dfa = shader(
      "N3DFA", "ND_noise3d_vector2FA", pxr::SdfValueTypeNames->Float2);
  n3dfa.CreateInput(pxr::TfToken("amplitude"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  n3dfa.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  ASSERT_TRUE(n3dfa.CreateInput(pxr::TfToken("position"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(position.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader combine = shader(
      "Combine", "ND_add_vector2", pxr::SdfValueTypeNames->Float2);
  ASSERT_TRUE(combine.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(n2d.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(combine.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(n2dfa.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader combine2 = shader(
      "Combine2", "ND_add_vector2", pxr::SdfValueTypeNames->Float2);
  ASSERT_TRUE(combine2.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(n3d.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(combine2.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(n3dfa.ConnectableAPI(), pxr::TfToken("out")));

  /* Route both vector2 chains into base_color via ND_image_color3's 'texcoord' input --
   * an established, well-exercised vector2 sink elsewhere in this file -- rather than
   * inventing an unverified OpenPBR terminal input name. */
  pxr::UsdShadeShader image1 = shader(
      "Image1", "ND_image_color3", pxr::SdfValueTypeNames->Color3f);
  image1.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
      .Set(pxr::SdfAssetPath(image_asset.path()));
  ASSERT_TRUE(image1.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(combine.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader image2 = shader(
      "Image2", "ND_image_color3", pxr::SdfValueTypeNames->Color3f);
  image2.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
      .Set(pxr::SdfAssetPath(image_asset.path()));
  ASSERT_TRUE(image2.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(combine2.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader add_color = shader(
      "AddColor", "ND_add_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(add_color.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(image1.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(add_color.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(image2.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(add_color.ConnectableAPI(), pxr::TfToken("out")));

  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const struct {
    const char *name;
    const char *id;
    const char *link_input;
    materialx::Type link_type;
  } expected[] = {
      {"N2D", "ND_noise2d_vector2", "texcoord", materialx::Type::Vector2},
      {"N2DFA", "ND_noise2d_vector2FA", "texcoord", materialx::Type::Vector2},
      {"N3D", "ND_noise3d_vector2", "position", materialx::Type::Vector3},
      {"N3DFA", "ND_noise3d_vector2FA", "position", materialx::Type::Vector3},
  };
  for (const auto &test : expected) {
    const auto found = std::find_if(source.nodes.begin(), source.nodes.end(),
                                     [&](const materialx::Node &n) { return n.name == test.name; });
    ASSERT_NE(found, source.nodes.end()) << test.id;
    EXPECT_EQ(found->nodedef, test.id);
    EXPECT_EQ(found->outputs.at("out"), materialx::Type::Vector2);
    EXPECT_EQ(found->links.at(test.link_input).type, test.link_type);
  }

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
}

/* ND_noise2d_vector3[FA] and ND_noise3d_vector3[FA] had the identical gap as the vector2
 * case above, but in read_vector3_output's dispatcher. */
TEST(materialx_usdshade_reader, reads_and_lowers_noise2d_and_noise3d_vector3_forms)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/NoiseVector3"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    auto node = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/NoiseVector3").AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };
  pxr::UsdShadeShader texcoord = shader(
      "Texcoord", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
  texcoord.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.1f, 0.2f));
  pxr::UsdShadeShader position = shader(
      "Position", "ND_constant_vector3", pxr::SdfValueTypeNames->Float3);
  position.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));

  pxr::UsdShadeShader n2d = shader("N2D", "ND_noise2d_vector3", pxr::SdfValueTypeNames->Float3);
  n2d.CreateInput(pxr::TfToken("amplitude"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.5f, 0.75f, 1.0f));
  n2d.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  ASSERT_TRUE(n2d.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(texcoord.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader n2dfa = shader(
      "N2DFA", "ND_noise2d_vector3FA", pxr::SdfValueTypeNames->Float3);
  n2dfa.CreateInput(pxr::TfToken("amplitude"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  n2dfa.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  ASSERT_TRUE(n2dfa.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(texcoord.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader n3d = shader("N3D", "ND_noise3d_vector3", pxr::SdfValueTypeNames->Float3);
  n3d.CreateInput(pxr::TfToken("amplitude"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.25f, 0.5f, 0.75f));
  n3d.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  ASSERT_TRUE(n3d.CreateInput(pxr::TfToken("position"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(position.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader n3dfa = shader(
      "N3DFA", "ND_noise3d_vector3FA", pxr::SdfValueTypeNames->Float3);
  n3dfa.CreateInput(pxr::TfToken("amplitude"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  n3dfa.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float).Set(0.0f);
  ASSERT_TRUE(n3dfa.CreateInput(pxr::TfToken("position"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(position.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader add1 = shader("Add1", "ND_add_vector3", pxr::SdfValueTypeNames->Float3);
  ASSERT_TRUE(add1.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(n2d.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(add1.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(n2dfa.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader add2 = shader("Add2", "ND_add_vector3", pxr::SdfValueTypeNames->Float3);
  ASSERT_TRUE(add2.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(n3d.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(add2.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(n3dfa.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader dot = shader("Dot", "ND_dotproduct_vector3", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(dot.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(add1.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(dot.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(add2.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(dot.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const struct {
    const char *name;
    const char *id;
    const char *link_input;
    materialx::Type link_type;
  } expected[] = {
      {"N2D", "ND_noise2d_vector3", "texcoord", materialx::Type::Vector2},
      {"N2DFA", "ND_noise2d_vector3FA", "texcoord", materialx::Type::Vector2},
      {"N3D", "ND_noise3d_vector3", "position", materialx::Type::Vector3},
      {"N3DFA", "ND_noise3d_vector3FA", "position", materialx::Type::Vector3},
  };
  for (const auto &test : expected) {
    const auto found = std::find_if(source.nodes.begin(), source.nodes.end(),
                                     [&](const materialx::Node &n) { return n.name == test.name; });
    ASSERT_NE(found, source.nodes.end()) << test.id;
    EXPECT_EQ(found->nodedef, test.id);
    EXPECT_EQ(found->outputs.at("out"), materialx::Type::Vector3);
    EXPECT_EQ(found->links.at(test.link_input).type, test.link_type);
  }

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  EXPECT_NE(std::find_if(lowered.nodes.begin(),
                         lowered.nodes.end(),
                         [](ShaderNode *n) { return dynamic_cast<VectorMathNode *>(n) != nullptr; }),
           lowered.nodes.end());
}

TEST(materialx_usdshade_reader, reads_and_lowers_cellnoise_family)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/CellNoise"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/CellNoise").AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };

  pxr::UsdShadeShader texcoord = shader(
      "Texcoord", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
  texcoord.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.125f, 0.875f));
  pxr::UsdShadeShader position = shader(
      "Position", "ND_constant_vector3", pxr::SdfValueTypeNames->Float3);
  position.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.25f, 0.5f, 0.75f));
  pxr::UsdShadeShader cellnoise2d = shader(
      "CellNoise2D", "ND_cellnoise2d_float", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(cellnoise2d.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(texcoord.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader cellnoise3d = shader(
      "CellNoise3D", "ND_cellnoise3d_float", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(cellnoise3d.CreateInput(pxr::TfToken("position"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(position.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader add = shader("Add", "ND_add_float", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(cellnoise2d.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(cellnoise3d.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(add.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;

  const struct {
    const char *name;
    const char *id;
    const char *input_name;
    materialx::Type input_type;
  } expected[] = {{"CellNoise2D", "ND_cellnoise2d_float", "texcoord", materialx::Type::Vector2},
                 {"CellNoise3D", "ND_cellnoise3d_float", "position", materialx::Type::Vector3}};
  for (const auto &test : expected) {
    const auto node = std::find_if(source.nodes.begin(), source.nodes.end(), [&](const materialx::Node &n) {
      return n.name == test.name;
    });
    ASSERT_NE(node, source.nodes.end()) << test.id;
    EXPECT_EQ(node->nodedef, test.id);
    EXPECT_EQ(node->outputs.at("out"), materialx::Type::Float);
    EXPECT_EQ(node->links.at(test.input_name).type, test.input_type);
  }

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  int white_noise_count = 0;
  for (ShaderNode *node : lowered.nodes) {
    if (const auto *white_noise = dynamic_cast<MaterialXCellNoiseNode *>(node)) {
      ++white_noise_count;
      if (node->name == "CellNoise2D") {
        EXPECT_EQ(white_noise->get_dimensions(), 2);
      }
      else if (node->name == "CellNoise3D") {
        EXPECT_EQ(white_noise->get_dimensions(), 3);
      }
    }
  }
  EXPECT_EQ(white_noise_count, 2);
}

TEST(materialx_usdshade_reader, reads_and_lowers_cellnoise_family_with_literal_coordinates)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/CellNoiseLiteralCoordinates"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };

  pxr::UsdShadeShader cellnoise2d = shader(
      "CellNoise2D", "ND_cellnoise2d_float", pxr::SdfValueTypeNames->Float);
  cellnoise2d.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.125f, 0.875f));
  pxr::UsdShadeShader cellnoise3d = shader(
      "CellNoise3D", "ND_cellnoise3d_float", pxr::SdfValueTypeNames->Float);
  cellnoise3d.CreateInput(pxr::TfToken("position"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.25f, 0.5f, 0.75f));

  pxr::UsdShadeShader add = shader("Add", "ND_add_float", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(cellnoise2d.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(cellnoise3d.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(add.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const auto find_node = [&](const char *name) {
    return std::find_if(source.nodes.begin(), source.nodes.end(), [&](const materialx::Node &node) {
      return node.name == name;
    });
  };
  const auto cell2d = find_node("CellNoise2D");
  const auto cell3d = find_node("CellNoise3D");
  ASSERT_NE(cell2d, source.nodes.end());
  ASSERT_NE(cell3d, source.nodes.end());
  EXPECT_EQ(cell2d->vector2_inputs.at("texcoord"), make_float2(0.125f, 0.875f));
  EXPECT_FALSE(cell2d->links.contains("texcoord"));
  EXPECT_EQ(cell3d->vector3_inputs.at("position"), make_float3(0.25f, 0.5f, 0.75f));
  EXPECT_FALSE(cell3d->links.contains("position"));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_worleynoise_distance_subset)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/WorleyNoise"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/WorleyNoise").AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };

  pxr::UsdShadeShader texcoord = shader(
      "Texcoord", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
  texcoord.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.125f, 0.875f));
  pxr::UsdShadeShader position = shader(
      "Position", "ND_constant_vector3", pxr::SdfValueTypeNames->Vector3f);
  position.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Vector3f)
      .Set(pxr::GfVec3f(0.25f, 0.5f, 0.75f));

  pxr::UsdShadeShader worley2d_float = shader(
      "Worley2DFloat", "ND_worleynoise2d_float", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(worley2d_float.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(texcoord.ConnectableAPI(), pxr::TfToken("out")));
  worley2d_float.CreateInput(pxr::TfToken("jitter"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  worley2d_float.CreateInput(pxr::TfToken("style"), pxr::SdfValueTypeNames->Int).Set(0);

  pxr::UsdShadeShader worley2d_vector2 = shader(
      "Worley2DVector2", "ND_worleynoise2d_vector2", pxr::SdfValueTypeNames->Float2);
  ASSERT_TRUE(worley2d_vector2.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(texcoord.ConnectableAPI(), pxr::TfToken("out")));
  worley2d_vector2.CreateInput(pxr::TfToken("jitter"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  worley2d_vector2.CreateInput(pxr::TfToken("style"), pxr::SdfValueTypeNames->Int).Set(0);

  pxr::UsdShadeShader worley3d_float = shader(
      "Worley3DFloat", "ND_worleynoise3d_float", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(worley3d_float.CreateInput(pxr::TfToken("position"), pxr::SdfValueTypeNames->Vector3f)
                  .ConnectToSource(position.ConnectableAPI(), pxr::TfToken("out")));
  worley3d_float.CreateInput(pxr::TfToken("jitter"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  worley3d_float.CreateInput(pxr::TfToken("style"), pxr::SdfValueTypeNames->Int).Set(0);

  pxr::UsdShadeShader add = shader(
      "AddWorley", "ND_add_float", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(worley2d_float.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(worley3d_float.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader convert = shader(
      "WorleyVectorToColor", "ND_convert_vector2_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(worley2d_vector2.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(add.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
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
  const auto worley_float = find_node("Worley2DFloat");
  ASSERT_NE(worley_float, source.nodes.end());
  EXPECT_EQ(worley_float->outputs.at("out"), materialx::Type::Float);
  EXPECT_EQ(worley_float->links.at("texcoord").type, materialx::Type::Vector2);
  EXPECT_FLOAT_EQ(worley_float->inputs.at("jitter"), 0.5f);
  EXPECT_EQ(worley_float->int_inputs.at("style"), 0);
  const auto worley_vector2 = find_node("Worley2DVector2");
  ASSERT_NE(worley_vector2, source.nodes.end());
  EXPECT_EQ(worley_vector2->outputs.at("out"), materialx::Type::Vector2);
  EXPECT_EQ(worley_vector2->links.at("texcoord").type, materialx::Type::Vector2);
  EXPECT_EQ(worley_vector2->int_inputs.at("style"), 0);
  const auto worley_3d = find_node("Worley3DFloat");
  ASSERT_NE(worley_3d, source.nodes.end());
  EXPECT_EQ(worley_3d->outputs.at("out"), materialx::Type::Float);
  EXPECT_EQ(worley_3d->links.at("position").type, materialx::Type::Vector3);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  int voronoi_count = 0;
  for (ShaderNode *node : lowered.nodes) {
    if (const auto *voronoi = dynamic_cast<MaterialXWorleyNode *>(node)) {
      ++voronoi_count;
    }
  }
  EXPECT_EQ(voronoi_count, 4);

  ASSERT_TRUE(worley3d_float.GetInput(pxr::TfToken("position"))
                  .GetAttr().SetTypeName(pxr::SdfValueTypeNames->Color3f));
  materialx::Graph rejected;
  rejected.nodes.push_back({"sentinel", "unsupported"});
  error.clear();
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &rejected, &error));
  EXPECT_NE(error.find("ND_worleynoise3d_float does not match its exact MaterialX signature"),
            string::npos) << error;
  ASSERT_EQ(rejected.nodes.size(), 1u);
  EXPECT_EQ(rejected.nodes[0].name, "sentinel");
}

TEST(materialx_usdshade_reader, reads_and_lowers_worleynoise_distance_subset_literal_coordinates)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/WorleyNoiseLiteralCoordinates"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };
  const auto set_worley_controls = [](pxr::UsdShadeShader &node, const float jitter) {
    node.CreateInput(pxr::TfToken("jitter"), pxr::SdfValueTypeNames->Float).Set(jitter);
    node.CreateInput(pxr::TfToken("style"), pxr::SdfValueTypeNames->Int).Set(0);
  };

  pxr::UsdShadeShader worley2d_float = shader(
      "Worley2DFloat", "ND_worleynoise2d_float", pxr::SdfValueTypeNames->Float);
  worley2d_float.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.125f, 0.875f));
  set_worley_controls(worley2d_float, 0.5f);

  pxr::UsdShadeShader worley2d_vector2 = shader(
      "Worley2DVector2", "ND_worleynoise2d_vector2", pxr::SdfValueTypeNames->Float2);
  worley2d_vector2.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.75f));
  set_worley_controls(worley2d_vector2, 0.25f);

  pxr::UsdShadeShader worley3d_float = shader(
      "Worley3DFloat", "ND_worleynoise3d_float", pxr::SdfValueTypeNames->Float);
  worley3d_float.CreateInput(pxr::TfToken("position"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.25f, 0.5f, 0.75f));
  set_worley_controls(worley3d_float, 1.0f);

  pxr::UsdShadeShader worley2d_vector3 = shader(
      "Worley2DVector3", "ND_worleynoise2d_vector3", pxr::SdfValueTypeNames->Float3);
  worley2d_vector3.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.375f, 0.625f));
  set_worley_controls(worley2d_vector3, 0.75f);

  pxr::UsdShadeShader worley3d_vector3 = shader(
      "Worley3DVector3", "ND_worleynoise3d_vector3", pxr::SdfValueTypeNames->Float3);
  worley3d_vector3.CreateInput(pxr::TfToken("position"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.125f, 0.25f, 0.5f));
  set_worley_controls(worley3d_vector3, 0.875f);

  pxr::UsdShadeShader add = shader("AddWorley", "ND_add_float", pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(worley2d_float.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(worley3d_float.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader convert = shader(
      "WorleyVectorToColor", "ND_convert_vector2_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(worley2d_vector2.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader convert3 = shader(
      "WorleyVector3ToColor", "ND_convert_vector3_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert3.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(worley2d_vector3.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader convert3d = shader(
      "Worley3DVector3ToColor", "ND_convert_vector3_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(convert3d.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(worley3d_vector3.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(add.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("coat_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert3.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("fuzz_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert3d.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;

  const auto find_node = [&](const char *name) {
    return std::find_if(source.nodes.begin(), source.nodes.end(), [&](const materialx::Node &node) {
      return node.name == name;
    });
  };
  const auto worley_float = find_node("Worley2DFloat");
  const auto worley_vector2 = find_node("Worley2DVector2");
  const auto worley_vector3 = find_node("Worley2DVector3");
  const auto worley_3d = find_node("Worley3DFloat");
  const auto worley_3d_vector3 = find_node("Worley3DVector3");
  ASSERT_NE(worley_float, source.nodes.end());
  ASSERT_NE(worley_vector2, source.nodes.end());
  ASSERT_NE(worley_vector3, source.nodes.end());
  ASSERT_NE(worley_3d, source.nodes.end());
  ASSERT_NE(worley_3d_vector3, source.nodes.end());
  EXPECT_EQ(worley_float->vector2_inputs.at("texcoord"), make_float2(0.125f, 0.875f));
  EXPECT_FALSE(worley_float->links.contains("texcoord"));
  EXPECT_EQ(worley_vector2->vector2_inputs.at("texcoord"), make_float2(0.25f, 0.75f));
  EXPECT_FALSE(worley_vector2->links.contains("texcoord"));
  EXPECT_EQ(worley_vector3->vector2_inputs.at("texcoord"), make_float2(0.375f, 0.625f));
  EXPECT_FALSE(worley_vector3->links.contains("texcoord"));
  EXPECT_EQ(worley_3d->vector3_inputs.at("position"), make_float3(0.25f, 0.5f, 0.75f));
  EXPECT_FALSE(worley_3d->links.contains("position"));
  EXPECT_EQ(worley_3d_vector3->vector3_inputs.at("position"), make_float3(0.125f, 0.25f, 0.5f));
  EXPECT_FALSE(worley_3d_vector3->links.contains("position"));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
}

TEST(materialx_usdshade_reader, rejects_worleynoise_vector3_color_style_without_mutating_graph)
{
  const auto expect_rejected = [](const char *nodedef,
                                  const char *input_name,
                                  const pxr::SdfValueTypeName &input_type) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/WorleyVector3Rejected"));
    const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
      pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
          stage, pxr::SdfPath("/Looks/WorleyVector3Rejected").AppendChild(pxr::TfToken(name)));
      node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      node.CreateOutput(pxr::TfToken("out"), type);
      return node;
    };

    pxr::UsdShadeShader coordinate = shader("Coordinate",
                                            input_type == pxr::SdfValueTypeNames->Float2 ?
                                                "ND_constant_vector2" :
                                                "ND_constant_vector3",
                                            input_type);
    if (input_type == pxr::SdfValueTypeNames->Float2) {
      coordinate.CreateInput(pxr::TfToken("value"), input_type).Set(pxr::GfVec2f(0.25f, 0.75f));
    }
    else {
      coordinate.CreateInput(pxr::TfToken("value"), input_type).Set(pxr::GfVec3f(0.25f, 0.5f, 0.75f));
    }
    pxr::UsdShadeShader worley = shader("WorleyVector3", nodedef, pxr::SdfValueTypeNames->Float3);
    ASSERT_TRUE(worley.CreateInput(pxr::TfToken(input_name), input_type)
                    .ConnectToSource(coordinate.ConnectableAPI(), pxr::TfToken("out")));
    worley.CreateInput(pxr::TfToken("jitter"), pxr::SdfValueTypeNames->Float).Set(0.5f);
    /* Style 1 (solid) is lowered exactly; an out-of-enum style is still
     * refused without mutating the graph. */
    worley.CreateInput(pxr::TfToken("style"), pxr::SdfValueTypeNames->Int).Set(2);
    pxr::UsdShadeShader convert = shader(
        "WorleyToColor", "ND_convert_vector3_color3", pxr::SdfValueTypeNames->Color3f);
    ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                    .ConnectToSource(worley.ConnectableAPI(), pxr::TfToken("out")));
    pxr::UsdShadeShader surface = shader(
        "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                    .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
    const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
        surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph graph;
    graph.nodes.push_back({"sentinel", "unsupported"});
    string error;
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error)) << nodedef;
    EXPECT_NE(error.find("style 0 (distance) or 1 (solid)"), string::npos) << error;
    ASSERT_EQ(graph.nodes.size(), 1) << nodedef;
    EXPECT_EQ(graph.nodes[0].name, "sentinel") << nodedef;
  };

  expect_rejected("ND_worleynoise2d_vector3", "texcoord", pxr::SdfValueTypeNames->Float2);
  expect_rejected("ND_worleynoise3d_vector3", "position", pxr::SdfValueTypeNames->Float3);
}

TEST(materialx_usdshade_reader, rejects_cellnoise_signature_mismatch_before_emitting_node)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/InvalidCellNoise"));
  pxr::UsdShadeShader position = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/InvalidCellNoise/Position"));
  position.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector3")));
  position.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.25f, 0.5f, 0.75f));
  position.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader cellnoise = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/InvalidCellNoise/CellNoise"));
  cellnoise.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_cellnoise2d_float")));
  ASSERT_TRUE(cellnoise.CreateInput(pxr::TfToken("position"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(position.ConnectableAPI(), pxr::TfToken("out")));
  cellnoise.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/InvalidCellNoise/OpenPBR"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(cellnoise.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &source, &error));
  EXPECT_NE(error.find("ND_cellnoise2d_float"), string::npos);
  EXPECT_TRUE(source.nodes.empty());
}

TEST(materialx_usdshade_reader, reads_four_channel_noise_and_fractal_variants)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/FourChannelProcedural"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/FourChannelProcedural").AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };

  pxr::UsdShadeShader texcoord = shader("Texcoord", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
  texcoord.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.125f, 0.875f));
  pxr::UsdShadeShader position = shader("Position", "ND_constant_vector3", pxr::SdfValueTypeNames->Float3);
  position.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.125f, 0.5f, 0.875f));

  const struct {
    const char *name;
    const char *id;
    pxr::SdfValueTypeName type;
    bool scalar_amplitude;
    bool fractal;
    bool dimensional_3d;
    materialx::Type graph_type;
  } cases[] = {{"Noise2DColor4", "ND_noise2d_color4", pxr::SdfValueTypeNames->Color4f, false, false, false, materialx::Type::Color4},
               {"Noise2DColor4FA", "ND_noise2d_color4FA", pxr::SdfValueTypeNames->Color4f, true, false, false, materialx::Type::Color4},
               {"Noise2DVector4", "ND_noise2d_vector4", pxr::SdfValueTypeNames->Float4, false, false, false, materialx::Type::Vector4},
               {"Noise3DVector4FA", "ND_noise3d_vector4FA", pxr::SdfValueTypeNames->Float4, true, false, true, materialx::Type::Vector4},
               {"Fractal2DColor4", "ND_fractal2d_color4", pxr::SdfValueTypeNames->Color4f, false, true, false, materialx::Type::Color4},
               {"Fractal2DVector4FA", "ND_fractal2d_vector4FA", pxr::SdfValueTypeNames->Float4, true, true, false, materialx::Type::Vector4},
               {"Fractal3DColor4FA", "ND_fractal3d_color4FA", pxr::SdfValueTypeNames->Color4f, true, true, true, materialx::Type::Color4},
               {"Fractal3DVector4", "ND_fractal3d_vector4", pxr::SdfValueTypeNames->Float4, false, true, true, materialx::Type::Vector4}};

  for (const auto &test : cases) {
    pxr::UsdShadeShader node = shader(test.name, test.id, test.type);
    if (test.scalar_amplitude) {
      node.CreateInput(pxr::TfToken("amplitude"), pxr::SdfValueTypeNames->Float).Set(0.5f);
    }
    else {
      node.CreateInput(pxr::TfToken("amplitude"), pxr::SdfValueTypeNames->Float4)
          .Set(pxr::GfVec4f(0.5f, 0.75f, 1.0f, 1.25f));
    }
    if (test.fractal) {
      node.CreateInput(pxr::TfToken("octaves"), pxr::SdfValueTypeNames->Int).Set(4);
      node.CreateInput(pxr::TfToken("lacunarity"), pxr::SdfValueTypeNames->Float).Set(2.25f);
      node.CreateInput(pxr::TfToken("diminish"), pxr::SdfValueTypeNames->Float).Set(0.625f);
    }
    else {
      node.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float).Set(0.125f);
    }
    ASSERT_TRUE(node.CreateInput(pxr::TfToken(test.dimensional_3d ? "position" : "texcoord"),
                                 test.dimensional_3d ? pxr::SdfValueTypeNames->Float3 :
                                                       pxr::SdfValueTypeNames->Float2)
                    .ConnectToSource((test.dimensional_3d ? position : texcoord).ConnectableAPI(),
                                     pxr::TfToken("out")));
  }

  pxr::UsdShadeShader to_color3 = shader(
      "Noise2DColor4ToColor3", "ND_convert_color4_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(to_color3.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(pxr::UsdShadeShader(stage->GetPrimAtPath(
                                       pxr::SdfPath("/Looks/FourChannelProcedural/Noise2DColor4")))
                                       .ConnectableAPI(),
                                   pxr::TfToken("out")));
  pxr::UsdShadeShader vector_extract = shader(
      "Fractal3DVector4X", "ND_extract_vector4", pxr::SdfValueTypeNames->Float);
  vector_extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
  ASSERT_TRUE(vector_extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(pxr::UsdShadeShader(stage->GetPrimAtPath(
                                       pxr::SdfPath("/Looks/FourChannelProcedural/Fractal3DVector4")))
                                       .ConnectableAPI(),
                                   pxr::TfToken("out")));
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(to_color3.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission_luminance"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(vector_extract.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  for (const auto &[name, id, graph_type] :
       {std::tuple{"Noise2DColor4", "ND_noise2d_color4", materialx::Type::Color4},
        std::tuple{"Fractal3DVector4", "ND_fractal3d_vector4", materialx::Type::Vector4}})
  {
    const auto it = std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const materialx::Node &node) {
      return node.name == name;
    });
    ASSERT_NE(it, graph.nodes.end()) << id;
    EXPECT_EQ(it->nodedef, id) << id;
    EXPECT_EQ(it->outputs.at("out"), graph_type) << id;
  }

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_noise2d_into_scalar_ramp)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/NoiseRamp"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/NoiseRamp/OpenPBR"));
  pxr::UsdShadeShader uv = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/NoiseRamp/UV"));
  pxr::UsdShadeShader noise = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/NoiseRamp/Noise"));
  pxr::UsdShadeShader noise_coordinate = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/NoiseRamp/NoiseCoordinate"));
  pxr::UsdShadeShader ramp = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/NoiseRamp/Ramp"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_vector2")));
  uv.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set("st");
  uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  noise.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_noise2d_float")));
  noise.CreateInput(pxr::TfToken("amplitude"), pxr::SdfValueTypeNames->Float).Set(0.75f);
  noise.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float).Set(0.1f);
  ASSERT_TRUE(noise.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  noise.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  noise_coordinate.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_combine2_vector2")));
  ASSERT_TRUE(noise_coordinate.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(noise.ConnectableAPI(), pxr::TfToken("out")));
  noise_coordinate.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  noise_coordinate.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  ramp.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_ramplr_float")));
  ramp.CreateInput(pxr::TfToken("valuel"), pxr::SdfValueTypeNames->Float).Set(0.2f);
  ramp.CreateInput(pxr::TfToken("valuer"), pxr::SdfValueTypeNames->Float).Set(0.8f);
  ASSERT_TRUE(ramp.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(noise_coordinate.ConnectableAPI(), pxr::TfToken("out")));
  ramp.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(ramp.ConnectableAPI(), pxr::TfToken("out")));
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
  const materialx::Node &noise_node = find_node("Noise");
  EXPECT_EQ(noise_node.nodedef, "ND_noise2d_float");
  EXPECT_EQ(noise_node.outputs.at("out"), materialx::Type::Float);
  EXPECT_FLOAT_EQ(noise_node.inputs.at("amplitude"), 0.75f);
  EXPECT_FLOAT_EQ(noise_node.inputs.at("pivot"), 0.1f);
  EXPECT_EQ(noise_node.links.at("texcoord").type, materialx::Type::Vector2);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, reads_and_lowers_homogeneous_fractal2d_variants)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Fractal2D"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Fractal2D/OpenPBR"));
  pxr::UsdShadeShader uv = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Fractal2D/UV"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_vector2")));
  uv.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set("st");
  uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);

  const auto shader = [&](const char *name,
                          const char *id,
                          const pxr::SdfValueTypeName &output_type) -> pxr::UsdShadeShader {
    pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/Fractal2D").AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), output_type);
    EXPECT_TRUE(node.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                    .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
    node.CreateInput(pxr::TfToken("octaves"), pxr::SdfValueTypeNames->Int).Set(4);
    node.CreateInput(pxr::TfToken("lacunarity"), pxr::SdfValueTypeNames->Float).Set(2.5f);
    node.CreateInput(pxr::TfToken("diminish"), pxr::SdfValueTypeNames->Float).Set(0.625f);
    return node;
  };

  pxr::UsdShadeShader scalar = shader(
      "Scalar", "ND_fractal2d_float", pxr::SdfValueTypeNames->Float);
  scalar.CreateInput(pxr::TfToken("amplitude"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  pxr::UsdShadeShader color = shader(
      "Color", "ND_fractal2d_color3", pxr::SdfValueTypeNames->Color3f);
  color.CreateInput(pxr::TfToken("amplitude"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.5f, 0.75f, 1.0f));
  pxr::UsdShadeShader color_fa = shader(
      "ColorFA", "ND_fractal2d_color3FA", pxr::SdfValueTypeNames->Color3f);
  color_fa.CreateInput(pxr::TfToken("amplitude"), pxr::SdfValueTypeNames->Float).Set(0.6f);
  pxr::UsdShadeShader vector2 = shader(
      "Vector2", "ND_fractal2d_vector2", pxr::SdfValueTypeNames->Float2);
  vector2.CreateInput(pxr::TfToken("amplitude"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.2f, 0.4f));
  pxr::UsdShadeShader vector2_fa = shader(
      "Vector2FA", "ND_fractal2d_vector2FA", pxr::SdfValueTypeNames->Float2);
  vector2_fa.CreateInput(pxr::TfToken("amplitude"), pxr::SdfValueTypeNames->Float).Set(0.7f);
  pxr::UsdShadeShader vector3 = shader(
      "Vector3", "ND_fractal2d_vector3", pxr::SdfValueTypeNames->Float3);
  vector3.CreateInput(pxr::TfToken("amplitude"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.3f, 0.5f, 0.7f));
  pxr::UsdShadeShader vector3_fa = shader(
      "Vector3FA", "ND_fractal2d_vector3FA", pxr::SdfValueTypeNames->Float3);
  vector3_fa.CreateInput(pxr::TfToken("amplitude"), pxr::SdfValueTypeNames->Float).Set(0.8f);

  pxr::UsdShadeShader extract2 = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Fractal2D/Extract2"));
  extract2.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_vector2")));
  extract2.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(1);
  ASSERT_TRUE(extract2.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(vector2.ConnectableAPI(), pxr::TfToken("out")));
  extract2.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader extract2_fa = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Fractal2D/Extract2FA"));
  extract2_fa.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_vector2")));
  extract2_fa.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
  ASSERT_TRUE(extract2_fa.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(vector2_fa.ConnectableAPI(), pxr::TfToken("out")));
  extract2_fa.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader extract3 = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Fractal2D/Extract3"));
  extract3.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_vector3")));
  extract3.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(2);
  ASSERT_TRUE(extract3.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(vector3.ConnectableAPI(), pxr::TfToken("out")));
  extract3.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader extract3_fa = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Fractal2D/Extract3FA"));
  extract3_fa.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_vector3")));
  extract3_fa.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(1);
  ASSERT_TRUE(extract3_fa.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(vector3_fa.ConnectableAPI(), pxr::TfToken("out")));
  extract3_fa.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);

  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color_fa.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(scalar.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract2.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("geometry_opacity"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract2_fa.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("coat_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract3.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("coat_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract3_fa.ConnectableAPI(), pxr::TfToken("out")));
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
  for (const auto &[name, id, type] : {std::tuple{"Scalar", "ND_fractal2d_float", materialx::Type::Float},
                                      std::tuple{"Color", "ND_fractal2d_color3", materialx::Type::Color3},
                                      std::tuple{"ColorFA", "ND_fractal2d_color3FA", materialx::Type::Color3},
                                      std::tuple{"Vector2", "ND_fractal2d_vector2", materialx::Type::Vector2},
                                      std::tuple{"Vector2FA", "ND_fractal2d_vector2FA", materialx::Type::Vector2},
                                      std::tuple{"Vector3", "ND_fractal2d_vector3", materialx::Type::Vector3},
                                      std::tuple{"Vector3FA", "ND_fractal2d_vector3FA", materialx::Type::Vector3}})
  {
    const materialx::Node &node = find_node(name);
    EXPECT_EQ(node.nodedef, id);
    EXPECT_EQ(node.outputs.at("out"), type);
    EXPECT_EQ(node.links.at("texcoord").type, materialx::Type::Vector2);
    EXPECT_EQ(node.int_inputs.at("octaves"), 4);
    EXPECT_FLOAT_EQ(node.inputs.at("lacunarity"), 2.5f);
    EXPECT_FLOAT_EQ(node.inputs.at("diminish"), 0.625f);
  }

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  int fractal_count = 0;
  for (ShaderNode *node : lowered.nodes) {
    if (const auto *noise = dynamic_cast<MaterialXNoiseNode *>(node)) {
      EXPECT_EQ(noise->get_dimensions(), 2);
      EXPECT_EQ(noise->get_type(), NODE_NOISE_FBM);
      EXPECT_FALSE(noise->get_use_normalize());
      EXPECT_FLOAT_EQ(noise->get_detail(), 3.0f);
      EXPECT_FLOAT_EQ(noise->get_lacunarity(), 2.5f);
      EXPECT_FLOAT_EQ(noise->get_roughness(), 0.625f);
      ++fractal_count;
    }
  }
  EXPECT_EQ(fractal_count, 7);
}

TEST(materialx_usdshade_reader, rejects_invalid_fractal2d_without_mutating_graph)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/BadFractal"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/BadFractal/OpenPBR"));
  pxr::UsdShadeShader uv = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/BadFractal/UV"));
  pxr::UsdShadeShader fractal = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/BadFractal/Fractal"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_vector2")));
  uv.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set("st");
  uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  fractal.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_fractal2d_color3")));
  fractal.CreateInput(pxr::TfToken("amplitude"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.5f, 0.75f, 1.0f));
  fractal.CreateInput(pxr::TfToken("octaves"), pxr::SdfValueTypeNames->Int).Set(0);
  fractal.CreateInput(pxr::TfToken("lacunarity"), pxr::SdfValueTypeNames->Float).Set(2.0f);
  fractal.CreateInput(pxr::TfToken("diminish"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  ASSERT_TRUE(fractal.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  fractal.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(fractal.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  graph.nodes.push_back({"sentinel", "unsupported"});
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_FALSE(error.empty());
  ASSERT_EQ(graph.nodes.size(), 1);
  EXPECT_EQ(graph.nodes[0].name, "sentinel");
}

TEST(materialx_usdshade_reader, reads_and_lowers_homogeneous_fractal3d_variants)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Fractal3D"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Fractal3D/OpenPBR"));
  pxr::UsdShadeShader position = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Fractal3D/Position"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  position.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector3")));
  position.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.125f, 0.5f, 0.875f));
  position.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);

  const auto shader = [&](const char *name,
                          const char *id,
                          const pxr::SdfValueTypeName &output_type) -> pxr::UsdShadeShader {
    pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/Fractal3D").AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), output_type);
    EXPECT_TRUE(node.CreateInput(pxr::TfToken("position"), pxr::SdfValueTypeNames->Float3)
                    .ConnectToSource(position.ConnectableAPI(), pxr::TfToken("out")));
    node.CreateInput(pxr::TfToken("octaves"), pxr::SdfValueTypeNames->Int).Set(5);
    node.CreateInput(pxr::TfToken("lacunarity"), pxr::SdfValueTypeNames->Float).Set(2.75f);
    node.CreateInput(pxr::TfToken("diminish"), pxr::SdfValueTypeNames->Float).Set(0.375f);
    return node;
  };

  pxr::UsdShadeShader scalar = shader(
      "Scalar", "ND_fractal3d_float", pxr::SdfValueTypeNames->Float);
  scalar.CreateInput(pxr::TfToken("amplitude"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  pxr::UsdShadeShader color = shader(
      "Color", "ND_fractal3d_color3", pxr::SdfValueTypeNames->Color3f);
  color.CreateInput(pxr::TfToken("amplitude"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.5f, 0.75f, 1.0f));
  pxr::UsdShadeShader color_fa = shader(
      "ColorFA", "ND_fractal3d_color3FA", pxr::SdfValueTypeNames->Color3f);
  color_fa.CreateInput(pxr::TfToken("amplitude"), pxr::SdfValueTypeNames->Float).Set(0.6f);
  pxr::UsdShadeShader vector2 = shader(
      "Vector2", "ND_fractal3d_vector2", pxr::SdfValueTypeNames->Float2);
  vector2.CreateInput(pxr::TfToken("amplitude"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.2f, 0.4f));
  pxr::UsdShadeShader vector2_fa = shader(
      "Vector2FA", "ND_fractal3d_vector2FA", pxr::SdfValueTypeNames->Float2);
  vector2_fa.CreateInput(pxr::TfToken("amplitude"), pxr::SdfValueTypeNames->Float).Set(0.7f);
  pxr::UsdShadeShader vector3 = shader(
      "Vector3", "ND_fractal3d_vector3", pxr::SdfValueTypeNames->Float3);
  vector3.CreateInput(pxr::TfToken("amplitude"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.3f, 0.5f, 0.7f));
  pxr::UsdShadeShader vector3_fa = shader(
      "Vector3FA", "ND_fractal3d_vector3FA", pxr::SdfValueTypeNames->Float3);
  vector3_fa.CreateInput(pxr::TfToken("amplitude"), pxr::SdfValueTypeNames->Float).Set(0.8f);

  pxr::UsdShadeShader extract2 = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Fractal3D/Extract2"));
  extract2.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_vector2")));
  extract2.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(1);
  ASSERT_TRUE(extract2.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(vector2.ConnectableAPI(), pxr::TfToken("out")));
  extract2.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader extract2_fa = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Fractal3D/Extract2FA"));
  extract2_fa.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_vector2")));
  extract2_fa.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
  ASSERT_TRUE(extract2_fa.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(vector2_fa.ConnectableAPI(), pxr::TfToken("out")));
  extract2_fa.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader extract3 = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Fractal3D/Extract3"));
  extract3.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_vector3")));
  extract3.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(2);
  ASSERT_TRUE(extract3.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(vector3.ConnectableAPI(), pxr::TfToken("out")));
  extract3.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader extract3_fa = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/Fractal3D/Extract3FA"));
  extract3_fa.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_vector3")));
  extract3_fa.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(1);
  ASSERT_TRUE(extract3_fa.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(vector3_fa.ConnectableAPI(), pxr::TfToken("out")));
  extract3_fa.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);

  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color_fa.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(scalar.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract2.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("geometry_opacity"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract2_fa.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("coat_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract3.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("coat_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract3_fa.ConnectableAPI(), pxr::TfToken("out")));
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
  for (const auto &[name, id, type] : {std::tuple{"Scalar", "ND_fractal3d_float", materialx::Type::Float},
                                      std::tuple{"Color", "ND_fractal3d_color3", materialx::Type::Color3},
                                      std::tuple{"ColorFA", "ND_fractal3d_color3FA", materialx::Type::Color3},
                                      std::tuple{"Vector2", "ND_fractal3d_vector2", materialx::Type::Vector2},
                                      std::tuple{"Vector2FA", "ND_fractal3d_vector2FA", materialx::Type::Vector2},
                                      std::tuple{"Vector3", "ND_fractal3d_vector3", materialx::Type::Vector3},
                                      std::tuple{"Vector3FA", "ND_fractal3d_vector3FA", materialx::Type::Vector3}})
  {
    const materialx::Node &node = find_node(name);
    EXPECT_EQ(node.nodedef, id);
    EXPECT_EQ(node.outputs.at("out"), type);
    EXPECT_EQ(node.links.at("position").type, materialx::Type::Vector3);
    EXPECT_EQ(node.int_inputs.at("octaves"), 5);
    EXPECT_FLOAT_EQ(node.inputs.at("lacunarity"), 2.75f);
    EXPECT_FLOAT_EQ(node.inputs.at("diminish"), 0.375f);
  }

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  int fractal_count = 0;
  for (ShaderNode *node : lowered.nodes) {
    if (const auto *noise = dynamic_cast<MaterialXNoiseNode *>(node)) {
      EXPECT_EQ(noise->get_dimensions(), 3);
      EXPECT_EQ(noise->get_type(), NODE_NOISE_FBM);
      EXPECT_FALSE(noise->get_use_normalize());
      EXPECT_FLOAT_EQ(noise->get_detail(), 4.0f);
      EXPECT_FLOAT_EQ(noise->get_lacunarity(), 2.75f);
      EXPECT_FLOAT_EQ(noise->get_roughness(), 0.375f);
      ++fractal_count;
    }
  }
  EXPECT_EQ(fractal_count, 7);
}

TEST(materialx_usdshade_reader, rejects_invalid_fractal3d_without_mutating_graph)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/BadFractal3D"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/BadFractal3D/OpenPBR"));
  pxr::UsdShadeShader position = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/BadFractal3D/Position"));
  pxr::UsdShadeShader fractal = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/BadFractal3D/Fractal"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  position.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector3")));
  position.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.125f, 0.5f, 0.875f));
  position.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  fractal.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_fractal3d_color3")));
  fractal.CreateInput(pxr::TfToken("amplitude"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.5f, 0.75f, 1.0f));
  fractal.CreateInput(pxr::TfToken("octaves"), pxr::SdfValueTypeNames->Int).Set(0);
  fractal.CreateInput(pxr::TfToken("lacunarity"), pxr::SdfValueTypeNames->Float).Set(2.0f);
  fractal.CreateInput(pxr::TfToken("diminish"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  ASSERT_TRUE(fractal.CreateInput(pxr::TfToken("position"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(position.ConnectableAPI(), pxr::TfToken("out")));
  fractal.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(fractal.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  graph.nodes.push_back({"sentinel", "unsupported"});
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_FALSE(error.empty());
  ASSERT_EQ(graph.nodes.size(), 1);
  EXPECT_EQ(graph.nodes[0].name, "sentinel");
}

TEST(materialx_usdshade_reader, noise2d_float_texcoord_literal_linked_uv0_and_invalid)
{
  for (const string mode : {"literal", "linked", "UV0", "wrong_type", "dangling"}) {
    SCOPED_TRACE(mode);
    const auto stage = pxr::UsdStage::CreateInMemory();
    const auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/Test"));
    const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
      auto node = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Looks/Test").AppendChild(pxr::TfToken(name)));
      node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      node.CreateOutput(pxr::TfToken("out"), type);
      return node;
    };
    auto noise = shader("Noise", "ND_noise2d_float", pxr::SdfValueTypeNames->Float);
    noise.CreateInput(pxr::TfToken("amplitude"), pxr::SdfValueTypeNames->Float).Set(1.0f);
    noise.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float).Set(0.0f);
    auto coord = noise.CreateInput(pxr::TfToken("texcoord"), mode == "wrong_type" ?
                                   pxr::SdfValueTypeNames->Float : pxr::SdfValueTypeNames->Float2);
    if (mode == "literal") coord.Set(pxr::GfVec2f(0.125f, 0.375f));
    else if (mode == "linked") {
      auto uv = shader("UV", "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
      uv.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(0.125f, 0.375f));
      ASSERT_TRUE(coord.ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
    }
    else if (mode == "UV0") coord.SetSdrMetadataByKey(pxr::TfToken("defaultgeomprop"), "UV0");
    else if (mode == "wrong_type") coord.Set(0.5f);
    else ASSERT_TRUE(coord.GetAttr().SetConnections({pxr::SdfPath("/Missing.outputs:out")}));
    auto surface = shader("Surface", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(noise.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
    materialx::Graph graph;
    string error;
    if (mode == "wrong_type" || mode == "dangling") {
      EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
      continue;
    }
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
    ASSERT_TRUE(materialx::validate(graph));
    const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(),
                                    [](const materialx::Node &node) { return node.name == "Noise"; });
    ASSERT_NE(found, graph.nodes.end());
    ASSERT_TRUE(found->links.contains("texcoord"));
    const auto link = found->links.at("texcoord");
    EXPECT_EQ(link.type, materialx::Type::Vector2);
    const auto source = std::find_if(graph.nodes.begin(), graph.nodes.end(),
                                     [&](const materialx::Node &node) { return node.name == link.source_node; });
    ASSERT_NE(source, graph.nodes.end());
    if (mode == "UV0") EXPECT_EQ(source->nodedef, "ND_geompropvalue_vector2");
    else EXPECT_EQ(source->nodedef, "ND_constant_vector2");
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
  }
}

TEST(materialx_usdshade_reader, noise2d_fractal2d_accept_literal_connected_varying_and_default)
{
  for (const char *nodedef : {"ND_noise2d_float",     "ND_noise2d_color3",
                              "ND_noise2d_color3FA",  "ND_noise2d_color4",
                              "ND_noise2d_color4FA",  "ND_noise2d_vector2",
                              "ND_noise2d_vector2FA", "ND_noise2d_vector3",
                              "ND_noise2d_vector3FA", "ND_noise2d_vector4",
                              "ND_noise2d_vector4FA", "ND_fractal2d_float",
                              "ND_fractal2d_color3",  "ND_fractal2d_color3FA",
                              "ND_fractal2d_color4",  "ND_fractal2d_color4FA",
                              "ND_fractal2d_vector2", "ND_fractal2d_vector2FA",
                              "ND_fractal2d_vector3", "ND_fractal2d_vector3FA",
                              "ND_fractal2d_vector4", "ND_fractal2d_vector4FA"})
  {
    for (const NoiseContract contract : {NoiseContract::Literal,
                                         NoiseContract::Constant,
                                         NoiseContract::Varying,
                                         NoiseContract::Defaulted,
                                         NoiseContract::UnvaluedTyped})
    {
      expect_noise_contract_lowers(nodedef, contract);
    }
  }
}

TEST(materialx_usdshade_reader, noise3d_fractal3d_accept_literal_connected_varying_and_default)
{
  for (const char *nodedef : {"ND_noise3d_float",     "ND_noise3d_color3",
                              "ND_noise3d_color3FA",  "ND_noise3d_color4",
                              "ND_noise3d_color4FA",  "ND_noise3d_vector2",
                              "ND_noise3d_vector2FA", "ND_noise3d_vector3",
                              "ND_noise3d_vector3FA", "ND_noise3d_vector4",
                              "ND_noise3d_vector4FA", "ND_fractal3d_float",
                              "ND_fractal3d_color3",  "ND_fractal3d_color3FA",
                              "ND_fractal3d_color4",  "ND_fractal3d_color4FA",
                              "ND_fractal3d_vector2", "ND_fractal3d_vector2FA",
                              "ND_fractal3d_vector3", "ND_fractal3d_vector3FA",
                              "ND_fractal3d_vector4", "ND_fractal3d_vector4FA"})
  {
    for (const NoiseContract contract : {NoiseContract::Literal,
                                         NoiseContract::Constant,
                                         NoiseContract::Varying,
                                         NoiseContract::Defaulted,
                                         NoiseContract::UnvaluedTyped})
    {
      expect_noise_contract_lowers(nodedef, contract);
    }
  }
}

TEST(materialx_usdshade_reader, noise_fractal_reject_invalid_controls_atomically)
{
  /* Relaxation must not admit what MaterialX forbids: non-positive
   * lacunarity, zero octaves, a mistyped amplitude and an unknown input. */
  for (int case_index = 0; case_index < 4; ++case_index) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    const pxr::SdfPath root("/Looks/NoiseReject");
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
    const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
      auto node = pxr::UsdShadeShader::Define(stage, root.AppendChild(pxr::TfToken(name)));
      node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      node.CreateOutput(pxr::TfToken("out"), type);
      return node;
    };
    pxr::UsdShadeShader noise = shader(
        "Noise", "ND_fractal2d_vector3", pxr::SdfValueTypeNames->Vector3f);
    if (case_index == 0) {
      noise.CreateInput(pxr::TfToken("lacunarity"), pxr::SdfValueTypeNames->Float).Set(0.0f);
    }
    else if (case_index == 1) {
      noise.CreateInput(pxr::TfToken("octaves"), pxr::SdfValueTypeNames->Int).Set(0);
    }
    else if (case_index == 2) {
      noise.CreateInput(pxr::TfToken("amplitude"), pxr::SdfValueTypeNames->Float).Set(1.0f);
    }
    else {
      noise.CreateInput(pxr::TfToken("pivot"), pxr::SdfValueTypeNames->Float).Set(0.0f);
    }
    pxr::UsdShadeShader surface = shader(
        "Surface", "ND_convert_vector3_surfaceshader", pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Vector3f)
                    .ConnectToSource(noise.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
    materialx::Graph graph;
    graph.nodes.push_back({"sentinel", "unsupported"});
    string error;
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error)) << case_index;
    EXPECT_NE(error.find("ND_fractal2d_vector3"), string::npos) << case_index << ": " << error;
    ASSERT_EQ(graph.nodes.size(), 1u) << case_index;
    EXPECT_EQ(graph.nodes[0].name, "sentinel");
  }
}

TEST(materialx_usdshade_reader, cellnoise_accepts_default_coordinate)
{
  for (const auto &[nodedef, coordinate, type, default_nodedef] :
       {std::tuple{"ND_cellnoise2d_float", "texcoord", pxr::SdfValueTypeNames->Float2,
                   "ND_geompropvalue_vector2"},
        std::tuple{"ND_cellnoise3d_float", "position", pxr::SdfValueTypeNames->Vector3f,
                   "ND_position_vector3"}})
  {
    for (const bool typed_unvalued : {false, true}) {
      SCOPED_TRACE(string(nodedef) + (typed_unvalued ? " unvalued" : " omitted"));
      StatisticalResult result = read_and_lower_statistical(
          nodedef, pxr::SdfValueTypeNames->Float, {}, typed_unvalued ? coordinate : nullptr, type);
      ASSERT_TRUE(result.read) << result.error;
      ASSERT_TRUE(result.lowered) << result.error;
      const materialx::Node *node = find_ir_node(result.graph, "Procedural");
      ASSERT_NE(node, nullptr);
      const materialx::Node *source = find_ir_node(result.graph,
                                                   node->links.at(coordinate).source_node.c_str());
      ASSERT_NE(source, nullptr);
      EXPECT_EQ(source->nodedef, default_nodedef);
      EXPECT_NE(result.lowered_nodes.at("Procedural.floor")->input("Vector1")->link, nullptr);
    }
  }
}

TEST(materialx_usdshade_reader, worleynoise_accepts_default_constant_and_varying_controls)
{
  for (const auto &[nodedef, coordinate, coordinate_type, output_type] :
       {std::tuple{"ND_worleynoise2d_float", "texcoord", pxr::SdfValueTypeNames->Float2,
                   pxr::SdfValueTypeNames->Float},
        std::tuple{"ND_worleynoise2d_vector2", "texcoord", pxr::SdfValueTypeNames->Float2,
                   pxr::SdfValueTypeNames->Float2},
        std::tuple{"ND_worleynoise2d_vector3", "texcoord", pxr::SdfValueTypeNames->Float2,
                   pxr::SdfValueTypeNames->Vector3f},
        std::tuple{"ND_worleynoise3d_float", "position", pxr::SdfValueTypeNames->Vector3f,
                   pxr::SdfValueTypeNames->Float},
        std::tuple{"ND_worleynoise3d_vector2", "position", pxr::SdfValueTypeNames->Vector3f,
                   pxr::SdfValueTypeNames->Float2},
        std::tuple{"ND_worleynoise3d_vector3", "position", pxr::SdfValueTypeNames->Vector3f,
                   pxr::SdfValueTypeNames->Vector3f}})
  {
    SCOPED_TRACE(nodedef);
    /* D: everything omitted except a typed, unvalued coordinate. */
    StatisticalResult defaulted = read_and_lower_statistical(
        nodedef, output_type, {}, coordinate, coordinate_type);
    ASSERT_TRUE(defaulted.read) << defaulted.error;
    ASSERT_TRUE(defaulted.lowered) << defaulted.error;
    const materialx::Node *node = find_ir_node(defaulted.graph, "Procedural");
    EXPECT_EQ(node->inputs.at("jitter"), 1.0f);
    EXPECT_EQ(node->int_inputs.at("style"), 0);
    EXPECT_TRUE(node->links.contains(coordinate));

    /* K: jitter and style from constant nodes; V: jitter from a primvar. */
    for (const ControlMode jitter_mode : {ControlMode::Constant, ControlMode::Varying}) {
      StatisticalResult result = read_and_lower_statistical(
          nodedef,
          output_type,
          {{"jitter", pxr::SdfValueTypeNames->Float, jitter_mode, pxr::VtValue(0.5f)},
           {"style", pxr::SdfValueTypeNames->Int, ControlMode::Constant, pxr::VtValue(0)}});
      ASSERT_TRUE(result.read) << result.error;
      ASSERT_TRUE(result.lowered) << result.error;
      int linked_randomness = 0;
      for (const auto &[name, lowered] : result.lowered_nodes) {
        if (dynamic_cast<MaterialXWorleyNode *>(lowered)) {
          EXPECT_NE(lowered->input("Randomness")->link, nullptr) << name;
          ++linked_randomness;
        }
      }
      EXPECT_GE(linked_randomness, 1);
    }

    /* Solid style (constant-driven) lowers to exact mx_worley_noise solid. */
    StatisticalResult solid = read_and_lower_statistical(
        nodedef,
        output_type,
        {{"style", pxr::SdfValueTypeNames->Int, ControlMode::Constant, pxr::VtValue(1)}});
    ASSERT_TRUE(solid.read) << solid.error;
    ASSERT_TRUE(solid.lowered) << solid.error;
    int solid_voronoi = 0;
    for (const auto &[name, lowered] : solid.lowered_nodes) {
      if (auto *voronoi = dynamic_cast<MaterialXWorleyNode *>(lowered)) {
        EXPECT_NE(voronoi->get_mode() & 2, 0) << name;
        ++solid_voronoi;
      }
    }
    EXPECT_GE(solid_voronoi, 1);
    /* An out-of-enum style is still refused. */
    StatisticalResult bad_style = read_and_lower_statistical(
        nodedef,
        output_type,
        {{"style", pxr::SdfValueTypeNames->Int, ControlMode::Constant, pxr::VtValue(2)}});
    EXPECT_FALSE(bad_style.read);
    EXPECT_NE(bad_style.error.find("style 0 (distance) or 1 (solid)"), string::npos)
        << bad_style.error;
  }
}

TEST(materialx_usdshade_reader, unifiednoise_accepts_default_and_constant_controls)
{
  for (const bool is_3d : {false, true}) {
    const char *nodedef = is_3d ? "ND_unifiednoise3d_float" : "ND_unifiednoise2d_float";
    const pxr::SdfValueTypeName vector_type = is_3d ? pxr::SdfValueTypeNames->Vector3f :
                                                      pxr::SdfValueTypeNames->Float2;
    const pxr::VtValue freq = is_3d ? pxr::VtValue(pxr::GfVec3f(2.0f, 3.0f, 4.0f)) :
                                      pxr::VtValue(pxr::GfVec2f(2.0f, 3.0f));
    SCOPED_TRACE(nodedef);
    /* D: every input omitted -> stdlib_defs defaults (Perlin, clamped 0..1). */
    StatisticalResult defaulted = read_and_lower_statistical(
        nodedef, pxr::SdfValueTypeNames->Float, {});
    ASSERT_TRUE(defaulted.read) << defaulted.error;
    ASSERT_TRUE(defaulted.lowered) << defaulted.error;
    const materialx::Node *node = find_ir_node(defaulted.graph, "Procedural");
    EXPECT_EQ(node->int_inputs.at("type"), 0);
    EXPECT_EQ(node->int_inputs.at("octaves"), 3);
    EXPECT_EQ(node->int_inputs.at("clampoutput"), 1);
    EXPECT_EQ(node->inputs.at("outmax"), 1.0f);
    EXPECT_EQ(node->inputs.at("lacunarity"), 2.0f);

    /* K: every control driven by a constant node folds to its value. */
    StatisticalResult constant = read_and_lower_statistical(
        nodedef,
        pxr::SdfValueTypeNames->Float,
        {{"freq", vector_type, ControlMode::Constant, freq},
         {"outmin", pxr::SdfValueTypeNames->Float, ControlMode::Constant, pxr::VtValue(0.25f)},
         {"outmax", pxr::SdfValueTypeNames->Float, ControlMode::Constant, pxr::VtValue(0.75f)},
         {"octaves", pxr::SdfValueTypeNames->Int, ControlMode::Constant, pxr::VtValue(4)},
         {"lacunarity", pxr::SdfValueTypeNames->Float, ControlMode::Constant, pxr::VtValue(1.5f)},
         {"diminish", pxr::SdfValueTypeNames->Float, ControlMode::Constant, pxr::VtValue(0.4f)},
         {"type", pxr::SdfValueTypeNames->Int, ControlMode::Constant, pxr::VtValue(3)},
         {"clampoutput", pxr::SdfValueTypeNames->Bool, ControlMode::Constant, pxr::VtValue(false)}});
    ASSERT_TRUE(constant.read) << constant.error;
    ASSERT_TRUE(constant.lowered) << constant.error;
    node = find_ir_node(constant.graph, "Procedural");
    EXPECT_EQ(node->int_inputs.at("type"), 3);
    EXPECT_EQ(node->int_inputs.at("octaves"), 4);
    EXPECT_EQ(node->int_inputs.at("clampoutput"), 0);
    EXPECT_EQ(node->inputs.at("outmin"), 0.25f);
    EXPECT_EQ(node->inputs.at("lacunarity"), 1.5f);

    /* V: every parameter with a Cycles socket may vary. Fractal (type 3)
     * wires freq/offset/outmin/outmax/lacunarity/diminish. */
    StatisticalResult varying = read_and_lower_statistical(
        nodedef,
        pxr::SdfValueTypeNames->Float,
        {{"freq", vector_type, ControlMode::Varying, pxr::VtValue()},
         {"offset", vector_type, ControlMode::Varying, pxr::VtValue()},
         {"outmin", pxr::SdfValueTypeNames->Float, ControlMode::Varying, pxr::VtValue()},
         {"outmax", pxr::SdfValueTypeNames->Float, ControlMode::Varying, pxr::VtValue()},
         {"lacunarity", pxr::SdfValueTypeNames->Float, ControlMode::Varying, pxr::VtValue()},
         {"diminish", pxr::SdfValueTypeNames->Float, ControlMode::Varying, pxr::VtValue()},
         {"type", pxr::SdfValueTypeNames->Int, ControlMode::Literal, pxr::VtValue(3)}});
    ASSERT_TRUE(varying.read) << varying.error;
    ASSERT_TRUE(varying.lowered) << varying.error;
    node = find_ir_node(varying.graph, "Procedural");
    for (const char *name : {"freq", "offset", "outmin", "outmax", "lacunarity", "diminish"}) {
      EXPECT_TRUE(node->links.contains(name)) << name;
      EXPECT_FALSE(node->inputs.contains(name)) << name;
    }
    EXPECT_FALSE(node->vector2_inputs.contains("freq"));
    EXPECT_FALSE(node->vector3_inputs.contains("offset"));
    EXPECT_NE(varying.lowered_nodes.at("Procedural.frequency")->input("Vector2")->link, nullptr);
    EXPECT_NE(varying.lowered_nodes.at("Procedural.offset")->input("Vector2")->link, nullptr);
    EXPECT_NE(varying.lowered_nodes.at("Procedural")->input("To Min")->link, nullptr);
    EXPECT_NE(varying.lowered_nodes.at("Procedural")->input("To Max")->link, nullptr);
    EXPECT_NE(varying.lowered_nodes.at("Procedural.fractal")->input("Lacunarity")->link, nullptr);
    EXPECT_NE(varying.lowered_nodes.at("Procedural.fractal")->input("Roughness")->link, nullptr);

    /* Worley (type 2): a varying jitter drives Voronoi Randomness. */
    StatisticalResult worley = read_and_lower_statistical(
        nodedef,
        pxr::SdfValueTypeNames->Float,
        {{"jitter", pxr::SdfValueTypeNames->Float, ControlMode::Varying, pxr::VtValue()},
         {"type", pxr::SdfValueTypeNames->Int, ControlMode::Literal, pxr::VtValue(2)}});
    ASSERT_TRUE(worley.read) << worley.error;
    ASSERT_TRUE(worley.lowered) << worley.error;
    EXPECT_NE(worley.lowered_nodes.at("Procedural.worley")->input("Randomness")->link, nullptr);

    /* Outside Worley, jitter has no meaning in the lowering beyond the
     * literal 1.0 the reader already requires; a varying jitter is refused. */
    StatisticalResult perlin_jitter = read_and_lower_statistical(
        nodedef,
        pxr::SdfValueTypeNames->Float,
        {{"jitter", pxr::SdfValueTypeNames->Float, ControlMode::Varying, pxr::VtValue()}});
    EXPECT_FALSE(perlin_jitter.read);
    EXPECT_NE(perlin_jitter.error.find("jitter 1.0 (literal) outside Worley"), string::npos)
        << perlin_jitter.error;

    /* Branch selectors stay compile-time: a varying one is refused, naming it. */
    for (const auto &[name, type] :
         {std::pair{"type", pxr::SdfValueTypeNames->Int},
          std::pair{"octaves", pxr::SdfValueTypeNames->Int},
          std::pair{"style", pxr::SdfValueTypeNames->Int}})
    {
      StatisticalResult selector = read_and_lower_statistical(
          nodedef, pxr::SdfValueTypeNames->Float, {{name, type, ControlMode::Varying, pxr::VtValue()}});
      EXPECT_FALSE(selector.read) << name;
      EXPECT_NE(selector.error.find(string("constant-connected or omitted input '") + name + "'"),
                string::npos)
          << selector.error;
    }
  }
}

/* The Boolean and Integer reader chains dispatch every registered NodeDef;
 * they never carried a procedural-noise branch and failed closed at their
 * trailing unsupported-node tails before registration. The family
 * dispatcher's Boolean/Integer mismatch arms must reproduce exactly those
 * tails. The chains are reachable for these producers only through
 * type-inconsistent USD (an authored Bool/Int output on a noise prim). */
TEST(materialx_usdshade_reader, noise_boolean_and_integer_chain_requests_fail_closed)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const auto noise = [&](const char *name, const pxr::SdfValueTypeName &out_type) {
    pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/NoiseGate").AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_noise2d_float")));
    node.CreateOutput(pxr::TfToken("out"), out_type);
    return node;
  };
  const pxr::UsdShadeShader noise_bool = noise("NoiseBool", pxr::SdfValueTypeNames->Bool);
  const pxr::UsdShadeShader noise_int = noise("NoiseInt", pxr::SdfValueTypeNames->Int);
  pxr::UsdShadeShader consumer = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/NoiseGate/Consumer"));
  pxr::UsdShadeInput flag = consumer.CreateInput(pxr::TfToken("flag"),
                                                 pxr::SdfValueTypeNames->Bool);
  ASSERT_TRUE(flag.ConnectToSource(noise_bool.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeInput count = consumer.CreateInput(pxr::TfToken("count"),
                                                  pxr::SdfValueTypeNames->Int);
  ASSERT_TRUE(count.ConnectToSource(noise_int.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  materialx::Link link;
  std::unordered_set<string> active;
  std::unordered_map<string, string> emitted;
  string error;
  EXPECT_FALSE(
      materialx::core_read_boolean_output(flag, &graph, &link, &active, &emitted, 0, &error));
  EXPECT_EQ(error,
            "MaterialX Boolean node 'ND_noise2d_float' is not a supported native Boolean lowerer "
            "(ND_constant_boolean and integer-to-boolean convert are implemented)");
  EXPECT_TRUE(graph.nodes.empty());
  error.clear();
  active.clear();
  emitted.clear();
  EXPECT_FALSE(
      materialx::core_read_integer_output(count, &graph, &link, &active, &emitted, 0, &error));
  EXPECT_EQ(error,
            "MaterialX Integer node 'ND_noise2d_float' is not a supported native Integer lowerer "
            "(ND_constant_integer, literal integer math, and bool/int converts are implemented)");
  EXPECT_TRUE(graph.nodes.empty());
}
CCL_NAMESPACE_END
