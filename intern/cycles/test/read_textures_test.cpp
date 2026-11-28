/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "testing/testing.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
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
#include <pxr/usd/sdf/assetPath.h>
#include <pxr/usd/sdf/layer.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/sdf/types.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdShade/material.h>
#include <pxr/usd/usdShade/materialBindingAPI.h>
#include <pxr/usd/usdShade/nodeGraph.h>
#include <pxr/usd/usdShade/shader.h>

#include "materialx/graph.h"
#include "materialx/usdshade_reader.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "scene/shader_nodes_materialx.h"
#include "util/color.h"
#include "util/math.h"

CCL_NAMESPACE_BEGIN

/* Shared reader-test scaffolding copied file-locally from
 * materialx_usdshade_reader_test.cpp (the originals stay there for the glTF,
 * latlongimage, surface-interop and regression-fixture tests): the
 * TemporaryImage asset helper and the USDA fixture driver pair (renamed
 * read_and_lower_usda_fixture / material_usda_fixture here). */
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

bool read_and_lower_usda_fixture(const string &usda, ShaderGraph *lowered, string *error)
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

string material_usda_fixture(const string &surface_source, const string &shaders)
{
  return "#usda 1.0\ndef Scope \"Looks\" {\n def Material \"Material\" {\n"
         "  token outputs:mtlx:surface.connect = <" + surface_source + ">\n" + shaders +
         " }\n}\n";
}

}  // namespace

TEST(materialx_usdshade_reader, reads_tiledimage_texture2d_family)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TiledImage"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader surface = shader("OpenPBR");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader uv = shader("UV");
  uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector2")));
  uv.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(0.25f, 0.5f));
  uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);

  struct Case {
    const char *name;
    const char *nodedef;
    const pxr::SdfValueTypeName *type;
    materialx::Type graph_type;
  };
  const Case cases[] = {{"TileFloat", "ND_tiledimage_float", &pxr::SdfValueTypeNames->Float, materialx::Type::Float},
                        {"TileColor3", "ND_tiledimage_color3", &pxr::SdfValueTypeNames->Color3f, materialx::Type::Color3},
                        {"TileColor4", "ND_tiledimage_color4", &pxr::SdfValueTypeNames->Color4f, materialx::Type::Color4},
                        {"TileVector2", "ND_tiledimage_vector2", &pxr::SdfValueTypeNames->Float2, materialx::Type::Vector2},
                        {"TileVector3", "ND_tiledimage_vector3", &pxr::SdfValueTypeNames->Float3, materialx::Type::Vector3},
                        {"TileVector4", "ND_tiledimage_vector4", &pxr::SdfValueTypeNames->Float4, materialx::Type::Vector4}};

  for (const Case &item : cases) {
    pxr::UsdShadeShader tile = shader(item.name);
    tile.CreateIdAttr(pxr::VtValue(pxr::TfToken(item.nodedef)));
    tile.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
        .Set(pxr::SdfAssetPath(image_asset.path()));
    ASSERT_TRUE(tile.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                    .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
    tile.CreateInput(pxr::TfToken("uvtiling"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(2.0f, 3.0f));
    tile.CreateInput(pxr::TfToken("uvoffset"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(0.1f, 0.2f));
    tile.CreateInput(pxr::TfToken("realworldimagesize"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(4.0f, 5.0f));
    tile.CreateInput(pxr::TfToken("realworldtilesize"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(6.0f, 7.0f));
    tile.CreateInput(pxr::TfToken("filtertype"), pxr::SdfValueTypeNames->String).Set("cubic");
    tile.CreateInput(pxr::TfToken("framerange"), pxr::SdfValueTypeNames->String).Set("");
    tile.CreateInput(pxr::TfToken("frameoffset"), pxr::SdfValueTypeNames->Int).Set(0);
    tile.CreateInput(pxr::TfToken("frameendaction"), pxr::SdfValueTypeNames->String).Set("constant");
    pxr::UsdShadeInput fallback = tile.CreateInput(pxr::TfToken("default"), *item.type);
    if (item.graph_type == materialx::Type::Float) {
      fallback.Set(0.25f);
    }
    else if (item.graph_type == materialx::Type::Color3 || item.graph_type == materialx::Type::Vector3) {
      fallback.Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
    }
    else if (item.graph_type == materialx::Type::Vector2) {
      fallback.Set(pxr::GfVec2f(0.1f, 0.2f));
    }
    else {
      fallback.Set(pxr::GfVec4f(0.1f, 0.2f, 0.3f, 0.4f));
    }
    tile.CreateOutput(pxr::TfToken("out"), *item.type);
  }

  pxr::UsdShadeShader convert = shader("TileVector3Color");
  convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector3_color3")));
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(shader("TileVector3").ConnectableAPI(), pxr::TfToken("out")));
  convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  const auto connect_conversion = [&](const char *name, const char *id, const char *tile,
                                      const pxr::SdfValueTypeName &input_type, const char *port) {
    pxr::UsdShadeShader conv = shader(name);
    conv.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    EXPECT_TRUE(conv.CreateInput(pxr::TfToken("in"), input_type)
                    .ConnectToSource(shader(tile).ConnectableAPI(), pxr::TfToken("out")));
    conv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
    EXPECT_TRUE(surface.CreateInput(pxr::TfToken(port), pxr::SdfValueTypeNames->Color3f)
                    .ConnectToSource(conv.ConnectableAPI(), pxr::TfToken("out")));
  };
  connect_conversion("Color4RGB", "ND_convert_color4_color3", "TileColor4",
                     pxr::SdfValueTypeNames->Color4f, "coat_color");
  connect_conversion("Vector4RGB", "ND_convert_vector4_color3", "TileVector4",
                     pxr::SdfValueTypeNames->Float4, "fuzz_color");
  pxr::UsdShadeShader extract = shader("Vector2X");
  extract.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_vector2")));
  ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(shader("TileVector2").ConnectableAPI(), pxr::TfToken("out")));
  extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
  extract.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));

  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(shader("TileFloat").ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(shader("TileColor3").ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  int tiled_count = 0;
  for (const materialx::Node &node : graph.nodes) {
    if (node.nodedef.find("ND_tiledimage_") == 0) {
      ++tiled_count;
      EXPECT_EQ(node.links.at("texcoord").type, materialx::Type::Vector2);
      EXPECT_EQ(node.vector2_inputs.at("uvtiling"), make_float2(2.0f, 3.0f));
      EXPECT_EQ(node.vector2_inputs.at("realworldtilesize"), make_float2(6.0f, 7.0f));
      EXPECT_EQ(node.string_inputs.at("filtertype"), "cubic");
    }
  }
  EXPECT_EQ(tiled_count, 6);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : lowered.nodes) {
    nodes[node->name.string()] = node;
  }
  ASSERT_NE(nodes["TileFloat.tile"], nullptr);
  EXPECT_EQ(static_cast<VectorMathNode *>(nodes["TileFloat.tile"])->get_math_type(),
            NODE_VECTOR_MATH_MULTIPLY);
  ASSERT_NE(nodes["TileFloat.image"], nullptr);
  EXPECT_EQ(static_cast<ImageTextureNode *>(nodes["TileFloat.image"])->get_interpolation(),
            INTERPOLATION_CUBIC);
  ASSERT_NE(nodes["TileColor3.tile_size"], nullptr);
  ASSERT_NE(nodes["TileVector3"], nullptr);
  ASSERT_NE(nodes["TileColor4"], nullptr);
  ASSERT_NE(nodes["TileVector2.image"], nullptr);
  ASSERT_NE(nodes["TileVector4"], nullptr);
}

TEST(materialx_usdshade_reader, tiledimage_float_linked_controls_file_priority_and_empty_default)
{
  const TemporaryImage image_asset;
  for (const string mode : {"nonempty", "nonempty_dot", "empty_literal", "empty_constant", "empty_dot", "empty_dot_no_note", "image_empty_constant", "image_empty_dot"}) {
    SCOPED_TRACE(mode);
    const bool empty_file = mode.find("nonempty") != 0;
    const bool image_consumer = mode.find("image_empty") == 0;
    const auto stage = pxr::UsdStage::CreateInMemory();
    const auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Looks/Test"));
    const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
      auto node = pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
      node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      node.CreateOutput(pxr::TfToken("out"), type);
      return node;
    };
    auto tile = shader("Tile", image_consumer ? "ND_tiledimage_color3" : "ND_tiledimage_float",
                       image_consumer ? pxr::SdfValueTypeNames->Color3f : pxr::SdfValueTypeNames->Float);
    auto file = tile.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset);
    file.Set(pxr::SdfAssetPath(empty_file ? "" : "unused-fallback.ppm"));
    if (mode != "empty_literal") {
      const bool dot = mode.find("dot") != string::npos;
      auto filename = shader("Filename", dot ? "ND_dot_filename" : "ND_constant_filename", pxr::SdfValueTypeNames->Asset);
      filename.CreateInput(pxr::TfToken(dot ? "in" : "value"), pxr::SdfValueTypeNames->Asset)
          .Set(pxr::SdfAssetPath(empty_file ? "" : image_asset.path()));
      if (dot && mode != "empty_dot_no_note") filename.CreateInput(pxr::TfToken("note"), pxr::SdfValueTypeNames->String).Set("note");
      ASSERT_TRUE(file.ConnectToSource(filename.ConnectableAPI(), pxr::TfToken("out")));
    }
    if (image_consumer) tile.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Color3f).Set(pxr::GfVec3f(0.375f));
    else tile.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Float).Set(0.375f);
    const char *ports[] = {"texcoord", "uvtiling", "uvoffset", "realworldimagesize", "realworldtilesize"};
    for (int i = 0; i < 5; i++) {
      auto source = shader((string("UV") + std::to_string(i)).c_str(), "ND_constant_vector2", pxr::SdfValueTypeNames->Float2);
      source.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(float(i + 1), float(i + 2)));
      ASSERT_TRUE(tile.CreateInput(pxr::TfToken(ports[i]), pxr::SdfValueTypeNames->Float2)
                      .ConnectToSource(source.ConnectableAPI(), pxr::TfToken("out")));
    }
    tile.CreateInput(pxr::TfToken("filtertype"), pxr::SdfValueTypeNames->String).Set("linear");
    tile.CreateInput(pxr::TfToken("framerange"), pxr::SdfValueTypeNames->String).Set("");
    tile.CreateInput(pxr::TfToken("frameoffset"), pxr::SdfValueTypeNames->Int).Set(0);
    tile.CreateInput(pxr::TfToken("frameendaction"), pxr::SdfValueTypeNames->String).Set("constant");
    auto surface = shader("Surface", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken(image_consumer ? "base_color" : "base_weight"),
                                  image_consumer ? pxr::SdfValueTypeNames->Color3f : pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(tile.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx")).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
    materialx::Graph graph;
    string error;
    const bool read = materialx::read_usdshade_graph(material, &graph, &error);
    if (mode == "empty_dot_no_note") {
      EXPECT_FALSE(read);
      EXPECT_NE(error.find("exact required signature"), string::npos);
      continue;
    }
    if (image_consumer) {
      EXPECT_FALSE(read);
      EXPECT_NE(error.find("non-empty literal filename"), string::npos);
      continue;
    }
    ASSERT_TRUE(read) << error;
    const materialx::Node *target = nullptr;
    for (const auto &node : graph.nodes) if (node.name == "Tile") target = &node;
    ASSERT_NE(target, nullptr);
    if (empty_file) {
      EXPECT_EQ(target->nodedef, "ND_constant_float");
      EXPECT_FLOAT_EQ(target->inputs.at("value"), 0.375f);
    }
    else {
      EXPECT_EQ(target->asset_inputs.at("file"), image_asset.path());
      for (const char *port : ports) EXPECT_EQ(target->links.at(port).type, materialx::Type::Vector2);
    }
    ASSERT_TRUE(materialx::validate(graph));
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
    if (!empty_file) {
      const auto find = [&](const char *suffix) -> VectorMathNode * {
        for (ShaderNode *node : lowered.nodes)
          if (node->name == string("Tile.") + suffix) return dynamic_cast<VectorMathNode *>(node);
        return nullptr;
      };
      auto *tile_node = find("tile"), *offset = find("offset"), *image_size = find("image_size"), *tile_size = find("tile_size");
      ASSERT_NE(tile_node, nullptr); ASSERT_NE(offset, nullptr); ASSERT_NE(image_size, nullptr); ASSERT_NE(tile_size, nullptr);
      EXPECT_EQ(tile_node->get_math_type(), NODE_VECTOR_MATH_MULTIPLY);
      EXPECT_EQ(offset->get_math_type(), NODE_VECTOR_MATH_SUBTRACT);
      EXPECT_EQ(image_size->get_math_type(), NODE_VECTOR_MATH_DIVIDE);
      EXPECT_EQ(tile_size->get_math_type(), NODE_VECTOR_MATH_MULTIPLY);
      EXPECT_NE(tile_node->input("Vector1")->link, nullptr);
      EXPECT_EQ(offset->input("Vector1")->link, tile_node->output("Vector"));
      EXPECT_EQ(image_size->input("Vector1")->link, offset->output("Vector"));
      EXPECT_EQ(tile_size->input("Vector1")->link, image_size->output("Vector"));
      for (auto *node : {tile_node, offset, image_size, tile_size}) EXPECT_NE(node->input("Vector2")->link, nullptr);
    }
  }
}

TEST(materialx_usdshade_reader, reads_image_color3_canonical_sampling_controls)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ImageColor3"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader uv = shader("UV");
  uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector2")));
  uv.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.5f));
  uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);

  pxr::UsdShadeShader image = shader("Image");
  image.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_image_color3")));
  image.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
      .Set(pxr::SdfAssetPath(image_asset.path()));
  image.CreateInput(pxr::TfToken("layer"), pxr::SdfValueTypeNames->String).Set("");
  image.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.0f, 0.0f, 0.0f));
  ASSERT_TRUE(image.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  image.CreateInput(pxr::TfToken("uaddressmode"), pxr::SdfValueTypeNames->String).Set("periodic");
  image.CreateInput(pxr::TfToken("vaddressmode"), pxr::SdfValueTypeNames->String).Set("periodic");
  image.CreateInput(pxr::TfToken("filtertype"), pxr::SdfValueTypeNames->String).Set("closest");
  image.CreateInput(pxr::TfToken("framerange"), pxr::SdfValueTypeNames->String).Set("");
  image.CreateInput(pxr::TfToken("frameoffset"), pxr::SdfValueTypeNames->Int).Set(0);
  image.CreateInput(pxr::TfToken("frameendaction"), pxr::SdfValueTypeNames->String)
      .Set("constant");
  image.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  pxr::UsdShadeShader surface = shader("OpenPBR");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(image.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto image_node = std::find_if(
      graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
        return node.name == "Image";
      });
  ASSERT_NE(image_node, graph.nodes.end());
  EXPECT_EQ(image_node->asset_inputs.at("file"), image_asset.path());
  EXPECT_EQ(image_node->links.at("texcoord").type, materialx::Type::Vector2);
  EXPECT_EQ(image_node->color3_inputs.at("default"), zero_float3());
  EXPECT_EQ(image_node->string_inputs.at("filtertype"), "closest");
  EXPECT_EQ(image_node->string_inputs.at("addressmode"), "periodic");
  EXPECT_EQ(image_node->string_inputs.at("colorspace"), "");

  ASSERT_TRUE(image.GetInput(pxr::TfToken("uaddressmode")).Set("clamp"));
  ASSERT_TRUE(image.GetInput(pxr::TfToken("vaddressmode")).Set("clamp"));
  materialx::Graph clamp_graph;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &clamp_graph, &error)) << error;
  const auto clamp_image = std::find_if(
      clamp_graph.nodes.begin(), clamp_graph.nodes.end(), [](const materialx::Node &node) {
        return node.name == "Image";
      });
  ASSERT_NE(clamp_image, clamp_graph.nodes.end());
  EXPECT_EQ(clamp_image->string_inputs.at("addressmode"), "clamp");
}

TEST(materialx_usdshade_reader, image_color3_implicit_uv0_and_literal_coordinates)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ImageColor3"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader uv = shader("UV");
  uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector2")));
  uv.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.5f));
  uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);

  pxr::UsdShadeShader image = shader("Image");
  image.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_image_color3")));
  image.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
      .Set(pxr::SdfAssetPath(image_asset.path()));
  image.CreateInput(pxr::TfToken("layer"), pxr::SdfValueTypeNames->String).Set("");
  image.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.0f, 0.0f, 0.0f));
  ASSERT_TRUE(image.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  image.CreateInput(pxr::TfToken("uaddressmode"), pxr::SdfValueTypeNames->String).Set("periodic");
  image.CreateInput(pxr::TfToken("vaddressmode"), pxr::SdfValueTypeNames->String).Set("periodic");
  image.CreateInput(pxr::TfToken("filtertype"), pxr::SdfValueTypeNames->String).Set("closest");
  image.CreateInput(pxr::TfToken("framerange"), pxr::SdfValueTypeNames->String).Set("");
  image.CreateInput(pxr::TfToken("frameoffset"), pxr::SdfValueTypeNames->Int).Set(0);
  image.CreateInput(pxr::TfToken("frameendaction"), pxr::SdfValueTypeNames->String)
      .Set("constant");
  image.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  pxr::UsdShadeShader surface = shader("OpenPBR");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(image.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  auto texcoord_input = image.GetInput(pxr::TfToken("texcoord"));
  texcoord_input.ClearSources();
  texcoord_input.GetAttr().Clear();
  for (int variant = 0; variant < 3; ++variant) {
    if (variant == 1) {
      image.GetPrim().RemoveProperty(pxr::TfToken("inputs:texcoord"));
    }
    else if (variant == 2) {
      texcoord_input = image.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2);
      texcoord_input.Set(pxr::GfVec2f(0.25f, 0.75f));
    }
    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
    const auto image_node = std::find_if(
        graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
          return node.name == "Image";
        });
    ASSERT_NE(image_node, graph.nodes.end());
    const string uv_name = image_node->links.at("texcoord").source_node;
    const auto uv_node = std::find_if(
        graph.nodes.begin(), graph.nodes.end(), [&](const materialx::Node &node) {
          return node.name == uv_name;
        });
    ASSERT_NE(uv_node, graph.nodes.end());
    if (variant < 2) {
      EXPECT_EQ(uv_node->nodedef, "ND_geompropvalue_vector2");
      EXPECT_EQ(uv_node->string_inputs.at("geomprop"), "");
    }
    else {
      EXPECT_EQ(uv_node->nodedef, "ND_constant_vector2");
      EXPECT_EQ(uv_node->vector2_inputs.at("value"), make_float2(0.25f, 0.75f));
    }
    ShaderGraph lowered;
    EXPECT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
  }
  texcoord_input.Set(pxr::GfVec2f(std::numeric_limits<float>::infinity(), 0.0f));
  materialx::Graph rejected;
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &rejected, &error));
}

TEST(materialx_usdshade_reader, reads_image_color3_unvalued_descriptor_defaults)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/ImageColor3Defaults"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader uv = shader("UV");
  uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector2")));
  uv.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.5f));
  uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);

  pxr::UsdShadeShader image = shader("Image");
  image.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_image_color3")));
  image.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
      .Set(pxr::SdfAssetPath(image_asset.path()));
  image.CreateInput(pxr::TfToken("layer"), pxr::SdfValueTypeNames->String);
  image.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(image.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  image.CreateInput(pxr::TfToken("uaddressmode"), pxr::SdfValueTypeNames->String);
  image.CreateInput(pxr::TfToken("vaddressmode"), pxr::SdfValueTypeNames->String);
  image.CreateInput(pxr::TfToken("filtertype"), pxr::SdfValueTypeNames->String);
  image.CreateInput(pxr::TfToken("framerange"), pxr::SdfValueTypeNames->String);
  image.CreateInput(pxr::TfToken("frameoffset"), pxr::SdfValueTypeNames->Int);
  image.CreateInput(pxr::TfToken("frameendaction"), pxr::SdfValueTypeNames->String);
  image.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  image.GetInput(pxr::TfToken("file")).GetAttr().SetColorSpace(pxr::TfToken("srgb_texture"));

  pxr::UsdShadeShader surface = shader("OpenPBR");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(image.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto image_node = std::find_if(
      graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
        return node.name == "Image";
      });
  ASSERT_NE(image_node, graph.nodes.end());
  EXPECT_EQ(image_node->color3_inputs.at("default"), zero_float3());
  EXPECT_EQ(image_node->string_inputs.at("filtertype"), "linear");
  EXPECT_EQ(image_node->string_inputs.at("addressmode"), "periodic");
  EXPECT_EQ(image_node->string_inputs.at("colorspace"), "srgb_texture");
  for (const char *color_space : {"raw", "lin_rec709"}) {
    image.GetInput(pxr::TfToken("file")).GetAttr().SetColorSpace(pxr::TfToken(color_space));
    materialx::Graph next_graph;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &next_graph, &error)) << error;
    const auto found = std::find_if(
        next_graph.nodes.begin(), next_graph.nodes.end(), [](const materialx::Node &node) {
          return node.name == "Image";
        });
    ASSERT_NE(found, next_graph.nodes.end());
    EXPECT_EQ(found->string_inputs.at("colorspace"), color_space);
  }
  image.GetInput(pxr::TfToken("file")).GetAttr().SetColorSpace(pxr::TfToken("unsupported_space"));
  materialx::Graph rejected_graph;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &rejected_graph, &error));
  EXPECT_NE(error.find("unsupported authored colorspace"), string::npos) << error;
  image.GetInput(pxr::TfToken("file")).GetAttr().SetColorSpace(pxr::TfToken("raw"));
  image.GetOutput(pxr::TfToken("out")).GetAttr().SetColorSpace(pxr::TfToken("srgb_texture"));
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &rejected_graph, &error));
  EXPECT_NE(error.find("output colorspace transforms"), string::npos) << error;
}

TEST(materialx_usdshade_reader, rejects_unsupported_image_color3_controls)
{
  const TemporaryImage image_asset;
  const auto expect_rejected = [&](const char *edit_input,
                                   const pxr::VtValue &value,
                                   const char *expected_error) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/ImageColor3Reject"));
    const auto shader = [&](const char *name) {
      return pxr::UsdShadeShader::Define(stage,
                                         material.GetPath().AppendChild(pxr::TfToken(name)));
    };

    pxr::UsdShadeShader uv = shader("UV");
    uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector2")));
    uv.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.25f, 0.5f));
    uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);

    pxr::UsdShadeShader image = shader("Image");
    image.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_image_color3")));
    image.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
        .Set(pxr::SdfAssetPath(image_asset.path()));
    image.CreateInput(pxr::TfToken("layer"), pxr::SdfValueTypeNames->String).Set("");
    image.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Color3f)
        .Set(pxr::GfVec3f(0.0f, 0.0f, 0.0f));
    ASSERT_TRUE(image.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                    .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
    image.CreateInput(pxr::TfToken("uaddressmode"), pxr::SdfValueTypeNames->String)
        .Set("periodic");
    image.CreateInput(pxr::TfToken("vaddressmode"), pxr::SdfValueTypeNames->String)
        .Set("periodic");
    image.CreateInput(pxr::TfToken("filtertype"), pxr::SdfValueTypeNames->String).Set("linear");
    image.CreateInput(pxr::TfToken("framerange"), pxr::SdfValueTypeNames->String).Set("");
    image.CreateInput(pxr::TfToken("frameoffset"), pxr::SdfValueTypeNames->Int).Set(0);
    image.CreateInput(pxr::TfToken("frameendaction"), pxr::SdfValueTypeNames->String)
        .Set("constant");
    image.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
    ASSERT_TRUE(image.GetInput(pxr::TfToken(edit_input)).Set(value));

    pxr::UsdShadeShader surface = shader("OpenPBR");
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                    .ConnectToSource(image.ConnectableAPI(), pxr::TfToken("out")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                      pxr::TfToken("out")));

    materialx::Graph graph;
    string error;
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
    EXPECT_NE(error.find(expected_error), string::npos) << error;
  };

  expect_rejected("filtertype", pxr::VtValue(string("cubic")), "closest' or 'linear");
  expect_rejected("uaddressmode", pxr::VtValue(string("clamp")), "matching u/v address modes");
  expect_rejected("vaddressmode", pxr::VtValue(string("mirror")), "matching u/v address modes");
  expect_rejected("layer", pxr::VtValue(string("beauty")), "unsupported layer");
  expect_rejected("frameoffset", pxr::VtValue(1), "frameoffset 0");
  expect_rejected("default", pxr::VtValue(pxr::GfVec3f(0.1f, 0.0f, 0.0f)), "zero default");
}

TEST(materialx_usdshade_reader, elides_dot_filename_for_image_and_tiledimage_assets)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/DotFilenameAssets"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader surface = shader("OpenPBR");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader uv = shader("UV");
  uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector2")));
  uv.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(0.25f, 0.5f));
  uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);

  pxr::UsdShadeShader filename = shader("DotFilename");
  filename.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_dot_filename")));
  filename.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Asset)
      .Set(pxr::SdfAssetPath(image_asset.path()));
  filename.CreateInput(pxr::TfToken("note"), pxr::SdfValueTypeNames->String).Set("asset label");
  filename.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Asset);

  pxr::UsdShadeShader image = shader("ImageFloat");
  image.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_image_float")));
  ASSERT_TRUE(image.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
                  .ConnectToSource(filename.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(image.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  image.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);

  pxr::UsdShadeShader tiled = shader("TiledColor3");
  tiled.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_tiledimage_color3")));
  ASSERT_TRUE(tiled.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
                  .ConnectToSource(filename.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(tiled.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  tiled.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Color3f).Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
  tiled.CreateInput(pxr::TfToken("uvtiling"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(1.0f, 1.0f));
  tiled.CreateInput(pxr::TfToken("uvoffset"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(0.0f, 0.0f));
  tiled.CreateInput(pxr::TfToken("realworldimagesize"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(1.0f, 1.0f));
  tiled.CreateInput(pxr::TfToken("realworldtilesize"), pxr::SdfValueTypeNames->Float2).Set(pxr::GfVec2f(1.0f, 1.0f));
  tiled.CreateInput(pxr::TfToken("filtertype"), pxr::SdfValueTypeNames->String).Set("linear");
  tiled.CreateInput(pxr::TfToken("framerange"), pxr::SdfValueTypeNames->String).Set("");
  tiled.CreateInput(pxr::TfToken("frameoffset"), pxr::SdfValueTypeNames->Int).Set(0);
  tiled.CreateInput(pxr::TfToken("frameendaction"), pxr::SdfValueTypeNames->String).Set("constant");
  tiled.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(image.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(tiled.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto find_node = [&](const char *name) -> const materialx::Node * {
    const auto it = std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const materialx::Node &node) {
      return node.name == name;
    });
    return it == graph.nodes.end() ? nullptr : &*it;
  };
  ASSERT_NE(find_node("ImageFloat"), nullptr);
  EXPECT_EQ(find_node("ImageFloat")->asset_inputs.at("file"), image_asset.path());
  ASSERT_NE(find_node("TiledColor3"), nullptr);
  EXPECT_EQ(find_node("TiledColor3")->asset_inputs.at("file"), image_asset.path());

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, rejects_missing_image_asset_without_mutating_graph)
{
  const string missing_path =
      (std::filesystem::temp_directory_path() / "cycles_materialx_reader_missing.ppm").string();
  std::error_code file_error;
  std::filesystem::remove(missing_path, file_error);

  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  pxr::UsdShadeShader image = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/BaseColorImage"));
  pxr::UsdShadeShader uv = pxr::UsdShadeShader::Define(stage,
                                                       pxr::SdfPath("/Looks/TestMaterial/UV"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  image.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_image_color3")));
  image.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
      .Set(pxr::SdfAssetPath(missing_path));
  image.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_vector2")));
  uv.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set("st");
  uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  ASSERT_TRUE(image.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(image.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  graph.nodes.push_back({"sentinel", "unsupported"});
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_FALSE(error.empty());
  ASSERT_EQ(graph.nodes.size(), 1);
  EXPECT_EQ(graph.nodes[0].name, "sentinel");
}

TEST(materialx_usdshade_reader, rejects_hextiledimage_without_mutating_graph)
{
  const auto expect_rejected = [](const char *nodedef,
                                  const pxr::SdfValueTypeName &output_type,
                                  const bool color4) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/HexTiledImage"));
    pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/HexTiledImage/OpenPBR"));
    pxr::UsdShadeShader image = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/HexTiledImage/Image"));
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    image.CreateIdAttr(pxr::VtValue(pxr::TfToken(nodedef)));
    image.CreateOutput(pxr::TfToken("out"), output_type);

    if (color4) {
      pxr::UsdShadeShader convert = pxr::UsdShadeShader::Define(
          stage, pxr::SdfPath("/Looks/HexTiledImage/Color4ToColor3"));
      convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_color4_color3")));
      convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
      ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                      .ConnectToSource(image.ConnectableAPI(), pxr::TfToken("out")));
      ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                      .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
    }
    else {
      ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                      .ConnectToSource(image.ConnectableAPI(), pxr::TfToken("out")));
    }
    const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph graph;
    graph.nodes.push_back({"sentinel", "unsupported"});
    string error;
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error)) << nodedef;
    /* Hex tiling lowers natively; this fixture has no file asset. */
    EXPECT_FALSE(error.empty()) << nodedef;
    ASSERT_EQ(graph.nodes.size(), 1) << nodedef;
    EXPECT_EQ(graph.nodes[0].name, "sentinel") << nodedef;
  };

  expect_rejected("ND_hextiledimage_color3", pxr::SdfValueTypeNames->Color3f, false);
  expect_rejected("ND_hextiledimage_color4", pxr::SdfValueTypeNames->Color4f, true);
}

namespace {
void check_vector_image_public_surface(const char *nodedef, const int fault = 0)
{
  const string image_id = nodedef;
  const bool vector2 = image_id == "ND_image_vector2" || image_id == "ND_tiledimage_vector2";
  const bool vector3 = image_id == "ND_image_vector3" || image_id == "ND_tiledimage_vector3";
  const bool tiled = image_id == "ND_tiledimage_vector2" ||
                     image_id == "ND_tiledimage_vector3" || image_id == "ND_tiledimage_vector4";
  for (const bool connected : {false, true}) {
    for (const bool authored_controls : {true, false}) {
      SCOPED_TRACE(nodedef);
      SCOPED_TRACE(connected ? "connected UV" : "literal UV");
      SCOPED_TRACE(authored_controls ? "closest/clamp" : "default sampler");
      const TemporaryImage image_asset;
      const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
      ASSERT_TRUE(stage);
      const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
          stage, pxr::SdfPath("/Looks/VectorImage"));
      const auto shader = [&](const char *name, const char *id) {
        pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
            stage, material.GetPath().AppendChild(pxr::TfToken(name)));
        result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
        return result;
      };
      const auto value_type = vector2 ? pxr::SdfValueTypeNames->Float2 :
                              vector3 ? pxr::SdfValueTypeNames->Vector3f :
                                        pxr::SdfValueTypeNames->Float4;
      pxr::UsdShadeShader image = shader("Image", nodedef);
      ASSERT_TRUE(image.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
                      .Set(pxr::SdfAssetPath(image_asset.path())));
      image.GetInput(pxr::TfToken("file")).GetAttr().SetColorSpace(pxr::TfToken("raw"));
      if (vector2) {
        ASSERT_TRUE(image.CreateInput(pxr::TfToken("default"), value_type).Set(pxr::GfVec2f(0)));
      }
      else if (vector3) {
        ASSERT_TRUE(image.CreateInput(pxr::TfToken("default"), value_type).Set(pxr::GfVec3f(0)));
      }
      else {
        ASSERT_TRUE(image.CreateInput(pxr::TfToken("default"), value_type).Set(pxr::GfVec4f(0)));
      }
      pxr::UsdShadeInput texcoord = image.CreateInput(pxr::TfToken("texcoord"),
                                                      pxr::SdfValueTypeNames->Float2);
      if (connected) {
        pxr::UsdShadeShader uv = shader("UV", "ND_constant_vector2");
        ASSERT_TRUE(uv.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
                        .Set(pxr::GfVec2f(0.28125f, 0.71875f)));
        uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
        ASSERT_TRUE(texcoord.ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
      }
      else {
        ASSERT_TRUE(texcoord.Set(pxr::GfVec2f(0.28125f, 0.71875f)));
      }
      if (authored_controls) {
        ASSERT_TRUE(image.CreateInput(pxr::TfToken("filtertype"), pxr::SdfValueTypeNames->String)
                        .Set("closest"));
        if (!tiled) {
          for (const char *name : {"uaddressmode", "vaddressmode"}) {
            ASSERT_TRUE(image.CreateInput(pxr::TfToken(name), pxr::SdfValueTypeNames->String)
                            .Set("clamp"));
          }
        }
      }
      if (tiled) {
        for (const char *name : {"uvtiling", "realworldimagesize", "realworldtilesize"}) {
          ASSERT_TRUE(image.CreateInput(pxr::TfToken(name), pxr::SdfValueTypeNames->Float2)
                          .Set(pxr::GfVec2f(1)));
        }
        ASSERT_TRUE(image.CreateInput(pxr::TfToken("uvoffset"), pxr::SdfValueTypeNames->Float2)
                        .Set(pxr::GfVec2f(0)));
        /* The existing tiled parser requires the default uniform declarations. */
        if (!authored_controls) {
          ASSERT_TRUE(image.CreateInput(pxr::TfToken("filtertype"), pxr::SdfValueTypeNames->String)
                          .Set("linear"));
        }
        ASSERT_TRUE(
            image.CreateInput(pxr::TfToken("framerange"), pxr::SdfValueTypeNames->String).Set(""));
        ASSERT_TRUE(
            image.CreateInput(pxr::TfToken("frameoffset"), pxr::SdfValueTypeNames->Int).Set(0));
        ASSERT_TRUE(
            image.CreateInput(pxr::TfToken("frameendaction"), pxr::SdfValueTypeNames->String)
                .Set("constant"));
      }
      image.CreateOutput(pxr::TfToken("out"), value_type);
      pxr::UsdShadeShader surface = shader("Surface",
                                           vector2 ? "ND_convert_vector2_surfaceshader" :
                                           vector3 ? "ND_convert_vector3_surfaceshader" :
                                                     "ND_convert_vector4_surfaceshader");
      ASSERT_TRUE(surface.CreateInput(pxr::TfToken("in"), value_type)
                      .ConnectToSource(image.ConnectableAPI(), pxr::TfToken("out")));
      surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
      ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                      .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
      if (fault == 1) {
        texcoord.DisconnectSource();
        ASSERT_TRUE(texcoord.Set(pxr::GfVec2f(std::numeric_limits<float>::quiet_NaN(), 0.5f)));
      }
      else if (fault == 2) {
        ASSERT_TRUE(image.GetPrim().RemoveProperty(pxr::TfToken("inputs:texcoord")));
        ASSERT_TRUE(image.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float3)
                        .Set(pxr::GfVec3f(0.28125f, 0.71875f, 0.0f)));
      }
      else if (fault == 3) {
        ASSERT_TRUE(image.CreateInput(pxr::TfToken("filtertype"), pxr::SdfValueTypeNames->String)
                        .Set("cubic"));
      }
      else if (fault == 4) {
        ASSERT_TRUE(image.CreateInput(pxr::TfToken("uaddressmode"), pxr::SdfValueTypeNames->String)
                        .Set("clamp"));
        ASSERT_TRUE(image.CreateInput(pxr::TfToken("vaddressmode"), pxr::SdfValueTypeNames->String)
                        .Set("periodic"));
      }
      else if (fault == 5) {
        image.GetInput(pxr::TfToken("file")).GetAttr().SetColorSpace(pxr::TfToken("srgb_texture"));
      }
      else if (fault == 6) {
        pxr::UsdShadeShader cycle = shader("Cycle", "ND_dot_vector2");
        cycle.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
        ASSERT_TRUE(cycle.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                        .ConnectToSource(cycle.ConnectableAPI(), pxr::TfToken("out")));
        ASSERT_TRUE(texcoord.ConnectToSource(cycle.ConnectableAPI(), pxr::TfToken("out")));
      }
      string before;
      ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&before));
      materialx::Graph parsed;
      string error;
      if (fault != 0) {
        SCOPED_TRACE(fault);
        EXPECT_FALSE(materialx::read_usdshade_graph(material, &parsed, &error)) << error;
        EXPECT_TRUE(parsed.nodes.empty());
        EXPECT_FALSE(error.empty());
        string after;
        ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&after));
        EXPECT_EQ(before, after);
        continue;
      }
      ASSERT_TRUE(materialx::read_usdshade_graph(material, &parsed, &error)) << error;
      const auto read_image = std::find_if(
          parsed.nodes.begin(), parsed.nodes.end(), [&](const materialx::Node &node) {
            return node.name == "Image";
          });
      ASSERT_NE(read_image, parsed.nodes.end());
      EXPECT_EQ(read_image->nodedef, nodedef);
      EXPECT_EQ(read_image->outputs.at("out"),
                vector2 ? materialx::Type::Vector2 :
                vector3 ? materialx::Type::Vector3 : materialx::Type::Vector4);
      const auto coordinate = std::find_if(
          parsed.nodes.begin(), parsed.nodes.end(), [&](const materialx::Node &node) {
            return node.name == read_image->links.at("texcoord").source_node;
          });
      ASSERT_NE(coordinate, parsed.nodes.end());
      EXPECT_EQ(coordinate->nodedef, "ND_constant_vector2");
      EXPECT_EQ(coordinate->vector2_inputs.at("value"), make_float2(0.28125f, 0.71875f));
      ShaderGraph lowered;
      ASSERT_TRUE(materialx::lower(parsed, &lowered, &error)) << error;
      ImageTextureNode *native_image = nullptr;
      CombineXYZNode *native_uv = nullptr;
      for (ShaderNode *node : lowered.nodes) {
        if (auto *candidate = dynamic_cast<ImageTextureNode *>(node)) {
          ASSERT_EQ(native_image, nullptr);
          native_image = candidate;
        }
        if (node->name == coordinate->name) {
          native_uv = dynamic_cast<CombineXYZNode *>(node);
        }
      }
      ASSERT_NE(native_image, nullptr);
      EXPECT_EQ(native_image->get_filename(), ustring(image_asset.path()));
      EXPECT_EQ(native_image->get_colorspace(), u_colorspace_data);
      EXPECT_EQ(native_image->get_interpolation(),
                authored_controls ? INTERPOLATION_CLOSEST : INTERPOLATION_LINEAR);
      EXPECT_EQ(native_image->get_extension(),
                !tiled && authored_controls ? EXTENSION_EXTEND : EXTENSION_REPEAT);
      ASSERT_NE(native_image->input("Vector")->link, nullptr);
      ASSERT_NE(native_uv, nullptr);
      EXPECT_FLOAT_EQ(native_uv->get_x(), 0.28125f);
      EXPECT_FLOAT_EQ(native_uv->get_y(), 0.71875f);
      EXPECT_FLOAT_EQ(native_uv->get_z(), 0.0f);
      if (!vector2 && !vector3) {
        const auto w = std::find_if(lowered.nodes.begin(),
                                    lowered.nodes.end(),
                                    [](const auto &node) { return node->name == "Image.W"; });
        ASSERT_NE(w, lowered.nodes.end());
        EXPECT_EQ((*w)->input("Value1")->link, native_image->output("Alpha"));
      }
      string after;
      ASSERT_TRUE(stage->GetRootLayer()->ExportToString(&after));
      EXPECT_EQ(before, after);
    }
  }
}
}  // namespace

TEST(materialx_usdshade_reader, reads_public_image_vector3_surface_with_literal_texcoord)
{
  check_vector_image_public_surface("ND_image_vector3");
}

TEST(materialx_usdshade_reader, reads_public_image_vector4_surface_with_literal_texcoord)
{
  check_vector_image_public_surface("ND_image_vector4");
}

TEST(materialx_usdshade_reader, reads_public_tiledimage_vector4_surface_with_literal_texcoord)
{
  check_vector_image_public_surface("ND_tiledimage_vector4");
}

TEST(materialx_usdshade_reader, reads_public_image_vector2_surface_with_literal_texcoord)
{
  check_vector_image_public_surface("ND_image_vector2");
}

TEST(materialx_usdshade_reader, reads_public_tiledimage_vector2_surface_with_literal_texcoord)
{
  check_vector_image_public_surface("ND_tiledimage_vector2");
}

TEST(materialx_usdshade_reader, reads_public_tiledimage_vector3_surface_with_literal_texcoord)
{
  check_vector_image_public_surface("ND_tiledimage_vector3");
}

TEST(materialx_usdshade_reader, rejects_public_image_vector_invalid_uv_and_sampler_controls)
{
  for (const char *nodedef : {"ND_image_vector3", "ND_image_vector4"}) {
    for (const int fault : {1, 2, 3, 4, 5, 6}) {
      check_vector_image_public_surface(nodedef, fault);
    }
  }
}

TEST(materialx_usdshade_reader, reads_manifest_bound_image_vector4_preserving_alpha)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/FixtureBoundVector4"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/FixtureBoundVector4/OpenPBR"));
  pxr::UsdShadeShader image = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/FixtureBoundVector4/Vector4Image"));
  pxr::UsdShadeShader uv = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/FixtureBoundVector4/UV"));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_vector2")));
  uv.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set("st");
  uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  image.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_image_vector4")));
  image.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
      .Set(pxr::SdfAssetPath(image_asset.path()));
  image.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Float4)
      .Set(pxr::GfVec4f(0.1f, 0.2f, 0.3f, 0.4f));
  ASSERT_TRUE(image.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  image.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float4);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("geometry_opacity"), pxr::SdfValueTypeNames->Float4)
                  .ConnectToSource(image.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  const vector<materialx::SelectedOutput> selected = {
      {"/Looks/FixtureBoundVector4/Vector4Image", "ND_image_vector4", "out", materialx::Type::Vector4},
  };
  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  ASSERT_TRUE(
      materialx::resolve_manifest_outputs(material, "mtlx", selected, &graph, &results, &error))
      << error;
  ASSERT_EQ(results.size(), 1);
  EXPECT_EQ(results[0].type, materialx::Type::Vector4);

  const materialx::Node *read_image = nullptr;
  for (const materialx::Node &node : graph.nodes) {
    read_image = node.nodedef == "ND_image_vector4" ? &node : read_image;
  }
  ASSERT_NE(read_image, nullptr);
  EXPECT_EQ(read_image->asset_inputs.at("file"), image_asset.path());
  EXPECT_FLOAT_EQ(read_image->vector4_inputs.at("default").w, 0.4f);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  std::unordered_map<string, ShaderNode *> lowered_nodes;
  for (ShaderNode *node : lowered.nodes) {
    lowered_nodes[string(node->name.c_str())] = node;
  }
  ASSERT_NE(dynamic_cast<ImageTextureNode *>(lowered_nodes["Vector4Image"]), nullptr);
  ASSERT_NE(lowered_nodes["Vector4Image.W"], nullptr);
  EXPECT_EQ(lowered_nodes["Vector4Image.W"]->input("Value1")->link,
            lowered_nodes["Vector4Image"]->output("Alpha"));
}

TEST(materialx_usdshade_reader, reads_flat_default_hextilednormalmap_as_normalized_normal)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/HexTiledFlat"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/HexTiledFlat/OpenPBR"));
  pxr::UsdShadeShader normalmap = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/HexTiledFlat/HexTiledNormalMap"));
  pxr::UsdShadeShader convert = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/HexTiledFlat/Convert"));

  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(material.CreateSurfaceOutput()
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  normalmap.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_hextilednormalmap_vector3")));
  normalmap.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
      .Set(pxr::SdfAssetPath(""));
  normalmap.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.5f, 0.5f, 1.0f));
  normalmap.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.25f, 0.75f));
  normalmap.CreateInput(pxr::TfToken("tiling"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(1.0f, 1.0f));
  normalmap.CreateInput(pxr::TfToken("rotation"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  normalmap.CreateInput(pxr::TfToken("rotationrange"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.0f, 360.0f));
  normalmap.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  normalmap.CreateInput(pxr::TfToken("scalerange"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.5f, 2.0f));
  normalmap.CreateInput(pxr::TfToken("offset"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  normalmap.CreateInput(pxr::TfToken("offsetrange"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.0f, 1.0f));
  normalmap.CreateInput(pxr::TfToken("falloff"), pxr::SdfValueTypeNames->Float).Set(0.5f);
  normalmap.CreateInput(pxr::TfToken("strength"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  normalmap.CreateInput(pxr::TfToken("flip_g"), pxr::SdfValueTypeNames->Bool).Set(false);
  normalmap.CreateInput(pxr::TfToken("normal"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.0f, 0.0f, 2.0f));
  normalmap.CreateInput(pxr::TfToken("tangent"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(1.0f, 0.0f, 0.0f));
  normalmap.CreateInput(pxr::TfToken("bitangent"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.0f, 1.0f, 0.0f));
  normalmap.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);

  convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector3_color3")));
  ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(normalmap.ConnectableAPI(), pxr::TfToken("out")));
  convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;

  VectorMathNode *normal = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    normal = node->name == "HexTiledNormalMap" ? dynamic_cast<VectorMathNode *>(node) : normal;
    principled = node->name == "OpenPBR" ? dynamic_cast<PrincipledBsdfNode *>(node) : principled;
  }
  ASSERT_NE(normal, nullptr);
  ASSERT_NE(principled, nullptr);
  EXPECT_EQ(normal->get_math_type(), NODE_VECTOR_MATH_NORMALIZE);
  EXPECT_EQ(normal->get_vector1(), make_float3(0.0f, 0.0f, 2.0f));
  EXPECT_EQ(principled->input("Base Color")->link->parent->name, ustring("Convert"));
}

/* An omitted (SDK empty) image filename was refused as "file asset is
 * unavailable" / "requires a valid vector2 output, file and controls" instead
 * of returning the node's default value (MaterialX defines the empty-file
 * image result as the default), and ND_image_float with a literal texcoord
 * was refused with "has no connected source: image.inputs:texcoord". */
TEST(materialx_usdshade_reader, lineage_image_empty_filename_default_and_literal_texcoord)
{
  struct Case {
    const char *id;
    const char *type;
    const char *convert;
    const char *default_value;
  };
  for (const Case &c : {Case{"ND_image_float", "float", "ND_convert_float_surfaceshader", "0.25"},
                        Case{"ND_image_color3", "color3f", "ND_convert_color3_surfaceshader", "(0.25, 0.5, 0.75)"},
                        Case{"ND_image_vector2", "float2", "ND_convert_vector2_surfaceshader", "(0.25, 0.5)"}})
  {
    const string usda = material_usda_fixture(
        "/Looks/Material/convert.outputs:out",
        "  def Shader \"image\" {\n"
        "   uniform token info:id = \"" + string(c.id) + "\"\n"
        "   " + c.type + " inputs:default = " + c.default_value + "\n"
        "   uniform asset inputs:file\n"
        "   float2 inputs:texcoord\n"
        "   " + c.type + " outputs:out\n"
        "  }\n"
        "  def Shader \"convert\" {\n"
        "   uniform token info:id = \"" + c.convert + "\"\n"
        "   " + c.type + " inputs:in.connect = </Looks/Material/image.outputs:out>\n"
        "   token outputs:out\n"
        "  }\n");
    ShaderGraph lowered;
    string error;
    ASSERT_TRUE(read_and_lower_usda_fixture(usda, &lowered, &error)) << c.id << ": " << error;
    for (ShaderNode *node : lowered.nodes) {
      EXPECT_EQ(dynamic_cast<ImageTextureNode *>(node), nullptr) << c.id;
    }
  }

  const std::filesystem::path asset = std::filesystem::temp_directory_path() /
                                      "materialx_image_float_sdk_default_20261113.png";
  {
    std::ofstream bytes(asset, std::ios::binary);
    bytes << "image-fixture";
  }
  const string usda = material_usda_fixture(
      "/Looks/Material/convert.outputs:out",
      "  def Shader \"image\" {\n"
      "   uniform token info:id = \"ND_image_float\"\n"
      "   float inputs:default = 0\n"
      "   uniform asset inputs:file = @" + asset.generic_string() + "@\n"
      "   float2 inputs:texcoord = (0.28125, 0.71875)\n"
      "   float outputs:out\n"
      "  }\n"
      "  def Shader \"convert\" {\n"
      "   uniform token info:id = \"ND_convert_float_surfaceshader\"\n"
      "   float inputs:in.connect = </Looks/Material/image.outputs:out>\n"
      "   token outputs:out\n"
      "  }\n");
  ShaderGraph lowered;
  string error;
  const bool ok = read_and_lower_usda_fixture(usda, &lowered, &error);
  std::error_code ignored;
  std::filesystem::remove(asset, ignored);
  ASSERT_TRUE(ok) << error;
  ImageTextureNode *texture = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    texture = texture ? texture : dynamic_cast<ImageTextureNode *>(node);
  }
  ASSERT_NE(texture, nullptr);
  ASSERT_NE(texture->input("Vector")->link, nullptr);
}

/* Measured 2026-11-14 regression: ND_image_float with an authored file
 * ignored its sampler controls and colorspace, so a closest-filtered
 * literal-texcoord texel read was linearly interpolated (and
 * sRGB-decoded): region 0 rendered 0 where 1 is expected. The reader now
 * applies read_image_vector_controls as for image_vector2/4. */
TEST(materialx_usdshade_reader, image_float_authored_file_applies_sampler_controls_raw)
{
  const std::filesystem::path asset = std::filesystem::temp_directory_path() /
                                      "materialx_image_float_controls_20261114.png";
  {
    std::ofstream bytes(asset, std::ios::binary);
    bytes << "controls-fixture";
  }
  const auto material = [&](const string &controls) {
    return material_usda_fixture(
        "/Looks/Material/convert.outputs:out",
        "  def Shader \"image\" {\n"
        "   uniform token info:id = \"ND_image_float\"\n"
        "   float inputs:default = 0\n"
        "   uniform asset inputs:file = @" + asset.generic_string() + "@\n" + controls +
        "   float2 inputs:texcoord = (0.28125, 0.71875)\n"
        "   float outputs:out\n"
        "  }\n"
        "  def Shader \"convert\" {\n"
        "   uniform token info:id = \"ND_convert_float_surfaceshader\"\n"
        "   float inputs:in.connect = </Looks/Material/image.outputs:out>\n"
        "   token outputs:out\n"
        "  }\n");
  };
  const auto texture_of = [](ShaderGraph &graph) {
    ImageTextureNode *texture = nullptr;
    for (ShaderNode *node : graph.nodes) {
      texture = texture ? texture : dynamic_cast<ImageTextureNode *>(node);
    }
    return texture;
  };

  /* Closest filter, clamp addressing. */
  ShaderGraph closest;
  string error;
  const bool closest_ok = read_and_lower_usda_fixture(
      material("   uniform string inputs:filtertype = \"closest\"\n"
               "   uniform string inputs:uaddressmode = \"clamp\"\n"
               "   uniform string inputs:vaddressmode = \"clamp\"\n"
               "   uniform string inputs:frameendaction = \"constant\"\n"
               "   uniform int inputs:frameoffset = 0\n"
               "   uniform string inputs:framerange = \"\"\n"
               "   uniform string inputs:layer = \"\"\n"),
      &closest,
      &error);
  ShaderGraph defaults;
  string defaults_error;
  const bool defaults_ok = read_and_lower_usda_fixture(material(""), &defaults, &defaults_error);
  ShaderGraph unsupported;
  string unsupported_error;
  const bool unsupported_ok = read_and_lower_usda_fixture(
      material("   uniform string inputs:uaddressmode = \"mirror\"\n"
               "   uniform string inputs:vaddressmode = \"mirror\"\n"),
      &unsupported,
      &unsupported_error);
  std::error_code ignored;
  std::filesystem::remove(asset, ignored);

  ASSERT_TRUE(closest_ok) << error;
  ImageTextureNode *texture = texture_of(closest);
  ASSERT_NE(texture, nullptr);
  EXPECT_EQ(texture->get_interpolation(), INTERPOLATION_CLOSEST);
  EXPECT_EQ(texture->get_extension(), EXTENSION_EXTEND);
  EXPECT_EQ(texture->get_colorspace(), u_colorspace_data);

  /* SDK defaults: linear filter, periodic addressing, raw data. */
  ASSERT_TRUE(defaults_ok) << defaults_error;
  texture = texture_of(defaults);
  ASSERT_NE(texture, nullptr);
  EXPECT_EQ(texture->get_interpolation(), INTERPOLATION_LINEAR);
  EXPECT_EQ(texture->get_extension(), EXTENSION_REPEAT);
  EXPECT_EQ(texture->get_colorspace(), u_colorspace_data);

  /* An unsupported sampler control fails closed instead of sampling wrong. */
  EXPECT_FALSE(unsupported_ok);
}

/* ND_hextiledimage_color3/_color4 read literal controls (NodeDef
 * defaults when unauthored) and lower to the mx_hextile math expansion: three
 * ImageTextureNodes on hex-cell coordinates blended by luminance/falloff
 * weights, with a mean-alpha sidecar for color4. */
TEST(materialx_usdshade_reader, hextiledimage_reads_controls_and_lowers_three_tap_hex_blend)
{
  const TemporaryImage image_asset;
  for (const bool color4 : {false, true}) {
    for (const float falloff : {0.5f, 0.25f}) {
      SCOPED_TRACE(color4 ? "color4" : "color3");
      SCOPED_TRACE(falloff);
      const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
      const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
          stage, pxr::SdfPath("/Looks/HexTile"));
      const auto shader = [&](const char *name) {
        return pxr::UsdShadeShader::Define(stage,
                                           material.GetPath().AppendChild(pxr::TfToken(name)));
      };
      pxr::UsdShadeShader hex = shader("Hex");
      hex.CreateIdAttr(pxr::VtValue(
          pxr::TfToken(color4 ? "ND_hextiledimage_color4" : "ND_hextiledimage_color3")));
      hex.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
          .Set(pxr::SdfAssetPath(image_asset.path()));
      hex.CreateInput(pxr::TfToken("tiling"), pxr::SdfValueTypeNames->Float2)
          .Set(pxr::GfVec2f(2.0f, 3.0f));
      hex.CreateInput(pxr::TfToken("falloff"), pxr::SdfValueTypeNames->Float).Set(falloff);
      hex.CreateInput(pxr::TfToken("lumacoeffs"), pxr::SdfValueTypeNames->Color3f)
          .Set(pxr::GfVec3f(0.2126f, 0.7152f, 0.0722f));
      hex.CreateOutput(pxr::TfToken("out"),
                       color4 ? pxr::SdfValueTypeNames->Color4f : pxr::SdfValueTypeNames->Color3f);
      pxr::UsdShadeShader convert;
      if (color4) {
        convert = shader("Convert");
        convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_color4_color3")));
        ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                        .ConnectToSource(hex.ConnectableAPI(), pxr::TfToken("out")));
        convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
      }
      pxr::UsdShadeShader surface = shader("OpenPBR");
      surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
      surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
      ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                      .ConnectToSource((color4 ? convert : hex).ConnectableAPI(),
                                       pxr::TfToken("out")));
      const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
      ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
          surface.ConnectableAPI(), pxr::TfToken("out")));

      materialx::Graph graph;
      string error;
      ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
      const auto found = std::find_if(
          graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
            return node.nodedef.rfind("ND_hextiledimage_", 0) == 0;
          });
      ASSERT_NE(found, graph.nodes.end());
      EXPECT_FLOAT_EQ(found->vector2_inputs.at("tiling").y, 3.0f);
      EXPECT_FLOAT_EQ(found->vector2_inputs.at("rotationrange").y, 360.0f);
      EXPECT_FLOAT_EQ(found->inputs.at("falloffcontrast"), 0.5f);
      EXPECT_FLOAT_EQ(found->color3_inputs.at("lumacoeffs").x, 0.2126f);
      ASSERT_TRUE(found->links.contains("texcoord"));
      ASSERT_TRUE(materialx::validate(graph));
      ShaderGraph lowered;
      ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
      int images = 0, sines = 0, powers = 0, less_than = 0;
      bool texcoord_linked = false;
      bool alpha = false;
      for (ShaderNode *node : lowered.nodes) {
        if (auto *image = dynamic_cast<ImageTextureNode *>(node)) {
          images++;
          EXPECT_EQ(image->get_extension(), EXTENSION_REPEAT);
          ASSERT_NE(image->input("Vector")->link, nullptr);
        }
        if (auto *math = dynamic_cast<MathNode *>(node)) {
          sines += math->get_math_type() == NODE_MATH_MATERIALX_SINE;
          powers += math->get_math_type() == NODE_MATH_POWER;
          less_than += math->get_math_type() == NODE_MATH_LESS_THAN;
        }
        if (node->name == found->name + ".hextile.texcoord") {
          texcoord_linked = node->input("Vector")->link != nullptr;
        }
        alpha |= node->name == found->name + ".Alpha";
      }
      EXPECT_EQ(images, 3);
      EXPECT_EQ(sines, 3);
      EXPECT_EQ(powers, 3);
      EXPECT_EQ(less_than, falloff == 0.5f ? 0 : (color4 ? 4 : 3));
      EXPECT_TRUE(texcoord_linked);
      EXPECT_EQ(alpha, color4);
    }
  }
}

/* A connected hex-tiling control is read as a link (per-pixel
 * operand); a time-sampled literal control stays refused. */
TEST(materialx_usdshade_reader, hextiledimage_reads_connected_controls)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/HexTileLinked"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };
  pxr::UsdShadeShader value = shader("Value");
  value.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_float")));
  value.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float).Set(0.25f);
  value.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  pxr::UsdShadeShader hex = shader("Hex");
  hex.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_hextiledimage_color3")));
  hex.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
      .Set(pxr::SdfAssetPath(image_asset.path()));
  ASSERT_TRUE(hex.CreateInput(pxr::TfToken("rotation"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(value.ConnectableAPI(), pxr::TfToken("out")));
  hex.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
  pxr::UsdShadeShader surface = shader("OpenPBR");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(hex.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));
  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto read = std::find_if(graph.nodes.begin(), graph.nodes.end(),
                                 [](const materialx::Node &node) {
                                   return node.nodedef == "ND_hextiledimage_color3";
                                 });
  ASSERT_NE(read, graph.nodes.end());
  EXPECT_TRUE(read->links.contains("rotation"));
  EXPECT_FALSE(read->inputs.contains("rotation"));
  EXPECT_FLOAT_EQ(read->inputs.at("scale"), 1.0f);
  ShaderGraph lowered;
  EXPECT_TRUE(materialx::lower(graph, &lowered, &error)) << error;

  hex.CreateInput(pxr::TfToken("scale"), pxr::SdfValueTypeNames->Float)
      .Set(0.5f, pxr::UsdTimeCode(1.0));
  materialx::Graph sampled;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &sampled, &error));
  EXPECT_NE(error.find("literal finite float input 'scale'"), string::npos) << error;
}

/* ND_hextilednormalmap_vector3 beyond the literal-constant subset.
 * Unauthored inputs take their stdlib_defs.mtlx defaults (texcoord UV0,
 * Nworld/Tworld/Bworld), a texture file takes the hex-tiled sampling network,
 * and OpenPBR geometry_normal / standard_surface normal accept it. */
TEST(materialx_usdshade_reader, hextilednormalmap_textured_default_basis_feeds_normal_terminals)
{
  const TemporaryImage image_asset;
  for (const int variant : {0, 1, 2}) {
    /* 0: probe graph (nothing authored, empty file) into OpenPBR;
     * 1: textured, flip_g, strength into OpenPBR;
     * 2: textured into standard_surface normal. */
    SCOPED_TRACE(variant);
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/HexNormal"));
    const auto shader = [&](const char *name) {
      return pxr::UsdShadeShader::Define(stage,
                                         material.GetPath().AppendChild(pxr::TfToken(name)));
    };
    pxr::UsdShadeShader hex = shader("Hex");
    hex.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_hextilednormalmap_vector3")));
    if (variant != 0) {
      hex.CreateInput(pxr::TfToken("file"), pxr::SdfValueTypeNames->Asset)
          .Set(pxr::SdfAssetPath(image_asset.path()));
      hex.CreateInput(pxr::TfToken("tiling"), pxr::SdfValueTypeNames->Float2)
          .Set(pxr::GfVec2f(2.0f, 3.0f));
    }
    if (variant == 1) {
      hex.CreateInput(pxr::TfToken("flip_g"), pxr::SdfValueTypeNames->Bool).Set(true);
      hex.CreateInput(pxr::TfToken("strength"), pxr::SdfValueTypeNames->Float).Set(0.5f);
    }
    hex.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Vector3f);
    const bool standard = variant == 2;
    pxr::UsdShadeShader surface = shader("Surface");
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken(
        standard ? "ND_standard_surface_surfaceshader" : "ND_open_pbr_surface_surfaceshader")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    surface.CreateInput(pxr::TfToken(standard ? "base" : "base_weight"),
                        pxr::SdfValueTypeNames->Float)
        .Set(1.0f);
    ASSERT_TRUE(surface
                    .CreateInput(pxr::TfToken(standard ? "normal" : "geometry_normal"),
                                 pxr::SdfValueTypeNames->Vector3f)
                    .ConnectToSource(hex.ConnectableAPI(), pxr::TfToken("out")));
    const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                      pxr::TfToken("out")));

    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
    const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(),
                                    [](const materialx::Node &node) {
                                      return node.nodedef == "ND_hextilednormalmap_vector3";
                                    });
    ASSERT_NE(found, graph.nodes.end());
    ASSERT_TRUE(found->links.contains("texcoord"));
    ASSERT_TRUE(found->links.contains("normal"));
    ASSERT_TRUE(found->links.contains("tangent"));
    ASSERT_TRUE(found->links.contains("bitangent"));
    EXPECT_EQ(found->asset_inputs.at("file").empty(), variant == 0);
    EXPECT_EQ(found->int_inputs.at("flip_g"), variant == 1 ? 1 : 0);
    EXPECT_FLOAT_EQ(found->inputs.at("strength"), variant == 1 ? 0.5f : 1.0f);
    EXPECT_FLOAT_EQ(found->inputs.at("rotation"), 1.0f);
    EXPECT_FLOAT_EQ(found->vector2_inputs.at("rotationrange").y, 360.0f);
    EXPECT_FLOAT_EQ(found->vector2_inputs.at("tiling").y, variant == 0 ? 1.0f : 3.0f);
    EXPECT_EQ(found->vector3_inputs.at("default"), make_float3(0.5f, 0.5f, 1.0f));
    const auto source_nodedef = [&](const char *name) {
      const string source = found->links.at(name).source_node;
      for (const materialx::Node &node : graph.nodes) {
        if (node.name == source) {
          return node.nodedef;
        }
      }
      return string();
    };
    EXPECT_EQ(source_nodedef("normal"), "ND_normal_vector3");
    EXPECT_EQ(source_nodedef("tangent"), "ND_tangent_vector3");
    EXPECT_EQ(source_nodedef("bitangent"), "ND_multiply_vector3FA");
    ASSERT_TRUE(materialx::validate(graph));
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
    int images = 0;
    bool normal_linked = false;
    for (ShaderNode *node : lowered.nodes) {
      images += dynamic_cast<ImageTextureNode *>(node) != nullptr;
      if (ShaderInput *normal = node->input("Normal");
          normal && normal->link)
      {
        normal_linked = true;
      }
    }
    EXPECT_EQ(images, variant == 0 ? 0 : 3);
    EXPECT_TRUE(normal_linked);
  }
}

/* The all-literal empty-file subset keeps its constant
 * lowering; a connected 'default' or a time-sampled control still refuses. */
TEST(materialx_usdshade_reader, hextilednormalmap_general_path_refusals)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/HexNormalRefuse"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };
  pxr::UsdShadeShader value = shader("Value");
  value.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector3")));
  value.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Vector3f)
      .Set(pxr::GfVec3f(0.5f, 0.5f, 1.0f));
  value.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Vector3f);
  pxr::UsdShadeShader hex = shader("Hex");
  hex.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_hextilednormalmap_vector3")));
  ASSERT_TRUE(hex.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Vector3f)
                  .ConnectToSource(value.ConnectableAPI(), pxr::TfToken("out")));
  hex.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Vector3f);
  pxr::UsdShadeShader surface = shader("OpenPBR");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("geometry_normal"), pxr::SdfValueTypeNames->Vector3f)
                  .ConnectToSource(hex.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));
  materialx::Graph graph;
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
  EXPECT_NE(error.find("literal finite vector3 input 'default'"), string::npos) << error;

  hex.GetInput(pxr::TfToken("default")).DisconnectSource();
  hex.GetInput(pxr::TfToken("default")).GetAttr().ClearConnections();
  hex.CreateInput(pxr::TfToken("strength"), pxr::SdfValueTypeNames->Float)
      .Set(0.5f, pxr::UsdTimeCode(1.0));
  materialx::Graph sampled;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &sampled, &error));
  EXPECT_NE(error.find("'strength'"), string::npos) << error;
}

/* ND_hextilednormalmap_vector3 reads
 * vector (normal) data. MaterialX 1.39.4 applies no color transform to a
 * non-color image without an authored colorspace, but the reader left the
 * colorspace empty, which lowers to Cycles "auto" and decodes an 8-bit file
 * as sRGB. Load an actual 8-bit file through Cycles' image metadata/pixel path
 * with each lowered ImageTextureNode's colorspace: texel 128 must read
 * 128/255 when unauthored or authored "raw", and the sRGB decode only when
 * "srgb_texture" is authored. */
TEST(materialx_usdshade_reader, hextilednormalmap_unauthored_colorspace_decodes_raw_texels)
{
  ColorSpaceManager::init_fallback_config();
  const std::filesystem::path path = std::filesystem::temp_directory_path() /
                                     "cycles_materialx_hextile_texel128.ppm";
  {
    std::ofstream file(path, std::ios::binary);
    file << "P6\n1 1\n255\n";
    const unsigned char pixel[] = {128, 64, 255};
    file.write(reinterpret_cast<const char *>(pixel), sizeof(pixel));
  }
  struct Remove {
    std::filesystem::path path;
    ~Remove()
    {
      std::error_code error;
      std::filesystem::remove(path, error);
    }
  } remove{path};
  const float raw[3] = {128.0f / 255.0f, 64.0f / 255.0f, 1.0f};

  /* Decode texel (0,0) the way ImageManager::load_image_metadata and
   * OIIOImageLoader::load_pixels do, then as the kernel reads the storage. */
  const auto decode = [&](const ustring colorspace, ustring *finalized) {
    ImageMetaData metadata;
    metadata.colorspace = colorspace;
    EXPECT_TRUE(metadata.oiio_load_metadata(path.string()));
    metadata.finalize(IMAGE_ALPHA_AUTO);
    *finalized = metadata.colorspace;
    std::vector<uint8_t> buffer(metadata.memory_size());
    EXPECT_TRUE(metadata.oiio_load_pixels(path.string(), buffer.data()));
    metadata.conform_pixels(buffer.data());
    float3 texel = zero_float3();
    switch (metadata.type) {
      case IMAGE_DATA_TYPE_BYTE4: {
        const uchar *p = buffer.data();
        texel = make_float3(p[0], p[1], p[2]) / 255.0f;
        if (metadata.is_compressible_as_srgb) {
          texel = color_srgb_to_linear_v3(texel);
        }
        break;
      }
      case IMAGE_DATA_TYPE_HALF4: {
        const half *p = reinterpret_cast<const half *>(buffer.data());
        texel = make_float3(half_to_float(p[0]), half_to_float(p[1]), half_to_float(p[2]));
        break;
      }
      case IMAGE_DATA_TYPE_FLOAT4: {
        const float *p = reinterpret_cast<const float *>(buffer.data());
        texel = make_float3(p[0], p[1], p[2]);
        break;
      }
      default:
        ADD_FAILURE() << "unexpected conformed image type " << int(metadata.type);
    }
    return texel;
  };

  for (const char *authored : {"", "raw", "srgb_texture"}) {
    SCOPED_TRACE(authored);
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/HexNormal"));
    pxr::UsdShadeShader hex = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken("Hex")));
    hex.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_hextilednormalmap_vector3")));
    pxr::UsdShadeInput file = hex.CreateInput(pxr::TfToken("file"),
                                              pxr::SdfValueTypeNames->Asset);
    file.Set(pxr::SdfAssetPath(path.string()));
    if (authored[0] != '\0') {
      file.GetAttr().SetColorSpace(pxr::TfToken(authored));
    }
    hex.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Vector3f);
    pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken("Surface")));
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface
                    .CreateInput(pxr::TfToken("geometry_normal"),
                                 pxr::SdfValueTypeNames->Vector3f)
                    .ConnectToSource(hex.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
    const auto found = std::find_if(graph.nodes.begin(), graph.nodes.end(),
                                    [](const materialx::Node &node) {
                                      return node.nodedef == "ND_hextilednormalmap_vector3";
                                    });
    ASSERT_NE(found, graph.nodes.end());
    EXPECT_EQ(found->string_inputs.at("colorspace"),
              authored[0] == '\0' ? string("raw") : string(authored));
    ASSERT_TRUE(materialx::validate(graph));
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
    int images = 0;
    for (ShaderNode *node : lowered.nodes) {
      ImageTextureNode *image = dynamic_cast<ImageTextureNode *>(node);
      if (image == nullptr) {
        continue;
      }
      ++images;
      ustring finalized;
      const float3 texel = decode(image->get_colorspace(), &finalized);
      if (string(authored) == "srgb_texture") {
        EXPECT_NE(image->get_colorspace(), u_colorspace_data);
        EXPECT_NEAR(texel.x, color_srgb_to_linear(raw[0]), 2e-3f);
        EXPECT_NEAR(texel.y, color_srgb_to_linear(raw[1]), 2e-3f);
      }
      else {
        EXPECT_EQ(image->get_colorspace(), u_colorspace_data);
        /* The loader keeps the texels as non-color data. (cycles_test runs on
         * the fallback OCIO config, whose "auto" byte decode is not the sRGB
         * curve Blender's config applies, so the colorspace the loader settles
         * on is what discriminates here; the texel values pin raw decoding.) */
        EXPECT_TRUE(ColorSpaceManager::colorspace_is_data(finalized)) << finalized.string();
        EXPECT_FLOAT_EQ(texel.x, raw[0]);
        EXPECT_FLOAT_EQ(texel.y, raw[1]);
        EXPECT_FLOAT_EQ(texel.z, raw[2]);
      }
    }
    EXPECT_EQ(images, 3);
  }
}

CCL_NAMESPACE_END
