/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "testing/testing.h"

#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/token.h>
#include <pxr/usd/sdf/assetPath.h>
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
#include "util/color.h"
#include "util/colorspace.h"
#include "util/half.h"
#include "util/image_metadata.h"

CCL_NAMESPACE_BEGIN

namespace {

/* The same scaffolding class as the remaining god test TUs, under a file-local
 * name so concurrent suites never share a temp path. */
class TemporaryImage {
 public:
  TemporaryImage()
      : path_(std::filesystem::temp_directory_path() / "cycles_materialx_read_triplanar_test.ppm")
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

/* Batch 9: the usdshade reader feeds graph.cpp's triplanarprojection
 * lowering. position/normal may be connected, literal (synthesized
 * ND_constant_vector3) or absent (Pobject/Nobject defaultgeomprop); per-axis
 * empty files keep `default`, which may itself be connected. */
TEST(materialx_usdshade_reader, reads_triplanarprojection_family_with_literal_and_empty_axes)
{
  const TemporaryImage image_asset;
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Triplanar"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };
  pxr::UsdShadeShader surface = shader("OpenPBR");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader normal = shader("NormalSource");
  normal.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector3")));
  normal.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Vector3f)
      .Set(pxr::GfVec3f(0.2f, 0.3f, 0.4f));
  normal.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Vector3f);
  pxr::UsdShadeShader fallback = shader("FallbackSource");
  fallback.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_color3")));
  fallback.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
  fallback.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  struct Case {
    const char *name;
    const char *nodedef;
    const pxr::SdfValueTypeName *type;
    const char *port;
  };
  const Case cases[] = {
      {"TriFloat", "ND_triplanarprojection_float", &pxr::SdfValueTypeNames->Float, "base_weight"},
      {"TriColor3", "ND_triplanarprojection_color3", &pxr::SdfValueTypeNames->Color3f, "base_color"},
      {"TriColor4", "ND_triplanarprojection_color4", &pxr::SdfValueTypeNames->Color4f, nullptr},
      {"TriVector2", "ND_triplanarprojection_vector2", &pxr::SdfValueTypeNames->Float2, nullptr},
      {"TriVector3", "ND_triplanarprojection_vector3", &pxr::SdfValueTypeNames->Vector3f, nullptr},
      {"TriVector4", "ND_triplanarprojection_vector4", &pxr::SdfValueTypeNames->Float4, nullptr}};
  for (const Case &item : cases) {
    pxr::UsdShadeShader tri = shader(item.name);
    tri.CreateIdAttr(pxr::VtValue(pxr::TfToken(item.nodedef)));
    tri.CreateInput(pxr::TfToken("filex"), pxr::SdfValueTypeNames->Asset)
        .Set(pxr::SdfAssetPath(image_asset.path()));
    /* filey: typed, unvalued -> empty filename -> default for that axis. */
    tri.CreateInput(pxr::TfToken("filey"), pxr::SdfValueTypeNames->Asset);
    tri.CreateInput(pxr::TfToken("filez"), pxr::SdfValueTypeNames->Asset)
        .Set(pxr::SdfAssetPath(image_asset.path()));
    for (const char *layer : {"layerx", "layery", "layerz", "framerange"}) {
      tri.CreateInput(pxr::TfToken(layer), pxr::SdfValueTypeNames->String);
    }
    tri.CreateInput(pxr::TfToken("frameoffset"), pxr::SdfValueTypeNames->Int).Set(0);
    tri.CreateInput(pxr::TfToken("frameendaction"), pxr::SdfValueTypeNames->String)
        .Set(string("constant"));
    tri.CreateInput(pxr::TfToken("filtertype"), pxr::SdfValueTypeNames->String)
        .Set(string("closest"));
    tri.CreateInput(pxr::TfToken("upaxis"), pxr::SdfValueTypeNames->Int).Set(2);
    tri.CreateInput(pxr::TfToken("blend"), pxr::SdfValueTypeNames->Float).Set(0.5f);
    tri.CreateInput(pxr::TfToken("position"), pxr::SdfValueTypeNames->Vector3f)
        .Set(pxr::GfVec3f(0.25f, 0.75f, 1.25f));
    pxr::UsdShadeInput normal_input = tri.CreateInput(pxr::TfToken("normal"),
                                                      pxr::SdfValueTypeNames->Vector3f);
    normal_input.Set(pxr::GfVec3f(7.0f, 8.0f, 9.0f)); /* USD fallback beside the link */
    ASSERT_TRUE(normal_input.ConnectToSource(normal.ConnectableAPI(), pxr::TfToken("out")));
    pxr::UsdShadeInput default_input = tri.CreateInput(pxr::TfToken("default"), *item.type);
    if (*item.type == pxr::SdfValueTypeNames->Float) {
      default_input.Set(0.125f);
    }
    else if (*item.type == pxr::SdfValueTypeNames->Float2) {
      default_input.Set(pxr::GfVec2f(0.125f, 0.375f));
    }
    else if (*item.type == pxr::SdfValueTypeNames->Color3f) {
      ASSERT_TRUE(default_input.ConnectToSource(fallback.ConnectableAPI(), pxr::TfToken("out")));
    }
    else if (*item.type == pxr::SdfValueTypeNames->Vector3f) {
      default_input.Set(pxr::GfVec3f(0.125f, 0.375f, 0.625f));
    }
    else {
      default_input.Set(pxr::GfVec4f(0.1f, 0.2f, 0.3f, 0.4f));
    }
    tri.CreateOutput(pxr::TfToken("out"), *item.type);
    if (item.port) {
      ASSERT_TRUE(surface.CreateInput(pxr::TfToken(item.port), *item.type)
                      .ConnectToSource(tri.ConnectableAPI(), pxr::TfToken("out")));
    }
  }
  const auto convert = [&](const char *name, const char *id, const char *source_name,
                           const pxr::SdfValueTypeName &in_type,
                           const pxr::SdfValueTypeName &out_type, const char *port) {
    pxr::UsdShadeShader conv = shader(name);
    conv.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    EXPECT_TRUE(conv.CreateInput(pxr::TfToken("in"), in_type)
                    .ConnectToSource(shader(source_name).ConnectableAPI(), pxr::TfToken("out")));
    conv.CreateOutput(pxr::TfToken("out"), out_type);
    EXPECT_TRUE(surface.CreateInput(pxr::TfToken(port), out_type)
                    .ConnectToSource(conv.ConnectableAPI(), pxr::TfToken("out")));
  };
  convert("C4", "ND_convert_color4_color3", "TriColor4", pxr::SdfValueTypeNames->Color4f,
          pxr::SdfValueTypeNames->Color3f, "coat_color");
  convert("V4", "ND_convert_vector4_color3", "TriVector4", pxr::SdfValueTypeNames->Float4,
          pxr::SdfValueTypeNames->Color3f, "fuzz_color");
  convert("V3", "ND_convert_vector3_color3", "TriVector3", pxr::SdfValueTypeNames->Vector3f,
          pxr::SdfValueTypeNames->Color3f, "emission_color");
  pxr::UsdShadeShader extract = shader("V2X");
  extract.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_extract_vector2")));
  ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(shader("TriVector2").ConnectableAPI(), pxr::TfToken("out")));
  extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
  extract.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                    pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  std::unordered_map<string, const materialx::Node *> by_name;
  for (const materialx::Node &node : graph.nodes) {
    by_name[node.name] = &node;
  }
  int count = 0;
  for (const materialx::Node &node : graph.nodes) {
    if (node.nodedef.rfind("ND_triplanarprojection_", 0) != 0) {
      continue;
    }
    ++count;
    EXPECT_EQ(node.asset_inputs.at("filex"), image_asset.path()) << node.name;
    EXPECT_EQ(node.asset_inputs.at("filey"), "") << node.name;
    EXPECT_EQ(node.int_inputs.at("upaxis"), 2) << node.name;
    EXPECT_EQ(node.string_inputs.at("filtertype"), "closest") << node.name;
    EXPECT_FLOAT_EQ(node.inputs.at("blend"), 0.5f) << node.name;
    const materialx::Node *position = by_name.at(node.links.at("position").source_node);
    EXPECT_EQ(position->nodedef, "ND_constant_vector3") << node.name;
    EXPECT_EQ(position->vector3_inputs.at("value"), make_float3(0.25f, 0.75f, 1.25f));
    /* The connection wins over the authored USD fallback value. */
    const materialx::Node *normal_node = by_name.at(node.links.at("normal").source_node);
    EXPECT_EQ(normal_node->vector3_inputs.at("value"), make_float3(0.2f, 0.3f, 0.4f));
    if (node.nodedef == "ND_triplanarprojection_color3") {
      EXPECT_EQ(node.links.at("default").type, materialx::Type::Color3);
      EXPECT_FALSE(node.color3_inputs.contains("default"));
    }
    else if (node.nodedef == "ND_triplanarprojection_float") {
      EXPECT_FLOAT_EQ(node.inputs.at("default"), 0.125f);
    }
    else if (node.nodedef == "ND_triplanarprojection_color4") {
      EXPECT_EQ(node.float4_inputs.at("default"), make_float4(0.1f, 0.2f, 0.3f, 0.4f));
    }
  }
  EXPECT_EQ(count, 6);
  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : lowered.nodes) {
    nodes[node->name.string()] = node;
  }
  EXPECT_NE(dynamic_cast<ImageTextureNode *>(nodes["TriFloat.image_x"]), nullptr);
  EXPECT_NE(dynamic_cast<ColorNode *>(nodes["TriFloat.image_y"]), nullptr);
  EXPECT_EQ(nodes.count("TriColor3.image_y"), 0u);
}

TEST(materialx_usdshade_reader, triplanarprojection_defaults_geometry_and_rejects_unsupported_controls)
{
  const TemporaryImage image_asset;
  const auto build = [&](const std::function<void(pxr::UsdShadeShader &)> &edit,
                         materialx::Graph *graph, string *error) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/Triplanar"));
    pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/Triplanar/OpenPBR"));
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    pxr::UsdShadeShader tri = pxr::UsdShadeShader::Define(stage,
                                                          pxr::SdfPath("/Looks/Triplanar/Tri"));
    tri.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_triplanarprojection_color3")));
    for (const char *file : {"filex", "filey", "filez"}) {
      tri.CreateInput(pxr::TfToken(file), pxr::SdfValueTypeNames->Asset)
          .Set(pxr::SdfAssetPath(image_asset.path()));
    }
    tri.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
    edit(tri);
    EXPECT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                    .ConnectToSource(tri.ConnectableAPI(), pxr::TfToken("out")));
    const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
    EXPECT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                      pxr::TfToken("out")));
    return materialx::read_usdshade_graph(material, graph, error);
  };

  /* Everything omitted: Pobject / Nobject, blend 1, upaxis 2, linear. */
  materialx::Graph graph;
  string error;
  ASSERT_TRUE(build([](pxr::UsdShadeShader &) {}, &graph, &error)) << error;
  const materialx::Node *tri = nullptr;
  std::unordered_map<string, const materialx::Node *> by_name;
  for (const materialx::Node &node : graph.nodes) {
    by_name[node.name] = &node;
    if (node.nodedef == "ND_triplanarprojection_color3") {
      tri = &node;
    }
  }
  ASSERT_NE(tri, nullptr);
  const materialx::Node *position = by_name.at(tri->links.at("position").source_node);
  const materialx::Node *normal = by_name.at(tri->links.at("normal").source_node);
  EXPECT_EQ(position->nodedef, "ND_position_vector3");
  EXPECT_EQ(position->string_inputs.at("space"), "object");
  EXPECT_EQ(normal->nodedef, "ND_normal_vector3");
  EXPECT_EQ(normal->string_inputs.at("space"), "object");
  EXPECT_FLOAT_EQ(tri->inputs.at("blend"), 1.0f);
  EXPECT_EQ(tri->string_inputs.at("filtertype"), "linear");
  /* With three files `default` is never sampled and is not carried. */
  EXPECT_FALSE(tri->color3_inputs.contains("default"));
  ShaderGraph lowered;
  EXPECT_TRUE(materialx::lower(graph, &lowered));

  const auto rejects = [&](const char *what, const std::function<void(pxr::UsdShadeShader &)> &edit) {
    materialx::Graph rejected;
    string message;
    EXPECT_FALSE(build(edit, &rejected, &message)) << what;
    EXPECT_FALSE(message.empty()) << what;
  };
  rejects("upaxis 3", [](pxr::UsdShadeShader &s) {
    s.CreateInput(pxr::TfToken("upaxis"), pxr::SdfValueTypeNames->Int).Set(3);
  });
  rejects("layer", [](pxr::UsdShadeShader &s) {
    s.CreateInput(pxr::TfToken("layerx"), pxr::SdfValueTypeNames->String).Set(string("diffuse"));
  });
  rejects("frameoffset", [](pxr::UsdShadeShader &s) {
    s.CreateInput(pxr::TfToken("frameoffset"), pxr::SdfValueTypeNames->Int).Set(3);
  });
  rejects("missing file", [](pxr::UsdShadeShader &s) {
    s.GetInput(pxr::TfToken("filex")).Set(pxr::SdfAssetPath("Z:/missing/triplanar.png"));
  });
  rejects("unknown input", [](pxr::UsdShadeShader &s) {
    s.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
        .Set(pxr::GfVec2f(0.0f, 0.0f));
  });
}

/* Batch 48 (user ruling 20261121q, "make them raw"): ND_tiledimage_float and
 * ND_triplanarprojection_float sample non-color image data. MaterialX 1.39.4
 * applies no color transform to image data without an authored colorspace,
 * but both lowerings kept the ImageTextureNode default "auto", which decodes
 * an 8-bit file as sRGB. Read, validate and lower each on an actual 8-bit
 * file and load it through Cycles' image metadata/pixel path with every
 * lowered ImageTextureNode's colorspace: texel 128 must read 128/255 when the
 * colorspace is unauthored or "raw"; an authored "srgb_texture" still decodes
 * as sRGB (per triplanar axis); an unsupported authored value is refused. */
TEST(materialx_usdshade_reader, float_tiled_and_triplanar_images_unauthored_colorspace_decode_raw)
{
  ColorSpaceManager::init_fallback_config();
  const std::filesystem::path path = std::filesystem::temp_directory_path() /
                                     "cycles_materialx_float_image_texel128.ppm";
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

  /* authored[i]: colorspace on file (tiled) or filex/filey/filez (triplanar);
   * "" leaves it unauthored. */
  const auto read = [&](const bool triplanar,
                        const std::array<const char *, 3> &authored,
                        materialx::Graph *graph,
                        string *error) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/FloatImage"));
    const auto shader = [&](const char *name) {
      return pxr::UsdShadeShader::Define(stage,
                                         material.GetPath().AppendChild(pxr::TfToken(name)));
    };
    pxr::UsdShadeShader image = shader(triplanar ? "Tri" : "Tile");
    image.CreateIdAttr(pxr::VtValue(pxr::TfToken(triplanar ? "ND_triplanarprojection_float" :
                                                             "ND_tiledimage_float")));
    const auto file_input = [&](const char *name, const char *colorspace) {
      pxr::UsdShadeInput file = image.CreateInput(pxr::TfToken(name),
                                                  pxr::SdfValueTypeNames->Asset);
      file.Set(pxr::SdfAssetPath(path.string()));
      if (colorspace[0] != '\0') {
        file.GetAttr().SetColorSpace(pxr::TfToken(colorspace));
      }
    };
    if (triplanar) {
      file_input("filex", authored[0]);
      file_input("filey", authored[1]);
      file_input("filez", authored[2]);
    }
    else {
      file_input("file", authored[0]);
      pxr::UsdShadeShader uv = shader("UV");
      uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_vector2")));
      uv.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Float2)
          .Set(pxr::GfVec2f(0.25f, 0.5f));
      uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
      EXPECT_TRUE(image.CreateInput(pxr::TfToken("texcoord"), pxr::SdfValueTypeNames->Float2)
                      .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
      for (const char *name : {"uvtiling", "realworldimagesize", "realworldtilesize"}) {
        image.CreateInput(pxr::TfToken(name), pxr::SdfValueTypeNames->Float2)
            .Set(pxr::GfVec2f(1.0f, 1.0f));
      }
      image.CreateInput(pxr::TfToken("uvoffset"), pxr::SdfValueTypeNames->Float2)
          .Set(pxr::GfVec2f(0.0f, 0.0f));
      image.CreateInput(pxr::TfToken("filtertype"), pxr::SdfValueTypeNames->String)
          .Set(string("linear"));
      image.CreateInput(pxr::TfToken("framerange"), pxr::SdfValueTypeNames->String)
          .Set(string(""));
      image.CreateInput(pxr::TfToken("frameoffset"), pxr::SdfValueTypeNames->Int).Set(0);
      image.CreateInput(pxr::TfToken("frameendaction"), pxr::SdfValueTypeNames->String)
          .Set(string("constant"));
      image.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Float).Set(0.0f);
    }
    image.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
    pxr::UsdShadeShader surface = shader("Surface");
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    EXPECT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(image.ConnectableAPI(), pxr::TfToken("out")));
    EXPECT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
    return materialx::read_usdshade_graph(material, graph, error);
  };

  struct Case {
    bool triplanar;
    std::array<const char *, 3> authored;
  };
  const Case cases[] = {{false, {"", "", ""}},
                        {false, {"raw", "", ""}},
                        {false, {"srgb_texture", "", ""}},
                        {true, {"", "", ""}},
                        {true, {"raw", "raw", "raw"}},
                        {true, {"", "srgb_texture", "raw"}}};
  for (const Case &item : cases) {
    SCOPED_TRACE(string(item.triplanar ? "triplanar " : "tiled ") + item.authored[0] + "/" +
                 item.authored[1] + "/" + item.authored[2]);
    materialx::Graph graph;
    string error;
    ASSERT_TRUE(read(item.triplanar, item.authored, &graph, &error)) << error;
    const string nodedef = item.triplanar ? "ND_triplanarprojection_float" :
                                            "ND_tiledimage_float";
    const auto found = std::find_if(
        graph.nodes.begin(), graph.nodes.end(), [&](const materialx::Node &node) {
          return node.nodedef == nodedef;
        });
    ASSERT_NE(found, graph.nodes.end());
    const auto expected = [&](const int axis) {
      return item.authored[axis][0] == '\0' ? string("raw") : string(item.authored[axis]);
    };
    if (item.triplanar) {
      EXPECT_EQ(found->string_inputs.at("colorspacex"), expected(0));
      EXPECT_EQ(found->string_inputs.at("colorspacey"), expected(1));
      EXPECT_EQ(found->string_inputs.at("colorspacez"), expected(2));
    }
    else {
      EXPECT_EQ(found->string_inputs.at("colorspace"), expected(0));
    }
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
      const string name = image->name.string();
      int axis = 0;
      if (item.triplanar) {
        ASSERT_EQ(name.substr(0, 10), "Tri.image_") << name;
        axis = name.back() - 'x';
        ASSERT_TRUE(axis >= 0 && axis <= 2) << name;
      }
      else {
        EXPECT_EQ(name, "Tile.image");
      }
      SCOPED_TRACE(name);
      ustring finalized;
      const float3 texel = decode(image->get_colorspace(), &finalized);
      if (expected(axis) == "srgb_texture") {
        EXPECT_NE(image->get_colorspace(), u_colorspace_data);
        EXPECT_NE(image->get_colorspace(), u_colorspace_auto);
        EXPECT_NEAR(texel.x, color_srgb_to_linear(raw[0]), 2e-3f);
        EXPECT_NEAR(texel.y, color_srgb_to_linear(raw[1]), 2e-3f);
      }
      else {
        EXPECT_EQ(image->get_colorspace(), u_colorspace_data);
        /* cycles_test runs on the fallback OCIO config, whose "auto" byte
         * decode is not Blender's sRGB curve, so the colorspace the loader
         * settles on discriminates here; the texel values pin raw decoding. */
        EXPECT_TRUE(ColorSpaceManager::colorspace_is_data(finalized)) << finalized.string();
        EXPECT_FLOAT_EQ(texel.x, raw[0]);
        EXPECT_FLOAT_EQ(texel.y, raw[1]);
        EXPECT_FLOAT_EQ(texel.z, raw[2]);
      }
    }
    EXPECT_EQ(images, item.triplanar ? 3 : 1);
  }

  for (const bool triplanar : {false, true}) {
    SCOPED_TRACE(triplanar ? "triplanar unsupported" : "tiled unsupported");
    materialx::Graph graph;
    string error;
    EXPECT_FALSE(read(triplanar, {"acescg", "", ""}, &graph, &error));
    EXPECT_NE(error.find("unsupported authored colorspace 'acescg'"), string::npos) << error;
  }
}

/* The Boolean and Integer reader chains dispatch every registered NodeDef,
 * but they never carried a triplanarprojection branch: before registration
 * they failed closed at their trailing unsupported-node tails. The handler's
 * type gate must reproduce exactly that -- a reader-level refusal with the
 * chain's tail text, before the handler reads the prim at all. The chains
 * are reachable for these producers only through type-inconsistent USD (an
 * authored Bool/Int output on a triplanarprojection prim). */
TEST(materialx_usdshade_reader, triplanar_boolean_and_integer_chain_requests_fail_closed)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const auto triplanar = [&](const char *name, const pxr::SdfValueTypeName &out_type) {
    pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/TriGate").AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_triplanarprojection_float")));
    node.CreateOutput(pxr::TfToken("out"), out_type);
    return node;
  };
  const pxr::UsdShadeShader tri_float = triplanar("TriFloat", pxr::SdfValueTypeNames->Float);
  const pxr::UsdShadeShader tri_bool = triplanar("TriBool", pxr::SdfValueTypeNames->Bool);
  const pxr::UsdShadeShader tri_int = triplanar("TriInt", pxr::SdfValueTypeNames->Int);
  pxr::UsdShadeShader consumer = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TriGate/Consumer"));
  pxr::UsdShadeInput weight = consumer.CreateInput(pxr::TfToken("weight"),
                                                   pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(weight.ConnectToSource(tri_float.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeInput flag = consumer.CreateInput(pxr::TfToken("flag"),
                                                 pxr::SdfValueTypeNames->Bool);
  ASSERT_TRUE(flag.ConnectToSource(tri_bool.ConnectableAPI(), pxr::TfToken("out")));
  pxr::UsdShadeInput count = consumer.CreateInput(pxr::TfToken("count"),
                                                  pxr::SdfValueTypeNames->Int);
  ASSERT_TRUE(count.ConnectToSource(tri_int.ConnectableAPI(), pxr::TfToken("out")));

  /* The same authoring is well formed at its own type: the float chain
   * reads the Float-output prim. */
  {
    materialx::Graph graph;
    materialx::Link link;
    std::unordered_set<string> active;
    std::unordered_map<string, string> emitted;
    std::unordered_map<string, string> emitted_color4;
    string error;
    ASSERT_TRUE(materialx::core_read_float_output(
        weight, &graph, &link, &active, &emitted, &emitted_color4, 0, &error))
        << error;
    EXPECT_EQ(link.type, materialx::Type::Float);
  }
  /* The same prim consumed through the Boolean chain fails at reader level
   * with the chain's old trailing-else text, without touching the graph. */
  {
    materialx::Graph graph;
    materialx::Link link;
    std::unordered_set<string> active;
    std::unordered_map<string, string> emitted;
    string error;
    EXPECT_FALSE(
        materialx::core_read_boolean_output(flag, &graph, &link, &active, &emitted, 0, &error));
    EXPECT_EQ(error,
              "MaterialX Boolean node 'ND_triplanarprojection_float' is not a supported native "
              "Boolean lowerer (ND_constant_boolean and integer-to-boolean convert are "
              "implemented)");
    EXPECT_TRUE(graph.nodes.empty());
  }
  /* And through the Integer chain. */
  {
    materialx::Graph graph;
    materialx::Link link;
    std::unordered_set<string> active;
    std::unordered_map<string, string> emitted;
    string error;
    EXPECT_FALSE(
        materialx::core_read_integer_output(count, &graph, &link, &active, &emitted, 0, &error));
    EXPECT_EQ(error,
              "MaterialX Integer node 'ND_triplanarprojection_float' is not a supported native "
              "Integer lowerer (ND_constant_integer, literal integer math, and bool/int converts "
              "are implemented)");
    EXPECT_TRUE(graph.nodes.empty());
  }
}

CCL_NAMESPACE_END
