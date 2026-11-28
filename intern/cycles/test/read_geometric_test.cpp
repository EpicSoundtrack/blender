/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "testing/testing.h"

#include <cmath>
#include <cstdint>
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
#include "materialx/usdshade_reader.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "scene/shader_nodes_materialx.h"

CCL_NAMESPACE_BEGIN

/* MaterialX 1.39 space="model" (local space before deformation) is read
 * verbatim and lowered as object space; a name outside model/object/world
 * still fails closed without mutating the graph. */
static void model_space_normal_fixture(const char *space, materialx::Graph *source, string *error, bool *read)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(1.0f);

  pxr::UsdShadeShader normal = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/ModelNormal"));
  normal.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_normal_vector3")));
  normal.CreateInput(pxr::TfToken("space"), pxr::SdfValueTypeNames->String).Set(string(space));
  normal.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);

  pxr::UsdShadeShader displacement = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Displacement"));
  displacement.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_displacement_vector3")));
  ASSERT_TRUE(displacement.CreateInput(pxr::TfToken("displacement"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(normal.ConnectableAPI(), pxr::TfToken("out")));
  displacement.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  material.CreateSurfaceOutput(mtlx_render_context)
      .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out"));
  material.CreateDisplacementOutput(mtlx_render_context)
      .ConnectToSource(displacement.ConnectableAPI(), pxr::TfToken("out"));

  *read = materialx::read_usdshade_graph(material, source, error);
}

/* Connected attribute fallback: a geompropvalue
 * 'default' or UsdPrimvarReader 'fallback' wired to a constant is a typed
 * "fallback" link, selected where the attribute is absent by two constant-fallback
 * readers (0 and 1) instead of a stock presence output. */
TEST(materialx_usdshade_reader, reads_and_lowers_linked_attribute_reader_fallbacks)
{
  struct Case {
    const char *nodedef;
    const char *name_input;
    const char *fallback_input;
    const char *constant;
    pxr::SdfValueTypeName type;
    pxr::VtValue value;
    materialx::Type output;
  };
  const vector<Case> cases = {
      {"ND_geompropvalue_float", "geomprop", "default", "ND_constant_float",
       pxr::SdfValueTypeNames->Float, pxr::VtValue(0.625f), materialx::Type::Float},
      {"ND_geompropvalue_vector2", "geomprop", "default", "ND_constant_vector2",
       pxr::SdfValueTypeNames->Float2, pxr::VtValue(pxr::GfVec2f(0.25f, -1.0f)),
       materialx::Type::Vector2},
      {"ND_geompropvalue_color3", "geomprop", "default", "ND_constant_color3",
       pxr::SdfValueTypeNames->Color3f, pxr::VtValue(pxr::GfVec3f(0.1f, 0.2f, 0.3f)),
       materialx::Type::Color3},
      {"ND_geompropvalue_color4", "geomprop", "default", "ND_constant_color4",
       pxr::SdfValueTypeNames->Color4f, pxr::VtValue(pxr::GfVec4f(0.1f, 0.2f, 0.3f, 0.4f)),
       materialx::Type::Color4},
      {"ND_geompropvalue_vector4", "geomprop", "default", "ND_constant_vector4",
       pxr::SdfValueTypeNames->Float4, pxr::VtValue(pxr::GfVec4f(1.0f, 2.0f, 3.0f, 4.0f)),
       materialx::Type::Vector4},
      {"ND_UsdPrimvarReader_float", "varname", "fallback", "ND_constant_float",
       pxr::SdfValueTypeNames->Float, pxr::VtValue(-2.5f), materialx::Type::Float},
      {"ND_UsdPrimvarReader_vector2", "varname", "fallback", "ND_constant_vector2",
       pxr::SdfValueTypeNames->Float2, pxr::VtValue(pxr::GfVec2f(0.5f)), materialx::Type::Vector2},
      {"ND_UsdPrimvarReader_vector3", "varname", "fallback", "ND_constant_vector3",
       pxr::SdfValueTypeNames->Float3, pxr::VtValue(pxr::GfVec3f(0.5f, 1.5f, 2.5f)),
       materialx::Type::Vector3},
      {"ND_UsdPrimvarReader_vector4", "varname", "fallback", "ND_constant_vector4",
       pxr::SdfValueTypeNames->Float4, pxr::VtValue(pxr::GfVec4f(0.5f)), materialx::Type::Vector4},
  };
  for (const Case &c : cases) {
    SCOPED_TRACE(c.nodedef);
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/LinkedFallback"));
    const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
      pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
          stage, material.GetPath().AppendChild(pxr::TfToken(name)));
      result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      result.CreateOutput(pxr::TfToken("out"), type);
      return result;
    };
    pxr::UsdShadeShader constant = shader("Fallback", c.constant, c.type);
    constant.CreateInput(pxr::TfToken("value"), c.type).Set(c.value);
    pxr::UsdShadeShader reader = shader("Reader", c.nodedef, c.type);
    reader.CreateInput(pxr::TfToken(c.name_input), pxr::SdfValueTypeNames->String)
        .Set(string("materialx_absent_primvar"));
    ASSERT_TRUE(reader.CreateInput(pxr::TfToken(c.fallback_input), c.type)
                    .ConnectToSource(constant.ConnectableAPI(), pxr::TfToken("out")));
    pxr::UsdShadeShader surface = shader(
        "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_reader"), c.type)
                    .ConnectToSource(reader.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph graph;
    vector<materialx::Link> outputs;
    string error;
    const vector<materialx::SelectedOutput> selected = {
        {reader.GetPath().GetString(), c.nodedef, "out", c.output}};
    ASSERT_TRUE(materialx::resolve_manifest_outputs(material, "mtlx", selected, &graph, &outputs,
                                                    &error))
        << error;
    const materialx::Node *node = nullptr;
    for (const materialx::Node &candidate : graph.nodes) {
      if (candidate.nodedef == c.nodedef) {
        node = &candidate;
      }
    }
    ASSERT_NE(node, nullptr);
    ASSERT_TRUE(node->links.count("fallback"));
    EXPECT_EQ(node->links.at("fallback").type, c.output);
    EXPECT_TRUE(node->fallback_inputs.empty() && node->fallback_vector2_inputs.empty() &&
                node->fallback_vector3_inputs.empty() && node->fallback_color3_inputs.empty() &&
                node->fallback_float4_inputs.empty() && node->fallback_vector4_inputs.empty());

    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered));
    bool zero = false, one = false, absent = false, result = false;
    for (ShaderNode *lowered_node : lowered.nodes) {
      zero |= lowered_node->name == node->name && dynamic_cast<AttributeNode *>(lowered_node);
      one |= lowered_node->name == node->name + ".fallback_one";
      absent |= lowered_node->name == node->name + ".fallback_absent";
      result |= lowered_node->name == node->name + ".fallback_result";
    }
    EXPECT_TRUE(zero && one && absent && result);
  }
}

/* Packed ND_geompropvalue_color4 (measured: C1/C2 read 0 in every
 * region while OVRTX passed): ND_extract_color4 RGB off a linked-'default'
 * color4 reader must read the selected ".fallback_result", not the raw
 * zero-fallback AttributeNode registered under the reader's own name. */
TEST(materialx_usdshade_reader, lowers_extract_color4_rgb_off_linked_attribute_fallback)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/LinkedFallbackExtract"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    result.CreateOutput(pxr::TfToken("out"), type);
    return result;
  };
  const pxr::SdfValueTypeName color4 = pxr::SdfValueTypeNames->Color4f;
  pxr::UsdShadeShader constant = shader("Fallback", "ND_constant_color4", color4);
  constant.CreateInput(pxr::TfToken("value"), color4)
      .Set(pxr::GfVec4f(0.625f, -1.25f, 2.75f, -0.125f));
  pxr::UsdShadeShader reader = shader("Reader", "ND_geompropvalue_color4", color4);
  reader.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String)
      .Set(string("materialx_absent_primvar"));
  ASSERT_TRUE(reader.CreateInput(pxr::TfToken("default"), color4)
                  .ConnectToSource(constant.ConnectableAPI(), pxr::TfToken("out")));
  vector<pxr::UsdShadeShader> extracts;
  for (int index = 0; index < 4; index++) {
    pxr::UsdShadeShader extract = shader(("Extract" + std::to_string(index)).c_str(),
                                         "ND_extract_color4", pxr::SdfValueTypeNames->Float);
    ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), color4)
                    .ConnectToSource(reader.ConnectableAPI(), pxr::TfToken("out")));
    extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(index);
    extracts.push_back(extract);
  }
  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  for (int index = 0; index < 4; index++) {
    ASSERT_TRUE(surface
                    .CreateInput(pxr::TfToken("unused_extract" + std::to_string(index)),
                                 pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(extracts[index].ConnectableAPI(), pxr::TfToken("out")));
  }
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  vector<materialx::Link> outputs;
  string error;
  vector<materialx::SelectedOutput> selected;
  for (const pxr::UsdShadeShader &extract : extracts) {
    selected.push_back(
        {extract.GetPath().GetString(), "ND_extract_color4", "out", materialx::Type::Float});
  }
  ASSERT_TRUE(materialx::resolve_manifest_outputs(material, "mtlx", selected, &graph, &outputs,
                                                  &error))
      << error;
  bool linked_reader = false;
  for (const materialx::Node &node : graph.nodes) {
    if (node.nodedef == "ND_geompropvalue_color4") {
      linked_reader = true;
      ASSERT_TRUE(node.links.count("fallback"));
    }
  }
  ASSERT_TRUE(linked_reader);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
  const auto ends_with = [](const string &name, const string &suffix) {
    return name.size() >= suffix.size() &&
           name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
  };
  int rgb_separates = 0;
  for (ShaderNode *node : lowered.nodes) {
    if (!dynamic_cast<SeparateColorNode *>(node)) {
      continue;
    }
    ShaderInput *color = node->input("Color");
    ASSERT_NE(color, nullptr);
    ASSERT_NE(color->link, nullptr);
    /* A Vector -> Color connection goes through an inserted ConvertNode. */
    ShaderNode *source = color->link->parent;
    if (!dynamic_cast<AttributeNode *>(source) && !ends_with(source->name.string(), ".fallback_result") &&
        !source->inputs.empty() && source->inputs[0]->link)
    {
      source = source->inputs[0]->link->parent;
    }
    rgb_separates++;
    /* The raw zero-fallback reader reads 0 where the attribute is absent. */
    EXPECT_EQ(dynamic_cast<AttributeNode *>(source), nullptr) << source->name;
    EXPECT_TRUE(ends_with(source->name.string(), ".fallback_result")) << source->name;
  }
  EXPECT_EQ(rgb_separates, 3);
}

/* ND_geompropvalue_vector3 reads
 * a uniform ND_constant_string name, a linked 'default' (lowered as the
 * linked attribute fallback), and an empty name as its literal 'default'. */
TEST(materialx_usdshade_reader, reads_and_lowers_geompropvalue_vector3_linked_name_default_and_empty)
{
  for (int variant = 0; variant < 3; variant++) {
    SCOPED_TRACE(variant);
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/Vector3Reader"));
    const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
      pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
          stage, material.GetPath().AppendChild(pxr::TfToken(name)));
      result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      result.CreateOutput(pxr::TfToken("out"), type);
      return result;
    };
    const pxr::SdfValueTypeName vector3 = pxr::SdfValueTypeNames->Float3;
    pxr::UsdShadeShader reader = shader("Reader", "ND_geompropvalue_vector3", vector3);
    pxr::UsdShadeInput name = reader.CreateInput(pxr::TfToken("geomprop"),
                                                 pxr::SdfValueTypeNames->String);
    pxr::UsdShadeInput fallback = reader.CreateInput(pxr::TfToken("default"), vector3);
    fallback.Set(pxr::GfVec3f(0.5f, 0.4f, 0.3f));
    if (variant == 0) {
      pxr::UsdShadeShader uniform = shader("Name", "ND_constant_string",
                                           pxr::SdfValueTypeNames->String);
      uniform.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->String)
          .Set(string("burley_color_vector"));
      name.Set(string("wrong_literal_name"));
      ASSERT_TRUE(name.ConnectToSource(uniform.ConnectableAPI(), pxr::TfToken("out")));
    }
    else if (variant == 1) {
      name.Set(string("absent_attribute"));
      pxr::UsdShadeShader constant = shader("Fallback", "ND_constant_vector3", vector3);
      constant.CreateInput(pxr::TfToken("value"), vector3).Set(pxr::GfVec3f(1.0f, 2.0f, 3.0f));
      ASSERT_TRUE(fallback.ConnectToSource(constant.ConnectableAPI(), pxr::TfToken("out")));
    }
    else {
      name.Set(string(""));
    }
    pxr::UsdShadeShader surface = shader(
        "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_reader"), vector3)
                    .ConnectToSource(reader.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
    materialx::Graph graph;
    vector<materialx::Link> outputs;
    string error;
    const vector<materialx::SelectedOutput> selected = {
        {reader.GetPath().GetString(), "ND_geompropvalue_vector3", "out", materialx::Type::Vector3}};
    ASSERT_TRUE(materialx::resolve_manifest_outputs(material, "mtlx", selected, &graph, &outputs,
                                                    &error))
        << error;
    const materialx::Node *node = nullptr;
    for (const materialx::Node &candidate : graph.nodes) {
      if (candidate.nodedef == "ND_geompropvalue_vector3" ||
          (variant == 2 && candidate.nodedef == "ND_constant_vector3"))
      {
        node = &candidate;
      }
    }
    ASSERT_NE(node, nullptr);
    if (variant == 0) {
      EXPECT_EQ(node->string_inputs.at("geomprop"), "burley_color_vector");
      EXPECT_TRUE(node->fallback_vector3_inputs.count("out"));
    }
    else if (variant == 1) {
      EXPECT_EQ(node->string_inputs.at("geomprop"), "absent_attribute");
      ASSERT_TRUE(node->links.count("fallback"));
      EXPECT_TRUE(node->fallback_vector3_inputs.empty());
    }
    else {
      EXPECT_EQ(node->nodedef, "ND_constant_vector3");
      EXPECT_FLOAT_EQ(node->vector3_inputs.at("value").y, 0.4f);
    }
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered));
    if (variant == 1) {
      bool result = false;
      for (ShaderNode *lowered_node : lowered.nodes) {
        result |= lowered_node->name == node->name + ".fallback_result";
      }
      EXPECT_TRUE(result);
    }
  }
}

/* An authored empty attribute name names no primvar, so the
 * Boolean/Integer reader's result is its literal fallback. */
TEST(materialx_usdshade_reader, reads_empty_named_boolean_and_integer_readers_as_fallback)
{
  struct Case {
    const char *nodedef;
    const char *name_input;
    const char *fallback_input;
    pxr::SdfValueTypeName type;
    pxr::VtValue fallback;
    const char *constant;
    materialx::Type output;
    int expected;
  };
  const vector<Case> cases = {
      {"ND_geompropvalue_boolean", "geomprop", "default", pxr::SdfValueTypeNames->Bool,
       pxr::VtValue(true), "ND_constant_boolean", materialx::Type::Boolean, 1},
      {"ND_geompropvalue_integer", "geomprop", "default", pxr::SdfValueTypeNames->Int,
       pxr::VtValue(-11), "ND_constant_integer", materialx::Type::Integer, -11},
      {"ND_UsdPrimvarReader_integer", "varname", "fallback", pxr::SdfValueTypeNames->Int,
       pxr::VtValue(4), "ND_constant_integer", materialx::Type::Integer, 4},
  };
  for (const Case &c : cases) {
    SCOPED_TRACE(c.nodedef);
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/EmptyName"));
    pxr::UsdShadeShader reader = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken("Reader")));
    reader.CreateIdAttr(pxr::VtValue(pxr::TfToken(c.nodedef)));
    reader.CreateOutput(pxr::TfToken("out"), c.type);
    reader.CreateInput(pxr::TfToken(c.name_input), pxr::SdfValueTypeNames->String)
        .Set(string(""));
    reader.CreateInput(pxr::TfToken(c.fallback_input), c.type).Set(c.fallback);
    pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken("OpenPBR")));
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_reader"), c.type)
                    .ConnectToSource(reader.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
    materialx::Graph graph;
    vector<materialx::Link> outputs;
    string error;
    const vector<materialx::SelectedOutput> selected = {
        {reader.GetPath().GetString(), c.nodedef, "out", c.output}};
    ASSERT_TRUE(materialx::resolve_manifest_outputs(material, "mtlx", selected, &graph, &outputs,
                                                    &error))
        << error;
    ASSERT_EQ(graph.nodes.size(), 1u);
    EXPECT_EQ(graph.nodes[0].nodedef, c.constant);
    EXPECT_EQ(graph.nodes[0].int_inputs.at("value"), c.expected);
    ShaderGraph lowered;
    EXPECT_TRUE(materialx::lower(graph, &lowered));
  }
}

/* read_projected_uniform_float_name: the add-on's
 * uniform String -> Float projection keeps the public String connection and adds a
 * private descriptor naming the derived float attribute on the consumer. */
TEST(materialx_usdshade_reader, reads_projected_uniform_string_float_consumer)
{
  for (const char *producer_id : {"ND_geompropvalueuniform_string", "ND_UsdPrimvarReader_string"}) {
    SCOPED_TRACE(producer_id);
    const bool geomprop = string(producer_id) == "ND_geompropvalueuniform_string";
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/UniformString"));
    const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
      pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
          stage, material.GetPath().AppendChild(pxr::TfToken(name)));
      result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      result.CreateOutput(pxr::TfToken("out"), type);
      return result;
    };
    pxr::UsdShadeShader producer = shader("Name", producer_id, pxr::SdfValueTypeNames->String);
    producer.CreateInput(pxr::TfToken(geomprop ? "geomprop" : "varname"),
                         pxr::SdfValueTypeNames->String)
        .Set(string("name_attr"));
    producer.CreateInput(pxr::TfToken(geomprop ? "default" : "fallback"),
                         pxr::SdfValueTypeNames->String)
        .Set(string("alpha"));
    pxr::UsdShadeShader consumer = shader("Value", "ND_geompropvalue_float",
                                          pxr::SdfValueTypeNames->Float);
    ASSERT_TRUE(consumer.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String)
                    .ConnectToSource(producer.ConnectableAPI(), pxr::TfToken("out")));
    consumer.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Float).Set(0.5f);
    const string private_name = "__mx_usf_" + string(40, 'a');
    const auto descriptor = [&](const char *key, const string &value) {
      consumer.CreateInput(pxr::TfToken(key), pxr::SdfValueTypeNames->String).Set(value);
    };
    descriptor("mx_private_uniform_geomprop", private_name);
    descriptor("mx_public_uniform_source",
               producer.GetOutput(pxr::TfToken("out")).GetAttr().GetPath().GetString());
    descriptor("mx_public_graph_sha256", string(64, '0'));
    descriptor("mx_projection_descriptor_sha256", string(64, 'f'));
    descriptor("mx_public_uniform_consumer", consumer.GetPath().GetString());
    pxr::UsdShadeShader surface = shader(
        "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(consumer.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
    const auto read = [&](materialx::Graph *graph, string *error) {
      vector<materialx::Link> outputs;
      const vector<materialx::SelectedOutput> selected = {
          {consumer.GetPath().GetString(), "ND_geompropvalue_float", "out",
           materialx::Type::Float}};
      return materialx::resolve_manifest_outputs(material, "mtlx", selected, graph, &outputs,
                                                 error);
    };
    {
      materialx::Graph graph;
      string error;
      ASSERT_TRUE(read(&graph, &error)) << error;
      ASSERT_EQ(graph.nodes.size(), 1u);
      EXPECT_EQ(graph.nodes[0].nodedef, "ND_geompropvalue_float");
      EXPECT_EQ(graph.nodes[0].string_inputs.at("geomprop"), private_name);
      EXPECT_FLOAT_EQ(graph.nodes[0].fallback_inputs.at("out"), 0.5f);
      ShaderGraph lowered;
      EXPECT_TRUE(materialx::lower(graph, &lowered));
    }
    descriptor("mx_public_graph_sha256", string(64, 'G'));
    {
      materialx::Graph graph;
      string error;
      EXPECT_FALSE(read(&graph, &error));
      EXPECT_NE(error.find("Invalid private uniform String Float-consumer descriptor"),
                string::npos)
          << error;
    }
  }
}

/* ND_UsdPrimvarReader_boolean: a connected
 * fallback is selected per point where the primvar is absent, as
 * out = A0 + (A1 - A0) * fallback with two readers of fallback 0 and 1; an
 * unvalued varname names no primvar, so the result is the fallback. */
TEST(materialx_usdshade_reader, usd_primvar_reader_boolean_connected_fallback_and_unvalued_varname)
{
  enum Mode { LINKED_CONSTANT, LINKED_VARYING, UNVALUED_NAME, UNVALUED_NAME_LINKED };
  for (const Mode mode : {LINKED_CONSTANT, LINKED_VARYING, UNVALUED_NAME, UNVALUED_NAME_LINKED}) {
    SCOPED_TRACE(int(mode));
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::SdfPath root("/Looks/PrimvarBool");
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
    const auto define = [&](const char *name, const char *id) {
      pxr::UsdShadeShader shader = pxr::UsdShadeShader::Define(stage,
                                                               root.AppendChild(pxr::TfToken(name)));
      shader.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      return shader;
    };
    pxr::UsdShadeShader reader = define("Reader", "ND_UsdPrimvarReader_boolean");
    pxr::UsdShadeInput varname = reader.CreateInput(pxr::TfToken("varname"),
                                                    pxr::SdfValueTypeNames->String);
    if (mode == LINKED_CONSTANT || mode == LINKED_VARYING) {
      varname.Set(string("materialx_absent_primvar"));
    }
    pxr::UsdShadeInput fallback = reader.CreateInput(pxr::TfToken("fallback"),
                                                     pxr::SdfValueTypeNames->Bool);
    fallback.Set(false);
    if (mode != UNVALUED_NAME) {
      pxr::UsdShadeShader source = mode == LINKED_VARYING ?
                                       define("FallbackPoint", "ND_geompropvalue_boolean") :
                                       define("FallbackTrue", "ND_constant_boolean");
      if (mode == LINKED_VARYING) {
        source.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String)
            .Set(string("point_flag"));
        source.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Bool).Set(false);
      }
      else {
        source.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Bool).Set(true);
      }
      source.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Bool);
      ASSERT_TRUE(fallback.ConnectToSource(source.ConnectableAPI(), pxr::TfToken("out")));
    }
    reader.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Bool);
    pxr::UsdShadeShader convert = define("Convert", "ND_convert_boolean_color3");
    ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Bool)
                    .ConnectToSource(reader.ConnectableAPI(), pxr::TfToken("out")));
    convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
    pxr::UsdShadeShader surface = define("OpenPBR", "ND_open_pbr_surface_surfaceshader");
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                    .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
    const auto find = [&](const char *id) {
      return std::find_if(graph.nodes.begin(), graph.nodes.end(),
                          [&](const materialx::Node &n) { return n.nodedef == id; });
    };
    const auto reader_node = find("ND_UsdPrimvarReader_boolean");
    string reader_name;
    if (mode == UNVALUED_NAME || mode == UNVALUED_NAME_LINKED) {
      EXPECT_EQ(reader_node, graph.nodes.end());
      const auto convert_node = find("ND_convert_boolean_color3");
      ASSERT_NE(convert_node, graph.nodes.end());
      const auto source = std::find_if(
          graph.nodes.begin(), graph.nodes.end(), [&](const materialx::Node &n) {
            return n.name == convert_node->links.at("in").source_node;
          });
      ASSERT_NE(source, graph.nodes.end());
      EXPECT_EQ(source->nodedef, "ND_constant_boolean");
      EXPECT_EQ(source->int_inputs.at("value"), mode == UNVALUED_NAME ? 0 : 1);
    }
    else {
      ASSERT_NE(reader_node, graph.nodes.end());
      ASSERT_TRUE(reader_node->links.contains("fallback"));
      EXPECT_TRUE(reader_node->fallback_int_inputs.empty());
      reader_name = reader_node->name;
    }
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
    if (reader_name.empty()) {
      continue;
    }
    std::unordered_map<string, ShaderNode *> by_name;
    for (ShaderNode *node : lowered.nodes) {
      by_name[node->name.string()] = node;
    }
    auto *a0 = dynamic_cast<AttributeNode *>(by_name[reader_name]);
    auto *a1 = dynamic_cast<AttributeNode *>(by_name[reader_name + ".fallback_one"]);
    auto *absent = dynamic_cast<MathNode *>(by_name[reader_name + ".fallback_absent"]);
    auto *selected = dynamic_cast<MathNode *>(by_name[reader_name + ".fallback_selected"]);
    auto *sum = dynamic_cast<MathNode *>(by_name[reader_name + ".fallback_result"]);
    ASSERT_NE(a0, nullptr);
    ASSERT_NE(a1, nullptr);
    ASSERT_NE(absent, nullptr);
    ASSERT_NE(selected, nullptr);
    ASSERT_NE(sum, nullptr);
    EXPECT_EQ(a0->get_attribute(), ustring("materialx_absent_primvar"));
    EXPECT_EQ(a1->get_attribute(), ustring("materialx_absent_primvar"));
    EXPECT_TRUE(a0->get_use_fallback());
    EXPECT_TRUE(a1->get_use_fallback());
    EXPECT_EQ(a0->get_fallback_color(), make_float3(0.0f));
    EXPECT_EQ(a1->get_fallback_color(), make_float3(1.0f));
    EXPECT_EQ(absent->get_math_type(), NODE_MATH_SUBTRACT);
    EXPECT_EQ(absent->input("Value1")->link, a1->output("Fac"));
    EXPECT_EQ(absent->input("Value2")->link, a0->output("Fac"));
    EXPECT_EQ(selected->input("Value1")->link, absent->output("Value"));
    ASSERT_NE(selected->input("Value2")->link, nullptr);
    EXPECT_EQ(sum->get_math_type(), NODE_MATH_ADD);
    EXPECT_EQ(sum->input("Value1")->link, a0->output("Fac"));
    EXPECT_EQ(sum->input("Value2")->link, selected->output("Value"));
    bool consumed = false;
    for (ShaderNode *node : lowered.nodes) {
      for (ShaderInput *input : node->inputs) {
        consumed |= node != selected && input->link == sum->output("Value");
      }
    }
    EXPECT_TRUE(consumed);
  }
}

/* ND_geompropvalue_integer and
 * ND_UsdPrimvarReader_integer absent_literal / absent_constant_link /
 * absent_varying_link fallbacks, incl. signed boundaries, rendered 0 in Cycles
 * while OVRTX passed): with the private Int32 word projection the absent
 * reader has no word attribute, so the predicate read words (0, 0) instead of
 * the reader's fallback. Evaluates the lowered ND_ifequal_integerI condition
 * with the operand attribute absent. */
TEST(materialx_usdshade_reader, integer_private_words_absent_reader_selects_fallback)
{
  const char *under_alias = "__mx_private_i32_words_00000000000000a1";
  const char *reference_alias = "__mx_private_i32_words_00000000000000b2";
  const char *nested_alias = "__mx_private_i32_words_00000000000000c3";
  const int boundaries[] = {
      INT32_MIN, INT32_MIN + 1, -16777217, -1, 0, 16777216, 16777217, INT32_MAX};
  for (const char *reader_id : {"ND_geompropvalue_integer", "ND_UsdPrimvarReader_integer"}) {
    const bool primvar = string(reader_id) == "ND_UsdPrimvarReader_integer";
    for (const int form : {0, 1, 2}) { /* literal, constant link, varying (nested reader) link */
      for (const int literal : boundaries) {
        if (form == 2 && literal != boundaries[0]) {
          continue; /* the varying fallback's values come from the nested words */
        }
        SCOPED_TRACE(string(reader_id) + " form " + std::to_string(form) + " literal " +
                     std::to_string(literal));
        const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
        const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
            stage, pxr::SdfPath("/Looks/AbsentIntegerFallback"));
        const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
          pxr::UsdShadeShader result = pxr::UsdShadeShader::Define(
              stage, material.GetPath().AppendChild(pxr::TfToken(name)));
          result.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
          result.CreateOutput(pxr::TfToken("out"), type);
          return result;
        };
        const pxr::SdfValueTypeName integer = pxr::SdfValueTypeNames->Int;
        const pxr::SdfValueTypeName text = pxr::SdfValueTypeNames->String;
        pxr::UsdShadeShader under_test = shader("under_test", reader_id, integer);
        under_test.CreateInput(pxr::TfToken(primvar ? "varname" : "geomprop"), text)
            .Set(string("numeric_pair_absent_attribute"));
        pxr::UsdShadeInput fallback = under_test.CreateInput(
            pxr::TfToken(primvar ? "fallback" : "default"), integer);
        fallback.Set(form == 0 ? literal : 0);
        if (form == 1) {
          pxr::UsdShadeShader constant = shader("fallback_constant", "ND_constant_integer", integer);
          constant.CreateInput(pxr::TfToken("value"), integer).Set(literal);
          ASSERT_TRUE(fallback.ConnectToSource(constant.ConnectableAPI(), pxr::TfToken("out")));
        }
        else if (form == 2) {
          pxr::UsdShadeShader point = shader("fallback_point", "ND_geompropvalue_integer", integer);
          point.CreateInput(pxr::TfToken("geomprop"), text).Set(string("conditional_value1"));
          point.CreateInput(pxr::TfToken("default"), integer).Set(0);
          point.CreateInput(pxr::TfToken("mx_private_words_out"), text).Set(string(nested_alias));
          point.CreateInput(pxr::TfToken("mx_public_geomprop_out"), text)
              .Set(string("conditional_value1"));
          point.CreateInput(pxr::TfToken("mx_public_graph_sha256"), text).Set(string(64, 'a'));
          point.CreateInput(pxr::TfToken("mx_projection_descriptor_sha256"), text)
              .Set(string(64, 'c'));
          ASSERT_TRUE(fallback.ConnectToSource(point.ConnectableAPI(), pxr::TfToken("out")));
        }
        pxr::UsdShadeShader reference = shader("reference_integer", "ND_geompropvalue_integer",
                                               integer);
        reference.CreateInput(pxr::TfToken("geomprop"), text).Set(string("expected_integer"));
        reference.CreateInput(pxr::TfToken("default"), integer).Set(0);
        pxr::UsdShadeShader match = shader("integer_match", "ND_ifequal_integerI", integer);
        match.CreateInput(pxr::TfToken("in1"), integer).Set(1);
        match.CreateInput(pxr::TfToken("in2"), integer).Set(0);
        ASSERT_TRUE(match.CreateInput(pxr::TfToken("value1"), integer)
                        .ConnectToSource(under_test.ConnectableAPI(), pxr::TfToken("out")));
        ASSERT_TRUE(match.CreateInput(pxr::TfToken("value2"), integer)
                        .ConnectToSource(reference.ConnectableAPI(), pxr::TfToken("out")));
        const auto descriptor = [&](const char *name, const string &value) {
          match.CreateInput(pxr::TfToken(name), text).Set(value);
        };
        descriptor("mx_private_words_value1", under_alias);
        descriptor("mx_public_geomprop_value1", "numeric_pair_absent_attribute");
        descriptor("mx_private_words_value2", reference_alias);
        descriptor("mx_public_geomprop_value2", "expected_integer");
        descriptor("mx_public_graph_sha256", string(64, 'a'));
        descriptor("mx_projection_descriptor_sha256", string(64, 'b'));
        pxr::UsdShadeShader surface = shader(
            "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
        ASSERT_TRUE(surface.CreateInput(pxr::TfToken("unused_integer"), integer)
                        .ConnectToSource(match.ConnectableAPI(), pxr::TfToken("out")));
        ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx", pxr::TfToken::Immortal))
                        .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

        materialx::Graph graph;
        vector<materialx::Link> outputs;
        string error;
        const vector<materialx::SelectedOutput> selected = {
            {match.GetPath().GetString(), "ND_ifequal_integerI", "out", materialx::Type::Integer}};
        ASSERT_TRUE(materialx::resolve_manifest_outputs(material, "mtlx", selected, &graph,
                                                        &outputs, &error))
            << error;
        const materialx::Node *node = nullptr;
        for (const materialx::Node &candidate : graph.nodes) {
          if (candidate.nodedef == "ND_ifequal_integerI") {
            node = &candidate;
          }
        }
        ASSERT_NE(node, nullptr);
        ASSERT_TRUE(materialx::validate(graph));
        ShaderGraph lowered;
        ASSERT_TRUE(materialx::lower(graph, &lowered, &error)) << error;
        ShaderNode *condition = nullptr;
        for (ShaderNode *lowered_node : lowered.nodes) {
          if (lowered_node->name == node->name + ".condition") {
            condition = lowered_node;
          }
        }
        ASSERT_NE(condition, nullptr);

        /* Attribute model: alias -> present words, or absent (no entry). */
        std::map<string, std::pair<float, float>> present;
        const auto words = [](const int value) {
          const int64_t v = value;
          const int64_t high = v >= 0 ? v / 65536 : -((-v + 65535) / 65536);
          return std::pair<float, float>(float(high), float(v - high * 65536));
        };
        std::function<float(ShaderOutput *)> eval = [&](ShaderOutput *output) -> float {
          ShaderNode *source = output->parent;
          if (auto *value = dynamic_cast<ValueNode *>(source)) {
            return value->get_value();
          }
          if (dynamic_cast<ConvertNode *>(source)) {
            return eval(source->inputs[0]->link);
          }
          if (auto *attribute = dynamic_cast<AttributeNode *>(source)) {
            const auto found = present.find(attribute->get_attribute().string());
            const bool fallback = attribute->get_use_fallback();
            if (output->name() == "Alpha") {
              return found != present.end() ? 1.0f :
                     fallback               ? attribute->get_fallback_alpha() :
                                              0.0f;
            }
            ADD_FAILURE() << "unexpected attribute output " << output->name().string();
            return NAN;
          }
          if (dynamic_cast<SeparateXYZNode *>(source)) {
            ShaderNode *vector = source->input("Vector")->link->parent;
            while (dynamic_cast<ConvertNode *>(vector) != nullptr) {
              vector = vector->inputs[0]->link->parent;
            }
            auto *attribute = dynamic_cast<AttributeNode *>(vector);
            EXPECT_NE(attribute, nullptr);
            if (attribute == nullptr) {
              return NAN;
            }
            const auto found = present.find(attribute->get_attribute().string());
            const float3 fallback = attribute->get_use_fallback() ? attribute->get_fallback_color() :
                                                                    zero_float3();
            const float x = found != present.end() ? found->second.first : fallback.x;
            const float y = found != present.end() ? found->second.second : fallback.y;
            return output->name() == "X" ? x : output->name() == "Y" ? y : 0.0f;
          }
          auto *math = dynamic_cast<MathNode *>(source);
          EXPECT_NE(math, nullptr) << source->name.string();
          if (math == nullptr) {
            return NAN;
          }
          const float a = math->input("Value1")->link ? eval(math->input("Value1")->link) :
                                                        math->get_value1();
          const float b = math->input("Value2")->link ? eval(math->input("Value2")->link) :
                                                        math->get_value2();
          switch (math->get_math_type()) {
            case NODE_MATH_ADD:
              return a + b;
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
              ADD_FAILURE() << "unexpected math type in " << source->name.string();
              return NAN;
          }
        };
        const auto run = [&](const std::optional<int> under, const int expected,
                             const std::optional<int> nested) {
          present.clear();
          if (under) {
            present[under_alias] = words(*under);
          }
          present[reference_alias] = words(expected);
          if (nested) {
            present[nested_alias] = words(*nested);
          }
          return eval(condition->output("Value"));
        };
        if (form == 2) {
          /* absent_varying_link_fallback (+ signed boundaries): the nested words. */
          for (const int value : boundaries) {
            EXPECT_EQ(run(std::nullopt, value, value), 1.0f) << value;
            EXPECT_EQ(run(std::nullopt, value == INT32_MAX ? INT32_MAX - 1 : value + 1, value),
                      0.0f)
                << value;
          }
          /* A nested attribute that is itself absent reads its literal default 0. */
          EXPECT_EQ(run(std::nullopt, 0, std::nullopt), 1.0f);
          /* Present: the operand's own words win over the fallback. */
          EXPECT_EQ(run(INT32_MIN, INT32_MIN, 7), 1.0f);
          EXPECT_EQ(run(INT32_MIN, 7, 7), 0.0f);
        }
        else {
          EXPECT_EQ(run(std::nullopt, literal, std::nullopt), 1.0f);
          EXPECT_EQ(run(std::nullopt, literal == INT32_MAX ? INT32_MAX - 1 : literal + 1,
                        std::nullopt),
                    0.0f);
          if (literal != 0) {
            EXPECT_EQ(run(std::nullopt, 0, std::nullopt), 0.0f);
          }
          const int other = literal == 5 ? 6 : 5;
          EXPECT_EQ(run(other, other, std::nullopt), 1.0f);
          EXPECT_EQ(run(other, literal, std::nullopt), literal == other ? 1.0f : 0.0f);
        }
      }
    }
  }
}

TEST(materialx_usdshade_reader, reads_four_component_attribute_reader_semantic_alias_inputs)
{
  const struct {
    const char *look_name;
    const char *source_nodedef;
    const char *resolved_nodedef;
    const pxr::SdfValueTypeName *source_type;
    materialx::Type graph_type;
    const char *canonical_name_input;
  } cases[] = {{"SemanticGeompropVector4",
                "ND_geompropvalue_vector4",
                "ND_convert_vector4_color3",
                &pxr::SdfValueTypeNames->Float4,
                materialx::Type::Vector4,
                "geomprop"},
               {"SemanticUsdPrimvarVector4",
                "ND_UsdPrimvarReader_vector4",
                "ND_convert_vector4_color3",
                &pxr::SdfValueTypeNames->Float4,
                materialx::Type::Vector4,
                "varname"}};

  for (const auto &test : cases) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::SdfPath look_path(string("/Looks/") + test.look_name);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, look_path);
    pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
        stage, look_path.AppendChild(pxr::TfToken("Surface")));
    pxr::UsdShadeShader source = pxr::UsdShadeShader::Define(
        stage, look_path.AppendChild(pxr::TfToken("under_test")));
    pxr::UsdShadeShader convert = pxr::UsdShadeShader::Define(
        stage, look_path.AppendChild(pxr::TfToken("display_value")));

    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_standard_surface_surfaceshader")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    source.CreateIdAttr(pxr::VtValue(pxr::TfToken(test.source_nodedef)));
    source.CreateInput(pxr::TfToken("attribute"), pxr::SdfValueTypeNames->String)
        .Set(string("semantic_typed_attribute"));
    source.CreateInput(pxr::TfToken("fallback"), pxr::SdfValueTypeNames->Float).Set(-0.75f);
    source.CreateOutput(pxr::TfToken("out"), *test.source_type);
    convert.CreateIdAttr(pxr::VtValue(pxr::TfToken(test.resolved_nodedef)));
    ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), *test.source_type)
                    .ConnectToSource(source.ConnectableAPI(), pxr::TfToken("out")));
    convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                    .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));
    const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                      pxr::TfToken("out")));

    materialx::Graph graph;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << test.source_nodedef
                                                                          << ": " << error;
    const auto attribute = std::find_if(graph.nodes.begin(), graph.nodes.end(), [](const materialx::Node &node) {
      return node.name == "under_test";
    });
    ASSERT_NE(attribute, graph.nodes.end());
    EXPECT_EQ(attribute->nodedef, test.source_nodedef);
    EXPECT_EQ(attribute->string_inputs.at(test.canonical_name_input), "semantic_typed_attribute");
    EXPECT_EQ(attribute->outputs.at("out"), test.graph_type);
    if (test.graph_type == materialx::Type::Color4) {
      EXPECT_EQ(attribute->fallback_float4_inputs.at("out"), make_float4(-0.75f));
    }
    else {
      EXPECT_EQ(attribute->fallback_vector4_inputs.at("out"), make_float4(-0.75f));
    }

    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(graph, &lowered)) << test.source_nodedef;
    AttributeNode *attribute_node = nullptr;
    for (ShaderNode *node : lowered.nodes) {
      attribute_node = node->name == "under_test" ? dynamic_cast<AttributeNode *>(node) : attribute_node;
    }
    ASSERT_NE(attribute_node, nullptr);
    EXPECT_TRUE(attribute_node->get_use_fallback());
    EXPECT_EQ(attribute_node->get_fallback_color(), make_float3(-0.75f));
    EXPECT_FLOAT_EQ(attribute_node->get_fallback_alpha(), -0.75f);
  }
}

TEST(materialx_usdshade_reader, resolves_manifest_bound_geompropvalue_output_for_uv_primvar)
{
  /* UV/primvar geometry: same proof for ND_geompropvalue_vector2 (the
   * canonical "st"/UV primvar reader), through the manifest path. */
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/FixtureBound"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/FixtureBound/OpenPBR"));
  pxr::UsdShadeShader uv = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/FixtureBound/UV"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  uv.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_vector2")));
  uv.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set("st");
  uv.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("geometry_opacity"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(
      surface.ConnectableAPI(), pxr::TfToken("out")));

  const vector<materialx::SelectedOutput> selected = {
      {"/Looks/FixtureBound/UV", "ND_geompropvalue_vector2", "out", materialx::Type::Vector2},
  };
  materialx::Graph graph;
  vector<materialx::Link> results;
  string error;
  ASSERT_TRUE(
      materialx::resolve_manifest_outputs(material, "mtlx", selected, &graph, &results, &error))
      << error;
  ASSERT_EQ(results.size(), 1);
  EXPECT_EQ(results[0].type, materialx::Type::Vector2);

  bool found = false;
  for (const materialx::Node &node : graph.nodes) {
    if (node.nodedef == "ND_geompropvalue_vector2") {
      found = true;
      ASSERT_TRUE(node.string_inputs.contains("geomprop"));
      EXPECT_EQ(node.string_inputs.at("geomprop"), "st");
    }
  }
  EXPECT_TRUE(found);
}

/* Geometric-source observation (real gap closed): ND_normal_vector3 /
 * ND_position_vector3, world space. Cycles' GeometryNode carries no space
 * parameter -- its Position/Normal outputs are always world space (see
 * kernel/osl/shaders/node_geometry.osl: `Position = P; Normal = N;`) -- so
 * `space="world"` is the only variant with a verified honest native
 * equivalent in this pass. */
TEST(materialx_usdshade_reader, reads_and_lowers_world_space_normal_and_position)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(1.0f);

  pxr::UsdShadeShader normal = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/WorldNormal"));
  normal.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_normal_vector3")));
  normal.CreateInput(pxr::TfToken("space"), pxr::SdfValueTypeNames->String).Set(string("world"));
  normal.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);

  pxr::UsdShadeShader position = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/WorldPosition"));
  position.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_position_vector3")));
  position.CreateInput(pxr::TfToken("space"), pxr::SdfValueTypeNames->String).Set(string("world"));
  position.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);

  pxr::UsdShadeShader add = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Add"));
  add.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_add_vector3")));
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(normal.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(add.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(position.ConnectableAPI(), pxr::TfToken("out")));
  add.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);

  /* OpenPBR's geometry_normal is gated to require a real ND_normalmap_float
   * chain (read_normal_terminal_input()/read_normalmap_output()), so it is
   * not a valid sink for an arbitrary vector3 expression -- use
   * ND_displacement_vector3's 'displacement' input instead, which accepts
   * any literal-or-linked vector3 (see read_displacement_vector3_input()),
   * to exercise the generic read_vector3_output() path these two nodedefs
   * are actually implemented in. */
  pxr::UsdShadeShader displacement = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Displacement"));
  displacement.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_displacement_vector3")));
  ASSERT_TRUE(displacement.CreateInput(pxr::TfToken("displacement"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(add.ConnectableAPI(), pxr::TfToken("out")));
  displacement.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateDisplacementOutput(mtlx_render_context)
                  .ConnectToSource(displacement.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  ASSERT_TRUE(source.has_displacement);
  EXPECT_TRUE(source.displacement_is_vector3);
  EXPECT_TRUE(source.displacement_vector3.is_linked);
  /* base_weight makes OpenPBR itself a "supported input" terminal that also
   * lands in source.nodes alongside the normal/position/add helper chain,
   * so check the three helper nodes by nodedef rather than pin an exact
   * total count/order that isn't this test's concern. */
  const materialx::Node *normal_node = nullptr;
  const materialx::Node *position_node = nullptr;
  bool has_add_node = false;
  for (const materialx::Node &node : source.nodes) {
    if (node.nodedef == "ND_normal_vector3") {
      normal_node = &node;
    }
    else if (node.nodedef == "ND_position_vector3") {
      position_node = &node;
    }
    else if (node.nodedef == "ND_add_vector3") {
      has_add_node = true;
    }
  }
  ASSERT_NE(normal_node, nullptr);
  EXPECT_EQ(normal_node->string_inputs.at("space"), "world");
  ASSERT_NE(position_node, nullptr);
  EXPECT_EQ(position_node->string_inputs.at("space"), "world");
  EXPECT_TRUE(has_add_node);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  bool has_geometry = false;
  for (ShaderNode *node : lowered.nodes) {
    has_geometry |= node->type->name == "geometry";
  }
  EXPECT_TRUE(has_geometry);
}

TEST(materialx_usdshade_reader, accepts_object_space_normal)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(1.0f);

  pxr::UsdShadeShader normal = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/ObjectNormal"));
  normal.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_normal_vector3")));
  normal.CreateInput(pxr::TfToken("space"), pxr::SdfValueTypeNames->String).Set(string("object"));
  normal.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);

  /* geometry_normal is gated to ND_normalmap_float only (see the positive
   * test above) -- route through ND_displacement_vector3's 'displacement'
   * instead so this actually exercises read_vector3_output()'s space-check
   * rejection rather than the unrelated normalmap-connection gate. */
  pxr::UsdShadeShader displacement = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Displacement"));
  displacement.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_displacement_vector3")));
  ASSERT_TRUE(displacement.CreateInput(pxr::TfToken("displacement"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(normal.ConnectableAPI(), pxr::TfToken("out")));
  displacement.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateDisplacementOutput(mtlx_render_context)
                  .ConnectToSource(displacement.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  EXPECT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const auto normal_node = std::find_if(
      source.nodes.begin(), source.nodes.end(), [](const materialx::Node &n) {
        return n.nodedef == "ND_normal_vector3";
      });
  ASSERT_NE(normal_node, source.nodes.end());
  const auto space_input = normal_node->string_inputs.find("space");
  ASSERT_NE(space_input, normal_node->string_inputs.end());
  EXPECT_EQ(space_input->second, "object");
}

TEST(materialx_usdshade_reader, model_space_normal_reads_verbatim_and_lowers)
{
  materialx::Graph source;
  string error;
  bool read = false;
  model_space_normal_fixture("model", &source, &error, &read);
  ASSERT_TRUE(read) << error;
  const auto normal_node = std::find_if(source.nodes.begin(), source.nodes.end(), [](const auto &n) {
    return n.nodedef == "ND_normal_vector3";
  });
  ASSERT_NE(normal_node, source.nodes.end());
  EXPECT_EQ(normal_node->string_inputs.at("space"), "model");
  EXPECT_TRUE(materialx::validate(source));
}

TEST(materialx_usdshade_reader, rejects_unknown_space_normal_without_mutating_graph)
{
  materialx::Graph source;
  source.nodes.push_back({"sentinel", "unsupported"});
  string error;
  bool read = true;
  model_space_normal_fixture("tangent", &source, &error, &read);
  EXPECT_FALSE(read);
  EXPECT_NE(error.find("is not a MaterialX geometric space"), string::npos) << error;
  ASSERT_EQ(source.nodes.size(), 1);
  EXPECT_EQ(source.nodes[0].name, "sentinel");
}

/* ND_position_vector3 defaults `space` to "object" per its nodedef
 * (stdlib_defs.mtlx: `<input name="space" type="string" value="object" .../>`)
 * when the input is not authored at all -- so an unauthored space must lower
 * as object space, matching MaterialX's own default. */
TEST(materialx_usdshade_reader, lowers_position_with_unauthored_default_object_space)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(1.0f);

  pxr::UsdShadeShader position = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/DefaultSpacePosition"));
  position.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_position_vector3")));
  position.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);

  /* geometry_normal is gated to ND_normalmap_float only (see the positive
   * test above) -- route through ND_displacement_vector3's 'displacement'
   * instead so this actually exercises read_vector3_output()'s space-check
   * rejection rather than the unrelated normalmap-connection gate. */
  pxr::UsdShadeShader displacement = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Displacement"));
  displacement.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_displacement_vector3")));
  ASSERT_TRUE(displacement.CreateInput(pxr::TfToken("displacement"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(position.ConnectableAPI(), pxr::TfToken("out")));
  displacement.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateDisplacementOutput(mtlx_render_context)
                  .ConnectToSource(displacement.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  EXPECT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const auto position_node = std::find_if(
      source.nodes.begin(), source.nodes.end(), [](const materialx::Node &n) {
        return n.nodedef == "ND_position_vector3";
      });
  ASSERT_NE(position_node, source.nodes.end());
  const auto space_input = position_node->string_inputs.find("space");
  ASSERT_NE(space_input, position_node->string_inputs.end());
  EXPECT_EQ(space_input->second, "object");
}

/* geometric_primvar_source_admission continuation: ND_UsdPrimvarReader_float/
 * _vector2/_vector3 (usd_preview_surface.mtlx) lower to a Cycles
 * AttributeNode reading the literal 'varname' primvar -- the same generic
 * node ND_geompropvalue_float/_color3/_color4 already reuse. */
TEST(materialx_usdshade_reader, reads_and_lowers_usdprimvarreader_float_vector2_vector3)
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

  pxr::UsdShadeShader float_reader = shader("FloatAttr");
  float_reader.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_UsdPrimvarReader_float")));
  float_reader.CreateInput(pxr::TfToken("varname"), pxr::SdfValueTypeNames->String)
      .Set(string("roughness_primvar"));
  float_reader.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(float_reader.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader vector2_reader = shader("Vector2Attr");
  vector2_reader.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_UsdPrimvarReader_vector2")));
  vector2_reader.CreateInput(pxr::TfToken("varname"), pxr::SdfValueTypeNames->String)
      .Set(string("uv_primvar"));
  vector2_reader.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader magnitude = shader("Vector2Magnitude");
  magnitude.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_magnitude_vector2")));
  magnitude.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(magnitude.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(vector2_reader.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_metalness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(magnitude.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader vector3_reader = shader("Vector3Attr");
  vector3_reader.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_UsdPrimvarReader_vector3")));
  vector3_reader.CreateInput(pxr::TfToken("varname"), pxr::SdfValueTypeNames->String)
      .Set(string("normal_primvar"));
  vector3_reader.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader displacement = shader("Displacement");
  displacement.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_displacement_vector3")));
  ASSERT_TRUE(displacement.CreateInput(pxr::TfToken("displacement"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(vector3_reader.ConnectableAPI(), pxr::TfToken("out")));
  displacement.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateDisplacementOutput(mtlx_render_context)
                  .ConnectToSource(displacement.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;

  const auto find_node = [&](const char *name) -> const materialx::Node & {
    const auto it = std::find_if(
        source.nodes.begin(), source.nodes.end(), [&](const materialx::Node &node) {
          return node.name == name;
        });
    EXPECT_NE(it, source.nodes.end());
    return *it;
  };
  const materialx::Node &float_node = find_node("FloatAttr");
  EXPECT_EQ(float_node.nodedef, "ND_UsdPrimvarReader_float");
  EXPECT_EQ(float_node.string_inputs.at("varname"), "roughness_primvar");
  EXPECT_EQ(float_node.outputs.at("out"), materialx::Type::Float);
  const materialx::Node &vector2_node = find_node("Vector2Attr");
  EXPECT_EQ(vector2_node.nodedef, "ND_UsdPrimvarReader_vector2");
  EXPECT_EQ(vector2_node.string_inputs.at("varname"), "uv_primvar");
  EXPECT_EQ(vector2_node.outputs.at("out"), materialx::Type::Vector2);
  const materialx::Node &vector3_node = find_node("Vector3Attr");
  EXPECT_EQ(vector3_node.nodedef, "ND_UsdPrimvarReader_vector3");
  EXPECT_EQ(vector3_node.string_inputs.at("varname"), "normal_primvar");
  EXPECT_EQ(vector3_node.outputs.at("out"), materialx::Type::Vector3);

  ASSERT_TRUE(source.has_displacement);
  EXPECT_TRUE(source.displacement_is_vector3);
  EXPECT_TRUE(source.displacement_vector3.is_linked);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  AttributeNode *float_attr = nullptr;
  AttributeNode *vector2_attr = nullptr;
  AttributeNode *vector3_attr = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    float_attr = node->name == "FloatAttr" ? dynamic_cast<AttributeNode *>(node) : float_attr;
    vector2_attr = node->name == "Vector2Attr" ? dynamic_cast<AttributeNode *>(node) : vector2_attr;
    vector3_attr = node->name == "Vector3Attr" ? dynamic_cast<AttributeNode *>(node) : vector3_attr;
  }
  ASSERT_NE(float_attr, nullptr);
  EXPECT_EQ(float_attr->get_attribute(), ustring("roughness_primvar"));
  ASSERT_NE(vector2_attr, nullptr);
  EXPECT_EQ(vector2_attr->get_attribute(), ustring("uv_primvar"));
  ASSERT_NE(vector3_attr, nullptr);
  EXPECT_EQ(vector3_attr->get_attribute(), ustring("normal_primvar"));
}

TEST(materialx_usdshade_reader, usdprimvarreader_typed_unassigned_fallback_uses_nodedef_zero)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/PrimvarDefaults"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };

  pxr::UsdShadeShader surface = shader(
      "Surface", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
  pxr::UsdShadeShader scalar = shader(
      "Scalar", "ND_UsdPrimvarReader_float", pxr::SdfValueTypeNames->Float);
  scalar.CreateInput(pxr::TfToken("varname"), pxr::SdfValueTypeNames->String).Set("missing_float");
  scalar.CreateInput(pxr::TfToken("fallback"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(scalar.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader uv = shader(
      "UV", "ND_UsdPrimvarReader_vector2", pxr::SdfValueTypeNames->Float2);
  uv.CreateInput(pxr::TfToken("varname"), pxr::SdfValueTypeNames->String).Set("missing_uv");
  uv.CreateInput(pxr::TfToken("fallback"), pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader uv_color = shader(
      "UVColor", "ND_convert_vector2_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(uv_color.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(uv.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(uv_color.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader vector = shader(
      "Vector", "ND_UsdPrimvarReader_vector3", pxr::SdfValueTypeNames->Float3);
  vector.CreateInput(pxr::TfToken("varname"), pxr::SdfValueTypeNames->String).Set("missing_vector");
  vector.CreateInput(pxr::TfToken("fallback"), pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader vector_color = shader(
      "VectorColor", "ND_convert_vector3_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(vector_color.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(vector.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("coat_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(vector_color.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  for (const char *name : {"Scalar", "UV", "Vector"}) {
    const auto it = std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const materialx::Node &node) {
      return node.name == name;
    });
    ASSERT_NE(it, graph.nodes.end());
    EXPECT_TRUE(it->fallback_inputs.empty());
    EXPECT_TRUE(it->fallback_vector2_inputs.empty());
    EXPECT_TRUE(it->fallback_vector3_inputs.empty());
  }
  ShaderGraph lowered;
  EXPECT_TRUE(materialx::lower(graph, &lowered));
}

TEST(materialx_usdshade_reader, usdprimvarreader_default_rejects_wrong_type_and_dangling_connection)
{
  for (const bool wrong_type : {true, false}) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    ASSERT_TRUE(stage);
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/BadPrimvarDefault"));
    pxr::UsdShadeShader reader = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken("Reader")));
    reader.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_UsdPrimvarReader_float")));
    reader.CreateInput(pxr::TfToken("varname"), pxr::SdfValueTypeNames->String).Set("missing");
    pxr::UsdShadeInput fallback = reader.CreateInput(
        pxr::TfToken("fallback"),
        wrong_type ? pxr::SdfValueTypeNames->Float2 : pxr::SdfValueTypeNames->Float);
    if (!wrong_type) {
      ASSERT_TRUE(fallback.Set(0.25f));
      ASSERT_TRUE(fallback.GetAttr().SetConnections({pxr::SdfPath("/Missing.outputs:out")}));
    }
    reader.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
    pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
        stage, material.GetPath().AppendChild(pxr::TfToken("Surface")));
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(reader.ConnectableAPI(), pxr::TfToken("out")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
    materialx::Graph graph;
    string error;
    EXPECT_FALSE(materialx::read_usdshade_graph(material, &graph, &error));
    EXPECT_FALSE(error.empty());
  }
}

/* geometric_primvar_source_admission continuation: ND_geomcolor_float/
 * _color3/_color4 carry only an integer color-set index. The reader resolves
 * that to the same named AttributeNode path used by ND_geompropvalue_* so the
 * native Cycles lowerer reads Blender/USD displayColor primvars instead of
 * substituting constants. */
TEST(materialx_usdshade_reader, reads_and_lowers_geomcolor_float_color3_color4)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/GeomColor"));
  const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
    pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
        stage, pxr::SdfPath("/Looks/GeomColor").AppendChild(pxr::TfToken(name)));
    node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
    node.CreateOutput(pxr::TfToken("out"), type);
    return node;
  };

  pxr::UsdShadeShader surface = shader(
      "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader float_color = shader(
      "FloatGeomColor", "ND_geomcolor_float", pxr::SdfValueTypeNames->Float);
  float_color.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(1);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("specular_roughness"),
                                  pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(float_color.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader color3 = shader(
      "Color3GeomColor", "ND_geomcolor_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color3.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader color4 = shader(
      "Color4GeomColor", "ND_geomcolor_color4", pxr::SdfValueTypeNames->Color4f);
  color4.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(2);
  pxr::UsdShadeShader color4_to_color3 = shader(
      "Color4ToColor3", "ND_convert_color4_color3", pxr::SdfValueTypeNames->Color3f);
  ASSERT_TRUE(color4_to_color3.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                  .ConnectToSource(color4.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color4_to_color3.ConnectableAPI(), pxr::TfToken("out")));

  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;

  const auto find_node = [&](const char *name) -> const materialx::Node & {
    const auto it = std::find_if(
        source.nodes.begin(), source.nodes.end(), [&](const materialx::Node &node) {
          return node.name == name;
        });
    EXPECT_NE(it, source.nodes.end());
    return *it;
  };
  const materialx::Node &float_node = find_node("FloatGeomColor");
  EXPECT_EQ(float_node.nodedef, "ND_geompropvalue_float");
  EXPECT_EQ(float_node.string_inputs.at("geomprop"), "displayColor1");
  EXPECT_EQ(float_node.outputs.at("out"), materialx::Type::Float);
  const materialx::Node &color3_node = find_node("Color3GeomColor");
  EXPECT_EQ(color3_node.nodedef, "ND_geompropvalue_color3");
  EXPECT_EQ(color3_node.string_inputs.at("geomprop"), "displayColor");
  EXPECT_EQ(color3_node.outputs.at("out"), materialx::Type::Color3);
  const materialx::Node &color4_node = find_node("Color4GeomColor");
  EXPECT_EQ(color4_node.nodedef, "ND_geompropvalue_color4");
  EXPECT_EQ(color4_node.string_inputs.at("geomprop"), "displayColor2");
  EXPECT_EQ(color4_node.outputs.at("out"), materialx::Type::Color4);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  std::unordered_map<string, AttributeNode *> attributes;
  for (ShaderNode *node : lowered.nodes) {
    if (AttributeNode *attribute = dynamic_cast<AttributeNode *>(node)) {
      attributes[node->name.string()] = attribute;
    }
  }
  ASSERT_NE(attributes["FloatGeomColor"], nullptr);
  EXPECT_EQ(attributes["FloatGeomColor"]->get_attribute(), ustring("displayColor1"));
  ASSERT_NE(attributes["Color3GeomColor"], nullptr);
  EXPECT_EQ(attributes["Color3GeomColor"]->get_attribute(), ustring("displayColor"));
  ASSERT_NE(attributes["Color4GeomColor"], nullptr);
  EXPECT_EQ(attributes["Color4GeomColor"]->get_attribute(), ustring("displayColor2"));
}

/* A geomcolor 'index' linked
 * to a uniform exact ND_constant_integer folds to that color-set index; other
 * producers and negative constants stay refused. */
TEST(materialx_usdshade_reader, geomcolor_index_linked_constant_integer_folds)
{
  const auto build = [](const int constant, const char *producer_id, const bool color3,
                        materialx::Graph *source, string *error) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    const pxr::SdfPath root("/Looks/GeomColorLinked");
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
    const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
      pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(stage,
                                                             root.AppendChild(pxr::TfToken(name)));
      node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      node.CreateOutput(pxr::TfToken("out"), type);
      return node;
    };
    pxr::UsdShadeShader surface = shader(
        "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
    pxr::UsdShadeShader index = shader("Index", producer_id, pxr::SdfValueTypeNames->Int);
    if (string(producer_id) == "ND_constant_integer") {
      index.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Int).Set(constant);
    }
    else {
      index.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Int).Set(constant);
      index.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Int).Set(0);
    }
    pxr::UsdShadeShader geom = shader("GeomColor",
                                      color3 ? "ND_geomcolor_color3" : "ND_geomcolor_float",
                                      color3 ? pxr::SdfValueTypeNames->Color3f :
                                               pxr::SdfValueTypeNames->Float);
    EXPECT_TRUE(geom.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int)
                    .ConnectToSource(index.ConnectableAPI(), pxr::TfToken("out")));
    EXPECT_TRUE(surface
                    .CreateInput(pxr::TfToken(color3 ? "base_color" : "specular_roughness"),
                                 color3 ? pxr::SdfValueTypeNames->Color3f :
                                          pxr::SdfValueTypeNames->Float)
                    .ConnectToSource(geom.ConnectableAPI(), pxr::TfToken("out")));
    EXPECT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
    return materialx::read_usdshade_graph(material, source, error);
  };
  const auto geomprop_of = [](const materialx::Graph &graph) -> string {
    for (const materialx::Node &node : graph.nodes) {
      if (node.name == "GeomColor") {
        return node.string_inputs.at("geomprop");
      }
    }
    return "<missing>";
  };

  for (const bool color3 : {false, true}) {
    for (const int constant : {0, 1, 3}) {
      materialx::Graph source;
      string error;
      ASSERT_TRUE(build(constant, "ND_constant_integer", color3, &source, &error)) << error;
      EXPECT_EQ(geomprop_of(source),
                constant == 0 ? string("displayColor") :
                                "displayColor" + std::to_string(constant));
      ShaderGraph lowered;
      ASSERT_TRUE(materialx::lower(source, &lowered));
      bool found = false;
      for (ShaderNode *node : lowered.nodes) {
        if (AttributeNode *attribute = dynamic_cast<AttributeNode *>(node)) {
          if (node->name == "GeomColor") {
            found = true;
            EXPECT_EQ(attribute->get_attribute(), ustring(geomprop_of(source)));
          }
        }
      }
      EXPECT_TRUE(found);
    }
    {
      materialx::Graph source;
      string error;
      EXPECT_FALSE(build(-1, "ND_constant_integer", color3, &source, &error));
      EXPECT_NE(error.find("linked index requires exact uniform non-negative ConstantInteger"),
                string::npos)
          << error;
    }
    {
      materialx::Graph source;
      string error;
      EXPECT_FALSE(build(1, "ND_add_integer", color3, &source, &error));
      EXPECT_FALSE(error.empty());
    }
  }
}

/* ND_geomcolor_color4 'index' takes the same read_geomcolor_index() admission
 * as _float and _color3: a literal non-negative Int, or a link to a uniform
 * exact ND_constant_integer folded at read time (the
 * uniform-constant-linked-selector mode). Non-uniform, non-constant, negative
 * and mistyped indices stay refused. */
TEST(materialx_usdshade_reader, geomcolor_color4_index_linked_uniform_constant_integer_folds)
{
  enum class IndexMode {
    LINKED_CONSTANT,
    LINKED_ADD,
    LINKED_TIME_SAMPLED_CONSTANT,
    LINKED_AND_TIME_SAMPLED_INDEX,
    LITERAL,
    LITERAL_FLOAT
  };
  const auto build = [](const IndexMode mode, const int constant, materialx::Graph *source,
                        string *error) {
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    const pxr::SdfPath root("/Looks/GeomColor4Linked");
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
    const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
      pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(stage,
                                                             root.AppendChild(pxr::TfToken(name)));
      node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      node.CreateOutput(pxr::TfToken("out"), type);
      return node;
    };
    pxr::UsdShadeShader surface = shader(
        "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
    pxr::UsdShadeShader geom = shader(
        "GeomColor", "ND_geomcolor_color4", pxr::SdfValueTypeNames->Color4f);
    if (mode == IndexMode::LITERAL) {
      geom.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(constant);
    }
    else if (mode == IndexMode::LITERAL_FLOAT) {
      geom.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Float)
          .Set(float(constant));
    }
    else {
      const bool add = mode == IndexMode::LINKED_ADD;
      pxr::UsdShadeShader index = shader(
          "Index", add ? "ND_add_integer" : "ND_constant_integer", pxr::SdfValueTypeNames->Int);
      if (add) {
        index.CreateInput(pxr::TfToken("in1"), pxr::SdfValueTypeNames->Int).Set(constant);
        index.CreateInput(pxr::TfToken("in2"), pxr::SdfValueTypeNames->Int).Set(0);
      }
      else {
        pxr::UsdShadeInput value = index.CreateInput(pxr::TfToken("value"),
                                                     pxr::SdfValueTypeNames->Int);
        if (mode == IndexMode::LINKED_TIME_SAMPLED_CONSTANT) {
          value.Set(constant, pxr::UsdTimeCode(1.0));
          value.Set(constant + 1, pxr::UsdTimeCode(2.0));
        }
        else {
          value.Set(constant);
        }
      }
      pxr::UsdShadeInput index_input = geom.CreateInput(pxr::TfToken("index"),
                                                        pxr::SdfValueTypeNames->Int);
      EXPECT_TRUE(index_input.ConnectToSource(index.ConnectableAPI(), pxr::TfToken("out")));
      if (mode == IndexMode::LINKED_AND_TIME_SAMPLED_INDEX) {
        index_input.Set(constant, pxr::UsdTimeCode(1.0));
        index_input.Set(constant + 1, pxr::UsdTimeCode(2.0));
      }
    }
    pxr::UsdShadeShader to_color3 = shader(
        "Color4ToColor3", "ND_convert_color4_color3", pxr::SdfValueTypeNames->Color3f);
    EXPECT_TRUE(to_color3.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                    .ConnectToSource(geom.ConnectableAPI(), pxr::TfToken("out")));
    EXPECT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                    .ConnectToSource(to_color3.ConnectableAPI(), pxr::TfToken("out")));
    EXPECT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
    return materialx::read_usdshade_graph(material, source, error);
  };
  const auto geom_node = [](const materialx::Graph &graph) -> const materialx::Node * {
    for (const materialx::Node &node : graph.nodes) {
      if (node.name == "GeomColor") {
        return &node;
      }
    }
    return nullptr;
  };

  for (const IndexMode mode : {IndexMode::LINKED_CONSTANT, IndexMode::LITERAL}) {
    for (const int constant : {0, 1, 3}) {
      materialx::Graph source;
      string error;
      ASSERT_TRUE(build(mode, constant, &source, &error)) << error;
      const materialx::Node *node = geom_node(source);
      ASSERT_NE(node, nullptr);
      const string expected = constant == 0 ? string("displayColor") :
                                              "displayColor" + std::to_string(constant);
      EXPECT_EQ(node->nodedef, "ND_geompropvalue_color4");
      EXPECT_EQ(node->string_inputs.at("geomprop"), expected);
      EXPECT_EQ(node->outputs.at("out"), materialx::Type::Color4);
      ShaderGraph lowered;
      ASSERT_TRUE(materialx::lower(source, &lowered));
      bool found = false;
      for (ShaderNode *shader_node : lowered.nodes) {
        if (AttributeNode *attribute = dynamic_cast<AttributeNode *>(shader_node)) {
          if (shader_node->name == "GeomColor") {
            found = true;
            EXPECT_EQ(attribute->get_attribute(), ustring(expected));
          }
        }
      }
      EXPECT_TRUE(found);
    }
  }

  {
    materialx::Graph source;
    string error;
    EXPECT_FALSE(build(IndexMode::LINKED_CONSTANT, -1, &source, &error));
    EXPECT_NE(error.find("ND_geomcolor_color4 linked index requires exact uniform non-negative "
                         "ConstantInteger"),
              string::npos)
        << error;
  }
  for (const IndexMode mode : {IndexMode::LINKED_ADD,
                               IndexMode::LINKED_TIME_SAMPLED_CONSTANT,
                               IndexMode::LINKED_AND_TIME_SAMPLED_INDEX})
  {
    materialx::Graph source;
    string error;
    EXPECT_FALSE(build(mode, 1, &source, &error)) << int(mode);
    EXPECT_NE(error.find("ND_geomcolor_color4 linked index requires exact uniform non-negative "
                         "ConstantInteger"),
              string::npos)
        << int(mode) << ": " << error;
  }
  for (const IndexMode mode : {IndexMode::LITERAL, IndexMode::LITERAL_FLOAT}) {
    materialx::Graph source;
    string error;
    EXPECT_FALSE(build(mode, mode == IndexMode::LITERAL ? -1 : 1, &source, &error)) << int(mode);
    EXPECT_NE(error.find("ND_geomcolor_color4 'index' must be a literal non-negative integer"),
              string::npos)
        << int(mode) << ": " << error;
  }
}

/* Measured regression (zero-alpha and fourth-component reads): an absent
 * ND_geomcolor_color4 set must yield the nodedef output default
 * (stdlib_defs.mtlx 1.39.4: default="0.0, 0.0, 0.0, 0.0"), not Cycles'
 * missing-attribute sentinel whose Alpha is 1. The reader records that default
 * as the folded ND_geompropvalue_color4 fallback, for a literal and a linked
 * uniform-constant index alike, and lower() turns it into an AttributeNode
 * fallback of exactly (0, 0, 0) / alpha 0. The kernel side (absent -> 0,
 * present -> raw RGBA) is in materialx_principled_kernel_test.cpp. */
TEST(materialx_usdshade_reader, geomcolor_color4_absent_set_falls_back_to_nodedef_default)
{
  auto bits = [](const float v) { return std::bit_cast<uint32_t>(v); };
  for (const bool linked : {false, true}) {
    for (const int constant : {0, 2}) {
      SCOPED_TRACE(testing::Message() << "linked " << linked << " index " << constant);
      const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
      const pxr::SdfPath root("/Looks/GeomColor4Absent");
      const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
      const auto shader = [&](const char *name, const char *id,
                              const pxr::SdfValueTypeName &type) {
        pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
            stage, root.AppendChild(pxr::TfToken(name)));
        node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
        node.CreateOutput(pxr::TfToken("out"), type);
        return node;
      };
      pxr::UsdShadeShader geom = shader(
          "GeomColor", "ND_geomcolor_color4", pxr::SdfValueTypeNames->Color4f);
      if (linked) {
        pxr::UsdShadeShader index = shader(
            "Index", "ND_constant_integer", pxr::SdfValueTypeNames->Int);
        index.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Int).Set(constant);
        ASSERT_TRUE(geom.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int)
                        .ConnectToSource(index.ConnectableAPI(), pxr::TfToken("out")));
      }
      else {
        geom.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(constant);
      }
      pxr::UsdShadeShader extract = shader(
          "Extract", "ND_extract_color4", pxr::SdfValueTypeNames->Float);
      extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
      ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                      .ConnectToSource(geom.ConnectableAPI(), pxr::TfToken("out")));
      pxr::UsdShadeShader surface = shader(
          "Surface", "ND_convert_float_surfaceshader", pxr::SdfValueTypeNames->Token);
      ASSERT_TRUE(surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                      .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
      ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                      .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

      materialx::Graph source;
      string error;
      ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
      const auto node = std::find_if(
          source.nodes.begin(), source.nodes.end(), [](const materialx::Node &candidate) {
            return candidate.name == "GeomColor";
          });
      ASSERT_NE(node, source.nodes.end());
      const string expected = constant == 0 ? string("displayColor") :
                                              "displayColor" + std::to_string(constant);
      EXPECT_EQ(node->nodedef, "ND_geompropvalue_color4");
      EXPECT_EQ(node->string_inputs.at("geomprop"), expected);
      EXPECT_TRUE(node->links.empty());
      EXPECT_TRUE(node->int_inputs.empty());
      ASSERT_EQ(node->fallback_float4_inputs.size(), 1u);
      const auto fallback = node->fallback_float4_inputs.find("out");
      ASSERT_NE(fallback, node->fallback_float4_inputs.end());
      EXPECT_EQ(bits(fallback->second.x), 0u);
      EXPECT_EQ(bits(fallback->second.y), 0u);
      EXPECT_EQ(bits(fallback->second.z), 0u);
      EXPECT_EQ(bits(fallback->second.w), 0u);
      EXPECT_TRUE(node->fallback_inputs.empty() && node->fallback_color3_inputs.empty() &&
                  node->fallback_vector4_inputs.empty());
      ASSERT_TRUE(materialx::validate(source));

      ShaderGraph lowered;
      ASSERT_TRUE(materialx::lower(source, &lowered, &error)) << error;
      AttributeNode *attribute = nullptr;
      for (ShaderNode *candidate : lowered.nodes) {
        if (candidate->name == "GeomColor") {
          attribute = dynamic_cast<AttributeNode *>(candidate);
        }
      }
      ASSERT_NE(attribute, nullptr);
      EXPECT_EQ(attribute->get_attribute(), ustring(expected));
      EXPECT_TRUE(attribute->get_use_materialx_exact());
      EXPECT_TRUE(attribute->get_use_fallback());
      EXPECT_EQ(bits(attribute->get_fallback_color().x), 0u);
      EXPECT_EQ(bits(attribute->get_fallback_color().y), 0u);
      EXPECT_EQ(bits(attribute->get_fallback_color().z), 0u);
      EXPECT_EQ(bits(attribute->get_fallback_alpha()), 0u);
      /* extract(index 3) reads this same node's Alpha socket. */
      EXPECT_FALSE(attribute->output("Alpha")->links.empty());
    }
  }
}

/* A four-component attribute reader with NO authored default must
 * record its NodeDef default (0, 0, 0, 0) as the fallback -- stdlib_defs.mtlx
 * 1.39.4 ND_geompropvalue_color4 / ND_geompropvalue_vector4 'default', and
 * usd_preview_surface.mtlx ND_UsdPrimvarReader_vector4 'fallback'. Without it
 * the lowered AttributeNode has no fallback and an absent primvar reads Cycles'
 * missing-attribute sentinel, whose fourth component (Alpha) is 1. An authored
 * default still wins. The kernel side is in materialx_principled_kernel_test.cpp. */
TEST(materialx_usdshade_reader, four_component_reader_without_default_records_nodedef_default)
{
  auto bits = [](const float v) { return std::bit_cast<uint32_t>(v); };
  struct Case {
    const char *nodedef;
    const char *name_input;
    const char *default_input;
    bool color4;
  };
  const Case cases[] = {
      {"ND_geompropvalue_color4", "geomprop", "default", true},
      {"ND_geompropvalue_vector4", "geomprop", "default", false},
      {"ND_UsdPrimvarReader_vector4", "varname", "fallback", false},
  };
  const float4 authored = make_float4(0.5f, -0.25f, 2.0f, 0.75f);
  for (const Case &c : cases) {
    for (const bool author_default : {false, true}) {
      SCOPED_TRACE(testing::Message() << c.nodedef << " authored default " << author_default);
      const pxr::SdfValueTypeName type = c.color4 ? pxr::SdfValueTypeNames->Color4f :
                                                    pxr::SdfValueTypeNames->Float4;
      const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
      const pxr::SdfPath root("/Looks/FourComponentNoDefault");
      const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(stage, root);
      const auto shader = [&](const char *name, const char *id,
                              const pxr::SdfValueTypeName &output_type) {
        pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
            stage, root.AppendChild(pxr::TfToken(name)));
        node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
        node.CreateOutput(pxr::TfToken("out"), output_type);
        return node;
      };
      pxr::UsdShadeShader reader = shader("Reader", c.nodedef, type);
      reader.CreateInput(pxr::TfToken(c.name_input), pxr::SdfValueTypeNames->String)
          .Set(string("materialx_absent_primvar"));
      if (author_default) {
        reader.CreateInput(pxr::TfToken(c.default_input), type)
            .Set(pxr::GfVec4f(authored.x, authored.y, authored.z, authored.w));
      }
      pxr::UsdShadeShader extract = shader(
          "Extract", c.color4 ? "ND_extract_color4" : "ND_extract_vector4",
          pxr::SdfValueTypeNames->Float);
      extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
      ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), type)
                      .ConnectToSource(reader.ConnectableAPI(), pxr::TfToken("out")));
      pxr::UsdShadeShader surface = shader(
          "Surface", "ND_convert_float_surfaceshader", pxr::SdfValueTypeNames->Token);
      ASSERT_TRUE(surface.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float)
                      .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
      ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                      .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

      materialx::Graph source;
      string error;
      ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
      const auto node = std::find_if(
          source.nodes.begin(), source.nodes.end(), [](const materialx::Node &candidate) {
            return candidate.name == "Reader";
          });
      ASSERT_NE(node, source.nodes.end());
      EXPECT_EQ(node->nodedef, c.nodedef);
      EXPECT_EQ(node->string_inputs.at(c.name_input), "materialx_absent_primvar");
      EXPECT_TRUE(node->links.empty());
      const auto &recorded = c.color4 ? node->fallback_float4_inputs :
                                        node->fallback_vector4_inputs;
      const auto &other = c.color4 ? node->fallback_vector4_inputs :
                                     node->fallback_float4_inputs;
      ASSERT_EQ(recorded.size(), 1u);
      const auto fallback = recorded.find("out");
      ASSERT_NE(fallback, recorded.end());
      const float4 expected = author_default ? authored : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      EXPECT_EQ(bits(fallback->second.x), bits(expected.x));
      EXPECT_EQ(bits(fallback->second.y), bits(expected.y));
      EXPECT_EQ(bits(fallback->second.z), bits(expected.z));
      EXPECT_EQ(bits(fallback->second.w), bits(expected.w));
      EXPECT_TRUE(other.empty() && node->fallback_inputs.empty() &&
                  node->fallback_color3_inputs.empty() && node->fallback_vector2_inputs.empty() &&
                  node->fallback_vector3_inputs.empty() && node->fallback_int_inputs.empty());
      ASSERT_TRUE(materialx::validate(source));

      ShaderGraph lowered;
      ASSERT_TRUE(materialx::lower(source, &lowered, &error)) << error;
      AttributeNode *attribute = nullptr;
      for (ShaderNode *candidate : lowered.nodes) {
        if (candidate->name == "Reader") {
          attribute = dynamic_cast<AttributeNode *>(candidate);
        }
      }
      ASSERT_NE(attribute, nullptr);
      EXPECT_EQ(attribute->get_attribute(), ustring("materialx_absent_primvar"));
      EXPECT_TRUE(attribute->get_use_materialx_exact());
      EXPECT_TRUE(attribute->get_use_fallback());
      EXPECT_EQ(bits(attribute->get_fallback_color().x), bits(expected.x));
      EXPECT_EQ(bits(attribute->get_fallback_color().y), bits(expected.y));
      EXPECT_EQ(bits(attribute->get_fallback_color().z), bits(expected.z));
      EXPECT_EQ(bits(attribute->get_fallback_alpha()), bits(expected.w));
      /* extract(index 3) reads this same node's Alpha socket. */
      EXPECT_FALSE(attribute->output("Alpha")->links.empty());
    }
  }
}

TEST(materialx_usdshade_reader, reads_geomprop_and_primvar_fallback_inputs)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/Fallbacks"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader scalar = shader("Scalar");
  scalar.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_float")));
  scalar.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set("missing_float");
  scalar.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Float).Set(0.625f);
  scalar.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);

  pxr::UsdShadeShader texcoord = shader("Texcoord");
  texcoord.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_vector2")));
  texcoord.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set("missing_uv");
  texcoord.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.5f, 0.25f));
  texcoord.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader texcoord_color = shader("TexcoordColor");
  texcoord_color.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector2_color3")));
  ASSERT_TRUE(texcoord_color.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(texcoord.ConnectableAPI(), pxr::TfToken("out")));
  texcoord_color.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  pxr::UsdShadeShader color = shader("Color");
  color.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_geompropvalue_color3")));
  color.CreateInput(pxr::TfToken("geomprop"), pxr::SdfValueTypeNames->String).Set("missing_color");
  color.CreateInput(pxr::TfToken("default"), pxr::SdfValueTypeNames->Color3f)
      .Set(pxr::GfVec3f(0.1f, 0.2f, 0.3f));
  color.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  pxr::UsdShadeShader primvar_scalar = shader("PrimvarScalar");
  primvar_scalar.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_UsdPrimvarReader_float")));
  primvar_scalar.CreateInput(pxr::TfToken("varname"), pxr::SdfValueTypeNames->String)
      .Set("missing_primvar_float");
  primvar_scalar.CreateInput(pxr::TfToken("fallback"), pxr::SdfValueTypeNames->Float)
      .Set(0.375f);
  primvar_scalar.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);

  pxr::UsdShadeShader primvar_texcoord = shader("PrimvarTexcoord");
  primvar_texcoord.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_UsdPrimvarReader_vector2")));
  primvar_texcoord.CreateInput(pxr::TfToken("varname"), pxr::SdfValueTypeNames->String)
      .Set("missing_primvar_uv");
  primvar_texcoord.CreateInput(pxr::TfToken("fallback"), pxr::SdfValueTypeNames->Float2)
      .Set(pxr::GfVec2f(0.75f, 0.125f));
  primvar_texcoord.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader primvar_texcoord_color = shader("PrimvarTexcoordColor");
  primvar_texcoord_color.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector2_color3")));
  ASSERT_TRUE(primvar_texcoord_color.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(primvar_texcoord.ConnectableAPI(), pxr::TfToken("out")));
  primvar_texcoord_color.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  pxr::UsdShadeShader primvar_vector = shader("PrimvarVector");
  primvar_vector.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_UsdPrimvarReader_vector3")));
  primvar_vector.CreateInput(pxr::TfToken("varname"), pxr::SdfValueTypeNames->String)
      .Set("missing_primvar_vector");
  primvar_vector.CreateInput(pxr::TfToken("fallback"), pxr::SdfValueTypeNames->Float3)
      .Set(pxr::GfVec3f(0.8f, 0.7f, 0.6f));
  primvar_vector.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader primvar_vector_color = shader("PrimvarVectorColor");
  primvar_vector_color.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_vector3_color3")));
  ASSERT_TRUE(primvar_vector_color.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(primvar_vector.ConnectableAPI(), pxr::TfToken("out")));
  primvar_vector_color.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);

  pxr::UsdShadeShader surface = shader("OpenPBR");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(scalar.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(color.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("emission_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(texcoord_color.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_metalness"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(primvar_scalar.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("coat_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(primvar_texcoord_color.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("fuzz_color"), pxr::SdfValueTypeNames->Color3f)
                  .ConnectToSource(primvar_vector_color.ConnectableAPI(), pxr::TfToken("out")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph graph;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &graph, &error)) << error;
  const auto find_node = [&](const char *name) {
    return std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const materialx::Node &node) {
      return node.name == name;
    });
  };
  const auto scalar_node = find_node("Scalar");
  ASSERT_NE(scalar_node, graph.nodes.end());
  EXPECT_FLOAT_EQ(scalar_node->fallback_inputs.at("out"), 0.625f);
  const auto texcoord_node = find_node("Texcoord");
  ASSERT_NE(texcoord_node, graph.nodes.end());
  EXPECT_EQ(texcoord_node->fallback_vector2_inputs.at("out"), make_float2(0.5f, 0.25f));
  const auto color_node = find_node("Color");
  ASSERT_NE(color_node, graph.nodes.end());
  EXPECT_EQ(color_node->fallback_color3_inputs.at("out"), make_float3(0.1f, 0.2f, 0.3f));
  const auto primvar_scalar_node = find_node("PrimvarScalar");
  ASSERT_NE(primvar_scalar_node, graph.nodes.end());
  EXPECT_FLOAT_EQ(primvar_scalar_node->fallback_inputs.at("out"), 0.375f);
  const auto primvar_texcoord_node = find_node("PrimvarTexcoord");
  ASSERT_NE(primvar_texcoord_node, graph.nodes.end());
  EXPECT_EQ(primvar_texcoord_node->fallback_vector2_inputs.at("out"),
            make_float2(0.75f, 0.125f));
  const auto primvar_vector_node = find_node("PrimvarVector");
  ASSERT_NE(primvar_vector_node, graph.nodes.end());
  EXPECT_EQ(primvar_vector_node->fallback_vector3_inputs.at("out"), make_float3(0.8f, 0.7f, 0.6f));

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(graph, &lowered));
}

/* geometric_primvar_source_admission continuation: ND_texcoord_vector2 is
 * aliased onto the existing ND_geompropvalue_vector2 UVMapNode lowering;
 * ND_texcoord_vector3 keeps its own nodedef id through to lower() and reuses
 * the same UVMapNode class, reading its native "UV" (Point/3-component)
 * output directly. Both map integer "index" to the renderer's standard/default
 * UV set for index 0, and to Blender's USD additional-set convention
 * ("st1"/...) for nonzero indices. */
TEST(materialx_usdshade_reader, reads_and_lowers_texcoord_vector2_and_vector3)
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

  pxr::UsdShadeShader texcoord2 = shader("Texcoord2");
  texcoord2.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_texcoord_vector2")));
  texcoord2.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(1);
  texcoord2.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float2);
  pxr::UsdShadeShader magnitude = shader("Vector2Magnitude");
  magnitude.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_magnitude_vector2")));
  magnitude.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float);
  ASSERT_TRUE(magnitude.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Float2)
                  .ConnectToSource(texcoord2.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                  .ConnectToSource(magnitude.ConnectableAPI(), pxr::TfToken("out")));

  pxr::UsdShadeShader texcoord3 = shader("Texcoord3");
  texcoord3.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_texcoord_vector3")));
  texcoord3.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);
  pxr::UsdShadeShader displacement = shader("Displacement");
  displacement.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_displacement_vector3")));
  ASSERT_TRUE(displacement.CreateInput(pxr::TfToken("displacement"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(texcoord3.ConnectableAPI(), pxr::TfToken("out")));
  displacement.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateDisplacementOutput(mtlx_render_context)
                  .ConnectToSource(displacement.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;

  const auto find_node = [&](const char *name) -> const materialx::Node & {
    const auto it = std::find_if(
        source.nodes.begin(), source.nodes.end(), [&](const materialx::Node &node) {
          return node.name == name;
        });
    EXPECT_NE(it, source.nodes.end());
    return *it;
  };
  /* index=1 texcoord aliases to ND_geompropvalue_vector2, so it is not
   * reachable under its own name "Texcoord2" -- find it via the magnitude
   * node's 'in' link instead, matching the mask_uv pattern used for
   * ND_geompropvalue_vector2 elsewhere in this file. */
  const materialx::Node &magnitude_node = find_node("Vector2Magnitude");
  EXPECT_EQ(magnitude_node.nodedef, "ND_magnitude_vector2");
  const materialx::Node &texcoord2_node = find_node(magnitude_node.links.at("in").source_node.c_str());
  EXPECT_EQ(texcoord2_node.nodedef, "ND_geompropvalue_vector2");
  EXPECT_EQ(texcoord2_node.string_inputs.at("geomprop"), "st1");

  texcoord2.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
  materialx::Graph primary_source;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &primary_source, &error)) << error;
  const auto primary_magnitude = std::find_if(
      primary_source.nodes.begin(), primary_source.nodes.end(), [&](const materialx::Node &node) {
        return node.name == "Vector2Magnitude";
      });
  ASSERT_NE(primary_magnitude, primary_source.nodes.end());
  const auto primary_texcoord = std::find_if(
      primary_source.nodes.begin(), primary_source.nodes.end(), [&](const materialx::Node &node) {
        return node.name == primary_magnitude->links.at("in").source_node;
      });
  ASSERT_NE(primary_texcoord, primary_source.nodes.end());
  EXPECT_EQ(primary_texcoord->nodedef, "ND_geompropvalue_vector2");
  EXPECT_EQ(primary_texcoord->string_inputs.at("geomprop"), "");

  texcoord2.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(1);

  const materialx::Node &texcoord3_node = find_node("Texcoord3");
  EXPECT_EQ(texcoord3_node.nodedef, "ND_texcoord_vector3");
  EXPECT_EQ(texcoord3_node.string_inputs.at("geomprop"), "");
  EXPECT_EQ(texcoord3_node.outputs.at("out"), materialx::Type::Vector3);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  UVMapNode *uv2 = nullptr;
  UVMapNode *uv3 = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    uv2 = node->name == texcoord2_node.name ? dynamic_cast<UVMapNode *>(node) : uv2;
    uv3 = node->name == "Texcoord3" ? dynamic_cast<UVMapNode *>(node) : uv3;
  }
  ASSERT_NE(uv2, nullptr);
  EXPECT_EQ(uv2->get_attribute(), ustring("st1"));
  ASSERT_NE(uv3, nullptr);
  EXPECT_EQ(uv3->get_attribute(), ustring(""));
}

/* geometric_primvar_source_admission continuation: ND_viewdirection_vector3
 * (nprlib_defs.mtlx) space="world" lowers to the NEGATED Cycles GeometryNode
 * "Incoming" (MaterialX V points camera -> surface, Incoming
 * points surface -> camera). */
TEST(materialx_usdshade_reader, reads_and_lowers_world_space_viewdirection)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(1.0f);

  pxr::UsdShadeShader view = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/View"));
  view.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_viewdirection_vector3")));
  view.CreateInput(pxr::TfToken("space"), pxr::SdfValueTypeNames->String).Set(string("world"));
  view.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);

  pxr::UsdShadeShader displacement = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Displacement"));
  displacement.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_displacement_vector3")));
  ASSERT_TRUE(displacement.CreateInput(pxr::TfToken("displacement"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(view.ConnectableAPI(), pxr::TfToken("out")));
  displacement.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateDisplacementOutput(mtlx_render_context)
                  .ConnectToSource(displacement.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const materialx::Node *view_node = nullptr;
  for (const materialx::Node &node : source.nodes) {
    view_node = node.nodedef == "ND_viewdirection_vector3" ? &node : view_node;
  }
  ASSERT_NE(view_node, nullptr);
  EXPECT_EQ(view_node->string_inputs.at("space"), "world");

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  VectorMathNode *negate = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    if (node->name == view_node->name) {
      negate = dynamic_cast<VectorMathNode *>(node);
    }
  }
  ASSERT_NE(negate, nullptr);
  EXPECT_EQ(negate->get_math_type(), NODE_VECTOR_MATH_SCALE);
  EXPECT_FLOAT_EQ(negate->get_scale(), -1.0f);
  ASSERT_NE(negate->input("Vector1")->link, nullptr);
  ShaderOutput *incoming = negate->input("Vector1")->link;
  if (dynamic_cast<ConvertNode *>(incoming->parent) != nullptr) {
    incoming = incoming->parent->inputs[0]->link;
  }
  ASSERT_NE(dynamic_cast<GeometryNode *>(incoming->parent), nullptr);
  EXPECT_EQ(incoming, incoming->parent->output("Incoming"));
}

/* geometric_primvar_source_admission continuation: ND_viewdirection_vector3
 * has no space parameter on Cycles' GeometryNode, so only space="world" has
 * a verified honest equivalent -- object/camera/etc. must fail closed rather
 * than silently returning the world-space value. */
TEST(materialx_usdshade_reader, rejects_non_world_space_viewdirection_without_mutating_graph)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial"));
  pxr::UsdShadeShader surface = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/OpenPBR"));
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
  surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(1.0f);

  pxr::UsdShadeShader view = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/View"));
  view.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_viewdirection_vector3")));
  view.CreateInput(pxr::TfToken("space"), pxr::SdfValueTypeNames->String).Set(string("camera"));
  view.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);

  pxr::UsdShadeShader displacement = pxr::UsdShadeShader::Define(
      stage, pxr::SdfPath("/Looks/TestMaterial/Displacement"));
  displacement.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_displacement_vector3")));
  ASSERT_TRUE(displacement.CreateInput(pxr::TfToken("displacement"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(view.ConnectableAPI(), pxr::TfToken("out")));
  displacement.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(mtlx_render_context)
                  .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateDisplacementOutput(mtlx_render_context)
                  .ConnectToSource(displacement.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  source.nodes.push_back({"sentinel", "unsupported"});
  string error;
  EXPECT_FALSE(materialx::read_usdshade_graph(material, &source, &error));
  EXPECT_NE(error.find("no honest native Cycles equivalent"), string::npos) << error;
  ASSERT_EQ(source.nodes.size(), 1);
  EXPECT_EQ(source.nodes[0].name, "sentinel");
}

TEST(materialx_usdshade_reader, reads_and_lowers_world_tangent_vector3)
{
  const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
  ASSERT_TRUE(stage);
  const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
      stage, pxr::SdfPath("/Looks/WorldTangent"));
  const auto shader = [&](const char *name) {
    return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
  };

  pxr::UsdShadeShader tangent = shader("WorldTangent");
  tangent.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_tangent_vector3")));
  tangent.CreateInput(pxr::TfToken("space"), pxr::SdfValueTypeNames->String).Set("world");
  tangent.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(1);
  tangent.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Float3);

  pxr::UsdShadeShader surface = shader("OpenPBR");
  surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
  surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(1.0f);
  surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  pxr::UsdShadeShader displacement = shader("Displacement");
  displacement.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_displacement_vector3")));
  ASSERT_TRUE(displacement.CreateInput(pxr::TfToken("displacement"), pxr::SdfValueTypeNames->Float3)
                  .ConnectToSource(tangent.ConnectableAPI(), pxr::TfToken("out")));
  displacement.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);

  const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
  ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));
  ASSERT_TRUE(material.CreateDisplacementOutput(context)
                  .ConnectToSource(displacement.ConnectableAPI(), pxr::TfToken("out")));

  materialx::Graph source;
  string error;
  ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
  const auto read_tangent = std::find_if(source.nodes.begin(), source.nodes.end(), [](const materialx::Node &node) {
    return node.name == "WorldTangent";
  });
  ASSERT_NE(read_tangent, source.nodes.end());
  EXPECT_EQ(read_tangent->nodedef, "ND_tangent_vector3");
  EXPECT_EQ(read_tangent->string_inputs.at("space"), "world");
  EXPECT_EQ(read_tangent->int_inputs.at("index"), 1);

  ShaderGraph lowered;
  ASSERT_TRUE(materialx::lower(source, &lowered));
  /* normalize(object->world VECTOR transform of "st1.tangent"). */
  VectorMathNode *normalize = nullptr;
  for (ShaderNode *node : lowered.nodes) {
    normalize = node->name == "WorldTangent" ? dynamic_cast<VectorMathNode *>(node) : normalize;
  }
  ASSERT_NE(normalize, nullptr);
  EXPECT_EQ(normalize->get_math_type(), NODE_VECTOR_MATH_NORMALIZE);
  ASSERT_NE(normalize->input("Vector1")->link, nullptr);
  auto *transform = dynamic_cast<VectorTransformNode *>(normalize->input("Vector1")->link->parent);
  ASSERT_NE(transform, nullptr);
  EXPECT_EQ(transform->get_convert_from(), NODE_VECTOR_TRANSFORM_CONVERT_SPACE_OBJECT);
  EXPECT_EQ(transform->get_convert_to(), NODE_VECTOR_TRANSFORM_CONVERT_SPACE_WORLD);
  ShaderNode *attribute = transform->input("Vector")->link->parent;
  while (dynamic_cast<ConvertNode *>(attribute) != nullptr) {
    attribute = attribute->inputs[0]->link->parent;
  }
  ASSERT_NE(dynamic_cast<AttributeNode *>(attribute), nullptr);
  EXPECT_EQ(static_cast<AttributeNode *>(attribute)->get_attribute(), ustring("st1.tangent"));
}

/* tangent/viewdirection accept "object" space and uniform
 * space/index through ND_constant_string / ND_constant_integer. */
/* space="model" lowers exactly like "object" (normalized by the
 * reader, same decision as ND_position/ND_normal). */
TEST(materialx_usdshade_reader, object_space_tangent_and_viewdirection_with_linked_uniforms)
{
  for (const char *space_value : {"object", "model"})
  for (const char *nodedef : {"ND_tangent_vector3", "ND_viewdirection_vector3"}) {
    SCOPED_TRACE(nodedef);
    SCOPED_TRACE(space_value);
    const bool tangent = string(nodedef) == "ND_tangent_vector3";
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/ObjectSpace"));
    const auto shader = [&](const char *name) {
      return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    };
    pxr::UsdShadeShader space = shader("Space");
    space.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_string")));
    space.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->String).Set(string(space_value));
    space.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->String);
    pxr::UsdShadeShader index = shader("Index");
    index.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_constant_integer")));
    index.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Int).Set(1);
    index.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Int);
    pxr::UsdShadeShader geometric = shader("Geometric");
    geometric.CreateIdAttr(pxr::VtValue(pxr::TfToken(nodedef)));
    ASSERT_TRUE(geometric.CreateInput(pxr::TfToken("space"), pxr::SdfValueTypeNames->String)
                    .ConnectToSource(space.ConnectableAPI(), pxr::TfToken("out")));
    if (tangent) {
      ASSERT_TRUE(geometric.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int)
                      .ConnectToSource(index.ConnectableAPI(), pxr::TfToken("out")));
    }
    geometric.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Vector3f);
    pxr::UsdShadeShader surface = shader("OpenPBR");
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(1.0f);
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    pxr::UsdShadeShader displacement = shader("Displacement");
    displacement.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_displacement_vector3")));
    ASSERT_TRUE(displacement.CreateInput(pxr::TfToken("displacement"), pxr::SdfValueTypeNames->Float3)
                    .ConnectToSource(geometric.ConnectableAPI(), pxr::TfToken("out")));
    displacement.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                      pxr::TfToken("out")));
    ASSERT_TRUE(material.CreateDisplacementOutput(context)
                    .ConnectToSource(displacement.ConnectableAPI(), pxr::TfToken("out")));
    materialx::Graph source;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
    const auto read = std::find_if(source.nodes.begin(), source.nodes.end(),
                                   [&](const materialx::Node &node) { return node.nodedef == nodedef; });
    ASSERT_NE(read, source.nodes.end());
    EXPECT_EQ(read->string_inputs.at("space"), "object");
    if (tangent) {
      EXPECT_EQ(read->int_inputs.at("index"), 1);
    }
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(source, &lowered, &error)) << error;
    if (tangent) {
      /* Object space is normalize(raw object-space "st1.tangent"). */
      VectorMathNode *normalize = nullptr;
      for (ShaderNode *node : lowered.nodes) {
        normalize = node->name == read->name ? dynamic_cast<VectorMathNode *>(node) : normalize;
      }
      ASSERT_NE(normalize, nullptr);
      EXPECT_EQ(normalize->get_math_type(), NODE_VECTOR_MATH_NORMALIZE);
      ShaderNode *attribute = normalize->input("Vector1")->link->parent;
      while (dynamic_cast<ConvertNode *>(attribute) != nullptr) {
        attribute = attribute->inputs[0]->link->parent;
      }
      ASSERT_NE(dynamic_cast<AttributeNode *>(attribute), nullptr);
      EXPECT_EQ(static_cast<AttributeNode *>(attribute)->get_attribute(), ustring("st1.tangent"));
      continue;
    }
    VectorTransformNode *transform = nullptr;
    for (ShaderNode *node : lowered.nodes) {
      if (node->name == read->name) {
        transform = dynamic_cast<VectorTransformNode *>(node);
      }
    }
    ASSERT_NE(transform, nullptr);
    EXPECT_EQ(transform->get_transform_type(), NODE_VECTOR_TRANSFORM_TYPE_VECTOR);
    EXPECT_EQ(transform->get_convert_from(), NODE_VECTOR_TRANSFORM_CONVERT_SPACE_WORLD);
    EXPECT_EQ(transform->get_convert_to(), NODE_VECTOR_TRANSFORM_CONVERT_SPACE_OBJECT);
    ASSERT_NE(transform->input("Vector")->link, nullptr);
    ShaderOutput *source_socket = transform->input("Vector")->link;
    /* Cycles may insert a normal->vector convert in front of the transform. */
    if (dynamic_cast<ConvertNode *>(source_socket->parent) != nullptr) {
      ASSERT_NE(source_socket->parent->inputs[0]->link, nullptr);
      source_socket = source_socket->parent->inputs[0]->link;
    }
    ShaderNode *world = source_socket->parent;
    if (tangent) {
      auto *native = dynamic_cast<TangentNode *>(world);
      ASSERT_NE(native, nullptr);
      EXPECT_EQ(native->get_attribute(), ustring("st1"));
      EXPECT_EQ(source_socket, native->output("Tangent"));
    }
    else {
      /* Object-space transform of -Incoming. */
      auto *negate = dynamic_cast<VectorMathNode *>(world);
      ASSERT_NE(negate, nullptr);
      EXPECT_EQ(negate->get_math_type(), NODE_VECTOR_MATH_SCALE);
      EXPECT_FLOAT_EQ(negate->get_scale(), -1.0f);
      ShaderOutput *incoming = negate->input("Vector1")->link;
      ASSERT_NE(incoming, nullptr);
      if (dynamic_cast<ConvertNode *>(incoming->parent) != nullptr) {
        incoming = incoming->parent->inputs[0]->link;
      }
      ASSERT_NE(dynamic_cast<GeometryNode *>(incoming->parent), nullptr);
      EXPECT_EQ(incoming, incoming->parent->output("Incoming"));
    }
  }
}

/* ND_bitangent_vector3 = normalize(cross(N, T)) * MikkTSpace sign,
 * with the sign read from Cycles' "<uvmap>.tangent_sign" attribute, and
 * object/model space as a world->object vector transform. */
TEST(materialx_usdshade_reader, bitangent_lowers_to_signed_cross_of_normal_and_uv_tangent)
{
  const struct {
    const char *space;
    int index;
    const char *sign_attribute;
    bool object;
  } cases[] = {{"world", 0, "tangent_sign", false},
               {"object", 1, "st1.tangent_sign", true},
               {"model", 0, "tangent_sign", true}};
  for (const auto &test : cases) {
    SCOPED_TRACE(test.space);
    const pxr::UsdStageRefPtr stage = pxr::UsdStage::CreateInMemory();
    const pxr::UsdShadeMaterial material = pxr::UsdShadeMaterial::Define(
        stage, pxr::SdfPath("/Looks/Bitangent"));
    const auto shader = [&](const char *name) {
      return pxr::UsdShadeShader::Define(stage, material.GetPath().AppendChild(pxr::TfToken(name)));
    };
    pxr::UsdShadeShader bitangent = shader("Bitangent");
    bitangent.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_bitangent_vector3")));
    bitangent.CreateInput(pxr::TfToken("space"), pxr::SdfValueTypeNames->String)
        .Set(string(test.space));
    bitangent.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(test.index);
    bitangent.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Vector3f);
    pxr::UsdShadeShader surface = shader("OpenPBR");
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_open_pbr_surface_surfaceshader")));
    surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float).Set(1.0f);
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    pxr::UsdShadeShader displacement = shader("Displacement");
    displacement.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_displacement_vector3")));
    ASSERT_TRUE(displacement.CreateInput(pxr::TfToken("displacement"), pxr::SdfValueTypeNames->Float3)
                    .ConnectToSource(bitangent.ConnectableAPI(), pxr::TfToken("out")));
    displacement.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    const pxr::TfToken context("mtlx", pxr::TfToken::Immortal);
    ASSERT_TRUE(material.CreateSurfaceOutput(context).ConnectToSource(surface.ConnectableAPI(),
                                                                      pxr::TfToken("out")));
    ASSERT_TRUE(material.CreateDisplacementOutput(context)
                    .ConnectToSource(displacement.ConnectableAPI(), pxr::TfToken("out")));
    materialx::Graph source;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
    ShaderGraph lowered;
    ASSERT_TRUE(materialx::lower(source, &lowered, &error)) << error;
    AttributeNode *sign = nullptr;
    TangentNode *tangent = nullptr;
    VectorMathNode *cross = nullptr;
    VectorTransformNode *transform = nullptr;
    for (ShaderNode *node : lowered.nodes) {
      if (auto *attribute = dynamic_cast<AttributeNode *>(node)) {
        sign = attribute->get_attribute() == ustring(test.sign_attribute) ? attribute : sign;
      }
      tangent = dynamic_cast<TangentNode *>(node) ? dynamic_cast<TangentNode *>(node) : tangent;
      if (auto *math = dynamic_cast<VectorMathNode *>(node)) {
        cross = math->get_math_type() == NODE_VECTOR_MATH_CROSS_PRODUCT ? math : cross;
      }
      transform = dynamic_cast<VectorTransformNode *>(node) ? dynamic_cast<VectorTransformNode *>(node) :
                                                              transform;
    }
    ASSERT_NE(sign, nullptr);
    ASSERT_NE(tangent, nullptr);
    ASSERT_NE(cross, nullptr);
    EXPECT_EQ(tangent->get_attribute(), ustring(test.index == 0 ? "" : "st1"));
    ASSERT_NE(cross->input("Vector1")->link, nullptr);
    ASSERT_NE(cross->input("Vector2")->link, nullptr);
    EXPECT_EQ(transform != nullptr, test.object);
    if (transform) {
      EXPECT_EQ(transform->get_transform_type(), NODE_VECTOR_TRANSFORM_TYPE_VECTOR);
      EXPECT_EQ(transform->get_convert_from(), NODE_VECTOR_TRANSFORM_CONVERT_SPACE_WORLD);
      EXPECT_EQ(transform->get_convert_to(), NODE_VECTOR_TRANSFORM_CONVERT_SPACE_OBJECT);
    }
  }
}
CCL_NAMESPACE_END
