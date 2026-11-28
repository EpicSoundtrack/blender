/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "testing/testing.h"

#include <cmath>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "materialx/graph.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "scene/shader_nodes_materialx.h"

CCL_NAMESPACE_BEGIN

/* ND_tangent_vector3 lowers to normalize([object->world VECTOR
 * transform of] the raw MikkTSpace "<uv>.tangent" attribute). */
static void expect_direction_tangent(ShaderNode *result,
                                     const char *attribute_name,
                                     const bool world)
{
  auto *normalize = dynamic_cast<VectorMathNode *>(result);
  ASSERT_NE(normalize, nullptr);
  EXPECT_EQ(normalize->get_math_type(), NODE_VECTOR_MATH_NORMALIZE);
  const auto source_of = [](ShaderInput *input) -> ShaderNode * {
    if (input->link == nullptr) {
      return nullptr;
    }
    ShaderNode *node = input->link->parent;
    while (dynamic_cast<ConvertNode *>(node) != nullptr) {
      node = node->inputs[0]->link->parent;
    }
    return node;
  };
  ShaderNode *upstream = source_of(normalize->input("Vector1"));
  if (world) {
    auto *transform = dynamic_cast<VectorTransformNode *>(upstream);
    ASSERT_NE(transform, nullptr);
    EXPECT_EQ(transform->get_transform_type(), NODE_VECTOR_TRANSFORM_TYPE_VECTOR);
    EXPECT_EQ(transform->get_convert_from(), NODE_VECTOR_TRANSFORM_CONVERT_SPACE_OBJECT);
    EXPECT_EQ(transform->get_convert_to(), NODE_VECTOR_TRANSFORM_CONVERT_SPACE_WORLD);
    upstream = source_of(transform->input("Vector"));
  }
  auto *attribute = dynamic_cast<AttributeNode *>(upstream);
  ASSERT_NE(attribute, nullptr);
  EXPECT_EQ(attribute->get_attribute(), ustring(attribute_name));
}

TEST(materialx_graph, lowers_nworld_geomprop_to_open_pbr_normal)
{
  materialx::Node geomprop;
  geomprop.name = "WorldNormal";
  geomprop.nodedef = "ND_geompropvalue_vector3";
  geomprop.string_inputs["geomprop"] = "Nworld";
  geomprop.outputs["out"] = materialx::Type::Vector3;

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["geometry_normal"] = {"WorldNormal", "out", materialx::Type::Vector3};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{geomprop, surface}}, &graph));

  GeometryNode *geometry = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    geometry = geometry ? geometry : dynamic_cast<GeometryNode *>(node);
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(geometry, nullptr);
  ASSERT_NE(principled, nullptr);
  EXPECT_EQ(principled->input("Normal")->link, geometry->output("Normal"));

  geomprop.string_inputs["geomprop"] = "customNormal";
  ShaderGraph invalid_graph;
  EXPECT_FALSE(materialx::lower({{geomprop, surface}}, &invalid_graph));
}

TEST(materialx_graph, lowers_world_tangent_to_native_uvmap_tangent)
{
  materialx::Node tangent;
  tangent.name = "WorldTangent";
  tangent.nodedef = "ND_tangent_vector3";
  tangent.string_inputs["space"] = "world";
  tangent.int_inputs["index"] = 1;
  tangent.outputs["out"] = materialx::Type::Vector3;

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["geometry_normal"] = {"WorldTangent", "out", materialx::Type::Vector3};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{tangent, surface}}, &graph));

  ShaderNode *world_tangent = nullptr;
  PrincipledBsdfNode *principled = nullptr;
  for (ShaderNode *node : graph.nodes) {
    world_tangent = node->name == "WorldTangent" ? node : world_tangent;
    principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
  }
  ASSERT_NE(world_tangent, nullptr);
  ASSERT_NE(principled, nullptr);
  expect_direction_tangent(world_tangent, "st1.tangent", true);
  ASSERT_NE(principled->input("Normal")->link, nullptr);
  ShaderNode *normal_source = principled->input("Normal")->link->parent;
  while (dynamic_cast<ConvertNode *>(normal_source) != nullptr) {
    normal_source = normal_source->inputs[0]->link->parent;
  }
  EXPECT_EQ(normal_source, world_tangent);

  /* "object" is admitted (world->object vector transform); "model"
   * stays a documented boundary. */
  tangent.string_inputs["space"] = "model";
  ShaderGraph invalid_graph;
  EXPECT_FALSE(materialx::lower({{tangent, surface}}, &invalid_graph));
}

/* ND_tangent_vector3 (measured under non-uniform object scale):
 * world/object tangents are the MikkTSpace tangent transformed as a
 * direction and normalized, never Cycles' normal-transformed TangentNode. */
TEST(materialx_graph, tangent_is_normalized_direction_transform_for_world_and_object)
{
  for (const char *space : {"world", "object"}) {
    SCOPED_TRACE(space);
    materialx::Node tangent{"T", "ND_tangent_vector3"};
    tangent.string_inputs["space"] = space;
    tangent.int_inputs["index"] = 2;
    tangent.outputs["out"] = materialx::Type::Vector3;
    materialx::Node extract{"X", "ND_extract_vector3"};
    extract.links["in"] = {"T", "out", materialx::Type::Vector3};
    extract.int_inputs["index"] = 0;
    extract.outputs["out"] = materialx::Type::Float;
    ShaderGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower({{tangent, extract}}, &graph, &error)) << error;
    ShaderNode *result = nullptr;
    for (ShaderNode *node : graph.nodes) {
      EXPECT_EQ(dynamic_cast<TangentNode *>(node), nullptr) << node->name.string();
      result = node->name == "T" ? node : result;
    }
    ASSERT_NE(result, nullptr);
    expect_direction_tangent(result, "st2.tangent", string(space) == "world");
  }
}

TEST(materialx_graph, lowers_world_tangent_index_zero_to_default_uv_tangent)
{
  materialx::Node tangent;
  tangent.name = "WorldTangent0";
  tangent.nodedef = "ND_tangent_vector3";
  tangent.string_inputs["space"] = "world";
  tangent.int_inputs["index"] = 0;
  tangent.outputs["out"] = materialx::Type::Vector3;

  materialx::Node surface;
  surface.name = "OpenPBR";
  surface.nodedef = "ND_open_pbr_surface_surfaceshader";
  surface.links["geometry_normal"] = {"WorldTangent0", "out", materialx::Type::Vector3};
  surface.outputs["out"] = materialx::Type::SurfaceShader;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{tangent, surface}}, &graph));
  ShaderNode *world_tangent = nullptr;
  for (ShaderNode *node : graph.nodes) {
    world_tangent = node->name == "WorldTangent0" ? node : world_tangent;
  }
  ASSERT_NE(world_tangent, nullptr);
  /* Index 0: the standard default-UV tangent (ATTR_STD_UV_TANGENT). */
  expect_direction_tangent(world_tangent, "tangent", true);
}

TEST(materialx_graph, lowers_texcoord_vector2_to_native_uvmap)
{
  /* stdlib_defs.mtlx declares ND_texcoord_vector2 with only a uniform integer
   * index. Direct graph lowering should mirror the USD reader's index mapping:
   * index 0 is the renderer's standard/default UV set (empty UVMap attribute)
   * and nonzero indices use the USD additional-set convention "stN". */
  const struct {
    const char *name;
    int index;
    const char *attribute;
  } cases[] = {{"Texcoord0", 0, ""}, {"Texcoord2", 2, "st2"}};

  materialx::Graph source;
  for (const auto &test : cases) {
    materialx::Node texcoord;
    texcoord.name = test.name;
    texcoord.nodedef = "ND_texcoord_vector2";
    texcoord.int_inputs["index"] = test.index;
    texcoord.outputs["out"] = materialx::Type::Vector2;
    source.nodes.push_back(std::move(texcoord));
  }

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  std::unordered_map<string, UVMapNode *> uv_maps;
  for (ShaderNode *node : graph.nodes) {
    if (auto *uv = dynamic_cast<UVMapNode *>(node)) {
      uv_maps[node->name.string()] = uv;
    }
  }
  for (const auto &test : cases) {
    ASSERT_NE(uv_maps[test.name], nullptr) << test.name;
    EXPECT_EQ(uv_maps[test.name]->get_attribute(), ustring(test.attribute)) << test.name;
  }

  materialx::Node invalid;
  invalid.name = "InvalidTexcoord";
  invalid.nodedef = "ND_texcoord_vector2";
  invalid.int_inputs["index"] = -1;
  invalid.outputs["out"] = materialx::Type::Vector2;
  EXPECT_FALSE(materialx::validate({{invalid}}));
}

TEST(materialx_graph, lowers_object_space_normal_and_position_to_texture_coordinate_outputs)
{
  materialx::Node normal;
  normal.name = "ObjectNormal";
  normal.nodedef = "ND_normal_vector3";
  normal.string_inputs["space"] = "object";
  normal.outputs["out"] = materialx::Type::Vector3;

  materialx::Node position;
  position.name = "ObjectPosition";
  position.nodedef = "ND_position_vector3";
  position.string_inputs["space"] = "object";
  position.outputs["out"] = materialx::Type::Vector3;

  materialx::Node add;
  add.name = "Add";
  add.nodedef = "ND_add_vector3";
  add.links["in1"] = {"ObjectNormal", "out", materialx::Type::Vector3};
  add.links["in2"] = {"ObjectPosition", "out", materialx::Type::Vector3};
  add.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{normal, position, add}}, &graph));

  TextureCoordinateNode *normal_coord = nullptr;
  TextureCoordinateNode *position_coord = nullptr;
  VectorMathNode *add_node = nullptr;
  for (ShaderNode *node : graph.nodes) {
    normal_coord = node->name == "ObjectNormal" ? dynamic_cast<TextureCoordinateNode *>(node) :
                                                   normal_coord;
    position_coord = node->name == "ObjectPosition" ? dynamic_cast<TextureCoordinateNode *>(node) :
                                                       position_coord;
    add_node = node->name == "Add" ? dynamic_cast<VectorMathNode *>(node) : add_node;
  }

  ASSERT_NE(normal_coord, nullptr);
  ASSERT_NE(position_coord, nullptr);
  ASSERT_NE(add_node, nullptr);
  EXPECT_EQ(add_node->get_math_type(), NODE_VECTOR_MATH_ADD);
}

/* MaterialX 1.39 space="model" (local space before deformation) lowers to the
 * same TextureCoordinateNode object-space sockets as space="object", wired
 * through to the consumer; an unknown space stays rejected. */
TEST(materialx_graph, lowers_model_space_normal_and_position_as_object_space)
{
  materialx::Node normal{"ModelNormal", "ND_normal_vector3"};
  normal.string_inputs["space"] = "model";
  normal.outputs["out"] = materialx::Type::Vector3;
  materialx::Node position{"ModelPosition", "ND_position_vector3"};
  position.string_inputs["space"] = "model";
  position.outputs["out"] = materialx::Type::Vector3;
  materialx::Node add{"Add", "ND_add_vector3"};
  add.links["in1"] = {"ModelNormal", "out", materialx::Type::Vector3};
  add.links["in2"] = {"ModelPosition", "out", materialx::Type::Vector3};
  add.outputs["out"] = materialx::Type::Vector3;

  ASSERT_TRUE(materialx::validate({{normal, position, add}}));
  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{normal, position, add}}, &graph));
  TextureCoordinateNode *normal_coord = nullptr;
  TextureCoordinateNode *position_coord = nullptr;
  VectorMathNode *add_node = nullptr;
  for (ShaderNode *node : graph.nodes) {
    if (node->name == "ModelNormal") {
      normal_coord = dynamic_cast<TextureCoordinateNode *>(node);
    }
    if (node->name == "ModelPosition") {
      position_coord = dynamic_cast<TextureCoordinateNode *>(node);
    }
    if (node->name == "Add") {
      add_node = dynamic_cast<VectorMathNode *>(node);
    }
  }
  ASSERT_NE(normal_coord, nullptr);
  ASSERT_NE(position_coord, nullptr);
  ASSERT_NE(add_node, nullptr);
  /* The consumer may sit behind lowering adapters; follow first inputs back to
   * the object-space TextureCoordinate sockets. */
  const auto reaches = [](ShaderInput *input, ShaderOutput *target) {
    ShaderOutput *output = input->link;
    for (int hop = 0; output != nullptr && hop < 4; hop++) {
      if (output == target) {
        return true;
      }
      output = output->parent->inputs.empty() ? nullptr : output->parent->inputs[0]->link;
    }
    return false;
  };
  EXPECT_TRUE(reaches(add_node->input("Vector1"), normal_coord->output("Normal")));
  EXPECT_TRUE(reaches(add_node->input("Vector2"), position_coord->output("Object")));

  materialx::Node bogus = position;
  bogus.string_inputs["space"] = "tangent";
  EXPECT_FALSE(materialx::validate({{bogus}}));
}

/* Track B8: the exact scalar store and fallback are MaterialX-only attribute modes. A
 * stock AttributeNode keeps both off; every AttributeNode the lowering creates for a
 * geomprop/primvar reader turns on the exact store. */
TEST(materialx_graph, attribute_readers_use_materialx_only_exact_mode)
{
  ShaderGraph stock_graph;
  const AttributeNode *stock = stock_graph.create_node<AttributeNode>();
  EXPECT_FALSE(stock->get_use_fallback());
  EXPECT_FALSE(stock->get_use_materialx_exact());

  materialx::Node scalar;
  scalar.name = "ExactFloat";
  scalar.nodedef = "ND_geompropvalue_float";
  scalar.string_inputs["geomprop"] = "exact_float";
  scalar.fallback_inputs["out"] = 0.5f;
  scalar.outputs["out"] = materialx::Type::Float;
  materialx::Node primvar;
  primvar.name = "ExactPrimvar";
  primvar.nodedef = "ND_UsdPrimvarReader_vector3";
  primvar.string_inputs["varname"] = "exact_vector";
  primvar.fallback_vector3_inputs["out"] = make_float3(0.1f, 0.2f, 0.3f);
  primvar.outputs["out"] = materialx::Type::Vector3;
  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{scalar, primvar}}, &graph));
  int attributes = 0;
  for (ShaderNode *node : graph.nodes) {
    if (const AttributeNode *attribute = dynamic_cast<AttributeNode *>(node)) {
      attributes++;
      EXPECT_TRUE(attribute->get_use_materialx_exact()) << attribute->name;
    }
  }
  EXPECT_GE(attributes, 2);
}

TEST(materialx_graph, lowers_geomprop_and_primvar_readers_to_authored_fallbacks)
{
  materialx::Node scalar;
  scalar.name = "MissingFloat";
  scalar.nodedef = "ND_geompropvalue_float";
  scalar.string_inputs["geomprop"] = "missing_float";
  scalar.fallback_inputs["out"] = 0.625f;
  scalar.outputs["out"] = materialx::Type::Float;

  materialx::Node color3;
  color3.name = "MissingColor3";
  color3.nodedef = "ND_geompropvalue_color3";
  color3.string_inputs["geomprop"] = "missing_color3";
  color3.fallback_color3_inputs["out"] = make_float3(0.2f, 0.4f, 0.6f);
  color3.outputs["out"] = materialx::Type::Color3;

  materialx::Node uv;
  uv.name = "MissingUV";
  uv.nodedef = "ND_geompropvalue_vector2";
  uv.string_inputs["geomprop"] = "missing_uv";
  uv.fallback_vector2_inputs["out"] = make_float2(0.5f, 0.25f);
  uv.outputs["out"] = materialx::Type::Vector2;

  materialx::Node primvar_float;
  primvar_float.name = "MissingPrimvarFloat";
  primvar_float.nodedef = "ND_UsdPrimvarReader_float";
  primvar_float.string_inputs["varname"] = "missing_primvar_float";
  primvar_float.fallback_inputs["out"] = 0.375f;
  primvar_float.outputs["out"] = materialx::Type::Float;

  materialx::Node primvar_uv;
  primvar_uv.name = "MissingPrimvarUV";
  primvar_uv.nodedef = "ND_UsdPrimvarReader_vector2";
  primvar_uv.string_inputs["varname"] = "missing_primvar_uv";
  primvar_uv.fallback_vector2_inputs["out"] = make_float2(0.75f, 0.125f);
  primvar_uv.outputs["out"] = materialx::Type::Vector2;

  materialx::Node primvar;
  primvar.name = "MissingPrimvar";
  primvar.nodedef = "ND_UsdPrimvarReader_vector3";
  primvar.string_inputs["varname"] = "missing_vector";
  primvar.fallback_vector3_inputs["out"] = make_float3(0.1f, 0.2f, 0.3f);
  primvar.outputs["out"] = materialx::Type::Vector3;

  materialx::Node color4;
  color4.name = "MissingColor4";
  color4.nodedef = "ND_geompropvalue_color4";
  color4.string_inputs["geomprop"] = "missing_color4";
  color4.fallback_float4_inputs["out"] = make_float4(0.4f, 0.5f, 0.6f, 0.7f);
  color4.outputs["out"] = materialx::Type::Color4;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{scalar, color3, uv, primvar_float, primvar_uv, primvar, color4}}, &graph));

  AttributeNode *float_fallback = nullptr;
  AttributeNode *color3_fallback = nullptr;
  AttributeNode *uv_fallback = nullptr;
  AttributeNode *primvar_float_fallback = nullptr;
  AttributeNode *primvar_uv_fallback = nullptr;
  AttributeNode *primvar_fallback = nullptr;
  AttributeNode *color_fallback = nullptr;
  for (ShaderNode *node : graph.nodes) {
    float_fallback = node->name == "MissingFloat" ? dynamic_cast<AttributeNode *>(node) :
                                                     float_fallback;
    color3_fallback = node->name == "MissingColor3" ? dynamic_cast<AttributeNode *>(node) :
                                                       color3_fallback;
    uv_fallback = node->name == "MissingUV" ? dynamic_cast<AttributeNode *>(node) : uv_fallback;
    primvar_float_fallback = node->name == "MissingPrimvarFloat" ?
                                 dynamic_cast<AttributeNode *>(node) :
                                 primvar_float_fallback;
    primvar_uv_fallback = node->name == "MissingPrimvarUV" ? dynamic_cast<AttributeNode *>(node) :
                                                             primvar_uv_fallback;
    primvar_fallback = node->name == "MissingPrimvar" ? dynamic_cast<AttributeNode *>(node) :
                                                        primvar_fallback;
    color_fallback = node->name == "MissingColor4" ? dynamic_cast<AttributeNode *>(node) :
                                                     color_fallback;
  }
  ASSERT_NE(float_fallback, nullptr);
  EXPECT_TRUE(float_fallback->get_use_fallback());
  EXPECT_EQ(float_fallback->get_fallback_color(), make_float3(0.625f));
  EXPECT_FLOAT_EQ(float_fallback->get_fallback_alpha(), 0.625f);
  ASSERT_NE(color3_fallback, nullptr);
  EXPECT_TRUE(color3_fallback->get_use_fallback());
  EXPECT_EQ(color3_fallback->get_fallback_color(), make_float3(0.2f, 0.4f, 0.6f));
  EXPECT_FLOAT_EQ(color3_fallback->get_fallback_alpha(), 1.0f);
  ASSERT_NE(uv_fallback, nullptr);
  EXPECT_TRUE(uv_fallback->get_use_fallback());
  EXPECT_EQ(uv_fallback->get_fallback_color(), make_float3(0.5f, 0.25f, 0.0f));
  ASSERT_NE(primvar_float_fallback, nullptr);
  EXPECT_TRUE(primvar_float_fallback->get_use_fallback());
  EXPECT_EQ(primvar_float_fallback->get_fallback_color(), make_float3(0.375f));
  EXPECT_FLOAT_EQ(primvar_float_fallback->get_fallback_alpha(), 0.375f);
  ASSERT_NE(primvar_uv_fallback, nullptr);
  EXPECT_TRUE(primvar_uv_fallback->get_use_fallback());
  EXPECT_EQ(primvar_uv_fallback->get_fallback_color(), make_float3(0.75f, 0.125f, 0.0f));
  ASSERT_NE(primvar_fallback, nullptr);
  EXPECT_TRUE(primvar_fallback->get_use_fallback());
  EXPECT_EQ(primvar_fallback->get_fallback_color(), make_float3(0.1f, 0.2f, 0.3f));
  ASSERT_NE(color_fallback, nullptr);
  EXPECT_TRUE(color_fallback->get_use_fallback());
  EXPECT_EQ(color_fallback->get_fallback_color(), make_float3(0.4f, 0.5f, 0.6f));
  EXPECT_FLOAT_EQ(color_fallback->get_fallback_alpha(), 0.7f);
}

/* Regression, measured 2026-09-15. ND_extract_color4(index=3) resolves a
 * color4's alpha in TWO places -- lowered_color4_alpha_output() and lower()'s
 * own alias -- and they disagreed about which sources keep their alpha ON the
 * lowered node instead of in a "<name>.Alpha" companion. ND_geompropvalue_color4
 * lowers to a single AttributeNode with no companion, so lower()'s unguarded
 * .at("<name>.Alpha") threw std::out_of_range and killed the renderer during
 * Cycles sync (exit 127, no shader ever reached ShaderGraph::finalize). The
 * node was fail-closed for it. This test lowers the exact shape: before the
 * fix it does not fail, it THROWS. */
TEST(materialx_graph, lowers_extract_alpha_off_geompropvalue_color4_to_the_attribute_node)
{
  materialx::Node geomprop;
  geomprop.name = "Color4Primvar";
  geomprop.nodedef = "ND_geompropvalue_color4";
  geomprop.string_inputs["geomprop"] = "mtlx_present";
  geomprop.fallback_float4_inputs["out"] = make_float4(0.1f, 0.2f, 0.3f, 0.4f);
  geomprop.outputs["out"] = materialx::Type::Color4;

  materialx::Node alpha;
  alpha.name = "PrimvarAlpha";
  alpha.nodedef = "ND_extract_color4";
  alpha.links["in"] = {"Color4Primvar", "out", materialx::Type::Color4};
  alpha.int_inputs["index"] = 3;
  alpha.outputs["out"] = materialx::Type::Float;

  /* A consumer, so the alpha is actually wired rather than merely resolved. */
  materialx::Node consumer;
  consumer.name = "AlphaConsumer";
  consumer.nodedef = "ND_add_float";
  consumer.links["in1"] = {"PrimvarAlpha", "out", materialx::Type::Float};
  consumer.inputs["in2"] = 0.25f;
  consumer.outputs["out"] = materialx::Type::Float;

  ASSERT_TRUE(materialx::validate({{geomprop, alpha, consumer}}));

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{geomprop, alpha, consumer}}, &graph));

  AttributeNode *attribute = nullptr;
  MathNode *add = nullptr;
  for (ShaderNode *node : graph.nodes) {
    attribute = node->name == "Color4Primvar" ? dynamic_cast<AttributeNode *>(node) : attribute;
    add = node->name == "AlphaConsumer" ? dynamic_cast<MathNode *>(node) : add;
  }
  ASSERT_NE(attribute, nullptr);
  EXPECT_EQ(attribute->get_attribute(), ustring("mtlx_present"));
  /* The MaterialX `default` becomes the AttributeNode fallback, so an ABSENT
   * geomprop yields it -- while a PRESENT one is still read off the mesh. */
  EXPECT_TRUE(attribute->get_use_fallback());
  EXPECT_FLOAT_EQ(attribute->get_fallback_alpha(), 0.4f);

  ASSERT_NE(add, nullptr);
  ASSERT_NE(add->input("Value1")->link, nullptr);
  EXPECT_EQ(add->input("Value1")->link->parent, attribute);
  EXPECT_EQ(add->input("Value1")->link->name(), ustring("Alpha"));
}
CCL_NAMESPACE_END
