/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* TEXTURES-MISC family lowering tests, moved verbatim from
 * materialx_graph_test.cpp (phase 3.1 step-16 test carve-out):
 * latlongimage. Suite names are unchanged so printed test names
 * stay stable. */
#include "testing/testing.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "materialx/authority.h"
#include "materialx/graph.h"
#include "kernel/svm/noisetex.h"
#include "kernel/svm/voronoi.h"
#include "kernel/svm/white_noise.h"
#include "kernel/svm/materialx_blackbody.h"
#include "kernel/svm/materialx_cellnoise.h"
#include "kernel/svm/materialx_heighttonormal.h"
#include "kernel/svm/materialx_math.h"
#include "kernel/svm/materialx_noise.h"
#include "kernel/svm/map_range.h"
#include "kernel/svm/math.h"
#include "kernel/svm/color_util.h"
#include "device/device.h"
#include "scene/constant_fold.h"
#include "scene/scene.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "scene/shader_nodes_materialx.h"
#include "util/profiling.h"
#include "util/stats.h"
#include "util/color.h"
#include "util/colorspace.h"
#include "util/image_metadata.h"
#include "util/transform.h"

CCL_NAMESPACE_BEGIN

namespace {

ShaderNode *materialx_divide_named_node(ShaderGraph &graph, const string &name)
{
  for (ShaderNode *node : graph.nodes) if (node->name == name) return node;
  return nullptr;
}
void expect_materialx_color3_divide(ShaderGraph &graph, const string &name,
                                    bool scalar, ShaderOutput *first, ShaderOutput *second,
                                    const float3 a, const float3 b)
{
  auto *combine = dynamic_cast<CombineColorNode *>(materialx_divide_named_node(graph, name));
  ASSERT_NE(combine, nullptr);
  auto *left = dynamic_cast<SeparateColorNode *>(materialx_divide_named_node(graph, name + ".first"));
  ASSERT_NE(left, nullptr);
  EXPECT_EQ(left->input("Color")->link, first);
  auto *right = scalar ? nullptr : dynamic_cast<SeparateColorNode *>(
      materialx_divide_named_node(graph, name + ".second"));
  if (!scalar) { ASSERT_NE(right, nullptr); EXPECT_EQ(right->input("Color")->link, second); }
  int i = 0;
  for (const char *channel : {"Red", "Green", "Blue"}) {
    auto *math = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, name + "." + channel));
    ASSERT_NE(math, nullptr);
    EXPECT_EQ(math->get_math_type(), NODE_MATH_MATERIALX_DIVIDE);
    EXPECT_EQ(combine->input(channel)->link, math->output("Value"));
    EXPECT_EQ(math->input("Value1")->link, first ? left->output(channel) : nullptr);
    EXPECT_EQ(math->input("Value2")->link,
              second ? (scalar ? second : right->output(channel)) : nullptr);
    if (!first) EXPECT_FLOAT_EQ(math->get_value1(), i == 0 ? a.x : i == 1 ? a.y : a.z);
    if (!second) EXPECT_FLOAT_EQ(math->get_value2(), scalar ? b.x : i == 0 ? b.x : i == 1 ? b.y : b.z);
    ++i;
  }
}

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
      : path_(std::filesystem::temp_directory_path() / "cycles_materialx_graph_test.ppm")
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




TEST(materialx_graph, lowers_latlongimage_with_literal_and_linked_viewdir)
{
  const TemporaryImage image_asset;

  materialx::Node viewdir;
  viewdir.name = "Viewdir";
  viewdir.nodedef = "ND_constant_vector3";
  viewdir.vector3_inputs["value"] = make_float3(0.0f, 0.0f, 1.0f);
  viewdir.outputs["out"] = materialx::Type::Vector3;

  materialx::Node literal;
  literal.name = "LatLongLiteral";
  literal.nodedef = "ND_latlongimage";
  literal.asset_inputs["file"] = image_asset.path();
  literal.color3_inputs["default"] = make_float3(0.1f, 0.2f, 0.3f);
  literal.vector3_inputs["viewdir"] = make_float3(1.0f, 0.0f, 0.0f);
  literal.inputs["rotation"] = 45.0f;
  literal.outputs["out"] = materialx::Type::Color3;

  materialx::Node linked = literal;
  linked.name = "LatLongLinked";
  linked.vector3_inputs.clear();
  linked.links["viewdir"] = {"Viewdir", "out", materialx::Type::Vector3};

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{viewdir, literal, linked}}, &graph));

  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }
  auto *literal_image = dynamic_cast<ImageTextureNode *>(nodes["LatLongLiteral"]);
  auto *linked_image = dynamic_cast<ImageTextureNode *>(nodes["LatLongLinked"]);
  auto *literal_viewdir = dynamic_cast<SeparateXYZNode *>(nodes["LatLongLiteral.viewdir"]);
  auto *linked_viewdir = dynamic_cast<SeparateXYZNode *>(nodes["LatLongLinked.viewdir"]);
  auto *literal_angle = dynamic_cast<MathNode *>(nodes["LatLongLiteral.angle_xz"]);
  auto *literal_asin = dynamic_cast<MathNode *>(nodes["LatLongLiteral.angle_y"]);
  auto *literal_rotation = dynamic_cast<MathNode *>(nodes["LatLongLiteral.rotation"]);
  ASSERT_NE(literal_image, nullptr);
  ASSERT_NE(linked_image, nullptr);
  ASSERT_NE(literal_viewdir, nullptr);
  ASSERT_NE(linked_viewdir, nullptr);
  ASSERT_NE(literal_angle, nullptr);
  ASSERT_NE(literal_asin, nullptr);
  ASSERT_NE(literal_rotation, nullptr);
  EXPECT_EQ(literal_image->get_filename(), ustring(image_asset.path()));
  EXPECT_EQ(literal_image->get_extension(), EXTENSION_REPEAT);
  EXPECT_EQ(literal_viewdir->get_vector(), make_float3(1.0f, 0.0f, 0.0f));
  EXPECT_EQ(literal_viewdir->input("Vector")->link, nullptr);
  EXPECT_NE(linked_viewdir->input("Vector")->link, nullptr);
  EXPECT_EQ(literal_angle->get_math_type(), NODE_MATH_ARCTAN2);
  EXPECT_EQ(literal_asin->get_math_type(), NODE_MATH_ARCSINE);
  EXPECT_EQ(literal_rotation->get_math_type(), NODE_MATH_MULTIPLY);
  EXPECT_FLOAT_EQ(literal_rotation->get_value1(), 45.0f);
  EXPECT_FLOAT_EQ(literal_rotation->get_value2(), 0.00277778f);
  EXPECT_NE(literal_image->input("Vector")->link, nullptr);
}

/* A linked latlongimage rotation feeds the
 * degrees-to-turns multiply; a literal plus a link is rejected. */
TEST(materialx_graph, lowers_latlongimage_with_linked_rotation)
{
  const TemporaryImage image_asset;

  materialx::Node rotation;
  rotation.name = "Rotation";
  rotation.nodedef = "ND_constant_float";
  rotation.inputs["value"] = 90.0f;
  rotation.outputs["out"] = materialx::Type::Float;

  materialx::Node latlong;
  latlong.name = "LatLong";
  latlong.nodedef = "ND_latlongimage";
  latlong.asset_inputs["file"] = image_asset.path();
  latlong.color3_inputs["default"] = make_float3(0.1f, 0.2f, 0.3f);
  latlong.vector3_inputs["viewdir"] = make_float3(1.0f, 0.0f, 0.0f);
  latlong.links["rotation"] = {"Rotation", "out", materialx::Type::Float};
  latlong.outputs["out"] = materialx::Type::Color3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{rotation, latlong}}, &graph));
  std::unordered_map<string, ShaderNode *> nodes;
  for (ShaderNode *node : graph.nodes) {
    nodes[node->name.string()] = node;
  }
  auto *turns = dynamic_cast<MathNode *>(nodes["LatLong.rotation"]);
  ASSERT_NE(turns, nullptr);
  EXPECT_NE(turns->input("Value1")->link, nullptr);
  EXPECT_FLOAT_EQ(turns->get_value2(), 0.00277778f);

  materialx::Node both = latlong;
  both.inputs["rotation"] = 45.0f;
  ShaderGraph rejected;
  EXPECT_FALSE(materialx::lower({{rotation, both}}, &rejected));
}

/* An unauthored latlongimage file colorspace
 * means no transform in MaterialX. Cycles' default "auto" decodes 8-bit
 * files as sRGB after bilinear filtering, so the default-viewdir texel-corner
 * sample of 0/1 texels read srgb_to_linear(0.5). Unauthored lowers to data;
 * an authored file colorspace is honoured; anything else is rejected. */
TEST(materialx_graph, latlongimage_unauthored_colorspace_is_data_authored_is_honoured)
{
  const TemporaryImage image_asset;

  materialx::Node latlong;
  latlong.name = "LatLong";
  latlong.nodedef = "ND_latlongimage";
  latlong.asset_inputs["file"] = image_asset.path();
  latlong.color3_inputs["default"] = make_float3(0.0f, 0.0f, 0.0f);
  latlong.vector3_inputs["viewdir"] = make_float3(0.0f, 0.0f, 1.0f);
  latlong.inputs["rotation"] = 0.0f;
  latlong.outputs["out"] = materialx::Type::Color3;

  const auto lowered_colorspace = [](const materialx::Node &node, bool *ok) {
    ShaderGraph graph;
    *ok = materialx::lower({{node}}, &graph);
    for (ShaderNode *candidate : graph.nodes) {
      if (auto *image = dynamic_cast<ImageTextureNode *>(candidate)) {
        return image->get_colorspace();
      }
    }
    return ustring();
  };

  bool ok = false;
  EXPECT_EQ(lowered_colorspace(latlong, &ok), u_colorspace_data);
  EXPECT_TRUE(ok);

  latlong.string_inputs["colorspace"] = "raw";
  EXPECT_EQ(lowered_colorspace(latlong, &ok), u_colorspace_data);
  EXPECT_TRUE(ok);

  latlong.string_inputs["colorspace"] = "lin_rec709";
  EXPECT_EQ(lowered_colorspace(latlong, &ok), u_colorspace_scene_linear);
  EXPECT_TRUE(ok);

  latlong.string_inputs["colorspace"] = "srgb_texture";
  const ustring srgb = lowered_colorspace(latlong, &ok);
  EXPECT_TRUE(ok);
  EXPECT_NE(srgb, u_colorspace_data);
  EXPECT_NE(srgb, u_colorspace_auto);
  EXPECT_NE(srgb, u_colorspace_scene_linear);

  latlong.string_inputs["colorspace"] = "acescg";
  ShaderGraph rejected;
  EXPECT_FALSE(materialx::lower({{latlong}}, &rejected));

  latlong.string_inputs.clear();
  latlong.string_inputs["filtertype"] = "closest";
  ShaderGraph rejected_other;
  EXPECT_FALSE(materialx::lower({{latlong}}, &rejected_other));
}

CCL_NAMESPACE_END
