/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "testing/testing.h"

#include <bit>
#include <cmath>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "kernel/svm/math.h"

#include "materialx/graph.h"
#include "scene/constant_fold.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "scene/shader_nodes_materialx.h"
#include "util/math.h"

CCL_NAMESPACE_BEGIN

/* Shared graph-test scaffolding copied file-locally from
 * materialx_graph_test.cpp (the originals stay there for the remaining
 * consumers): the named-node lookup, the constant-folding graph and the
 * fast-math-safe NaN classifier. */
namespace {

ShaderNode *materialx_divide_named_node(ShaderGraph &graph, const string &name)
{
  for (ShaderNode *node : graph.nodes) if (node->name == name) return node;
  return nullptr;
}

class BaseContractFoldGraph : public ShaderGraph {
 public:
  void fold_constants()
  {
    constant_fold(nullptr);
  }
};

bool materialx_divide_test_is_nan(const float value)
{
  /* Numeric classification must survive the native test build's fast-math flags. */
  const uint bits = std::bit_cast<uint>(value) & 0x7fffffffu;
  return bits > 0x7f800000u;
}

}  // namespace

TEST(materialx_graph, lowers_native_materialx_space_transforms_to_vector_transform_nodes)
{
  struct TransformCase {
    const char *name;
    const char *nodedef;
    NodeVectorTransformType transform_type;
    const char *fromspace;
    const char *tospace;
  };
  const TransformCase cases[] = {
      {"Point", "ND_transformpoint_vector3", NODE_VECTOR_TRANSFORM_TYPE_POINT, "object", "world"},
      {"Vector", "ND_transformvector_vector3", NODE_VECTOR_TRANSFORM_TYPE_VECTOR, "world", "camera"},
      {"Normal", "ND_transformnormal_vector3", NODE_VECTOR_TRANSFORM_TYPE_NORMAL, "camera", "object"}};
  materialx::Graph source;
  for (const TransformCase &item : cases) {
    materialx::Node transform;
    transform.name = item.name;
    transform.nodedef = item.nodedef;
    transform.vector3_inputs["in"] = make_float3(0.25f, 0.5f, 0.75f);
    transform.string_inputs["fromspace"] = item.fromspace;
    transform.string_inputs["tospace"] = item.tospace;
    transform.outputs["out"] = materialx::Type::Vector3;
    source.nodes.push_back(std::move(transform));
  }

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower(source, &graph));

  std::unordered_map<string, VectorTransformNode *> transforms;
  for (ShaderNode *node : graph.nodes) {
    if (node->type == VectorTransformNode::get_node_type()) {
      transforms[string(node->name.c_str())] = static_cast<VectorTransformNode *>(node);
    }
  }
  ASSERT_EQ(transforms.size(), std::size(cases));
  for (const TransformCase &item : cases) {
    ASSERT_NE(transforms[item.name], nullptr) << item.name;
    EXPECT_EQ(transforms[item.name]->get_transform_type(), item.transform_type) << item.name;
    EXPECT_EQ(transforms[item.name]->get_vector(), make_float3(0.25f, 0.5f, 0.75f)) << item.name;
  }
  EXPECT_EQ(transforms["Point"]->get_convert_from(), NODE_VECTOR_TRANSFORM_CONVERT_SPACE_OBJECT);
  EXPECT_EQ(transforms["Point"]->get_convert_to(), NODE_VECTOR_TRANSFORM_CONVERT_SPACE_WORLD);
  EXPECT_EQ(transforms["Vector"]->get_convert_from(), NODE_VECTOR_TRANSFORM_CONVERT_SPACE_WORLD);
  EXPECT_EQ(transforms["Vector"]->get_convert_to(), NODE_VECTOR_TRANSFORM_CONVERT_SPACE_CAMERA);
  EXPECT_EQ(transforms["Normal"]->get_convert_from(), NODE_VECTOR_TRANSFORM_CONVERT_SPACE_CAMERA);
  EXPECT_EQ(transforms["Normal"]->get_convert_to(), NODE_VECTOR_TRANSFORM_CONVERT_SPACE_OBJECT);
}

TEST(materialx_graph, lowers_default_space_transformpoint_as_literal_identity)
{
  /* stdlib_defs.mtlx declares ND_transformpoint_vector3 fromspace/tospace
   * defaults as empty strings; with no concrete spaces named this is the
   * defaultinput identity path, not an unsupported named transform. */
  materialx::Node transform;
  transform.name = "DefaultPoint";
  transform.nodedef = "ND_transformpoint_vector3";
  transform.vector3_inputs["in"] = make_float3(0.25f, 0.5f, 0.75f);
  transform.string_inputs["fromspace"] = "";
  transform.string_inputs["tospace"] = "";
  transform.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{transform}}, &graph));

  VectorTransformNode *lowered = nullptr;
  for (ShaderNode *node : graph.nodes) {
    lowered = node->name == "DefaultPoint" ? dynamic_cast<VectorTransformNode *>(node) : lowered;
  }
  ASSERT_NE(lowered, nullptr);
  EXPECT_EQ(lowered->get_transform_type(), NODE_VECTOR_TRANSFORM_TYPE_POINT);
  EXPECT_EQ(lowered->get_convert_from(), NODE_VECTOR_TRANSFORM_CONVERT_SPACE_WORLD);
  EXPECT_EQ(lowered->get_convert_to(), NODE_VECTOR_TRANSFORM_CONVERT_SPACE_WORLD);
  EXPECT_EQ(lowered->get_vector(), make_float3(0.25f, 0.5f, 0.75f));
}

TEST(materialx_graph, rejects_malformed_native_materialx_space_transforms_without_mutation)
{
  materialx::Node transform;
  transform.name = "BadTransform";
  transform.nodedef = "ND_transformpoint_vector3";
  transform.vector3_inputs["in"] = make_float3(0.25f, 0.5f, 0.75f);
  transform.string_inputs["fromspace"] = "world";
  transform.string_inputs["tospace"] = "model";
  transform.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  EmissionNode *sentinel = graph.create_node<EmissionNode>();
  graph.connect(sentinel->output("Emission"), graph.output()->input("Surface"));
  const size_t original_node_count = graph.nodes.size();
  ShaderOutput *const original_surface_link = graph.output()->input("Surface")->link;

  EXPECT_FALSE(materialx::lower({{transform}}, &graph));
  EXPECT_EQ(graph.nodes.size(), original_node_count);
  EXPECT_EQ(graph.output()->input("Surface")->link, original_surface_link);

  transform.string_inputs["tospace"] = "object";
  transform.string_inputs.erase("fromspace");
  EXPECT_FALSE(materialx::lower({{transform}}, &graph));
  EXPECT_EQ(graph.nodes.size(), original_node_count);
  EXPECT_EQ(graph.output()->input("Surface")->link, original_surface_link);
}

TEST(materialx_graph, lowers_exact_vector_rotation_utilities_to_native_vector_rotate)
{
  materialx::Node uv;
  uv.name = "UV";
  uv.nodedef = "ND_constant_vector2";
  uv.vector2_inputs["value"] = make_float2(0.25f, 0.75f);
  uv.outputs["out"] = materialx::Type::Vector2;

  materialx::Node rotate2d;
  rotate2d.name = "Rotate2D";
  rotate2d.nodedef = "ND_rotate2d_vector2";
  rotate2d.links["in"] = {"UV", "out", materialx::Type::Vector2};
  rotate2d.inputs["amount"] = 90.0f;
  rotate2d.outputs["out"] = materialx::Type::Vector2;

  materialx::Node vector;
  vector.name = "Vector";
  vector.nodedef = "ND_constant_vector3";
  vector.vector3_inputs["value"] = make_float3(1.0f, 0.0f, 0.0f);
  vector.outputs["out"] = materialx::Type::Vector3;

  materialx::Node angle;
  angle.name = "Angle";
  angle.nodedef = "ND_constant_float";
  angle.inputs["value"] = 180.0f;
  angle.outputs["out"] = materialx::Type::Float;

  materialx::Node rotate3d;
  rotate3d.name = "Rotate3D";
  rotate3d.nodedef = "ND_rotate3d_vector3";
  rotate3d.links["in"] = {"Vector", "out", materialx::Type::Vector3};
  rotate3d.links["amount"] = {"Angle", "out", materialx::Type::Float};
  rotate3d.vector3_inputs["axis"] = make_float3(0.0f, 1.0f, 0.0f);
  rotate3d.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{uv, rotate2d, vector, angle, rotate3d}}, &graph));

  ShaderNode *uv_node = nullptr;
  ShaderNode *vector_node = nullptr;
  ShaderNode *angle_node = nullptr;
  MaterialXVectorRotateNode *rotate2d_node = nullptr;
  MaterialXVectorRotateNode *rotate3d_node = nullptr;
  MathNode *rotate2d_radians = nullptr;
  MathNode *rotate3d_radians = nullptr;
  for (ShaderNode *node : graph.nodes) {
    uv_node = node->name == "UV" ? node : uv_node;
    vector_node = node->name == "Vector" ? node : vector_node;
    angle_node = node->name == "Angle" ? node : angle_node;
    rotate2d_node = node->name == "Rotate2D" ? dynamic_cast<MaterialXVectorRotateNode *>(node) : rotate2d_node;
    rotate3d_node = node->name == "Rotate3D" ? dynamic_cast<MaterialXVectorRotateNode *>(node) : rotate3d_node;
    rotate2d_radians = node->name == "Rotate2D.radians" ? dynamic_cast<MathNode *>(node) : rotate2d_radians;
    rotate3d_radians = node->name == "Rotate3D.radians" ? dynamic_cast<MathNode *>(node) : rotate3d_radians;
  }

  ASSERT_NE(rotate2d_node, nullptr);
  EXPECT_EQ(rotate2d_node->get_rotate_type(), NODE_VECTOR_ROTATE_TYPE_AXIS_Z);
  EXPECT_TRUE(rotate2d_node->get_invert());
  ASSERT_NE(rotate2d_radians, nullptr);
  EXPECT_EQ(rotate2d_radians->get_math_type(), NODE_MATH_RADIANS);
  EXPECT_FLOAT_EQ(rotate2d_radians->get_value1(), 90.0f);
  ASSERT_NE(uv_node, nullptr);
  EXPECT_EQ(rotate2d_node->input("Vector")->link, uv_node->output("Vector"));
  EXPECT_EQ(rotate2d_node->input("Angle")->link, rotate2d_radians->output("Value"));

  ASSERT_NE(rotate3d_node, nullptr);
  EXPECT_EQ(rotate3d_node->get_rotate_type(), NODE_VECTOR_ROTATE_TYPE_AXIS);
  EXPECT_TRUE(rotate3d_node->get_invert());
  EXPECT_EQ(rotate3d_node->get_axis(), make_float3(0.0f, 1.0f, 0.0f));
  ASSERT_NE(rotate3d_radians, nullptr);
  EXPECT_EQ(rotate3d_radians->get_math_type(), NODE_MATH_RADIANS);
  ASSERT_NE(vector_node, nullptr);
  ASSERT_NE(angle_node, nullptr);
  EXPECT_EQ(rotate3d_node->input("Vector")->link, vector_node->output("Vector"));
  EXPECT_EQ(rotate3d_node->input("Angle")->link, rotate3d_radians->output("Value"));
  EXPECT_EQ(rotate3d_radians->input("Value1")->link, angle_node->output("Value"));
}

TEST(materialx_graph, lowers_connected_rotate3d_axis_to_native_vector_rotate)
{
  materialx::Node input;
  input.name = "Input";
  input.nodedef = "ND_constant_vector3";
  input.vector3_inputs["value"] = make_float3(1.0f, 0.0f, 0.0f);
  input.outputs["out"] = materialx::Type::Vector3;

  materialx::Node axis;
  axis.name = "Axis";
  axis.nodedef = "ND_constant_vector3";
  axis.vector3_inputs["value"] = make_float3(0.0f, 1.0f, 0.0f);
  axis.outputs["out"] = materialx::Type::Vector3;

  materialx::Node rotate;
  rotate.name = "Rotate3D";
  rotate.nodedef = "ND_rotate3d_vector3";
  rotate.links["in"] = {"Input", "out", materialx::Type::Vector3};
  rotate.links["axis"] = {"Axis", "out", materialx::Type::Vector3};
  rotate.inputs["amount"] = 45.0f;
  rotate.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{input, axis, rotate}}, &graph));
  ShaderNode *axis_node = nullptr;
  MaterialXVectorRotateNode *rotate_node = nullptr;
  for (ShaderNode *node : graph.nodes) {
    axis_node = node->name == "Axis" ? node : axis_node;
    rotate_node = node->name == "Rotate3D" ? dynamic_cast<MaterialXVectorRotateNode *>(node) : rotate_node;
  }
  ASSERT_NE(axis_node, nullptr);
  ASSERT_NE(rotate_node, nullptr);
  EXPECT_EQ(rotate_node->get_rotate_type(), NODE_VECTOR_ROTATE_TYPE_AXIS);
  EXPECT_EQ(rotate_node->input("Axis")->link, axis_node->output("Vector"));
}

TEST(materialx_graph, lowers_vector_rotation_utilities_with_installed_defaults)
{
  materialx::Node rotate2d;
  rotate2d.name = "Rotate2DDefaults";
  rotate2d.nodedef = "ND_rotate2d_vector2";
  rotate2d.outputs["out"] = materialx::Type::Vector2;

  materialx::Node rotate3d;
  rotate3d.name = "Rotate3DDefaults";
  rotate3d.nodedef = "ND_rotate3d_vector3";
  rotate3d.outputs["out"] = materialx::Type::Vector3;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{rotate2d, rotate3d}}, &graph));

  MaterialXVectorRotateNode *rotate2d_node = nullptr;
  MaterialXVectorRotateNode *rotate3d_node = nullptr;
  MathNode *rotate2d_radians = nullptr;
  MathNode *rotate3d_radians = nullptr;
  for (ShaderNode *node : graph.nodes) {
    rotate2d_node = node->name == "Rotate2DDefaults" ? dynamic_cast<MaterialXVectorRotateNode *>(node) :
                                                       rotate2d_node;
    rotate3d_node = node->name == "Rotate3DDefaults" ? dynamic_cast<MaterialXVectorRotateNode *>(node) :
                                                       rotate3d_node;
    rotate2d_radians = node->name == "Rotate2DDefaults.radians" ? dynamic_cast<MathNode *>(node) :
                                                                  rotate2d_radians;
    rotate3d_radians = node->name == "Rotate3DDefaults.radians" ? dynamic_cast<MathNode *>(node) :
                                                                  rotate3d_radians;
  }

  ASSERT_NE(rotate2d_node, nullptr);
  EXPECT_EQ(rotate2d_node->get_vector(), zero_float3());
  ASSERT_NE(rotate2d_radians, nullptr);
  EXPECT_FLOAT_EQ(rotate2d_radians->get_value1(), 0.0f);
  EXPECT_EQ(rotate2d_node->input("Vector")->link, nullptr);
  EXPECT_EQ(rotate2d_radians->input("Value1")->link, nullptr);

  ASSERT_NE(rotate3d_node, nullptr);
  EXPECT_EQ(rotate3d_node->get_vector(), zero_float3());
  EXPECT_EQ(rotate3d_node->get_axis(), make_float3(0.0f, 1.0f, 0.0f));
  ASSERT_NE(rotate3d_radians, nullptr);
  EXPECT_FLOAT_EQ(rotate3d_radians->get_value1(), 0.0f);
  EXPECT_EQ(rotate3d_node->input("Vector")->link, nullptr);
  EXPECT_EQ(rotate3d_radians->input("Value1")->link, nullptr);
}

TEST(materialx_graph, rejects_unsafe_vector_rotation_utilities_without_mutating_graph)
{
  materialx::Node rotate2d;
  rotate2d.name = "Rotate2D";
  rotate2d.nodedef = "ND_rotate2d_vector2";
  rotate2d.vector2_inputs["in"] = make_float2(1.0f, 0.0f);
  rotate2d.inputs["amount"] = std::numeric_limits<float>::infinity();
  rotate2d.outputs["out"] = materialx::Type::Vector2;

  ShaderGraph graph;
  graph.create_node<MathNode>()->name = "sentinel";
  const size_t original_node_count = graph.nodes.size();
  EXPECT_FALSE(materialx::lower({{rotate2d}}, &graph));
  ASSERT_EQ(graph.nodes.size(), original_node_count);
  EXPECT_EQ(graph.nodes[original_node_count - 1]->name, "sentinel");

  materialx::Node rotate3d;
  rotate3d.name = "Rotate3D";
  rotate3d.nodedef = "ND_rotate3d_vector3";
  rotate3d.vector3_inputs["in"] = make_float3(1.0f, 0.0f, 0.0f);
  rotate3d.inputs["amount"] = 45.0f;
  rotate3d.vector3_inputs["axis"] = make_float3(0.0f, 0.0f, 0.0f);
  rotate3d.outputs["out"] = materialx::Type::Vector3;

  EXPECT_FALSE(materialx::lower({{rotate3d}}, &graph));
  ASSERT_EQ(graph.nodes.size(), original_node_count);
  EXPECT_EQ(graph.nodes[original_node_count - 1]->name, "sentinel");
}

TEST(materialx_graph, lowers_vector4_norm_and_metric_math_with_w_sidecar)
{
  /* Real MaterialX stdlib sources: libraries/stdlib/stdlib_defs.mtlx declares
   * ND_normalize/magnitude/distance/dotproduct_vector4 in nodegroup="math";
   * genglsl/stdlib_genglsl_impl.mtlx lines 443-456 and genosl sibling lines
   * 432-445 implement them as normalize/length/distance/dot over all four
   * components. */
  materialx::Node first;
  first.name = "First";
  first.nodedef = "ND_constant_vector4";
  first.vector4_inputs["value"] = make_float4(3.0f, 4.0f, 0.0f, 12.0f);
  first.outputs["out"] = materialx::Type::Vector4;

  materialx::Node second;
  second.name = "Second";
  second.nodedef = "ND_constant_vector4";
  second.vector4_inputs["value"] = make_float4(1.0f, 2.0f, 3.0f, 4.0f);
  second.outputs["out"] = materialx::Type::Vector4;

  materialx::Node normalize;
  normalize.name = "Normalize";
  normalize.nodedef = "ND_normalize_vector4";
  normalize.links["in"] = {"First", "out", materialx::Type::Vector4};
  normalize.outputs["out"] = materialx::Type::Vector4;

  materialx::Node magnitude;
  magnitude.name = "Magnitude";
  magnitude.nodedef = "ND_magnitude_vector4";
  magnitude.links["in"] = {"Normalize", "out", materialx::Type::Vector4};
  magnitude.outputs["out"] = materialx::Type::Float;

  materialx::Node distance;
  distance.name = "Distance";
  distance.nodedef = "ND_distance_vector4";
  distance.links["in1"] = {"Normalize", "out", materialx::Type::Vector4};
  distance.links["in2"] = {"Second", "out", materialx::Type::Vector4};
  distance.outputs["out"] = materialx::Type::Float;

  materialx::Node dot;
  dot.name = "Dot";
  dot.nodedef = "ND_dotproduct_vector4";
  dot.links["in1"] = {"Normalize", "out", materialx::Type::Vector4};
  dot.links["in2"] = {"Second", "out", materialx::Type::Vector4};
  dot.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{first, second, normalize, magnitude, distance, dot}}, &graph));
  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[node->name.string()] = node;
  }
  ASSERT_NE(dynamic_cast<VectorMathNode *>(lowered["Normalize"]), nullptr);
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["Normalize"])->get_math_type(),
            NODE_VECTOR_MATH_SCALE);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["Normalize.W"]), nullptr);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["Normalize.W"])->get_math_type(), NODE_MATH_DIVIDE);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["Magnitude"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["Distance"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["Dot"]), nullptr);
  ASSERT_NE(dynamic_cast<MathNode *>(lowered["Dot.W.product"]), nullptr);
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["Distance.xyz"])->input("Vector1")->link,
            lowered["Normalize"]->output("Vector"));
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["Distance.xyz"])->input("Vector2")->link,
            lowered["Second"]->output("Vector"));
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["Magnitude"])->get_math_type(), NODE_MATH_SQRT);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["Distance"])->get_math_type(),
            NODE_MATH_MATERIALX_SQRT);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["Dot"])->get_math_type(), NODE_MATH_ADD);
  ASSERT_NE(dynamic_cast<VectorMathNode *>(lowered["Dot.xyz"]), nullptr);
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["Dot.xyz"])->input("Vector1")->link,
            lowered["Normalize"]->output("Vector"));
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["Dot.xyz"])->input("Vector2")->link,
            lowered["Second"]->output("Vector"));
  EXPECT_EQ(dynamic_cast<VectorMathNode *>(lowered["Dot.xyz"])->get_math_type(),
            NODE_VECTOR_MATH_DOT_PRODUCT);
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["Dot.W.product"])->input("Value1")->link,
            lowered["Normalize.W"]->output("Value"));
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["Dot.W.product"])->input("Value2")->link,
            lowered["Second.W"]->output("Value"));
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["Dot"])->input("Value1")->link,
            lowered["Dot.xyz"]->output("Value"));
  EXPECT_EQ(dynamic_cast<MathNode *>(lowered["Dot"])->input("Value2")->link,
            lowered["Dot.W.product"]->output("Value"));
}

TEST(materialx_graph, lowers_literal_vector4_metric_math_with_w_sidecar)
{
  /* These measured failures are scalar outputs whose MaterialX definition uses
   * all four vector4 components. Literal operands must seed both the native XYZ
   * math and the parallel W scalar chain before lower() reaches the connect
   * pass, otherwise Cycles computes only the three-component part. */
  materialx::Node magnitude;
  magnitude.name = "Magnitude";
  magnitude.nodedef = "ND_magnitude_vector4";
  magnitude.vector4_inputs["in"] = make_float4(0.0f, 3.0f, 4.0f, 12.0f);
  magnitude.outputs["out"] = materialx::Type::Float;

  materialx::Node distance;
  distance.name = "Distance";
  distance.nodedef = "ND_distance_vector4";
  distance.vector4_inputs["in1"] = make_float4(1.0f, 2.0f, 3.0f, 4.0f);
  distance.vector4_inputs["in2"] = make_float4(5.0f, 2.0f, -3.0f, 12.0f);
  distance.outputs["out"] = materialx::Type::Float;

  materialx::Node dot;
  dot.name = "Dot";
  dot.nodedef = "ND_dotproduct_vector4";
  dot.vector4_inputs["in1"] = make_float4(1.0f, 2.0f, 3.0f, 4.0f);
  dot.vector4_inputs["in2"] = make_float4(5.0f, 2.0f, -3.0f, 12.0f);
  dot.outputs["out"] = materialx::Type::Float;

  ShaderGraph graph;
  ASSERT_TRUE(materialx::lower({{magnitude, distance, dot}}, &graph));
  std::unordered_map<string, ShaderNode *> lowered;
  for (ShaderNode *node : graph.nodes) {
    lowered[node->name.string()] = node;
  }

  const auto *magnitude_input = dynamic_cast<SeparateXYZNode *>(lowered["Magnitude.input"]);
  const auto *magnitude_w_scaled = dynamic_cast<MathNode *>(lowered["Magnitude.W.scaled"]);
  const auto *magnitude_scale = dynamic_cast<MathNode *>(lowered["Magnitude.scale"]);
  ASSERT_NE(magnitude_input, nullptr);
  ASSERT_NE(magnitude_w_scaled, nullptr);
  ASSERT_NE(magnitude_scale, nullptr);
  EXPECT_EQ(magnitude_input->get_vector(), make_float3(0.0f, 3.0f, 4.0f));
  EXPECT_EQ(magnitude_w_scaled->get_math_type(), NODE_MATH_DIVIDE);
  EXPECT_FLOAT_EQ(magnitude_w_scaled->get_value1(), 12.0f);
  EXPECT_EQ(magnitude_scale->get_math_type(), NODE_MATH_MAXIMUM);

  const auto *distance_xyz = dynamic_cast<VectorMathNode *>(lowered["Distance.xyz"]);
  const auto *distance_w_delta = dynamic_cast<MathNode *>(lowered["Distance.W.delta"]);
  ASSERT_NE(distance_xyz, nullptr);
  ASSERT_NE(distance_w_delta, nullptr);
  EXPECT_EQ(distance_xyz->get_math_type(), NODE_VECTOR_MATH_DISTANCE);
  EXPECT_EQ(distance_xyz->get_vector1(), make_float3(1.0f, 2.0f, 3.0f));
  EXPECT_EQ(distance_xyz->get_vector2(), make_float3(5.0f, 2.0f, -3.0f));
  EXPECT_FLOAT_EQ(distance_w_delta->get_value1(), 4.0f);
  EXPECT_FLOAT_EQ(distance_w_delta->get_value2(), 12.0f);

  auto *dot_xyz = dynamic_cast<VectorMathNode *>(lowered["Dot.xyz"]);
  auto *dot_w_product = dynamic_cast<MathNode *>(lowered["Dot.W.product"]);
  ASSERT_NE(dot_xyz, nullptr);
  ASSERT_NE(dot_w_product, nullptr);
  auto *dot_sum = dynamic_cast<MathNode *>(lowered["Dot"]);
  ASSERT_NE(dot_sum, nullptr);
  EXPECT_EQ(dot_xyz->get_math_type(), NODE_VECTOR_MATH_DOT_PRODUCT);
  EXPECT_EQ(dot_xyz->get_vector1(), make_float3(1.0f, 2.0f, 3.0f));
  EXPECT_EQ(dot_xyz->get_vector2(), make_float3(5.0f, 2.0f, -3.0f));
  EXPECT_FLOAT_EQ(dot_w_product->get_value1(), 4.0f);
  EXPECT_FLOAT_EQ(dot_w_product->get_value2(), 12.0f);
  EXPECT_EQ(dot_sum->input("Value1")->link, dot_xyz->output("Value"));
  EXPECT_EQ(dot_sum->input("Value2")->link, dot_w_product->output("Value"));
}

TEST(materialx_graph, distance_vector4_w_same_nonfinite_producer_preserves_nan)
{
  for (const bool infinity_producer : {false, true}) {
    SCOPED_TRACE(infinity_producer ? "Exp100 same alias" : "Divide1by0 same alias");
    materialx::Node producer{"Producer", infinity_producer ? "ND_exp_float" :
                                                          "ND_divide_float"};
    if (infinity_producer) {
      producer.inputs["in"] = 100.0f;
    }
    else {
      producer.inputs["in1"] = 1.0f;
      producer.inputs["in2"] = 0.0f;
    }
    producer.outputs["out"] = materialx::Type::Float;
    materialx::Node shared{"Shared", "ND_combine4_vector4"};
    shared.inputs["in1"] = 0.0f;
    shared.inputs["in2"] = 0.0f;
    shared.inputs["in3"] = 0.0f;
    shared.links["in4"] = {"Producer", "out", materialx::Type::Float};
    shared.outputs["out"] = materialx::Type::Vector4;
    materialx::Node distance{"Distance", "ND_distance_vector4"};
    distance.links["in1"] = {"Shared", "out", materialx::Type::Vector4};
    distance.links["in2"] = {"Shared", "out", materialx::Type::Vector4};
    distance.outputs["out"] = materialx::Type::Float;
    materialx::Node sink{"Sink", "ND_add_float"};
    sink.links["in1"] = {"Distance", "out", materialx::Type::Float};
    sink.inputs["in2"] = 1.0f;
    sink.outputs["out"] = materialx::Type::Float;
    BaseContractFoldGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower({{producer, shared, distance, sink}}, &graph, &error))
        << error;
    auto *shared_w = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, "Shared.W"));
    auto *delta = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, "Distance.W.delta"));
    auto *square = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, "Distance.W.square"));
    auto *sum = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, "Distance.length_squared"));
    auto *length = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, "Distance"));
    auto *consumer = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, "Sink"));
    ASSERT_NE(shared_w, nullptr);
    ASSERT_NE(delta, nullptr);
    ASSERT_NE(square, nullptr);
    ASSERT_NE(sum, nullptr);
    ASSERT_NE(length, nullptr);
    ASSERT_NE(consumer, nullptr);
    EXPECT_EQ(length->get_math_type(), NODE_MATH_MATERIALX_SQRT);
    ASSERT_EQ(delta->input("Value1")->link, shared_w->output("Value"));
    ASSERT_EQ(delta->input("Value2")->link, shared_w->output("Value"));
    ASSERT_EQ(square->input("Value1")->link, delta->output("Value"));
    ASSERT_EQ(square->input("Value2")->link, delta->output("Value"));
    ASSERT_EQ(sum->input("Value2")->link, square->output("Value"));
    ASSERT_EQ(length->input("Value1")->link, sum->output("Value"));
    ASSERT_EQ(consumer->input("Value1")->link, length->output("Value"));
    graph.fold_constants();
    ASSERT_EQ(consumer->input("Value1")->link, nullptr);
    EXPECT_TRUE(materialx_divide_test_is_nan(consumer->get_value1()))
        << "The W-only nonfinite delta was erased by Distance's final square root";
  }
}

TEST(materialx_graph, distance_vector4_private_sqrt_preserves_literal_and_linked_finite_w)
{
  for (const bool linked : {false, true}) {
    SCOPED_TRACE(linked ? "linked vector4 operands" : "literal vector4 operands");
    materialx::Graph source;
    materialx::Node distance{"Distance", "ND_distance_vector4"};
    distance.outputs["out"] = materialx::Type::Float;
    const float4 first = make_float4(1.0f, 2.0f, 3.0f, 4.0f);
    const float4 second = make_float4(1.0f, 2.0f, 3.0f, 1.0f);
    if (linked) {
      materialx::Node a{"First", "ND_constant_vector4"};
      a.vector4_inputs["value"] = first;
      a.outputs["out"] = materialx::Type::Vector4;
      materialx::Node b{"Second", "ND_constant_vector4"};
      b.vector4_inputs["value"] = second;
      b.outputs["out"] = materialx::Type::Vector4;
      source.nodes.push_back(a);
      source.nodes.push_back(b);
      distance.links["in1"] = {"First", "out", materialx::Type::Vector4};
      distance.links["in2"] = {"Second", "out", materialx::Type::Vector4};
    }
    else {
      distance.vector4_inputs["in1"] = first;
      distance.vector4_inputs["in2"] = second;
    }
    source.nodes.push_back(distance);
    materialx::Node sink{"Sink", "ND_add_float"};
    sink.links["in1"] = {"Distance", "out", materialx::Type::Float};
    sink.inputs["in2"] = 1.0f;
    sink.outputs["out"] = materialx::Type::Float;
    source.nodes.push_back(sink);
    BaseContractFoldGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
    auto *length = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, "Distance"));
    auto *consumer = dynamic_cast<MathNode *>(materialx_divide_named_node(graph, "Sink"));
    ASSERT_NE(length, nullptr);
    ASSERT_NE(consumer, nullptr);
    EXPECT_EQ(length->get_math_type(), NODE_MATH_MATERIALX_SQRT);
    ASSERT_EQ(consumer->input("Value1")->link, length->output("Value"));
    graph.fold_constants();
    ASSERT_EQ(consumer->input("Value1")->link, nullptr);
    EXPECT_FLOAT_EQ(consumer->get_value1(), 3.0f);
  }
}



TEST(materialx_graph, transformnormal_same_space_normalizes)
{
  for (const char *space : {"world", "object"}) {
    SCOPED_TRACE(space);
    materialx::Node node{"Normal", "ND_transformnormal_vector3"};
    node.vector3_inputs["in"] = make_float3(0.0f, 3.0f, 4.0f);
    node.string_inputs["fromspace"] = space;
    node.string_inputs["tospace"] = space;
    node.outputs["out"] = materialx::Type::Vector3;
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{node}}, &graph));
    VectorMathNode *normalize = nullptr;
    for (ShaderNode *n : graph.nodes) {
      normalize = n->name == "Normal" ? dynamic_cast<VectorMathNode *>(n) : normalize;
    }
    ASSERT_NE(normalize, nullptr);
    EXPECT_EQ(normalize->get_math_type(), NODE_VECTOR_MATH_NORMALIZE);
    EXPECT_EQ(normalize->get_vector1(), make_float3(0.0f, 3.0f, 4.0f));
  }
}
CCL_NAMESPACE_END
