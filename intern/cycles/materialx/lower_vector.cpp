/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/graph.h"
#include "materialx/nodedef_families.h"
#include "materialx/nodedef_registry.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "scene/shader_nodes_materialx.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX vector-math family (see lower_combine_separate.cpp for the
 * family's channel combine/separate and place2d siblings): the Vector4
 * norm/metric operations (normalize, magnitude, distance, dotproduct --
 * Vector4 values are represented internally as XYZ plus a parallel ".W"
 * scalar, so each builds or consumes the scalar companion), the 2D/3D
 * rotations, and the world/object space transforms. The vector2/vector3
 * normalize/magnitude/dot/cross/reflect/refract siblings lower through the
 * shared vector-math branches that stay in graph.cpp (their reader side
 * lives in read_vector.cpp). */
constexpr const char *normalize_vector4_id = "ND_normalize_vector4";
constexpr const char *magnitude_vector4_id = "ND_magnitude_vector4";
constexpr const char *distance_vector4_id = "ND_distance_vector4";
constexpr const char *dotproduct_vector4_id = "ND_dotproduct_vector4";
constexpr const char *rotate2d_vector2_id = "ND_rotate2d_vector2";
constexpr const char *rotate3d_vector3_id = "ND_rotate3d_vector3";
constexpr const char *transformpoint_vector3_id = "ND_transformpoint_vector3";
constexpr const char *transformvector_vector3_id = "ND_transformvector_vector3";
constexpr const char *transformnormal_vector3_id = "ND_transformnormal_vector3";

/* Family-domain predicate copies. The graph.cpp originals of the first two
 * STAY: the Vector4 literal-payload admission allow-list runs for every node
 * before the validate hook, and the staying separate4_vector4 /
 * convert_vector4_color4 chain branches read them through their has_native_w
 * neighbor checks. */
bool vector4_math_returns_float(const string &nodedef)
{
  return nodedef == magnitude_vector4_id || nodedef == distance_vector4_id ||
         nodedef == dotproduct_vector4_id;
}

bool is_vector4_norm_or_metric_math(const string &nodedef)
{
  return nodedef == normalize_vector4_id || vector4_math_returns_float(nodedef);
}

bool vector4_math_is_unary(const string &nodedef)
{
  return nodedef == normalize_vector4_id || nodedef == magnitude_vector4_id;
}

bool is_space_transform(const string &nodedef)
{
  return nodedef == transformpoint_vector3_id || nodedef == transformvector_vector3_id ||
         nodedef == transformnormal_vector3_id;
}

bool is_supported_transform_space(const string &space)
{
  return space == "world" || space == "object" || space == "camera" || space.empty();
}

NodeVectorTransformConvertSpace vector_transform_space(const string &space)
{
  if (space == "object") {
    return NODE_VECTOR_TRANSFORM_CONVERT_SPACE_OBJECT;
  }
  if (space == "camera") {
    return NODE_VECTOR_TRANSFORM_CONVERT_SPACE_CAMERA;
  }
  return NODE_VECTOR_TRANSFORM_CONVERT_SPACE_WORLD;
}

/* --- Validation (verbatim from validate()'s chain branches) --- */

bool validate_vector4_norm_metric(const Node &node, const ValidateContext &ctx)
{
  const bool unary = vector4_math_is_unary(node.nodedef);
  const Type output_type = vector4_math_returns_float(node.nodedef) ? Type::Float : Type::Vector4;
  const auto valid_vector4_operand = [&](const char *name) {
    const auto literal = node.vector4_inputs.find(name);
    const auto link = node.links.find(name);
    return (literal != node.vector4_inputs.end()) != (link != node.links.end()) &&
           (literal != node.vector4_inputs.end() ? ctx.finite(literal->second) :
                                                   ctx.valid_link(link->second, Type::Vector4));
  };
  const Type *out = ValidateContext::find(node.outputs, "out");
  if (!valid_vector4_operand(unary ? "in" : "in1") || (!unary && !valid_vector4_operand("in2")) ||
      node.vector4_inputs.size() + node.links.size() != size_t(unary ? 1 : 2) ||
      node.outputs.size() != 1 || out == nullptr || *out != output_type || !node.inputs.empty() ||
      !node.int_inputs.empty() || !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
      !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
      !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
      !node.string_inputs.empty() || !node.asset_inputs.empty() ||
      std::any_of(node.vector4_inputs.begin(),
                  node.vector4_inputs.end(),
                  [&](const auto &input) {
                    return unary ? input.first != "in" :
                                   input.first != "in1" && input.first != "in2";
                  }) ||
      std::any_of(node.links.begin(), node.links.end(), [&](const auto &input) {
        return unary ? input.first != "in" : input.first != "in1" && input.first != "in2";
      }))
  {
    return false;
  }
  return true;
}

bool validate_rotate2d(const Node &node, const ValidateContext &ctx)
{
  const float2 *in_literal = ValidateContext::find(node.vector2_inputs, "in");
  const float *amount_literal = ValidateContext::find(node.inputs, "amount");
  const Link *in_link = ValidateContext::find(node.links, "in");
  const Link *amount_link = ValidateContext::find(node.links, "amount");
  const bool input_value = in_literal != nullptr;
  const bool input_link = in_link != nullptr;
  const bool amount_value = amount_literal != nullptr;
  const bool amount_link_present = amount_link != nullptr;
  const Type *out = ValidateContext::find(node.outputs, "out");
  if ((input_value && input_link) || (amount_value && amount_link_present) ||
      (input_value && (!std::isfinite(in_literal->x) || !std::isfinite(in_literal->y))) ||
      (amount_value && !std::isfinite(*amount_literal)) ||
      (input_link && !ctx.valid_link(*in_link, Type::Vector2)) ||
      (amount_link_present && !ctx.valid_link(*amount_link, Type::Float)) ||
      node.outputs.size() != 1 || out == nullptr || *out != Type::Vector2 ||
      node.links.size() != size_t(input_link) + size_t(amount_link_present) ||
      node.vector2_inputs.size() != size_t(input_value) ||
      node.inputs.size() != size_t(amount_value) || !node.int_inputs.empty() ||
      !node.color3_inputs.empty() || !node.vector3_inputs.empty() ||
      !node.string_inputs.empty() || !node.asset_inputs.empty())
  {
    return false;
  }
  return true;
}

bool validate_rotate3d(const Node &node, const ValidateContext &ctx)
{
  const float3 *in_literal = ValidateContext::find(node.vector3_inputs, "in");
  const float *amount_literal = ValidateContext::find(node.inputs, "amount");
  const Link *in_link = ValidateContext::find(node.links, "in");
  const Link *amount_link = ValidateContext::find(node.links, "amount");
  const Link *axis_link_entry = ValidateContext::find(node.links, "axis");
  const bool input_value = in_literal != nullptr;
  const bool input_link = in_link != nullptr;
  const bool amount_value = amount_literal != nullptr;
  const bool amount_link_present = amount_link != nullptr;
  const float3 *axis = ValidateContext::find(node.vector3_inputs, "axis");
  const bool axis_value = axis != nullptr;
  const bool axis_link = axis_link_entry != nullptr;
  const bool valid_axis = !axis_value ||
                          (std::isfinite(axis->x) && std::isfinite(axis->y) &&
                           std::isfinite(axis->z) && len(*axis) != 0.0f);
  const Type *out = ValidateContext::find(node.outputs, "out");
  if ((input_value && input_link) || (amount_value && amount_link_present) ||
      (axis_value && axis_link) || !valid_axis ||
      (input_value && (!std::isfinite(in_literal->x) || !std::isfinite(in_literal->y) ||
                       !std::isfinite(in_literal->z))) ||
      (amount_value && !std::isfinite(*amount_literal)) ||
      (input_link && !ctx.valid_link(*in_link, Type::Vector3)) ||
      (amount_link_present && !ctx.valid_link(*amount_link, Type::Float)) ||
      (axis_link && !ctx.valid_link(*axis_link_entry, Type::Vector3)) ||
      node.outputs.size() != 1 || out == nullptr || *out != Type::Vector3 ||
      node.links.size() != size_t(input_link) + size_t(amount_link_present) + size_t(axis_link) ||
      node.vector3_inputs.size() != size_t(input_value) + size_t(axis_value) ||
      node.inputs.size() != size_t(amount_value) || !node.int_inputs.empty() ||
      !node.color3_inputs.empty() || !node.vector2_inputs.empty() ||
      !node.string_inputs.empty() || !node.asset_inputs.empty())
  {
    return false;
  }
  return true;
}

bool validate_space_transform(const Node &node, const ValidateContext &ctx)
{
  const auto input = node.vector3_inputs.find("in");
  const auto input_link = node.links.find("in");
  const auto fromspace = node.string_inputs.find("fromspace");
  const auto tospace = node.string_inputs.find("tospace");
  const auto output = node.outputs.find("out");
  /* fromspace == tospace == "" (the NodeDef defaults) is MaterialX's
   * identity transform for all three nodes. */
  const bool same_default_space = fromspace != node.string_inputs.end() &&
                                  tospace != node.string_inputs.end() &&
                                  fromspace->second.empty() && tospace->second.empty();
  const bool named_transform_spaces = fromspace != node.string_inputs.end() &&
                                      tospace != node.string_inputs.end() &&
                                      is_supported_transform_space(fromspace->second) &&
                                      is_supported_transform_space(tospace->second);
  if ((input == node.vector3_inputs.end()) == (input_link == node.links.end()) ||
      (input_link != node.links.end() && !ctx.valid_link(input_link->second, Type::Vector3)) ||
      fromspace == node.string_inputs.end() || tospace == node.string_inputs.end() ||
      (!named_transform_spaces && !same_default_space) || output == node.outputs.end() ||
      output->second != Type::Vector3 || node.outputs.size() != 1 ||
      node.vector3_inputs.size() != size_t(input != node.vector3_inputs.end()) ||
      node.links.size() != size_t(input_link != node.links.end()) ||
      node.string_inputs.size() != 2 || !node.inputs.empty() || !node.int_inputs.empty() ||
      !node.color3_inputs.empty() || !node.vector2_inputs.empty() ||
      !node.float4_inputs.empty() || !node.asset_inputs.empty())
  {
    return false;
  }
  return true;
}

/* --- Creation handlers (verbatim from lower_nodes()'s creation pass) --- */

bool lower_create_vector(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  unordered_map<string, ShaderNode *> &lowered_nodes = ctx.lowered_nodes;
  ShaderNode *lowered = nullptr;
  if (is_vector4_norm_or_metric_math(node.nodedef)) {
    const bool unary = vector4_math_is_unary(node.nodedef);
    SeparateXYZNode *first = graph->create_node<SeparateXYZNode>();
    first->name = node.name + (unary ? ".input" : ".first");
    lowered_nodes.emplace(first->name, first);
    if (node.nodedef == normalize_vector4_id) {
      VectorMathNode *xyz_length = graph->create_node<VectorMathNode>();
      xyz_length->name = node.name + ".xyz_length";
      xyz_length->set_math_type(NODE_VECTOR_MATH_LENGTH);
      MathNode *xyz_square = graph->create_node<MathNode>();
      xyz_square->name = node.name + ".xyz_square";
      xyz_square->set_math_type(NODE_MATH_MULTIPLY);
      MathNode *w_square = graph->create_node<MathNode>();
      w_square->name = node.name + ".W.square";
      w_square->set_math_type(NODE_MATH_MULTIPLY);
      VectorMathNode *scaled = graph->create_node<VectorMathNode>();
      scaled->set_math_type(NODE_VECTOR_MATH_SCALE);
      if (const auto input = node.vector4_inputs.find("in"); input != node.vector4_inputs.end()) {
        xyz_length->set_vector1(make_float3(input->second.x, input->second.y, input->second.z));
        scaled->set_vector1(make_float3(input->second.x, input->second.y, input->second.z));
        w_square->set_value1(input->second.w);
        w_square->set_value2(input->second.w);
      }
      MathNode *sum = graph->create_node<MathNode>();
      sum->name = node.name + ".length_squared";
      sum->set_math_type(NODE_MATH_ADD);
      MathNode *length = graph->create_node<MathNode>();
      length->name = node.name + ".length";
      length->set_math_type(NODE_MATH_SQRT);
      MathNode *inverse = graph->create_node<MathNode>();
      inverse->name = node.name + ".inverse_length";
      inverse->set_math_type(NODE_MATH_DIVIDE);
      inverse->set_value1(1.0f);
      MathNode *w = graph->create_node<MathNode>();
      w->name = node.name + ".W";
      w->set_math_type(NODE_MATH_DIVIDE);
      if (const auto input = node.vector4_inputs.find("in"); input != node.vector4_inputs.end()) {
        w->set_value1(input->second.w);
      }
      lowered_nodes.emplace(xyz_length->name, xyz_length);
      lowered_nodes.emplace(xyz_square->name, xyz_square);
      lowered_nodes.emplace(w_square->name, w_square);
      lowered_nodes.emplace(sum->name, sum);
      lowered_nodes.emplace(length->name, length);
      lowered_nodes.emplace(inverse->name, inverse);
      lowered_nodes.emplace(w->name, w);
      lowered = scaled;
    }
    else if (node.nodedef == magnitude_vector4_id) {
      /* Scaling before squaring keeps a finite vector such as (1e20, 0, 0, 0)
       * finite in FP32. The former XYZ length and W-square path overflowed
       * before the final square root. Divide each component by the largest
       * absolute component rather than multiplying by a reciprocal, which
       * could itself underflow for inputs near FLT_MAX. */
      const auto create_math = [&](const string &suffix, const NodeMathType operation) {
        MathNode *math = graph->create_node<MathNode>();
        math->name = node.name + suffix;
        math->set_math_type(operation);
        lowered_nodes.emplace(math->name, math);
        return math;
      };
      if (const auto input = node.vector4_inputs.find("in"); input != node.vector4_inputs.end()) {
        first->set_vector(make_float3(input->second.x, input->second.y, input->second.z));
      }
      for (const char *component : {"X", "Y", "Z", "W"}) {
        const string prefix = string(".") + component;
        MathNode *absolute = create_math(prefix + ".absolute", NODE_MATH_ABSOLUTE);
        MathNode *scaled = create_math(prefix + ".scaled", NODE_MATH_DIVIDE);
        create_math(prefix + ".square", NODE_MATH_MULTIPLY);
        if (component[0] == 'W') {
          if (const auto input = node.vector4_inputs.find("in");
              input != node.vector4_inputs.end())
          {
            absolute->set_value1(input->second.w);
            scaled->set_value1(input->second.w);
          }
        }
      }
      create_math(".max_xy", NODE_MATH_MAXIMUM);
      create_math(".max_xyz", NODE_MATH_MAXIMUM);
      create_math(".max_xyzw", NODE_MATH_MAXIMUM);
      MathNode *scale = create_math(".scale", NODE_MATH_MAXIMUM);
      scale->set_value2(std::numeric_limits<float>::min());
      create_math(".sum_xy", NODE_MATH_ADD);
      create_math(".sum_xyz", NODE_MATH_ADD);
      create_math(".sum_xyzw", NODE_MATH_ADD);
      create_math(".unit_length", NODE_MATH_SQRT);
      MathNode *length = graph->create_node<MathNode>();
      length->set_math_type(NODE_MATH_MULTIPLY);
      lowered = length;
    }
    else if (node.nodedef == distance_vector4_id) {
      SeparateXYZNode *second = nullptr;
      VectorMathNode *xyz = graph->create_node<VectorMathNode>();
      xyz->name = node.name + ".xyz";
      xyz->set_math_type(NODE_VECTOR_MATH_DISTANCE);
      if (node.nodedef == distance_vector4_id) {
        second = graph->create_node<SeparateXYZNode>();
        second->name = node.name + ".second";
        lowered_nodes.emplace(second->name, second);
        if (const auto input = node.vector4_inputs.find("in2");
            input != node.vector4_inputs.end())
        {
          second->set_vector(make_float3(input->second.x, input->second.y, input->second.z));
          xyz->set_vector2(make_float3(input->second.x, input->second.y, input->second.z));
        }
      }
      const char *first_name = unary ? "in" : "in1";
      if (const auto input = node.vector4_inputs.find(first_name);
          input != node.vector4_inputs.end())
      {
        first->set_vector(make_float3(input->second.x, input->second.y, input->second.z));
        xyz->set_vector1(make_float3(input->second.x, input->second.y, input->second.z));
      }
      MathNode *xyz_square = graph->create_node<MathNode>();
      xyz_square->name = node.name + ".xyz_square";
      xyz_square->set_math_type(NODE_MATH_MULTIPLY);
      MathNode *w_delta = nullptr;
      float w_value = 0.0f;
      if (node.nodedef == distance_vector4_id) {
        w_delta = graph->create_node<MathNode>();
        w_delta->name = node.name + ".W.delta";
        w_delta->set_math_type(NODE_MATH_SUBTRACT);
        if (const auto input = node.vector4_inputs.find("in1");
            input != node.vector4_inputs.end())
        {
          w_delta->set_value1(input->second.w);
        }
        if (const auto input = node.vector4_inputs.find("in2");
            input != node.vector4_inputs.end())
        {
          w_delta->set_value2(input->second.w);
        }
        lowered_nodes.emplace(w_delta->name, w_delta);
      }
      else if (const auto input = node.vector4_inputs.find("in");
               input != node.vector4_inputs.end())
      {
        w_value = input->second.w;
      }
      MathNode *w_square = graph->create_node<MathNode>();
      w_square->name = node.name + ".W.square";
      w_square->set_math_type(NODE_MATH_MULTIPLY);
      w_square->set_value1(w_value);
      w_square->set_value2(w_value);
      MathNode *sum = graph->create_node<MathNode>();
      sum->name = node.name + ".length_squared";
      sum->set_math_type(NODE_MATH_ADD);
      MathNode *length = graph->create_node<MathNode>();
      /* Distance must preserve an unordered W delta just like its XYZ metric.
       * Reuse the MaterialX-only Sqrt hook; other vector4 norms stay unchanged. */
      length->set_math_type(node.nodedef == distance_vector4_id ? NODE_MATH_MATERIALX_SQRT :
                                                                  NODE_MATH_SQRT);
      lowered_nodes.emplace(xyz->name, xyz);
      lowered_nodes.emplace(xyz_square->name, xyz_square);
      lowered_nodes.emplace(w_square->name, w_square);
      lowered_nodes.emplace(sum->name, sum);
      lowered = length;
    }
    else {
      SeparateXYZNode *second = graph->create_node<SeparateXYZNode>();
      second->name = node.name + ".second";
      VectorMathNode *xyz = graph->create_node<VectorMathNode>();
      xyz->name = node.name + ".xyz";
      xyz->set_math_type(NODE_VECTOR_MATH_DOT_PRODUCT);
      if (const auto input = node.vector4_inputs.find("in1"); input != node.vector4_inputs.end()) {
        first->set_vector(make_float3(input->second.x, input->second.y, input->second.z));
        xyz->set_vector1(make_float3(input->second.x, input->second.y, input->second.z));
      }
      if (const auto input = node.vector4_inputs.find("in2"); input != node.vector4_inputs.end()) {
        second->set_vector(make_float3(input->second.x, input->second.y, input->second.z));
        xyz->set_vector2(make_float3(input->second.x, input->second.y, input->second.z));
      }
      MathNode *w_product = graph->create_node<MathNode>();
      w_product->name = node.name + ".W.product";
      w_product->set_math_type(NODE_MATH_MULTIPLY);
      if (const auto input = node.vector4_inputs.find("in1"); input != node.vector4_inputs.end()) {
        w_product->set_value1(input->second.w);
      }
      if (const auto input = node.vector4_inputs.find("in2"); input != node.vector4_inputs.end()) {
        w_product->set_value2(input->second.w);
      }
      MathNode *sum = graph->create_node<MathNode>();
      sum->set_math_type(NODE_MATH_ADD);
      lowered_nodes.emplace(second->name, second);
      lowered_nodes.emplace(xyz->name, xyz);
      lowered_nodes.emplace(w_product->name, w_product);
      lowered = sum;
    }
    lowered->name = node.name;
    lowered_nodes.emplace(node.name, lowered);
    return true;
  }
  if (node.nodedef == transformnormal_vector3_id && [&] {
        const string *fromspace = ctx.find(node.string_inputs, "fromspace");
        const string *tospace = ctx.find(node.string_inputs, "tospace");
        return fromspace != nullptr && tospace != nullptr && *fromspace == *tospace;
      }())
  {
    /* Identity transformnormal (both spaces empty, or any space to itself,
     * e.g. world->world): MaterialX's hardware transform node still
     * normalizes its result, which VectorTransform X->X does not. */
    VectorMathNode *normalize = graph->create_node<VectorMathNode>();
    normalize->set_math_type(NODE_VECTOR_MATH_NORMALIZE);
    if (const auto input = node.vector3_inputs.find("in"); input != node.vector3_inputs.end()) {
      normalize->set_vector1(input->second);
    }
    lowered = normalize;
  }
  else if (is_space_transform(node.nodedef)) {
    const string *fromspace = ctx.require(node.string_inputs, "fromspace", node, "input");
    const string *tospace = ctx.require(node.string_inputs, "tospace", node, "input");
    if (fromspace == nullptr || tospace == nullptr) {
      return false;
    }
    VectorTransformNode *transform = graph->create_node<VectorTransformNode>();
    transform->set_transform_type(
        node.nodedef == transformpoint_vector3_id  ? NODE_VECTOR_TRANSFORM_TYPE_POINT :
        node.nodedef == transformnormal_vector3_id ? NODE_VECTOR_TRANSFORM_TYPE_NORMAL :
                                                     NODE_VECTOR_TRANSFORM_TYPE_VECTOR);
    transform->set_convert_from(vector_transform_space(*fromspace));
    transform->set_convert_to(vector_transform_space(*tospace));
    if (const auto input = node.vector3_inputs.find("in"); input != node.vector3_inputs.end()) {
      transform->set_vector(input->second);
    }
    lowered = transform;
  }
  else if (node.nodedef == rotate2d_vector2_id || node.nodedef == rotate3d_vector3_id) {
    MathNode *radians = graph->create_node<MathNode>();
    radians->name = node.name + ".radians";
    radians->set_math_type(NODE_MATH_RADIANS);
    if (const auto amount = node.inputs.find("amount"); amount != node.inputs.end()) {
      radians->set_value1(amount->second);
    }
    else {
      radians->set_value1(0.0f);
    }

    MaterialXVectorRotateNode *rotate = graph->create_node<MaterialXVectorRotateNode>();
    rotate->set_rotate_type(node.nodedef == rotate2d_vector2_id ? NODE_VECTOR_ROTATE_TYPE_AXIS_Z :
                                                                  NODE_VECTOR_ROTATE_TYPE_AXIS);
    rotate->set_invert(true);
    if (node.nodedef == rotate2d_vector2_id) {
      if (const auto input = node.vector2_inputs.find("in"); input != node.vector2_inputs.end()) {
        rotate->set_vector(make_float3(input->second.x, input->second.y, 0.0f));
      }
    }
    else {
      if (const auto input = node.vector3_inputs.find("in"); input != node.vector3_inputs.end()) {
        rotate->set_vector(input->second);
      }
      const auto axis = node.vector3_inputs.find("axis");
      rotate->set_axis(axis == node.vector3_inputs.end() ? make_float3(0.0f, 1.0f, 0.0f) :
                                                           axis->second);
    }
    lowered_nodes.emplace(radians->name, radians);
    lowered = rotate;
  }
  else {
    return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                    ") reached the vector family with no creation handler");
  }
  /* The creation pass's shared registration tail. */
  lowered->name = node.name;
  lowered_nodes.emplace(node.name, lowered);
  return true;
}

/* --- Connection handlers (verbatim from lower_nodes()'s connection pass) --- */

bool lower_connect_vector(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  bool stage_missing = false;
  const auto lookup = [&](const string &key) -> ShaderNode * {
    ShaderNode *found = ctx.require_lowered(key, node);
    if (found == nullptr) {
      stage_missing = true;
    }
    return found;
  };
  if (is_vector4_norm_or_metric_math(node.nodedef)) {
    const bool unary = vector4_math_is_unary(node.nodedef);
    ShaderNode *first = lookup(node.name + (unary ? ".input" : ".first"));
    if (stage_missing) {
      return false;
    }
    ShaderOutput *first_w = nullptr;
    const char *first_name = unary ? "in" : "in1";
    if (const auto input = node.links.find(first_name); input != node.links.end()) {
      graph->connect(ctx.resolve_output(input->second), first->input("Vector"));
      first_w = ctx.resolve_vector4_w(input->second);
    }
    if (node.nodedef == normalize_vector4_id) {
      ShaderNode *xyz_length = lookup(node.name + ".xyz_length");
      ShaderNode *xyz_square = lookup(node.name + ".xyz_square");
      ShaderNode *w_square = lookup(node.name + ".W.square");
      ShaderNode *sum = lookup(node.name + ".length_squared");
      ShaderNode *length = lookup(node.name + ".length");
      ShaderNode *inverse = lookup(node.name + ".inverse_length");
      ShaderNode *w = lookup(node.name + ".W");
      ShaderNode *scaled = lookup(node.name);
      if (stage_missing) {
        return false;
      }
      if (const auto input = node.links.find("in"); input != node.links.end()) {
        ShaderOutput *vector = ctx.resolve_output(input->second);
        graph->connect(vector, xyz_length->input("Vector1"));
        graph->connect(vector, scaled->input("Vector1"));
      }
      if (first_w) {
        graph->connect(first_w, w_square->input("Value1"));
        graph->connect(first_w, w_square->input("Value2"));
        graph->connect(first_w, w->input("Value1"));
      }
      graph->connect(xyz_length->output("Value"), xyz_square->input("Value1"));
      graph->connect(xyz_length->output("Value"), xyz_square->input("Value2"));
      graph->connect(xyz_square->output("Value"), sum->input("Value1"));
      graph->connect(w_square->output("Value"), sum->input("Value2"));
      graph->connect(sum->output("Value"), length->input("Value1"));
      graph->connect(length->output("Value"), inverse->input("Value2"));
      graph->connect(length->output("Value"), w->input("Value2"));
      graph->connect(inverse->output("Value"), scaled->input("Scale"));
    }
    else if (node.nodedef == magnitude_vector4_id) {
      const auto math = [&](const string &suffix) { return lookup(node.name + suffix); };
      const char *components[] = {"X", "Y", "Z", "W"};
      const char *outputs[] = {"X", "Y", "Z"};
      for (int i = 0; i < 4; i++) {
        const string prefix = string(".") + components[i];
        ShaderNode *absolute = math(prefix + ".absolute");
        ShaderNode *scaled_component = math(prefix + ".scaled");
        ShaderNode *square = math(prefix + ".square");
        ShaderNode *scale = math(".scale");
        if (stage_missing) {
          return false;
        }
        ShaderOutput *value = i < 3 ? first->output(outputs[i]) : first_w;
        if (value) {
          graph->connect(value, absolute->input("Value1"));
          graph->connect(value, scaled_component->input("Value1"));
        }
        graph->connect(scale->output("Value"), scaled_component->input("Value2"));
        graph->connect(scaled_component->output("Value"), square->input("Value1"));
        graph->connect(scaled_component->output("Value"), square->input("Value2"));
      }
      const auto connect_value = [&](const string &from, const string &to, const char *socket) {
        ShaderNode *from_node = math(from);
        ShaderNode *to_node = math(to);
        if (stage_missing) {
          return false;
        }
        graph->connect(from_node->output("Value"), to_node->input(socket));
        return true;
      };
      if (!connect_value(".X.absolute", ".max_xy", "Value1") ||
          !connect_value(".Y.absolute", ".max_xy", "Value2") ||
          !connect_value(".max_xy", ".max_xyz", "Value1") ||
          !connect_value(".Z.absolute", ".max_xyz", "Value2") ||
          !connect_value(".max_xyz", ".max_xyzw", "Value1") ||
          !connect_value(".W.absolute", ".max_xyzw", "Value2") ||
          !connect_value(".max_xyzw", ".scale", "Value1") ||
          !connect_value(".X.square", ".sum_xy", "Value1") ||
          !connect_value(".Y.square", ".sum_xy", "Value2") ||
          !connect_value(".sum_xy", ".sum_xyz", "Value1") ||
          !connect_value(".Z.square", ".sum_xyz", "Value2") ||
          !connect_value(".sum_xyz", ".sum_xyzw", "Value1") ||
          !connect_value(".W.square", ".sum_xyzw", "Value2") ||
          !connect_value(".sum_xyzw", ".unit_length", "Value1"))
      {
        return false;
      }
      ShaderNode *scale = math(".scale");
      ShaderNode *unit_length = math(".unit_length");
      ShaderNode *magnitude = math("");
      if (stage_missing) {
        return false;
      }
      graph->connect(scale->output("Value"), magnitude->input("Value1"));
      graph->connect(unit_length->output("Value"), magnitude->input("Value2"));
    }
    else if (node.nodedef == distance_vector4_id) {
      ShaderNode *xyz = lookup(node.name + ".xyz");
      ShaderNode *xyz_square = lookup(node.name + ".xyz_square");
      ShaderNode *w_square = lookup(node.name + ".W.square");
      ShaderNode *sum = lookup(node.name + ".length_squared");
      ShaderNode *length = lookup(node.name);
      if (stage_missing) {
        return false;
      }
      if (const auto input = node.links.find(first_name); input != node.links.end()) {
        graph->connect(ctx.resolve_output(input->second), xyz->input("Vector1"));
      }
      if (node.nodedef == distance_vector4_id) {
        ShaderNode *second = lookup(node.name + ".second");
        ShaderNode *w_delta = lookup(node.name + ".W.delta");
        if (stage_missing) {
          return false;
        }
        if (const auto input = node.links.find("in2"); input != node.links.end()) {
          ShaderOutput *vector = ctx.resolve_output(input->second);
          graph->connect(vector, second->input("Vector"));
          graph->connect(vector, xyz->input("Vector2"));
          graph->connect(ctx.resolve_vector4_w(input->second), w_delta->input("Value2"));
        }
        if (first_w) {
          graph->connect(first_w, w_delta->input("Value1"));
        }
        graph->connect(w_delta->output("Value"), w_square->input("Value1"));
        graph->connect(w_delta->output("Value"), w_square->input("Value2"));
      }
      else if (first_w) {
        graph->connect(first_w, w_square->input("Value1"));
        graph->connect(first_w, w_square->input("Value2"));
      }
      graph->connect(xyz->output("Value"), xyz_square->input("Value1"));
      graph->connect(xyz->output("Value"), xyz_square->input("Value2"));
      graph->connect(xyz_square->output("Value"), sum->input("Value1"));
      graph->connect(w_square->output("Value"), sum->input("Value2"));
      graph->connect(sum->output("Value"), length->input("Value1"));
    }
    else {
      ShaderNode *second = lookup(node.name + ".second");
      ShaderNode *xyz = lookup(node.name + ".xyz");
      ShaderNode *w_product = lookup(node.name + ".W.product");
      ShaderNode *sum = lookup(node.name);
      if (stage_missing) {
        return false;
      }
      if (const auto input = node.links.find("in1"); input != node.links.end()) {
        graph->connect(ctx.resolve_output(input->second), xyz->input("Vector1"));
        graph->connect(first_w, w_product->input("Value1"));
      }
      if (const auto input = node.links.find("in2"); input != node.links.end()) {
        ShaderOutput *vector = ctx.resolve_output(input->second);
        graph->connect(vector, second->input("Vector"));
        graph->connect(vector, xyz->input("Vector2"));
        graph->connect(ctx.resolve_vector4_w(input->second), w_product->input("Value2"));
      }
      graph->connect(xyz->output("Value"), sum->input("Value1"));
      graph->connect(w_product->output("Value"), sum->input("Value2"));
    }
    return true;
  }
  if (is_space_transform(node.nodedef)) {
    if (const auto input = node.links.find("in"); input != node.links.end()) {
      ShaderNode *transform = lookup(node.name);
      if (stage_missing) {
        return false;
      }
      /* VectorTransform takes "Vector"; the identity-normal VectorMath "Vector1". */
      ShaderInput *socket = transform->input("Vector") ? transform->input("Vector") :
                                                         transform->input("Vector1");
      graph->connect(ctx.resolve_output(input->second), socket);
    }
    return true;
  }
  if (node.nodedef == rotate2d_vector2_id || node.nodedef == rotate3d_vector3_id) {
    ShaderNode *rotate = lookup(node.name);
    ShaderNode *radians = lookup(node.name + ".radians");
    if (stage_missing) {
      return false;
    }
    if (const auto input = node.links.find("in"); input != node.links.end()) {
      graph->connect(ctx.resolve_output(input->second), rotate->input("Vector"));
    }
    if (const auto amount = node.links.find("amount"); amount != node.links.end()) {
      graph->connect(ctx.resolve_output(amount->second), radians->input("Value1"));
    }
    if (const auto axis = node.links.find("axis"); axis != node.links.end()) {
      graph->connect(ctx.resolve_output(axis->second), rotate->input("Axis"));
    }
    graph->connect(radians->output("Value"), rotate->input("Angle"));
    return true;
  }
  return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                  ") reached the vector family with no connection handler");
}

/* --- Output resolution (verbatim from lowered_output()'s typed sections;
 * each type section's generic tail is the behavior the family's members
 * relied on). --- */

ShaderOutput *resolve_vector_output(const Link &link,
                                    const Node &source,
                                    const ResolveContext &ctx)
{
  ShaderNode *const *lowered_entry = ctx.find(ctx.lowered_nodes, link.source_node);
  if (lowered_entry == nullptr) {
    return nullptr;
  }
  ShaderNode *lowered = *lowered_entry;
  if (link.type == Type::Float) {
    /* The Float section's generic tail: the norm/metric scalars are plain
     * MathNode results. */
    return lowered->output("Value");
  }
  if (link.type == Type::Vector2) {
    if (source.nodedef == rotate2d_vector2_id) {
      return lowered->output("Vector");
    }
    return lowered->output("Vector");
  }
  if (link.type == Type::Vector3) {
    if (is_space_transform(source.nodedef) || source.nodedef == rotate3d_vector3_id) {
      return lowered->output("Vector");
    }
    return nullptr;
  }
  if (link.type == Type::Vector4) {
    if (source.nodedef == normalize_vector4_id) {
      return lowered->output("Vector");
    }
    return nullptr;
  }
  return nullptr;
}

/* Replaces normalize_vector4's branch and membership term in graph.cpp's
 * lowered_vector4_w_output() chain: its creation builds a real ".W"
 * companion. */
ShaderOutput *lowered_vector_w(const Link &link,
                               const Node & /*source*/,
                               const ResolveContext &ctx)
{
  ShaderNode *const *w = ctx.find(ctx.lowered_nodes, link.source_node + ".W");
  return w == nullptr ? nullptr : (*w)->output("Value");
}

}  // namespace

void register_vector_nodedefs(NodeDefRegistry &registry)
{
  NodeDefHandlers handlers{validate_vector4_norm_metric,
                           lower_create_vector,
                           lower_connect_vector,
                           resolve_vector_output};
  /* Only normalize produces a Vector4 (and so a W sidecar); the metric
   * siblings return Float. */
  handlers.lowered_vector4_w = lowered_vector_w;
  registry.add(normalize_vector4_id, handlers);
  handlers.lowered_vector4_w = nullptr;
  for (const char *id : {magnitude_vector4_id, distance_vector4_id, dotproduct_vector4_id}) {
    registry.add(id, handlers);
  }
  handlers.validate = validate_rotate2d;
  registry.add(rotate2d_vector2_id, handlers);
  handlers.validate = validate_rotate3d;
  registry.add(rotate3d_vector3_id, handlers);
  handlers.validate = validate_space_transform;
  for (const char *id :
       {transformpoint_vector3_id, transformvector_vector3_id, transformnormal_vector3_id})
  {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
