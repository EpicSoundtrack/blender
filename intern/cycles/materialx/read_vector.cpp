/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/read_families.h"
#include "materialx/read_registry.h"

#include <cmath>

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX vector-math family reader (the UsdShade mirror of
 * lower_vector.cpp; see read_vector_adapters.cpp for the channel
 * combine/separate and place2d siblings): the vector2/vector3/vector4
 * norms and metrics, cross/reflect/refract, the 2D/3D rotations and the
 * space transforms. The vector2/vector3 members lower through the shared
 * vector-math branches that stay in graph.cpp; only their reader branches
 * live here. */
constexpr const char *normalize_vector2_id = "ND_normalize_vector2";
constexpr const char *magnitude_vector2_id = "ND_magnitude_vector2";
constexpr const char *dotproduct_vector2_id = "ND_dotproduct_vector2";
constexpr const char *distance_vector2_id = "ND_distance_vector2";
constexpr const char *normalize_vector3_id = "ND_normalize_vector3";
constexpr const char *magnitude_vector3_id = "ND_magnitude_vector3";
constexpr const char *dotproduct_vector3_id = "ND_dotproduct_vector3";
constexpr const char *distance_vector3_id = "ND_distance_vector3";
constexpr const char *crossproduct_vector3_id = "ND_crossproduct_vector3";
constexpr const char *reflect_vector3_id = "ND_reflect_vector3";
constexpr const char *refract_vector3_id = "ND_refract_vector3";
constexpr const char *normalize_vector4_id = "ND_normalize_vector4";
constexpr const char *magnitude_vector4_id = "ND_magnitude_vector4";
constexpr const char *distance_vector4_id = "ND_distance_vector4";
constexpr const char *dotproduct_vector4_id = "ND_dotproduct_vector4";
constexpr const char *rotate2d_vector2_id = "ND_rotate2d_vector2";
constexpr const char *rotate3d_vector3_id = "ND_rotate3d_vector3";
constexpr const char *transformpoint_vector3_id = "ND_transformpoint_vector3";
constexpr const char *transformvector_vector3_id = "ND_transformvector_vector3";
constexpr const char *transformnormal_vector3_id = "ND_transformnormal_vector3";
/* Non-family id emitted by reflect/refract's defaultgeomprop handling. */
constexpr const char *normal_vector3_id = "ND_normal_vector3";

/* Family-domain predicate copies (the usdshade_reader.cpp originals moved
 * with this family's branches). */
bool is_vector4_norm_or_metric_math(const string &nodedef)
{
  return nodedef == normalize_vector4_id || nodedef == magnitude_vector4_id ||
         nodedef == distance_vector4_id || nodedef == dotproduct_vector4_id;
}

bool vector4_norm_or_metric_returns_float(const string &nodedef)
{
  return nodedef == magnitude_vector4_id || nodedef == distance_vector4_id ||
         nodedef == dotproduct_vector4_id;
}

bool is_space_transform(const string &nodedef)
{
  return nodedef == transformpoint_vector3_id || nodedef == transformvector_vector3_id ||
         nodedef == transformnormal_vector3_id;
}

bool is_supported_transform_space(const string &space)
{
  return space == "world" || space == "object" || space == "camera";
}

/* Checked lookup for a key the handler itself just filled (the insert-
 * then-read replacement for the raw map lookup idiom). */
template<class Map>
const typename Map::mapped_type *find_value(const Map &map, const string &key)
{
  const auto it = map.find(key);
  return it == map.end() ? nullptr : &it->second;
}

/* --- Vector4 chain: the norm/metric arm of the fused vector4 math branch
 * (REDUCED copy: only the norm/metric ids register this handler, so the
 * fused branch's component-math and clamp arms are unreachable here and are
 * not copied; they keep serving their ids in the staying chain branch). --- */

bool read_vector4_norm_metric_shader(const pxr::UsdShadeShader &source_shader,
                                     const string &nodedef,
                                     const string &shader_path,
                                     const ReadContext &ctx,
                                     Link *result)
{
  Graph *graph = ctx.graph;
  Node operation;
  operation.name = core_unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
  operation.nodedef = nodedef;
  const bool returns_float = vector4_norm_or_metric_returns_float(nodedef);
  const bool unary = nodedef == normalize_vector4_id || nodedef == magnitude_vector4_id;
  const auto read_metric_operand = [&](const char *input_name) {
    const pxr::UsdShadeInput operand = source_shader.GetInput(pxr::TfToken(input_name));
    if (!operand || operand.GetTypeName() != pxr::SdfValueTypeNames->Float4) {
      core_set_error(ctx.error_message,
                     nodedef + " requires vector4 input '" + input_name + "'");
      return false;
    }
    if (operand.HasConnectedSource()) {
      Link link;
      if (!core_read_vector4_output(operand,
                                    graph,
                                    &link,
                                    ctx.active_shaders,
                                    ctx.emitted_shaders,
                                    ctx.depth + 1,
                                    ctx.error_message))
      {
        return false;
      }
      operation.links[input_name] = link;
    }
    else {
      pxr::GfVec4f value;
      if (!operand.Get(&value) || !core_color4_is_finite(value)) {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite vector4 input '" + input_name + "'");
        return false;
      }
      operation.vector4_inputs[input_name] = make_float4(value[0], value[1], value[2], value[3]);
    }
    return true;
  };
  const char *first_name = unary ? "in" : "in1";
  if (!read_metric_operand(first_name)) {
    return false;
  }
  if (!unary && !read_metric_operand("in2")) {
    return false;
  }
  const pxr::UsdShadeOutput output = source_shader.GetOutput(pxr::TfToken("out"));
  const pxr::SdfValueTypeName expected_output = returns_float ? pxr::SdfValueTypeNames->Float :
                                                                pxr::SdfValueTypeNames->Float4;
  if (!output || output.GetTypeName() != expected_output) {
    core_set_error(ctx.error_message, nodedef + " requires correctly typed output 'out'");
    return false;
  }
  operation.outputs["out"] = returns_float ? Type::Float : Type::Vector4;
  *result = {operation.name, "out", operation.outputs["out"]};
  ctx.emitted_shaders->emplace(shader_path, operation.name);
  graph->nodes.push_back(std::move(operation));
  return true;
}

/* --- Float chain branches (members of the chain's recorded else-if
 * section: each commits through the section's shared memoizing tail,
 * reproduced here through the float_emitted members). --- */

bool read_vector4_norm_metric_float_shader(const pxr::UsdShadeShader &source,
                                           const string &nodedef,
                                           const string &shader_path,
                                           const ReadContext &ctx,
                                           Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  const bool unary = nodedef == magnitude_vector4_id;
  const auto read_vector4_operand = [&](const char *input_name) {
    const pxr::UsdShadeInput operand = source.GetInput(pxr::TfToken(input_name));
    if (!operand || operand.GetTypeName() != pxr::SdfValueTypeNames->Float4) {
      core_set_error(ctx.error_message,
                     nodedef + " requires vector4 input '" + input_name + "'");
      return false;
    }
    if (operand.HasConnectedSource()) {
      Link link;
      std::unordered_set<string> active_vector4_shaders;
      std::unordered_map<string, string> emitted_vector4_shaders;
      if (!core_read_vector4_output(operand,
                                    graph,
                                    &link,
                                    &active_vector4_shaders,
                                    &emitted_vector4_shaders,
                                    ctx.depth + 1,
                                    ctx.error_message))
      {
        return false;
      }
      node.links[input_name] = link;
    }
    else {
      pxr::GfVec4f value;
      if (!operand.Get(&value) || !core_color4_is_finite(value)) {
        core_set_error(ctx.error_message,
                       nodedef + " requires literal finite vector4 input '" + input_name + "'");
        return false;
      }
      node.vector4_inputs[input_name] = make_float4(value[0], value[1], value[2], value[3]);
    }
    return true;
  };
  if (!read_vector4_operand(unary ? "in" : "in1") || (!unary && !read_vector4_operand("in2"))) {
    return false;
  }
  node.outputs["out"] = Type::Float;
  *result = {node.name, "out", Type::Float};
  ctx.float_emitted_shaders->emplace(*ctx.float_emitted_key, node.name);
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_vector3_metric_shader(const pxr::UsdShadeShader &source,
                                const string &nodedef,
                                const string &shader_path,
                                const ReadContext &ctx,
                                Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  const char *first = nodedef == magnitude_vector3_id ? "in" : "in1";
  std::unordered_set<string> active_vector_shaders;
  if (!core_read_vector3_operand(
          source, nodedef, first, graph, &node, &active_vector_shaders, 0, ctx.error_message))
  {
    return false;
  }
  if (nodedef == dotproduct_vector3_id || nodedef == distance_vector3_id) {
    if (!core_read_vector3_operand(
            source, nodedef, "in2", graph, &node, &active_vector_shaders, 0, ctx.error_message))
    {
      return false;
    }
  }
  node.outputs["out"] = Type::Float;
  *result = {node.name, "out", Type::Float};
  ctx.float_emitted_shaders->emplace(*ctx.float_emitted_key, node.name);
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_vector2_metric_shader(const pxr::UsdShadeShader &source,
                                const string &nodedef,
                                const string &shader_path,
                                const ReadContext &ctx,
                                Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  const char *first = nodedef == magnitude_vector2_id ? "in" : "in1";
  std::unordered_set<string> active_vector2_shaders;
  if (!core_read_vector2_operand(source,
                                 nodedef,
                                 first,
                                 graph,
                                 &node,
                                 &active_vector2_shaders,
                                 ctx.depth + 1,
                                 ctx.error_message))
  {
    return false;
  }
  if (nodedef != magnitude_vector2_id) {
    if (!core_read_vector2_operand(source,
                                   nodedef,
                                   "in2",
                                   graph,
                                   &node,
                                   &active_vector2_shaders,
                                   ctx.depth + 1,
                                   ctx.error_message))
    {
      return false;
    }
  }
  node.outputs["out"] = Type::Float;
  *result = {node.name, "out", Type::Float};
  ctx.float_emitted_shaders->emplace(*ctx.float_emitted_key, node.name);
  graph->nodes.push_back(std::move(node));
  return true;
}

/* --- Vector2 chain branches. The chain's shared commit tail is reproduced
 * at the bottom of each handler. --- */

/* REDUCED copy of the fused vector2 unary-math branch: only normalize
 * registers this handler, which takes the checked-operand arm; the inline
 * literal arm served the other unary ids and is unreachable here. */
bool read_normalize_vector2_shader(const pxr::UsdShadeShader &source,
                                   const string &nodedef,
                                   const string &shader_path,
                                   const ReadContext &ctx,
                                   Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector2;
  if (!core_read_vector2_operand(
          source, nodedef, "in", graph, &node, ctx.active_shaders, ctx.depth + 1,
          ctx.error_message))
  {
    return false;
  }
  *result = {node.name, "out", Type::Vector2};
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_rotate2d_shader(const pxr::UsdShadeShader &source,
                          const string &nodedef,
                          const string &shader_path,
                          const ReadContext &ctx,
                          Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector2;
  if (!core_shader_has_exact_signature(source, {"in", "amount"}, {"out"}, ctx.error_message) ||
      source.GetOutput(pxr::TfToken("out")).GetTypeName() != pxr::SdfValueTypeNames->Float2)
  {
    return false;
  }
  const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken("in"));
  if (input) {
    if (input.GetTypeName() != pxr::SdfValueTypeNames->Float2) {
      core_set_error(ctx.error_message, "ND_rotate2d_vector2 requires vector2 input 'in'");
      return false;
    }
    if (input.HasConnectedSource()) {
      Link link;
      if (!core_read_vector2_output(
              input, graph, &link, ctx.active_shaders, ctx.depth + 1, ctx.error_message))
      {
        return false;
      }
      node.links["in"] = link;
    }
    else {
      pxr::GfVec2f value;
      if (!input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1])) {
        core_set_error(
            ctx.error_message,
            "ND_rotate2d_vector2 requires literal finite or connected vector2 input 'in'");
        return false;
      }
      node.vector2_inputs["in"] = make_float2(value[0], value[1]);
    }
  }
  const pxr::UsdShadeInput amount = source.GetInput(pxr::TfToken("amount"));
  if (amount) {
    if (amount.GetTypeName() != pxr::SdfValueTypeNames->Float) {
      core_set_error(ctx.error_message, "ND_rotate2d_vector2 requires float input 'amount'");
      return false;
    }
    if (amount.HasConnectedSource()) {
      std::unordered_set<string> active_float_shaders;
      std::unordered_map<string, string> emitted_float_shaders;
      std::unordered_map<string, string> emitted_color4_shaders;
      Link link;
      if (!core_read_float_output(amount,
                                  graph,
                                  &link,
                                  &active_float_shaders,
                                  &emitted_float_shaders,
                                  &emitted_color4_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
      {
        return false;
      }
      node.links["amount"] = link;
    }
    else {
      float amount_value = 0.0f;
      if (!amount.Get(&amount_value) || !std::isfinite(amount_value)) {
        core_set_error(
            ctx.error_message,
            "ND_rotate2d_vector2 requires literal finite or connected float input 'amount'");
        return false;
      }
      node.inputs["amount"] = amount_value;
    }
  }
  *result = {node.name, "out", Type::Vector2};
  graph->nodes.push_back(std::move(node));
  return true;
}

/* --- Vector3 chain branches. --- */

/* REDUCED copy of the fused vector3 unary-math branch: only normalize
 * registers this handler (the branch body was uniform across its ids). */
bool read_normalize_vector3_shader(const pxr::UsdShadeShader &source,
                                   const string &nodedef,
                                   const string &shader_path,
                                   const ReadContext &ctx,
                                   Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector3;
  if (!core_read_vector3_operand(
          source, nodedef, "in", graph, &node, ctx.active_shaders, ctx.depth + 1,
          ctx.error_message))
  {
    return false;
  }
  *result = {node.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return true;
}

/* REDUCED copy of the fused vector3 binary-math branch: only crossproduct
 * registers this handler; the divide-default arm served ND_divide_vector3
 * and is unreachable here. */
bool read_crossproduct_vector3_shader(const pxr::UsdShadeShader &source,
                                      const string &nodedef,
                                      const string &shader_path,
                                      const ReadContext &ctx,
                                      Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector3;
  for (const char *input_name : {"in1", "in2"}) {
    if (!core_read_vector3_operand(source,
                                   nodedef,
                                   input_name,
                                   graph,
                                   &node,
                                   ctx.active_shaders,
                                   ctx.depth + 1,
                                   ctx.error_message))
    {
      return false;
    }
  }
  *result = {node.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_reflect_vector3_shader(const pxr::UsdShadeShader &source,
                                 const string &nodedef,
                                 const string &shader_path,
                                 const ReadContext &ctx,
                                 Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector3;
  for (const auto &[source_name, lowered_name] :
       {std::pair{"in", "in1"}, std::pair{"normal", "in2"}})
  {
    const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken(source_name));
    if (!input || !core_is_usd_vector3_type(input.GetTypeName())) {
      core_set_error(ctx.error_message,
                     "ND_reflect_vector3 requires vector3 input '" + string(source_name) + "'");
      return false;
    }
    if (string(source_name) == "normal" && !input.HasConnectedSource() &&
        core_composed_connection_count(input.GetAttr()) == 0 &&
        !input.GetAttr().HasAuthoredValueOpinion())
    {
      /* A declared, unvalued 'normal' keeps the NodeDef's defaultgeomprop
       * Nworld (measured against the reference renderer's reflect/refract
       * defaults). */
      Node geometric;
      geometric.name = core_unique_node_name(
          *graph, node.name + "__Nworld", shader_path + "/Nworld");
      geometric.nodedef = normal_vector3_id;
      geometric.string_inputs["space"] = "world";
      geometric.outputs["out"] = Type::Vector3;
      node.links[lowered_name] = {geometric.name, "out", Type::Vector3};
      graph->nodes.push_back(std::move(geometric));
      continue;
    }
    if (input.HasConnectedSource()) {
      Link link;
      if (!core_read_vector3_output(
              input, graph, &link, ctx.active_shaders, ctx.depth + 1, ctx.error_message))
      {
        return false;
      }
      node.links[lowered_name] = link;
    }
    else {
      pxr::GfVec3f value;
      if (!input.Get(&value)) {
        core_set_error(ctx.error_message,
                       "ND_reflect_vector3 requires literal or connected vector3 input '" +
                           string(source_name) + "'");
        return false;
      }
      node.vector3_inputs[lowered_name] = make_float3(value[0], value[1], value[2]);
    }
  }
  *result = {node.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_refract_vector3_shader(const pxr::UsdShadeShader &source,
                                 const string &nodedef,
                                 const string &shader_path,
                                 const ReadContext &ctx,
                                 Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector3;
  for (const auto &[source_name, lowered_name] :
       {std::pair{"in", "in1"}, std::pair{"normal", "in2"}})
  {
    const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken(source_name));
    if (!input || !core_is_usd_vector3_type(input.GetTypeName())) {
      core_set_error(ctx.error_message,
                     "ND_refract_vector3 requires vector3 input '" + string(source_name) + "'");
      return false;
    }
    if (string(source_name) == "normal" && !input.HasConnectedSource() &&
        core_composed_connection_count(input.GetAttr()) == 0 &&
        !input.GetAttr().HasAuthoredValueOpinion())
    {
      /* A declared, unvalued 'normal' keeps the NodeDef's defaultgeomprop
       * Nworld (measured against the reference renderer's reflect/refract
       * defaults). */
      Node geometric;
      geometric.name = core_unique_node_name(
          *graph, node.name + "__Nworld", shader_path + "/Nworld");
      geometric.nodedef = normal_vector3_id;
      geometric.string_inputs["space"] = "world";
      geometric.outputs["out"] = Type::Vector3;
      node.links[lowered_name] = {geometric.name, "out", Type::Vector3};
      graph->nodes.push_back(std::move(geometric));
      continue;
    }
    if (input.HasConnectedSource()) {
      Link link;
      if (!core_read_vector3_output(
              input, graph, &link, ctx.active_shaders, ctx.depth + 1, ctx.error_message))
      {
        return false;
      }
      node.links[lowered_name] = link;
    }
    else {
      pxr::GfVec3f value;
      if (!input.Get(&value)) {
        core_set_error(ctx.error_message,
                       "ND_refract_vector3 requires literal or connected vector3 input '" +
                           string(source_name) + "'");
        return false;
      }
      node.vector3_inputs[lowered_name] = make_float3(value[0], value[1], value[2]);
    }
  }
  const pxr::UsdShadeInput ior = source.GetInput(pxr::TfToken("ior"));
  if (!ior || ior.GetTypeName() != pxr::SdfValueTypeNames->Float) {
    core_set_error(ctx.error_message, "ND_refract_vector3 requires float input 'ior'");
    return false;
  }
  if (ior.HasConnectedSource()) {
    std::unordered_set<string> active_float_shaders;
    std::unordered_map<string, string> emitted_float_shaders;
    std::unordered_map<string, string> emitted_color4_shaders;
    Link link;
    if (!core_read_float_output(ior,
                                graph,
                                &link,
                                &active_float_shaders,
                                &emitted_float_shaders,
                                &emitted_color4_shaders,
                                ctx.depth + 1,
                                ctx.error_message))
    {
      return false;
    }
    node.links["scale"] = link;
  }
  else {
    float ior_value = 0.0f;
    if (!ior.Get(&ior_value) || !std::isfinite(ior_value)) {
      core_set_error(
          ctx.error_message,
          "ND_refract_vector3 requires literal finite or connected float input 'ior'");
      return false;
    }
    node.inputs["scale"] = ior_value;
  }
  *result = {node.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_rotate3d_shader(const pxr::UsdShadeShader &source,
                          const string &nodedef,
                          const string &shader_path,
                          const ReadContext &ctx,
                          Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector3;
  if (!core_shader_has_exact_signature(
          source, {"in", "amount", "axis"}, {"out"}, ctx.error_message) ||
      !core_is_usd_vector3_type(source.GetOutput(pxr::TfToken("out")).GetTypeName()))
  {
    return false;
  }
  const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken("in"));
  if (input) {
    if (!core_is_usd_vector3_type(input.GetTypeName())) {
      core_set_error(ctx.error_message, "ND_rotate3d_vector3 requires vector3 input 'in'");
      return false;
    }
    if (input.HasConnectedSource()) {
      Link link;
      if (!core_read_vector3_output(
              input, graph, &link, ctx.active_shaders, ctx.depth + 1, ctx.error_message))
      {
        return false;
      }
      node.links["in"] = link;
    }
    else {
      pxr::GfVec3f value;
      if (!input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
          !std::isfinite(value[2]))
      {
        core_set_error(
            ctx.error_message,
            "ND_rotate3d_vector3 requires literal finite or connected vector3 input 'in'");
        return false;
      }
      node.vector3_inputs["in"] = make_float3(value[0], value[1], value[2]);
    }
  }
  const pxr::UsdShadeInput amount = source.GetInput(pxr::TfToken("amount"));
  if (amount) {
    if (amount.GetTypeName() != pxr::SdfValueTypeNames->Float) {
      core_set_error(ctx.error_message, "ND_rotate3d_vector3 requires float input 'amount'");
      return false;
    }
    if (amount.HasConnectedSource()) {
      std::unordered_set<string> active_float_shaders;
      std::unordered_map<string, string> emitted_float_shaders;
      std::unordered_map<string, string> emitted_color4_shaders;
      Link link;
      if (!core_read_float_output(amount,
                                  graph,
                                  &link,
                                  &active_float_shaders,
                                  &emitted_float_shaders,
                                  &emitted_color4_shaders,
                                  ctx.depth + 1,
                                  ctx.error_message))
      {
        return false;
      }
      node.links["amount"] = link;
    }
    else {
      float amount_value = 0.0f;
      if (!amount.Get(&amount_value) || !std::isfinite(amount_value)) {
        core_set_error(
            ctx.error_message,
            "ND_rotate3d_vector3 requires literal finite or connected float input 'amount'");
        return false;
      }
      node.inputs["amount"] = amount_value;
    }
  }
  const pxr::UsdShadeInput axis = source.GetInput(pxr::TfToken("axis"));
  if (axis) {
    if (!core_is_usd_vector3_type(axis.GetTypeName())) {
      core_set_error(ctx.error_message, "ND_rotate3d_vector3 requires vector3 input 'axis'");
      return false;
    }
    if (axis.HasConnectedSource()) {
      Link link;
      if (!core_read_vector3_output(
              axis, graph, &link, ctx.active_shaders, ctx.depth + 1, ctx.error_message))
      {
        return false;
      }
      node.links["axis"] = link;
    }
    else {
      pxr::GfVec3f axis_value;
      if (!axis.Get(&axis_value) || !std::isfinite(axis_value[0]) ||
          !std::isfinite(axis_value[1]) || !std::isfinite(axis_value[2]) ||
          axis_value.GetLength() == 0.0f)
      {
        core_set_error(ctx.error_message,
                       "ND_rotate3d_vector3 requires literal finite nonzero or connected vector3 "
                       "input 'axis'");
        return false;
      }
      node.vector3_inputs["axis"] = make_float3(axis_value[0], axis_value[1], axis_value[2]);
    }
  }
  *result = {node.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_space_transform_shader(const pxr::UsdShadeShader &source,
                                 const string &nodedef,
                                 const string &shader_path,
                                 const ReadContext &ctx,
                                 Link *result)
{
  Graph *graph = ctx.graph;
  Node node;
  node.name = core_unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector3;
  if (!core_shader_has_exact_signature(
          source, {"in", "fromspace", "tospace"}, {"out"}, ctx.error_message))
  {
    return false;
  }
  const pxr::UsdShadeInput vector = source.GetInput(pxr::TfToken("in"));
  if (!vector || !core_is_usd_vector3_type(vector.GetTypeName())) {
    core_set_error(ctx.error_message, nodedef + " requires vector3 input 'in'");
    return false;
  }
  if (vector.HasConnectedSource()) {
    Link link;
    if (!core_read_vector3_output(
            vector, graph, &link, ctx.active_shaders, ctx.depth + 1, ctx.error_message))
    {
      return false;
    }
    node.links["in"] = link;
  }
  else if (!vector.GetAttr().HasAuthoredValueOpinion() &&
           !vector.GetAttr().HasAuthoredConnections())
  {
    /* Declared without a value (SDK-default export): the NodeDef default,
     * (0,0,1) for transformnormal and (0,0,0) for transformpoint/vector. */
    node.vector3_inputs["in"] = nodedef == transformnormal_vector3_id ?
                                    make_float3(0.0f, 0.0f, 1.0f) :
                                    make_float3(0.0f, 0.0f, 0.0f);
  }
  else {
    pxr::GfVec3f value;
    if (!vector.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
        !std::isfinite(value[2]))
    {
      core_set_error(ctx.error_message,
                     nodedef + " requires literal finite or connected vector3 input 'in'");
      return false;
    }
    node.vector3_inputs["in"] = make_float3(value[0], value[1], value[2]);
  }
  for (const char *name : {"fromspace", "tospace"}) {
    const pxr::UsdShadeInput space = source.GetInput(pxr::TfToken(name));
    string value;
    /* An omitted or value-less space is the NodeDef default "". Both
     * spaces empty is MaterialX's identity transform (validate() rejects
     * a single empty space). */
    const bool sdk_default = !space || (space.GetTypeName() == pxr::SdfValueTypeNames->String &&
                                        !space.GetAttr().HasAuthoredValueOpinion() &&
                                        !space.GetAttr().HasAuthoredConnections());
    if (!sdk_default &&
        (space.GetTypeName() != pxr::SdfValueTypeNames->String || space.HasConnectedSource() ||
         !space.Get(&value) || (!value.empty() && !is_supported_transform_space(value))))
    {
      core_set_error(ctx.error_message,
                     nodedef + " requires literal supported transform space '" + name + "'");
      return false;
    }
    node.string_inputs[name] = value;
  }
  const string *fromspace = find_value(node.string_inputs, "fromspace");
  const string *tospace = find_value(node.string_inputs, "tospace");
  if (fromspace == nullptr || tospace == nullptr || fromspace->empty() != tospace->empty()) {
    core_set_error(ctx.error_message,
                   nodedef + " requires both transform spaces named, or both empty (identity)");
    return false;
  }
  *result = {node.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return true;
}

/* The registry entry: each typed chain's vector-math branches, dispatched by
 * the calling chain's output type. A family id reaching a chain that had no
 * branch for it fell through to that chain's unsupported-node tail; the
 * per-type else arms reproduce those tails verbatim (every registered id
 * intercepts all ten hooked chains). */
bool read_vector_family(const pxr::UsdShadeShader &source,
                        const string &nodedef,
                        const string &shader_path,
                        const Type output_type,
                        const ReadContext &ctx,
                        Link *result)
{
  switch (output_type) {
    case Type::Vector4:
      if (is_vector4_norm_or_metric_math(nodedef)) {
        return read_vector4_norm_metric_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(
          ctx.error_message,
          "MaterialX Vector4 node '" + nodedef +
              "' is not a supported native Vector4 lowerer (only constants, attributes, "
              "contrast, combine/separate channel nodes, and float/bool/int conversion adapters "
              "are implemented)");
      return false;
    case Type::Float:
      if (is_vector4_norm_or_metric_math(nodedef) &&
          vector4_norm_or_metric_returns_float(nodedef))
      {
        return read_vector4_norm_metric_float_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == magnitude_vector3_id || nodedef == dotproduct_vector3_id ||
          nodedef == distance_vector3_id)
      {
        return read_vector3_metric_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == magnitude_vector2_id || nodedef == dotproduct_vector2_id ||
          nodedef == distance_vector2_id)
      {
        return read_vector2_metric_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX float input requires a supported float node, got ") +
                         nodedef);
      return false;
    case Type::Vector2:
      if (nodedef == normalize_vector2_id) {
        return read_normalize_vector2_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == rotate2d_vector2_id) {
        return read_rotate2d_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX texcoord requires a supported vector2 node, got ") +
                         nodedef);
      return false;
    case Type::Vector3:
      if (is_space_transform(nodedef)) {
        return read_space_transform_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == normalize_vector3_id) {
        return read_normalize_vector3_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == rotate3d_vector3_id) {
        return read_rotate3d_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == crossproduct_vector3_id) {
        return read_crossproduct_vector3_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == reflect_vector3_id) {
        return read_reflect_vector3_shader(source, nodedef, shader_path, ctx, result);
      }
      if (nodedef == refract_vector3_id) {
        return read_refract_vector3_shader(source, nodedef, shader_path, ctx, result);
      }
      core_set_error(ctx.error_message,
                     string("MaterialX vector input requires a supported vector3 node, got ") +
                         nodedef);
      return false;
    case Type::Color4:
      core_set_error(ctx.error_message,
                     string("MaterialX Color4 input requires ND_image_color4 or a supported "
                            "color4 operation, got ") +
                         nodedef);
      return false;
    case Type::Color3:
      core_set_error(ctx.error_message,
                     string("MaterialX color input requires a supported color3 node, got ") +
                         nodedef);
      return false;
    case Type::Boolean:
      core_set_error(ctx.error_message,
                     "MaterialX Boolean node '" + nodedef +
                         "' is not a supported native Boolean lowerer (ND_constant_boolean and "
                         "integer-to-boolean convert are "
                         "implemented)");
      return false;
    case Type::Integer:
      core_set_error(ctx.error_message,
                     "MaterialX Integer node '" + nodedef +
                         "' is not a supported native Integer lowerer (ND_constant_integer, "
                         "literal "
                         "integer math, and bool/int converts are "
                         "implemented)");
      return false;
    case Type::Matrix33:
      core_set_error(ctx.error_message,
                     "MaterialX Matrix33 node '" + nodedef +
                         "' is not a supported native Matrix33 lowerer (only "
                         "ND_constant_matrix33, literal "
                         "matrix conditionals, and literal matrix arithmetic are "
                         "implemented)");
      return false;
    case Type::Matrix44:
      core_set_error(ctx.error_message,
                     "MaterialX Matrix44 node '" + nodedef +
                         "' is not a supported native Matrix44 lowerer (only "
                         "ND_constant_matrix44, literal "
                         "matrix conditionals, and literal matrix arithmetic are "
                         "implemented)");
      return false;
    default:
      /* Only the ten typed chains dispatch through the reader registry;
       * any other output type is unreachable. */
      return false;
  }
}

}  // namespace

void register_vector_reader_nodedefs(ReaderRegistry &registry)
{
  const ReaderHandlers handlers{read_vector_family};
  for (const char *id : {normalize_vector2_id,    magnitude_vector2_id,
                         dotproduct_vector2_id,   distance_vector2_id,
                         normalize_vector3_id,    magnitude_vector3_id,
                         dotproduct_vector3_id,   distance_vector3_id,
                         crossproduct_vector3_id, reflect_vector3_id,
                         refract_vector3_id,      normalize_vector4_id,
                         magnitude_vector4_id,    distance_vector4_id,
                         dotproduct_vector4_id,   rotate2d_vector2_id,
                         rotate3d_vector3_id,     transformpoint_vector3_id,
                         transformvector_vector3_id, transformnormal_vector3_id})
  {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
