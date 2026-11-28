/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/graph.h"
#include "materialx/nodedef_families.h"
#include "materialx/nodedef_registry.h"

#include <cmath>

#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "scene/shader_nodes_materialx.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* MaterialX stdlib convolution2d nodes (see read_convolution.cpp for the
 * family's readers): blur in every value type, admitted only in its exact
 * size-0.0 degenerate form (a passthrough -- identity for both box and
 * gaussian filters), and heighttonormal, which admits the exact
 * derivative-capable height graphs the native Sobel kernel can honestly
 * evaluate and the zero-derivative literal/constant heights that produce the
 * exact flat normal. */
constexpr const char *blur_float_id = "ND_blur_float";
constexpr const char *blur_color3_id = "ND_blur_color3";
constexpr const char *blur_color4_id = "ND_blur_color4";
constexpr const char *blur_vector2_id = "ND_blur_vector2";
constexpr const char *blur_vector3_id = "ND_blur_vector3";
constexpr const char *blur_vector4_id = "ND_blur_vector4";
constexpr const char *heighttonormal_vector3_id = "ND_heighttonormal_vector3";

/* Non-family ids named by heighttonormal's neighbor-inspecting admission:
 * nodes of these NodeDefs never dispatch here -- the branches below inspect
 * them as NEIGHBORS of the admitted heighttonormal node. */
constexpr const char *constant_float_id = "ND_constant_float";
constexpr const char *texcoord_vector2_id = "ND_texcoord_vector2";
constexpr const char *geompropvalue_vector2_id = "ND_geompropvalue_vector2";
constexpr const char *extract_vector2_id = "ND_extract_vector2";
constexpr const char *fractal3d_float_id = "ND_fractal3d_float";
constexpr const char *position_vector3_id = "ND_position_vector3";
constexpr const char *unifiednoise3d_float_id = "ND_unifiednoise3d_float";
constexpr const char *geompropvalue_vector3_id = "ND_geompropvalue_vector3";

/* Family-local copy: graph.cpp's original was family-own and moved with the
 * family (the shared literal-payload admission lists name blur_color4_id
 * directly, not through this predicate). */
bool blur_type(const string &nodedef, Type *type = nullptr)
{
  Type result;
  if (nodedef == blur_float_id) {
    result = Type::Float;
  }
  else if (nodedef == blur_color3_id) {
    result = Type::Color3;
  }
  else if (nodedef == blur_color4_id) {
    result = Type::Color4;
  }
  else if (nodedef == blur_vector2_id) {
    result = Type::Vector2;
  }
  else if (nodedef == blur_vector3_id) {
    result = Type::Vector3;
  }
  else if (nodedef == blur_vector4_id) {
    result = Type::Vector4;
  }
  else {
    return false;
  }
  if (type) {
    *type = result;
  }
  return true;
}

/* Family-local copies of two staying graph.cpp neighbor-inspection helpers
 * (the geometric family's lower_geometric.cpp carries its own copies for the
 * same reason): heighttonormal's admission inspects geompropvalue NEIGHBOR
 * nodes through them. */
bool fallback_maps_are_empty(const Node &node)
{
  return node.fallback_inputs.empty() && node.fallback_int_inputs.empty() &&
         node.fallback_color3_inputs.empty() && node.fallback_float4_inputs.empty() &&
         node.fallback_vector2_inputs.empty() && node.fallback_vector3_inputs.empty() &&
         node.fallback_vector4_inputs.empty();
}

bool has_typed_fallback(const Node &node, const Type type, const char *name = "out")
{
  switch (type) {
    case Type::Float:
      return node.fallback_inputs.contains(name);
    case Type::Vector2:
      return node.fallback_vector2_inputs.contains(name);
    case Type::Vector3:
      return node.fallback_vector3_inputs.contains(name);
    case Type::Color3:
      return node.fallback_color3_inputs.contains(name);
    case Type::Color4:
      return node.fallback_float4_inputs.contains(name);
    case Type::Vector4:
      return node.fallback_vector4_inputs.contains(name);
    case Type::Boolean:
    case Type::Integer:
      return node.fallback_int_inputs.contains(name);
    default:
      return false;
  }
}

/* --- Validation (verbatim from validate()'s chain branches; raw map-lookup
 * neighbor reads converted to checked finds) --- */

bool validate_heighttonormal(const Node &node, const ValidateContext &ctx)
{
  const auto height = node.inputs.find("in");
  const auto height_link = node.links.find("in");
  const auto scale = node.inputs.find("scale");
  const auto scale_link = node.links.find("scale");
  const auto texcoord = node.vector2_inputs.find("texcoord");
  const auto texcoord_link = node.links.find("texcoord");
  const auto output = node.outputs.find("out");
  const bool connected = height_link != node.links.end();
  const auto linked_node = [&](const Link &link) -> const Node * {
    const auto found = ctx.nodes_by_name.find(link.source_node);
    return found == ctx.nodes_by_name.end() ? nullptr : found->second;
  };
  /* A genuine literal ND_constant_float height has zero spatial derivatives;
   * lower() emits the exact flat result. */
  const Node *constant_height = connected ? linked_node(height_link->second) : nullptr;
  const float *constant_height_value = constant_height ?
                                           ValidateContext::find(constant_height->inputs,
                                                                 "value") :
                                           nullptr;
  bool supported_connected_height =
      connected && constant_height && constant_height->nodedef == constant_float_id &&
      constant_height->links.empty() && constant_height->inputs.size() == 1 &&
      constant_height_value != nullptr && std::isfinite(*constant_height_value) &&
      ctx.valid_link(height_link->second, Type::Float) && texcoord_link != node.links.end() &&
      ctx.valid_link(texcoord_link->second, Type::Vector2);
  if (connected && texcoord_link != node.links.end() &&
      ctx.valid_link(height_link->second, Type::Float) &&
      ctx.valid_link(texcoord_link->second, Type::Vector2))
  {
    const Node *fractal = linked_node(height_link->second);
    const auto is_uv0 = [&](const Node *uv) {
      const int *uv_index = uv ? ValidateContext::find(uv->int_inputs, "index") : nullptr;
      const string *uv_geomprop = uv ? ValidateContext::find(uv->string_inputs, "geomprop") :
                                       nullptr;
      return uv &&
             ((uv->nodedef == texcoord_vector2_id && uv->int_inputs.size() == 1 &&
               uv_index != nullptr && *uv_index == 0) ||
              (uv->nodedef == geompropvalue_vector2_id && uv->string_inputs.size() == 1 &&
               uv_geomprop != nullptr && uv_geomprop->empty() && uv->int_inputs.empty())) &&
             uv->links.empty() && uv->inputs.empty() && uv->color3_inputs.empty() &&
             uv->vector2_inputs.empty() && uv->vector3_inputs.empty() &&
             fallback_maps_are_empty(*uv);
    };
    const bool uv0 = is_uv0(linked_node(texcoord_link->second));
    /* height = one UV0 component through ND_extract_vector2. UVMap and
     * SeparateXYZ both have SVM derivative variants, so the kernel receives
     * the exact dual of the component. */
    const int *fractal_index = fractal ? ValidateContext::find(fractal->int_inputs, "index") :
                                         nullptr;
    const Link *fractal_in = fractal ? ValidateContext::find(fractal->links, "in") : nullptr;
    if (fractal && fractal->nodedef == extract_vector2_id && uv0 &&
        fractal->links.size() == 1 && fractal_in != nullptr &&
        fractal->int_inputs.size() == 1 && fractal_index != nullptr &&
        (*fractal_index == 0 || *fractal_index == 1) && fractal->inputs.empty() &&
        fractal->vector2_inputs.empty() && is_uv0(linked_node(*fractal_in)))
    {
      supported_connected_height = true;
    }
    const Link *fractal_position = fractal ?
                                       ValidateContext::find(fractal->links, "position") :
                                       nullptr;
    const int *fractal_octaves = fractal ? ValidateContext::find(fractal->int_inputs, "octaves") :
                                           nullptr;
    if (fractal && fractal->nodedef == fractal3d_float_id && fractal_position != nullptr &&
        fractal->links.size() == 1 && fractal->inputs.contains("amplitude") &&
        fractal->inputs.contains("lacunarity") && fractal->inputs.contains("diminish") &&
        fractal_octaves != nullptr && *fractal_octaves == 7 && uv0)
    {
      const Node *multiply = linked_node(*fractal_position);
      const Link *multiply_in1 = multiply ? ValidateContext::find(multiply->links, "in1") :
                                            nullptr;
      const float3 *multiply_in2 = multiply ?
                                       ValidateContext::find(multiply->vector3_inputs, "in2") :
                                       nullptr;
      if (multiply && multiply->nodedef == "ND_multiply_vector3" && multiply_in1 != nullptr &&
          multiply->links.size() == 1 && multiply_in2 != nullptr &&
          *multiply_in2 == make_float3(18.0f))
      {
        const Node *position = linked_node(*multiply_in1);
        const string *position_space = position ?
                                           ValidateContext::find(position->string_inputs,
                                                                 "space") :
                                           nullptr;
        supported_connected_height = position && position->nodedef == position_vector3_id &&
                                     position_space != nullptr && *position_space == "object";
      }
    }
    const Link *fractal_term1 = fractal ? ValidateContext::find(fractal->links, "in1") : nullptr;
    const Link *fractal_term2 = fractal ? ValidateContext::find(fractal->links, "in2") : nullptr;
    if (fractal && fractal->nodedef == "ND_add_float" && fractal->links.size() == 2 &&
        fractal_term1 != nullptr && fractal_term2 != nullptr && uv0)
    {
      /* Two connected scalar noise terms have a derivative-capable native
       * path through normalized 3D fBM, linear range, multiply, and add
       * (measured on the Amber scene's height graph). Keep all other
       * connected heights fail-closed. */
      const auto supported_noise_term = [&](const Link &term_link) {
        const Node *multiply = linked_node(term_link);
        const Link *multiply_in1 = multiply ? ValidateContext::find(multiply->links, "in1") :
                                              nullptr;
        const float *multiply_in2 = multiply ? ValidateContext::find(multiply->inputs, "in2") :
                                               nullptr;
        if (!multiply || multiply->nodedef != "ND_multiply_float" ||
            multiply->links.size() != 1 || multiply_in1 == nullptr ||
            multiply->inputs.size() != 1 || multiply_in2 == nullptr ||
            !std::isfinite(*multiply_in2))
        {
          return false;
        }
        const Node *noise = linked_node(*multiply_in1);
        const int *noise_type = noise ? ValidateContext::find(noise->int_inputs, "type") :
                                        nullptr;
        const int *noise_clamp = noise ?
                                     ValidateContext::find(noise->int_inputs, "clampoutput") :
                                     nullptr;
        const Link *noise_position = noise ? ValidateContext::find(noise->links, "position") :
                                             nullptr;
        if (!noise || noise->nodedef != unifiednoise3d_float_id || noise_type == nullptr ||
            noise_clamp == nullptr || *noise_type != 3 || *noise_clamp != 0 ||
            noise->links.size() != 1 || noise_position == nullptr)
        {
          return false;
        }
        const Node *position = linked_node(*noise_position);
        const string *position_geomprop = position ?
                                              ValidateContext::find(position->string_inputs,
                                                                    "geomprop") :
                                              nullptr;
        return position && position->nodedef == geompropvalue_vector3_id &&
               position_geomprop != nullptr && *position_geomprop == "rest" &&
               has_typed_fallback(*position, Type::Vector3);
      };
      supported_connected_height = supported_noise_term(*fractal_term1) &&
                                   supported_noise_term(*fractal_term2);
    }
  }
  if ((height == node.inputs.end()) == !connected ||
      (height != node.inputs.end() && !std::isfinite(height->second)) ||
      (connected && !supported_connected_height) ||
      /* scale: finite literal XOR float link. */
      (scale == node.inputs.end()) == (scale_link == node.links.end()) ||
      (scale != node.inputs.end() && !std::isfinite(scale->second)) ||
      (scale_link != node.links.end() && !ctx.valid_link(scale_link->second, Type::Float)) ||
      (texcoord == node.vector2_inputs.end()) == (texcoord_link == node.links.end()) ||
      (texcoord != node.vector2_inputs.end() && !ctx.finite(texcoord->second)) ||
      (connected && texcoord_link == node.links.end()) || output == node.outputs.end() ||
      output->second != Type::Vector3 ||
      node.inputs.size() != size_t(scale != node.inputs.end()) + size_t(!connected) ||
      node.vector2_inputs.size() != size_t(texcoord_link == node.links.end()) ||
      node.outputs.size() != 1 ||
      node.links.size() != size_t(connected) + size_t(texcoord_link != node.links.end()) +
                               size_t(scale_link != node.links.end()) ||
      !node.int_inputs.empty() || !node.color3_inputs.empty() ||
      !node.vector3_inputs.empty() || !node.string_inputs.empty() ||
      !node.asset_inputs.empty())
  {
    return false;
  }
  return true;
}

bool validate_blur(const Node &node, const ValidateContext &ctx)
{
  Type output_type;
  if (!blur_type(node.nodedef, &output_type)) {
    return false;
  }
  const auto size = node.inputs.find("size");
  const auto filtertype = node.string_inputs.find("filtertype");
  const auto input = node.links.find("in");
  const auto output = node.outputs.find("out");
  const bool has_link = input != node.links.end();
  const bool has_literal = output_type == Type::Float   ? node.inputs.contains("in") :
                           output_type == Type::Color3  ? node.color3_inputs.contains("in") :
                           output_type == Type::Color4  ? node.float4_inputs.contains("in") :
                           output_type == Type::Vector2 ? node.vector2_inputs.contains("in") :
                           output_type == Type::Vector3 ? node.vector3_inputs.contains("in") :
                                                          node.vector4_inputs.contains("in");
  /* Checked-find hoists of the branch's literal reads (the maps are gated by
   * has_literal above). */
  const float *in_float = ValidateContext::find(node.inputs, "in");
  const float3 *in_color3 = ValidateContext::find(node.color3_inputs, "in");
  const float4 *in_color4 = ValidateContext::find(node.float4_inputs, "in");
  const float2 *in_vector2 = ValidateContext::find(node.vector2_inputs, "in");
  const float3 *in_vector3 = ValidateContext::find(node.vector3_inputs, "in");
  const float4 *in_vector4 = ValidateContext::find(node.vector4_inputs, "in");
  const bool literal_finite = !has_literal ? true :
                              output_type == Type::Float ?
                                             in_float != nullptr && std::isfinite(*in_float) :
                              output_type == Type::Color3 ?
                                             in_color3 != nullptr && ctx.finite(*in_color3) :
                              output_type == Type::Color4 ?
                                             in_color4 != nullptr && ctx.finite(*in_color4) :
                              output_type == Type::Vector2 ?
                                             in_vector2 != nullptr && ctx.finite(*in_vector2) :
                              output_type == Type::Vector3 ?
                                             in_vector3 != nullptr && ctx.finite(*in_vector3) :
                                             in_vector4 != nullptr && ctx.finite(*in_vector4);
  const bool valid_filter = filtertype != node.string_inputs.end() &&
                            (filtertype->second == "box" || filtertype->second == "gaussian");
  if (size == node.inputs.end() || size->second != 0.0f || !valid_filter ||
      has_link == has_literal ||
      (has_link && !ctx.valid_link(input->second, output_type)) ||
      !literal_finite || output == node.outputs.end() || output->second != output_type ||
      node.inputs.size() != 1 + size_t(output_type == Type::Float && has_literal) ||
      node.string_inputs.size() != 1 || node.links.size() != size_t(has_link) ||
      node.outputs.size() != 1 || !node.int_inputs.empty() ||
      node.color3_inputs.size() != size_t(output_type == Type::Color3 && has_literal) ||
      node.float4_inputs.size() != size_t(output_type == Type::Color4 && has_literal) ||
      node.vector2_inputs.size() != size_t(output_type == Type::Vector2 && has_literal) ||
      node.vector3_inputs.size() != size_t(output_type == Type::Vector3 && has_literal) ||
      node.vector4_inputs.size() != size_t(output_type == Type::Vector4 && has_literal) ||
      !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
      !node.asset_inputs.empty())
  {
    return false;
  }
  return true;
}

/* --- Creation (verbatim from lower_nodes()'s creation pass; raw map-lookup
 * reads converted to the checked accessor). A degenerate blur with a
 * connected input is a passthrough ALIAS: the input's already-lowered node is
 * registered under the blur's name too, keeping its own name (the chain's
 * preserve_lowered_name tail behavior). --- */

bool lower_create_blur(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  Type blur_output_type;
  if (!blur_type(node.nodedef, &blur_output_type)) {
    return false;
  }
  ShaderNode *lowered = nullptr;
  if (const auto link = node.links.find("in"); link != node.links.end()) {
    lowered = ctx.require_lowered(link->second.source_node, node);
    if (lowered == nullptr) {
      return false;
    }
    /* preserve_lowered_name: the alias keeps the input's node name. */
    ctx.lowered_nodes.emplace(node.name, lowered);
    return true;
  }
  if (blur_output_type == Type::Float) {
    const float *value_literal = ctx.require(node.inputs, "in", node, "input");
    if (value_literal == nullptr) {
      return false;
    }
    ValueNode *value = graph->create_node<ValueNode>();
    value->set_value(*value_literal);
    lowered = value;
  }
  else if (blur_output_type == Type::Color3) {
    const float3 *value_literal = ctx.require(node.color3_inputs, "in", node, "input");
    if (value_literal == nullptr) {
      return false;
    }
    ColorNode *color = graph->create_node<ColorNode>();
    color->set_value(*value_literal);
    lowered = color;
  }
  else if (blur_output_type == Type::Color4) {
    const float4 *value_literal = ctx.require(node.float4_inputs, "in", node, "input");
    if (value_literal == nullptr) {
      return false;
    }
    const float4 value = *value_literal;
    CombineColorNode *color = graph->create_node<CombineColorNode>();
    color->set_color_type(NODE_COMBSEP_COLOR_RGB);
    color->set_r(value.x);
    color->set_g(value.y);
    color->set_b(value.z);
    ValueNode *alpha = graph->create_node<ValueNode>();
    alpha->name = node.name + ".Alpha";
    alpha->set_value(value.w);
    ctx.lowered_nodes.emplace(alpha->name, alpha);
    lowered = color;
  }
  else {
    const float2 *vector2_literal = ctx.find(node.vector2_inputs, "in");
    const float3 *vector3_literal = ctx.find(node.vector3_inputs, "in");
    const float4 *vector4_literal = ctx.find(node.vector4_inputs, "in");
    if ((blur_output_type == Type::Vector2 && vector2_literal == nullptr) ||
        (blur_output_type == Type::Vector3 && vector3_literal == nullptr) ||
        (blur_output_type == Type::Vector4 && vector4_literal == nullptr))
    {
      return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                      "): missing input 'in'");
    }
    const float3 value = blur_output_type == Type::Vector2 ?
                             make_float3(vector2_literal->x, vector2_literal->y, 0.0f) :
                         blur_output_type == Type::Vector3 ?
                             *vector3_literal :
                             make_float3(vector4_literal->x,
                                         vector4_literal->y,
                                         vector4_literal->z);
    CombineXYZNode *vector = graph->create_node<CombineXYZNode>();
    vector->set_x(value.x);
    vector->set_y(value.y);
    vector->set_z(value.z);
    if (blur_output_type == Type::Vector4) {
      ValueNode *w = graph->create_node<ValueNode>();
      w->name = node.name + ".W";
      w->set_value(vector4_literal->w);
      ctx.lowered_nodes.emplace(w->name, w);
    }
    lowered = vector;
  }
  lowered->name = node.name;
  ctx.lowered_nodes.emplace(node.name, lowered);
  return true;
}

bool lower_create_heighttonormal(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  ShaderNode *lowered = nullptr;
  const auto height_link = node.links.find("in");
  bool linked_constant_height = false;
  if (height_link != node.links.end()) {
    const Node *const *height_source = ctx.find(ctx.nodes_by_name,
                                                height_link->second.source_node);
    linked_constant_height = height_source != nullptr &&
                             (*height_source)->nodedef == constant_float_id;
  }
  if (height_link != node.links.end() && !linked_constant_height) {
    MaterialXHeightToNormalNode *height = graph->create_node<MaterialXHeightToNormalNode>();
    /* Seed a literal scale; a connected one is wired by the connect pass. */
    if (const auto scale = node.inputs.find("scale"); scale != node.inputs.end()) {
      height->set_scale(scale->second);
    }
    lowered = height;
  }
  else {
    CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
    combine->set_x(0.5f);
    combine->set_y(0.5f);
    combine->set_z(1.0f);
    lowered = combine;
  }
  lowered->name = node.name;
  ctx.lowered_nodes.emplace(node.name, lowered);
  return true;
}

/* --- Connection (verbatim; blur never had a connection branch -- its linked
 * form is a creation-time alias -- so blur registers a null lower_connect
 * exactly like the chain it replaced). --- */

bool lower_connect_heighttonormal(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  const Link *height_link = ctx.find(node.links, "in");
  if (height_link == nullptr) {
    return true;
  }
  const Node *const *height_source = ctx.find(ctx.nodes_by_name, height_link->source_node);
  if (height_source != nullptr && (*height_source)->nodedef == constant_float_id) {
    return true; /* Exact flat result already created; no derivative sockets. */
  }
  ShaderNode *height = ctx.require_lowered(node.name, node);
  if (height == nullptr) {
    return false;
  }
  const Link *texcoord_link = ctx.require(node.links, "texcoord", node, "link");
  if (texcoord_link == nullptr) {
    return false;
  }
  graph->connect(ctx.resolve_output(*height_link), height->input("Height"));
  graph->connect(ctx.resolve_output(*texcoord_link), height->input("Texcoord"));
  if (const auto scale = node.links.find("scale"); scale != node.links.end()) {
    graph->connect(ctx.resolve_output(scale->second), height->input("Scale"));
  }
  return true;
}

/* --- Output resolution (verbatim from lowered_output()'s blur branch and the
 * Vector3 section's heighttonormal arm). A linked degenerate blur resolves by
 * recursing into its input link, exactly as before. Off-type heighttonormal
 * links fail closed (validate_link() admits only Vector3 links on its
 * Vector3-typed 'out'). --- */

ShaderOutput *resolve_blur_output(const Link &link,
                                  const Node &source,
                                  const ResolveContext &ctx)
{
  if (const auto input = source.links.find("in"); input != source.links.end()) {
    return ctx.resolve(input->second);
  }
  ShaderNode *const *lowered_entry = ctx.find(ctx.lowered_nodes, link.source_node);
  if (lowered_entry == nullptr) {
    return nullptr;
  }
  ShaderNode *lowered = *lowered_entry;
  if (link.type == Type::Float) {
    return lowered->output("Value");
  }
  if (link.type == Type::Color3 || link.type == Type::Color4) {
    return lowered->output("Color");
  }
  if (link.type == Type::Vector2 || link.type == Type::Vector3 || link.type == Type::Vector4) {
    return lowered->output("Vector");
  }
  return nullptr;
}

ShaderOutput *resolve_heighttonormal_output(const Link &link,
                                            const Node & /*source*/,
                                            const ResolveContext &ctx)
{
  ShaderNode *const *lowered_entry = ctx.find(ctx.lowered_nodes, link.source_node);
  if (lowered_entry == nullptr) {
    return nullptr;
  }
  if (link.type == Type::Vector3) {
    return (*lowered_entry)->output("Vector");
  }
  return nullptr;
}

/* Sidecar hooks (verbatim from the alpha/W chains' blur branches): a linked
 * degenerate blur forwards the companion resolution into its input link; a
 * literal one resolves the ".Alpha"/".W" ValueNode the creation pass built. */

ShaderOutput *lowered_blur_color4_alpha(const Link &link,
                                        const Node &source,
                                        const ResolveContext &ctx)
{
  if (const auto input = source.links.find("in"); input != source.links.end()) {
    return ctx.resolve_color4_alpha(input->second);
  }
  ShaderNode *const *alpha = ctx.find(ctx.lowered_nodes, link.source_node + ".Alpha");
  return alpha == nullptr ? nullptr : (*alpha)->output("Value");
}

ShaderOutput *lowered_blur_vector4_w(const Link &link,
                                     const Node &source,
                                     const ResolveContext &ctx)
{
  if (const auto input = source.links.find("in"); input != source.links.end()) {
    return ctx.resolve_vector4_w(input->second);
  }
  ShaderNode *const *w = ctx.find(ctx.lowered_nodes, link.source_node + ".W");
  return w == nullptr ? nullptr : (*w)->output("Value");
}

}  // namespace

void register_convolution_nodedefs(NodeDefRegistry &registry)
{
  NodeDefHandlers handlers{validate_blur, lower_create_blur, nullptr, resolve_blur_output};
  for (const char *id : {blur_float_id, blur_color3_id, blur_vector2_id, blur_vector3_id}) {
    registry.add(id, handlers);
  }
  /* The four-component ids also own their alpha/W sidecar resolution. */
  handlers.lowered_color4_alpha = lowered_blur_color4_alpha;
  registry.add(blur_color4_id, handlers);
  handlers.lowered_color4_alpha = nullptr;
  handlers.lowered_vector4_w = lowered_blur_vector4_w;
  registry.add(blur_vector4_id, handlers);
  /* Reset the reused aggregate's sidecar hook after the id groups: a stale
   * member would silently attach this group's hook to a later id. */
  handlers.lowered_vector4_w = nullptr;
  handlers.validate = validate_heighttonormal;
  handlers.lower_create = lower_create_heighttonormal;
  handlers.lower_connect = lower_connect_heighttonormal;
  handlers.resolve_output = resolve_heighttonormal_output;
  registry.add(heighttonormal_vector3_id, handlers);
}

}  // namespace materialx

CCL_NAMESPACE_END
