/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "materialx/graph.h"

#include "util/map.h"
#include "util/param.h"
#include "util/string.h"
#include "util/types_image.h"

CCL_NAMESPACE_BEGIN

class CombineXYZNode;
class MathNode;
class MixNode;
class PrincipledBsdfNode;
class ShaderGraph;
class ShaderInput;
class ShaderNode;
class ShaderOutput;
class VectorMathNode;

namespace materialx {

/* The normalmap pair's cross-pass pre-scale helper nodes: the create handler
 * records them, the connect handler wires the linked sample through them
 * (lower_core.cpp). Deliberate context extension (step 15): this was
 * lower_nodes()-local state, phase3k's measured blocker for registering
 * ND_normalmap_float/_vector2 — lowered_nodes cannot express it because the
 * helpers are keyed by the source node's own name and must stay invisible to
 * name-collision suffixing. */
struct NormalMapScaleNodes {
  VectorMathNode *scaled;
  VectorMathNode *presence;
  MathNode *nonblack;
  MixNode *guard;
  /* Runtime float scale only (null for a literal scale):
   * centered = sample - 0.5, axis = (scale, scale, 1). */
  VectorMathNode *centered = nullptr;
  CombineXYZNode *axis = nullptr;
};

/* Per-NodeDef dispatch registry.
 *
 * validate() and lower_nodes() in graph.cpp dispatch on Node::nodedef through
 * four per-NodeDef sites: the validate() admission chain, the creation and
 * connection passes of lower_nodes(), and lowered_output()'s per-producer
 * output resolution. A NodeDef family registered here supplies one handler
 * per site and is dispatched through the registry instead of those chains;
 * unregistered NodeDefs fall through to the existing chains unchanged.
 *
 * The contexts below are the shared-service surface for family files:
 * graph.cpp defines the members that forward to its file-internal helpers;
 * surface_shader_consumer() is defined in lower_core.cpp with the consumer
 * scan it forwards to. */

/* Read-only resolution state available inside lowered_output(). */
struct ResolveContext {
  const unordered_map<string, const Node *> &nodes_by_name;
  const unordered_map<string, ShaderNode *> &lowered_nodes;

  /* nullptr when `key` is absent. */
  template<class Map>
  static const typename Map::mapped_type *find(const Map &map, const string &key)
  {
    const auto it = map.find(key);
    return it == map.end() ? nullptr : &it->second;
  }

  /* Forward to graph.cpp's lowered_output() / lowered_color4_alpha_output() /
   * lowered_vector4_w_output(). */
  ShaderOutput *resolve(const Link &link) const;
  ShaderOutput *resolve_color4_alpha(const Link &link) const;
  ShaderOutput *resolve_vector4_w(const Link &link) const;
};

/* State available to a family validate handler. Rejection is `return false`;
 * validate()'s loop head has already recorded the node under consideration,
 * exactly as for a chain-branch rejection. */
struct ValidateContext {
  const unordered_map<string, const Node *> &nodes_by_name;
  /* The MaterialX source graph under validation (deliberate context
   * extension, phase3n: standard_surface's admission consults the graph's
   * SurfaceShader consumer set and terminal state, which no pre-existing
   * member could express — the validate-side mirror of
   * LowerContext::source_graph). */
  const Graph *source_graph = nullptr;

  template<class Map>
  static const typename Map::mapped_type *find(const Map &map, const string &key)
  {
    const auto it = map.find(key);
    return it == map.end() ? nullptr : &it->second;
  }

  /* Forward to graph.cpp's validate_link(). */
  bool valid_link(const Link &link, Type expected_type) const;
  /* Forward to graph.cpp's validate_finite_float_link() (it stays there: it
   * inspects a linked constant-float NEIGHBOR of any nodedef). */
  bool valid_finite_float_link(const Link &link) const;
  /* Forward to graph.cpp's finite_value() overloads. */
  bool finite(const float2 &value) const;
  bool finite(const float3 &value) const;
  bool finite(const float4 &value) const;
  /* Forward to graph.cpp's non_color_image_colorspace_valid(). */
  bool valid_non_color_colorspace(const string &colorspace) const;
  /* Forward to graph.cpp's image_color3_controls_error() (it stays there:
   * the non-color-colorspace probe and lower_nodes' rejected-image
   * diagnostic read it for nodes of any nodedef). */
  string image_controls_error(const Node &node) const;
  /* Forward to lower_core.cpp's
   * surface_shader_node_has_surface_shader_consumer() over source_graph (the
   * validate-side twin of LowerContext::surface_shader_consumer). */
  bool surface_shader_consumer(const string &node_name) const;
};

/* State available to family lower_create / lower_connect handlers. A handler
 * returning false aborts lower_nodes(), which rolls the destination graph
 * back; the handler must first route its reason through fail()/require() so
 * the caller-visible error message is never empty. */
struct LowerContext {
  ShaderGraph *graph;
  const unordered_map<string, const Node *> &nodes_by_name;
  unordered_map<string, ShaderNode *> &lowered_nodes;
  string *error_message;
  /* The MaterialX source graph being lowered (deliberate context extension,
   * phase3m: the closure families' surface-terminal connect wiring consults
   * the source graph's consumer set through surface_shader_consumer() below,
   * which no pre-existing member could express). */
  const Graph *source_graph = nullptr;
  /* lower_nodes()'s cross-pass standard_surface base map (deliberate context
   * extension, phase3n): the standard_surface create hook records the
   * Principled base here and the connect hook reads it back. lowered_nodes
   * cannot express the link — the base is registered there under a
   * collision-suffixed ".standard_surface_base" name, while this map is
   * keyed by the source node's own name. */
  unordered_map<string, PrincipledBsdfNode *> *standard_surface_bases = nullptr;
  /* lower_nodes()'s cross-pass normalmap pre-scale helper map (deliberate
   * context extension, step 15): the normalmap create hook records the
   * helper nodes here and the connect hook reads them back (see
   * NormalMapScaleNodes above). */
  unordered_map<string, NormalMapScaleNodes> *normalmap_scale_nodes = nullptr;

  bool fail(const string &reason) const
  {
    if (error_message) {
      *error_message = reason;
    }
    return false;
  }

  template<class Map>
  static const typename Map::mapped_type *find(const Map &map, const string &key)
  {
    const auto it = map.find(key);
    return it == map.end() ? nullptr : &it->second;
  }

  /* nullptr AND a routed failure message when `key` is absent: the checked
   * replacement for the raw `.at()` idiom (an unguarded `.at()` here would
   * throw and abort the renderer instead of failing the lowering). */
  template<class Map>
  const typename Map::mapped_type *require(const Map &map,
                                           const string &key,
                                           const Node &node,
                                           const char *what) const
  {
    const typename Map::mapped_type *value = find(map, key);
    if (value == nullptr) {
      fail("MaterialX node '" + node.name + "' (" + node.nodedef + "): missing " + what + " '" +
           key + "'");
    }
    return value;
  }

  /* Checked lowered_nodes lookup, the connection pass's dominant idiom. */
  ShaderNode *require_lowered(const string &key, const Node &node) const
  {
    ShaderNode *const *lowered = find(lowered_nodes, key);
    if (lowered == nullptr) {
      fail("MaterialX node '" + node.name + "' (" + node.nodedef +
           "): missing lowered node '" + key + "'");
      return nullptr;
    }
    return *lowered;
  }

  ResolveContext resolve_context() const
  {
    return {nodes_by_name, lowered_nodes};
  }

  /* Forward to lower_core.cpp's
   * surface_shader_node_has_surface_shader_consumer(), scanning
   * ctx.source_graph. */
  bool surface_shader_consumer(const string &node_name) const;
  /* Forward to graph.cpp's lowered_output() family (see ResolveContext). */
  ShaderOutput *resolve_output(const Link &link) const;
  ShaderOutput *resolve_color4_alpha(const Link &link) const;
  ShaderOutput *resolve_vector4_w(const Link &link) const;
  /* Forward to graph.cpp's non_color_image_colorspace() / image_filter() /
   * image_color3_colorspace() (the last stays there: the latlongimage
   * lowering and non_color_image_colorspace() read it too). */
  ustring non_color_colorspace(const Node &node, const string &key) const;
  InterpolationType image_interpolation(const string &filtertype) const;
  ustring image_colorspace(const string &colorspace) const;
};

struct NodeDefHandlers {
  /* Every member defaults to nullptr so a default-initialized instance never
   * carries an indeterminate pointer past the `handlers->X` dispatch guards. */

  /* Reject with `return false`, or accept. Replaces one validate() chain
   * branch (shared cross-node admission passes still run for every node). */
  bool (*validate)(const Node &node, const ValidateContext &ctx) = nullptr;
  /* Pass 1: create Cycles node(s), register them in ctx.lowered_nodes.
   * Replaces one lower_nodes() creation-pass branch. */
  bool (*lower_create)(const Node &node, const LowerContext &ctx) = nullptr;
  /* Pass 2: wire node.links through ctx.resolve_output().
   * Replaces one lower_nodes() connection-pass branch. */
  bool (*lower_connect)(const Node &node, const LowerContext &ctx) = nullptr;
  /* Map a Link on this nodedef to the producing ShaderOutput. Replaces this
   * nodedef's lowered_output() branches; nullptr from the handler mirrors
   * the chains' trailing `return nullptr`. */
  ShaderOutput *(*resolve_output)(const Link &link,
                                  const Node &source,
                                  const ResolveContext &ctx) = nullptr;
  /* Nullable sidecar hooks: map a color4 Link on this nodedef to its alpha
   * ShaderOutput, and a vector4 Link to its W ShaderOutput. Each replaces
   * this nodedef's branch (or membership-list term) in graph.cpp's
   * lowered_color4_alpha_output() / lowered_vector4_w_output(); ids with a
   * null hook fall through to those chains unchanged. A family registering
   * one must verify no chain branch above its old branch position can match
   * its ids (the hooks dispatch at the chain top). */
  ShaderOutput *(*lowered_color4_alpha)(const Link &link,
                                        const Node &source,
                                        const ResolveContext &ctx) = nullptr;
  ShaderOutput *(*lowered_vector4_w)(const Link &link,
                                     const Node &source,
                                     const ResolveContext &ctx) = nullptr;
};

class NodeDefRegistry {
 public:
  /* A duplicate id is a programming error: aborts in every build type with
   * the colliding id named on stderr. */
  void add(const char *nodedef_id, const NodeDefHandlers &handlers);
  /* nullptr if unregistered. */
  const NodeDefHandlers *find(const string &nodedef_id) const;

 private:
  unordered_map<string, NodeDefHandlers> handlers_;
};

/* The registry, built once from the explicit per-family registration
 * functions declared in nodedef_families.h (deterministic order, no static
 * initializers). */
const NodeDefRegistry &nodedef_registry();

/* Shared lowering services for graph.cpp's generic dispatch sections and the
 * per-family files. Defined in lower_core.cpp (the SPLIT-PLAN step-15
 * carve-out), next to the file-internal bodies they wrap. */

/* Conty-Kulla sheen roughness -> Cycles microfiber roughness energy fit. */
float core_sheen_conty_kulla_microfiber_roughness(float roughness);
/* ND_multiply_bsdfC non-uniform/varying tint probe. */
bool core_multiply_bsdfc_is_per_channel(const Node &node);
/* ND_generalized_schlick_edf scalar-subset probe. */
bool core_generalized_schlick_edf_is_scalar(const Node &node);
/* Graph form of the same fit for a linked sheen roughness:
 * max(r, floor) -> ln -> multiply_add (clamped). */
void core_connect_sheen_conty_kulla_roughness(ShaderGraph *graph,
                                              const string &name,
                                              ShaderOutput *roughness,
                                              ShaderInput *target);
/* The closure-combinator membership and the generic closure-output-name
 * mapping read by lowered_output()'s BSDF and SurfaceShader type sections
 * (graph.cpp) for every id registered with a null resolve_output hook: the
 * closure families (phase3m) and the surface models (phase3n) ride these by
 * design, so the mapping is cross-cutting core machinery, not family code
 * (the step-15 P6 ruling; the measured argument is in the lane's
 * verification notes). */
bool core_is_bsdf_combinator(const string &nodedef);
const char *core_generic_surface_closure_output_name(const Node &source);
/* The per-channel ND_multiply_bsdfC post-pass: runs over the whole source
 * graph after lower_nodes()'s connection pass (graph.cpp calls it there);
 * false routes the reason through ctx and the caller rolls back. */
bool core_lower_multiply_bsdfc_per_channel(const Graph &source, const LowerContext &ctx);
/* The runtime matrix post-passes (transformmatrix_vector4/vector3M4,
 * determinant_matrix44 and the runtime Matrix33 consumers), relocated whole
 * into lower_core.cpp with the matrix fold/runtime surface (the step-15
 * P10.1 ruling); same calling convention as the post-pass above. */
bool core_lower_runtime_matrix_post_pass(const Graph &source, const LowerContext &ctx);

/* Conditionals/switch shared services for cross-family constant folding. The
 * definitions stay in graph.cpp — its Color4/Vector4 literal-payload
 * admission lists and the staying conditional/switch branches read the same
 * file-internal helpers — while lower_core.cpp's matrix fold consults them
 * through these forwarders (the reader's conditionals/switch core_ service
 * precedent). */
bool core_is_switch(const string &nodedef);
Type core_switch_output_type(const string &nodedef);
bool core_switch_uses_integer_selector(const string &nodedef);
int core_selected_switch_input_index_from_integer(int which);
int core_selected_switch_input_index_from_float(float which);
string core_switch_input_name(int index);
bool core_is_float_predicate_conditional(const string &nodedef);
bool core_is_integer_predicate_conditional(const string &nodedef);
bool core_is_boolean_predicate_conditional(const string &nodedef);
Type core_float_predicate_conditional_output_type(const string &nodedef);
Type core_integer_predicate_conditional_output_type(const string &nodedef);
Type core_boolean_predicate_conditional_output_type(const string &nodedef);
float core_float_predicate_condition_value(const string &nodedef, float value1, float value2);
float core_integer_predicate_condition_value(const string &nodedef, int value1, int value2);

/* Neighbor allow-list predicates for the normalmap validate handler
 * (lower_core.cpp): the definitions stay in graph.cpp, whose literal-payload
 * and neighbor admission lists read the same file-internal helpers. */
bool core_is_contrast_vector3(const string &nodedef);
bool core_is_linear_range_vector3(const string &nodedef);
bool core_is_vector_conditional(const string &nodedef);
bool core_is_vector3_ramp4(const string &nodedef);

}  // namespace materialx

CCL_NAMESPACE_END
