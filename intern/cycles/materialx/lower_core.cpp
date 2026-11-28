/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/graph.h"
#include "materialx/nodedef_registry.h"

#include <algorithm>
#include <cmath>

#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "scene/shader_nodes_materialx.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* Cross-cutting lowering machinery shared across registered families
 * (lower_core, the registry core's companion TU to graph.cpp).
 *
 * The services here are deliberately NOT per-family registry hooks: the
 * closure family and the surface models register with null resolve_output
 * hooks and resolve through lowered_output()'s generic BSDF/SurfaceShader
 * type sections in graph.cpp, which call the core_ entry points below.
 * Dissolving them into per-id hooks would clone one coherent output-name
 * mapping into ~35 trivial per-id handlers across five family TUs; the
 * mapping is the shared machinery itself, so it lives here whole. */

/* The surface-model uber-shader terminals; the family files
 * (lower_surface_standard.cpp / lower_surface_openpbr.cpp) carry their own
 * copies, and these ids keep NULL resolve_output hooks, so
 * generic_surface_closure_output_name() below still reads them (and the
 * has_standard_surface_* probes). */
constexpr const char *open_pbr_surface_id = "ND_open_pbr_surface_surfaceshader";
constexpr const char *standard_surface_id = "ND_standard_surface_surfaceshader";

/* These probes decide standard_surface's closure-vs-BSDF output choice;
 * lower_surface_standard.cpp carries its own copies. */
bool has_standard_surface_parameter(const Node &node, const string &name)
{
  return node.inputs.contains(name) || node.color3_inputs.contains(name) ||
         node.vector3_inputs.contains(name) || node.int_inputs.contains(name) ||
         node.links.contains(name);
}

bool has_standard_surface_sheen(const Node &node)
{
  return has_standard_surface_parameter(node, "sheen") ||
         has_standard_surface_parameter(node, "sheen_color") ||
         has_standard_surface_parameter(node, "sheen_roughness");
}

bool has_standard_surface_transmission(const Node &node)
{
  return has_standard_surface_parameter(node, "transmission") ||
         has_standard_surface_parameter(node, "transmission_color");
}

/** Real BSDF closure-producer leaves with explicit native model selection.
 * The LAMA+closure lowering surface lives on the registry
 * (lower_closures_leaf.cpp / lower_closures_combine.cpp); these id constants
 * are this TU's copies for the generic catch-alls below, which serve
 * registered closure ids through their null resolve_output hooks and the
 * surface models alike. */
constexpr const char *burley_diffuse_bsdf_id = "ND_burley_diffuse_bsdf";
constexpr const char *oren_nayar_diffuse_bsdf_id = "ND_oren_nayar_diffuse_bsdf";
constexpr const char *translucent_bsdf_id = "ND_translucent_bsdf";
constexpr const char *sheen_bsdf_id = "ND_sheen_bsdf";
constexpr const char *subsurface_bsdf_id = "ND_subsurface_bsdf";
constexpr const char *conductor_bsdf_id = "ND_conductor_bsdf";
constexpr const char *dielectric_bsdf_id = "ND_dielectric_bsdf";
constexpr const char *chiang_hair_bsdf_id = "ND_chiang_hair_bsdf";
constexpr const char *generalized_schlick_bsdf_id = "ND_generalized_schlick_bsdf";
constexpr const char *lama_diffuse_id = "ND_lama_diffuse";
constexpr const char *lama_translucent_id = "ND_lama_translucent";
constexpr const char *lama_emission_id = "ND_lama_emission";
constexpr const char *lama_sss_id = "ND_lama_sss";
constexpr const char *lama_sheen_id = "ND_lama_sheen";
constexpr const char *lama_conductor_id = "ND_lama_conductor";
constexpr const char *lama_iridescence_id = "ND_lama_iridescence";

/* The closure family files carry their own copies of this membership. */
bool is_lama_microfacet_surface_bsdf(const string &nodedef)
{
  return nodedef == lama_conductor_id || nodedef == lama_iridescence_id;
}

/** Real BSDF closure *combinators* -- lower onto Cycles' only two real
 *  closure-combining node types, AddClosureNode and MixClosureNode (see
 *  scene/shader_nodes.h ~1186-1206; there is no third combining node in this
 *  codebase, e.g. no per-channel/vector closure-weighting node exists).
 *
 *  ND_layer_bsdf is a deliberate, documented boundary and is NOT in this
 *  list: MaterialX's real layering semantics
 *  (libraries/pbrlib/genglsl/mx_layer_bsdf.glsl) are
 *      result.response  = top.response + base.response * top.throughput
 *      result.throughput = top.throughput * base.throughput
 *  i.e. true energy-conserving vertical layering keyed on the *top* layer's
 *  own throughput (transmittance) -- a per-closure quantity that OSL/full
 *  closure trees carry but Cycles' node-graph (AddClosureNode/
 *  MixClosureNode) has no access to. Neither combining node reproduces this;
 *  approximating it with add/mix would be exactly the "proxy/substitute"
 *  mapping this project forbids, so ND_layer_bsdf is honestly rejected
 *  (it never registers, and validate()'s trailing rejection refuses it)
 *  rather than implemented. */
constexpr const char *add_bsdf_id = "ND_add_bsdf";
constexpr const char *mix_bsdf_id = "ND_mix_bsdf";
constexpr const char *multiply_bsdff_id = "ND_multiply_bsdfF";
constexpr const char *multiply_bsdfc_id = "ND_multiply_bsdfC";
constexpr const char *lama_add_bsdf_id = "ND_lama_add_bsdf";
constexpr const char *lama_mix_bsdf_id = "ND_lama_mix_bsdf";
constexpr const char *lama_add_edf_id = "ND_lama_add_edf";
constexpr const char *lama_mix_edf_id = "ND_lama_mix_edf";

bool is_bsdf_combinator(const string &nodedef)
{
  return nodedef == add_bsdf_id || nodedef == mix_bsdf_id || nodedef == multiply_bsdff_id ||
         nodedef == multiply_bsdfc_id || nodedef == lama_add_bsdf_id ||
         nodedef == lama_mix_bsdf_id;
}

/* Generic <surface> closure-composition terminal: composes whatever real
 * BSDF/EDF closures are connected to it, rather than an uber-shader with
 * fixed inputs like standard_surface_id above. Its own admitted upstream
 * closure set is deliberately scoped to what has been verified end-to-end
 * (oren_nayar_diffuse_bsdf/uniform_edf plus their mix/add/multiply
 * combinators) -- not the full is_bsdf_producer/is_bsdf_combinator sets
 * above, which include producers (translucent, sheen, subsurface,
 * conductor, dielectric) not yet verified as generic_surface upstream
 * links. */
constexpr const char *generic_surface_id = "ND_surface";
constexpr const char *mix_surfaceshader_id = "ND_mix_surfaceshader";
constexpr const char *lama_surface_id = "ND_lama_surface";
/* Two-sided ND_surfacematerial (links surfaceshader/backsurfaceshader); the
 * reader emits this IR node only when backsurfaceshader is connected. The
 * single-sided wrapper is unwrapped by the reader and never reaches here. */
constexpr const char *surface_material_id = "ND_surfacematerial";
constexpr const char *uniform_edf_id = "ND_uniform_edf";
constexpr const char *mix_edf_id = "ND_mix_edf";
constexpr const char *add_edf_id = "ND_add_edf";
/* ND_multiply_edfF/ND_multiply_edfC (pbrlib/pbrlib_defs.mtlx): the EDF-typed
 * siblings of multiply_bsdff_id/multiply_bsdfc_id below (and of
 * multiply_vdff_id/multiply_vdfc_id in usdshade_reader.cpp) -- same "in1"
 * (EDF to scale) / "in2" (literal float or literal uniform-channel color3
 * weight) shape. Unlike multiply_bsdff_id/multiply_bsdfc_id, these have no
 * other flavor and are always SurfaceShader-typed at the IR level (mirroring
 * mix_edf_id/add_edf_id above), so they need no Type::SurfaceShader dual-
 * purpose gate. */
constexpr const char *multiply_edff_id = "ND_multiply_edfF";
constexpr const char *multiply_edfc_id = "ND_multiply_edfC";
/* ND_generalized_schlick_edf (pbrlib/pbrlib_defs.mtlx: color0,
 * color90, exponent, base EDF -> EDF) attenuates its base EDF by
 * mx_fresnel_schlick(abs(dot(N,-I)), color0, color90, exponent).  Cycles has
 * no directional EDF closure, but for the exact subset color0==color90 and a
 * uniform-channel factor the directional term is a constant scalar; then this
 * degenerates without loss to the same scalar closure-weighting primitive used
 * for ND_multiply_edfF/C. Non-constant/generalized-directional cases remain an
 * explicit unsupported boundary in validate()/usdshade_reader.cpp. */
constexpr const char *generalized_schlick_edf_id = "ND_generalized_schlick_edf";

/* ND_multiply_bsdfC with a NON-uniform (or connected, i.e. varying) tint.
 * Cycles has no per-channel closure weight, but every Cycles closure is
 * evaluated channel-wise in Spectrum, so for a leaf L(color):
 *   tint * L(color) == sum_c tint_c * L(e_c * color)
 * where e_c masks one channel: the masked clone's channel c equals L(color)'s
 * channel c exactly (including Oren-Nayar's albedo-dependent multiscatter,
 * which is computed per channel) and its other channels are zero. Each clone
 * carries tint_c on MaterialXDiffuseBsdfNode's independent, unclamped ClosureWeight
 * socket, so the colour parameter itself is never rescaled. Admitted only for
 * leaves lowered to MaterialXDiffuseBsdfNode (oren_nayar / burley). */
bool multiply_bsdfc_is_per_channel(const Node &node)
{
  if (node.nodedef != "ND_multiply_bsdfC") {
    return false;
  }
  if (node.links.contains("in2")) {
    return true;
  }
  const auto tint = node.color3_inputs.find("in2");
  return tint != node.color3_inputs.end() &&
         (tint->second.x != tint->second.y || tint->second.y != tint->second.z);
}

/* The pre-existing scalar subset (color0 == color90, R==G==B) lowers as a
 * MixClosure factor; anything else folds into the base ND_uniform_edf
 * emission color (measured behavior; see the generalized_schlick_edf_id
 * comment above). */
bool generalized_schlick_edf_is_scalar(const Node &node)
{
  if (node.links.contains("color0") || node.links.contains("color90") ||
      node.links.contains("exponent"))
  {
    return false;
  }
  /* Checked finds (`contains` + a raw map read in the god file; identical
   * reachable behavior through the shared find). */
  const float3 *color0_value = ResolveContext::find(node.color3_inputs, "color0");
  const float3 *color90_value = ResolveContext::find(node.color3_inputs, "color90");
  const float3 color0 = color0_value ? *color0_value : make_float3(1.0f, 1.0f, 1.0f);
  const float3 color90 = color90_value ? *color90_value : make_float3(1.0f, 1.0f, 1.0f);
  return color0 == color90 && color0.x == color0.y && color0.y == color0.z;
}

/* The generic catch-all read by lowered_output()'s SurfaceShader type
 * section (graph.cpp), shared by every id registered with a null
 * resolve_output hook -- the closure family and the surface models
 * (standard_surface and open_pbr_surface state is read below) all reach it
 * that way. */
const char *generic_surface_closure_output_name(const Node &source)
{
  if (source.nodedef == standard_surface_id) {
    /* The coat is Principled's native coat layer (no extra closure node); only the
     * separate sheen and transmission lobes wrap the base in a closure combinator. */
    return has_standard_surface_sheen(source) || has_standard_surface_transmission(source) ?
               "Closure" :
               "BSDF";
  }
  /* Checked find (`contains` + a raw map read in the god file; identical
   * reachable behavior through the shared find). */
  const float *weight = ResolveContext::find(source.inputs, "weight");
  if ((source.nodedef == conductor_bsdf_id || source.nodedef == generalized_schlick_bsdf_id) &&
      weight != nullptr && *weight != 1.0f)
  {
    return "Closure";
  }
  if (source.nodedef == generalized_schlick_bsdf_id) {
    return "BSDF";
  }
  if (source.nodedef == burley_diffuse_bsdf_id || source.nodedef == oren_nayar_diffuse_bsdf_id ||
      source.nodedef == translucent_bsdf_id || source.nodedef == sheen_bsdf_id ||
      source.nodedef == conductor_bsdf_id || source.nodedef == dielectric_bsdf_id ||
      source.nodedef == chiang_hair_bsdf_id || source.nodedef == lama_diffuse_id ||
      source.nodedef == lama_translucent_id || source.nodedef == lama_sheen_id ||
      is_lama_microfacet_surface_bsdf(source.nodedef))
  {
    return "BSDF";
  }
  if (source.nodedef == subsurface_bsdf_id || source.nodedef == lama_sss_id) {
    return "BSSRDF";
  }
  if (source.nodedef == uniform_edf_id || source.nodedef == lama_emission_id) {
    return "Emission";
  }
  if (source.nodedef == generalized_schlick_edf_id && !generalized_schlick_edf_is_scalar(source)) {
    return "Emission";
  }
  if (source.nodedef == generic_surface_id || source.nodedef == mix_surfaceshader_id ||
      source.nodedef == lama_surface_id || source.nodedef == surface_material_id)
  {
    return "Closure";
  }
  if (source.nodedef == open_pbr_surface_id) {
    /* The OpenPBR PrincipledBsdf as a unit-opacity operand (measured when the
     * unit-opacity surface operand support landed). */
    return "BSDF";
  }
  if (source.nodedef == mix_bsdf_id || source.nodedef == mix_edf_id ||
      source.nodedef == lama_mix_bsdf_id || source.nodedef == lama_mix_edf_id)
  {
    return "Closure";
  }
  if (source.nodedef == add_bsdf_id || source.nodedef == add_edf_id ||
      source.nodedef == lama_add_bsdf_id || source.nodedef == lama_add_edf_id)
  {
    return "Closure";
  }
  if (source.nodedef == multiply_bsdff_id || source.nodedef == multiply_bsdfc_id ||
      source.nodedef == multiply_edff_id || source.nodedef == multiply_edfc_id ||
      source.nodedef == generalized_schlick_edf_id)
  {
    return "Closure";
  }
  return nullptr;
}

bool surface_shader_node_has_surface_shader_consumer(const Graph &source, const string &node_name)
{
  for (const Node &node : source.nodes) {
    for (const auto &link : node.links) {
      if (link.second.source_node == node_name && link.second.type == Type::SurfaceShader) {
        return true;
      }
    }
  }
  return false;
}

/* Conty-Kulla roughness r -> Cycles microfiber roughness r', chosen so the two
 * closures reflect the same energy: equal cosine-weighted hemispherical albedo
 * E_avg = 2 * int E(mu) mu dmu, E being MaterialX genglsl
 * mx_imageworks_sheen_brdf * NdotL integrated over the hemisphere and Cycles'
 * own microfiber albedo (scene/shader.tables table_sheen_ltc, as read by
 * bsdf_sheen_setup()). The energy-matched r' is fitted over r in
 * [0.005, 1] (0.005 = the mx_imageworks_sheen_NDF roughness floor) by
 *   r' = clamp(0.7019 + 0.0859 * ln(max(r, 0.005)), 0, 1)
 * (max |r' - matched r'| 0.022; microfiber/Conty-Kulla E_avg 0.81..1.08 over
 * the range, versus 0.0002..1.85 for r' = r). This matches energy, not lobe
 * shape: at low r Conty-Kulla concentrates far more at grazing angles than
 * any microfiber lobe can, so the result is an APPROXIMATION, not exact
 * parity. Cycles "ashikhmin" velvet is not used: energy-matched it fits the
 * albedo curve better only below r ~ 0.15 and worse above, it is not
 * energy-bounded and it samples the hemisphere uniformly. The fit was derived
 * by numerically integrating both albedos (the genglsl
 * mx_imageworks_sheen_brdf and Cycles' table_sheen_ltc microfiber table) over
 * the hemisphere per roughness sample and matching E_avg. */
constexpr float sheen_conty_kulla_roughness_floor = 0.005f;
constexpr float sheen_conty_kulla_microfiber_offset = 0.7019f;
constexpr float sheen_conty_kulla_microfiber_log_scale = 0.0859f;

float sheen_conty_kulla_microfiber_roughness(const float roughness)
{
  return std::clamp(sheen_conty_kulla_microfiber_offset +
                        sheen_conty_kulla_microfiber_log_scale *
                            std::log(std::max(roughness, sheen_conty_kulla_roughness_floor)),
                    0.0f,
                    1.0f);
}

/* Graph form of sheen_conty_kulla_microfiber_roughness() for a linked
 * ND_sheen_bsdf roughness: max(r, floor) -> ln -> multiply_add (clamped). */
void connect_sheen_conty_kulla_roughness(ShaderGraph *graph,
                                         const string &name,
                                         ShaderOutput *roughness,
                                         ShaderInput *target)
{
  MathNode *floor = graph->create_node<MathNode>();
  floor->name = name + ".conty_kulla_roughness_floor";
  floor->set_math_type(NODE_MATH_MAXIMUM);
  floor->set_value2(sheen_conty_kulla_roughness_floor);
  MathNode *log = graph->create_node<MathNode>();
  log->name = name + ".conty_kulla_roughness_ln";
  log->set_math_type(NODE_MATH_LOGARITHM);
  log->set_value2(M_E);
  MathNode *map = graph->create_node<MathNode>();
  map->name = name + ".conty_kulla_microfiber_roughness";
  map->set_math_type(NODE_MATH_MULTIPLY_ADD);
  map->set_value2(sheen_conty_kulla_microfiber_log_scale);
  map->set_value3(sheen_conty_kulla_microfiber_offset);
  map->set_use_clamp(true);
  graph->connect(roughness, floor->input("Value1"));
  graph->connect(floor->output("Value"), log->input("Value1"));
  graph->connect(log->output("Value"), map->input("Value1"));
  graph->connect(map->output("Value"), target);
}

}  // namespace

/* Shared lowering services for graph.cpp's generic sections and the
 * per-family files (declared in nodedef_registry.h). */

bool core_is_bsdf_combinator(const string &nodedef)
{
  return is_bsdf_combinator(nodedef);
}

const char *core_generic_surface_closure_output_name(const Node &source)
{
  return generic_surface_closure_output_name(source);
}

float core_sheen_conty_kulla_microfiber_roughness(const float roughness)
{
  return sheen_conty_kulla_microfiber_roughness(roughness);
}

bool core_multiply_bsdfc_is_per_channel(const Node &node)
{
  return multiply_bsdfc_is_per_channel(node);
}

bool core_generalized_schlick_edf_is_scalar(const Node &node)
{
  return generalized_schlick_edf_is_scalar(node);
}

void core_connect_sheen_conty_kulla_roughness(ShaderGraph *graph,
                                              const string &name,
                                              ShaderOutput *roughness,
                                              ShaderInput *target)
{
  connect_sheen_conty_kulla_roughness(graph, name, roughness, target);
}

bool ValidateContext::surface_shader_consumer(const string &node_name) const
{
  return source_graph != nullptr &&
         surface_shader_node_has_surface_shader_consumer(*source_graph, node_name);
}

bool LowerContext::surface_shader_consumer(const string &node_name) const
{
  return source_graph != nullptr &&
         surface_shader_node_has_surface_shader_consumer(*source_graph, node_name);
}

/* Per-channel ND_multiply_bsdfC (see multiply_bsdfc_is_per_channel()):
 * Closure2 of the MixClosure (fac 1) becomes
 *   clone_r + clone_g + clone_b,  clone_c = leaf with Color masked to
 *   channel c and ClosureWeight = tint_c.
 * Runs after lower_nodes()'s connection pass (graph.cpp calls it there);
 * a false return has routed its reason through ctx.fail() and the caller
 * rolls the destination graph back. */
bool core_lower_multiply_bsdfc_per_channel(const Graph &source, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  for (const Node &node : source.nodes) {
    if (!multiply_bsdfc_is_per_channel(node)) {
      continue;
    }
    ShaderNode *mix = ctx.require_lowered(node.name, node);
    const Link *in1 = ctx.require(node.links, "in1", node, "input");
    if (mix == nullptr || in1 == nullptr) {
      return false;
    }
    ShaderOutput *leaf_output = ctx.resolve_output(*in1);
    MaterialXDiffuseBsdfNode *leaf = leaf_output ? dynamic_cast<MaterialXDiffuseBsdfNode *>(
                                                       leaf_output->parent) :
                                                   nullptr;
    if (leaf == nullptr || leaf->input("ClosureWeight")->link != nullptr ||
        leaf->get_closure_weight() != 1.0f)
    {
      return ctx.fail("MaterialX node '" + node.name +
                      "' (ND_multiply_bsdfC) per-channel tint requires an unweighted diffuse "
                      "leaf");
    }
    ShaderOutput *tint_channels[3] = {nullptr, nullptr, nullptr};
    float3 tint_literal = make_float3(1.0f, 1.0f, 1.0f);
    if (const auto tint = node.links.find("in2"); tint != node.links.end()) {
      SeparateColorNode *separate = graph->create_node<SeparateColorNode>();
      separate->name = node.name + ".tint_channels";
      separate->set_color_type(NODE_COMBSEP_COLOR_RGB);
      graph->connect(ctx.resolve_output(tint->second), separate->input("Color"));
      tint_channels[0] = separate->output("Red");
      tint_channels[1] = separate->output("Green");
      tint_channels[2] = separate->output("Blue");
    }
    else {
      const float3 *tint_value = ctx.require(node.color3_inputs, "in2", node, "input");
      if (tint_value == nullptr) {
        return false;
      }
      tint_literal = *tint_value;
    }
    ShaderOutput *leaf_color = leaf->input("Color")->link;
    SeparateColorNode *color_channels = nullptr;
    if (leaf_color != nullptr) {
      color_channels = graph->create_node<SeparateColorNode>();
      color_channels->name = node.name + ".color_channels";
      color_channels->set_color_type(NODE_COMBSEP_COLOR_RGB);
      graph->connect(leaf_color, color_channels->input("Color"));
    }
    static const char *channel_names[3] = {"Red", "Green", "Blue"};
    ShaderOutput *sum = nullptr;
    for (int c = 0; c < 3; c++) {
      MaterialXDiffuseBsdfNode *clone = static_cast<MaterialXDiffuseBsdfNode *>(
          leaf->clone(graph));
      clone->name = node.name + ".channel" + std::to_string(c);
      for (ShaderInput *input : leaf->inputs) {
        if (input->link != nullptr && input->name() != "Color") {
          graph->connect(input->link, clone->input(input->name()));
        }
      }
      if (color_channels != nullptr) {
        CombineColorNode *masked = graph->create_node<CombineColorNode>();
        masked->name = node.name + ".channel" + std::to_string(c) + ".color";
        masked->set_color_type(NODE_COMBSEP_COLOR_RGB);
        masked->set_r(0.0f);
        masked->set_g(0.0f);
        masked->set_b(0.0f);
        graph->connect(color_channels->output(channel_names[c]), masked->input(channel_names[c]));
        graph->connect(masked->output("Color"), clone->input("Color"));
      }
      else {
        const float3 color = leaf->get_color();
        clone->set_color(make_float3(
            c == 0 ? color.x : 0.0f, c == 1 ? color.y : 0.0f, c == 2 ? color.z : 0.0f));
      }
      if (tint_channels[c] != nullptr) {
        graph->connect(tint_channels[c], clone->input("ClosureWeight"));
      }
      else {
        clone->set_closure_weight(c == 0 ? tint_literal.x :
                                  c == 1 ? tint_literal.y :
                                           tint_literal.z);
      }
      if (sum == nullptr) {
        sum = clone->output("BSDF");
      }
      else {
        AddClosureNode *add = graph->create_node<AddClosureNode>();
        add->name = node.name + ".sum" + std::to_string(c);
        graph->connect(sum, add->input("Closure1"));
        graph->connect(clone->output("BSDF"), add->input("Closure2"));
        sum = add->output("Closure");
      }
    }
    graph->disconnect(mix->input("Closure2"));
    graph->connect(sum, mix->input("Closure2"));
  }
  return true;
}

}  // namespace materialx

CCL_NAMESPACE_END
