/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/graph.h"
#include "materialx/nodedef_registry.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>

#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "scene/shader_nodes_materialx.h"
#include "util/transform.h"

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


/** The matrix family (the P10.1 ruling: matrix lowering is step-15 core, not
 * a family file — the validate/create branches, the fold/runtime surface and
 * the runtime post-passes share one recursive surface that must live whole in
 * one TU). creatematrix_vector4_matrix44_id also stays in graph.cpp for the
 * shared Vector4 literal-payload admission list; lower_logic.cpp carries its
 * own copies of the constant/dot ids its registrations own. */
constexpr const char *dot_matrix33_id = "ND_dot_matrix33";
constexpr const char *dot_matrix44_id = "ND_dot_matrix44";
constexpr const char *constant_matrix33_id = "ND_constant_matrix33";
constexpr const char *constant_matrix44_id = "ND_constant_matrix44";
constexpr const char *determinant_matrix33_id = "ND_determinant_matrix33";
constexpr const char *determinant_matrix44_id = "ND_determinant_matrix44";
constexpr const char *add_matrix33_id = "ND_add_matrix33";
constexpr const char *add_matrix33fa_id = "ND_add_matrix33FA";
constexpr const char *add_matrix44_id = "ND_add_matrix44";
constexpr const char *add_matrix44fa_id = "ND_add_matrix44FA";
constexpr const char *subtract_matrix33_id = "ND_subtract_matrix33";
constexpr const char *subtract_matrix33fa_id = "ND_subtract_matrix33FA";
constexpr const char *subtract_matrix44_id = "ND_subtract_matrix44";
constexpr const char *subtract_matrix44fa_id = "ND_subtract_matrix44FA";
constexpr const char *multiply_matrix33_id = "ND_multiply_matrix33";
constexpr const char *multiply_matrix44_id = "ND_multiply_matrix44";
constexpr const char *divide_matrix33_id = "ND_divide_matrix33";
constexpr const char *divide_matrix44_id = "ND_divide_matrix44";
constexpr const char *transpose_matrix33_id = "ND_transpose_matrix33";
constexpr const char *transpose_matrix44_id = "ND_transpose_matrix44";
constexpr const char *invertmatrix_matrix33_id = "ND_invertmatrix_matrix33";
constexpr const char *invertmatrix_matrix44_id = "ND_invertmatrix_matrix44";
constexpr const char *creatematrix_vector3_matrix33_id = "ND_creatematrix_vector3_matrix33";
constexpr const char *creatematrix_vector3_matrix44_id = "ND_creatematrix_vector3_matrix44";
constexpr const char *creatematrix_vector4_matrix44_id = "ND_creatematrix_vector4_matrix44";
constexpr const char *transformmatrix_vector2m3_id = "ND_transformmatrix_vector2M3";
constexpr const char *transformmatrix_vector3_id = "ND_transformmatrix_vector3";
constexpr const char *transformmatrix_vector3m4_id = "ND_transformmatrix_vector3M4";
constexpr const char *transformmatrix_vector4_id = "ND_transformmatrix_vector4";

/* Transposed for the same reason as the matrix44 encoder below: MaterialX is
 * v*M, Cycles' Transform is M*v. For a matrix33 used as a 2D transform this
 * also puts the translation (6, 7) where a transform expects it. */
Transform transform_from_matrix33(const std::array<float, 9> &value)
{
  Transform transform;
  transform.x = make_float4(value[0], value[3], value[6], 0.0f);
  transform.y = make_float4(value[1], value[4], value[7], 0.0f);
  transform.z = make_float4(value[2], value[5], value[8], 0.0f);
  return transform;
}

/* Cycles' Transform is three rows of a row-major M*v matrix; MaterialX's is
 * v*M, which is the transpose. Carrying the rows across verbatim therefore
 * encoded the wrong matrix, AND dropped elements 12..14 -- which under the
 * correct reading are the TRANSLATION, not the projective row. Transposing
 * keeps the translation (it lands in each row's w) and discards M's last
 * column instead, which is exactly the part matrix44_is_affine() guarantees is
 * (0, 0, 0, 1). That is what makes the 3-row truncation lossless rather than
 * merely convenient. */
/* Part of the matrix fold/runtime surface; lower_logic.cpp carries its own
 * copy for the constant/dot matrix lowerings. */
Transform transform_from_matrix44(const std::array<float, 16> &value)
{
  Transform transform;
  transform.x = make_float4(value[0], value[4], value[8], value[12]);
  transform.y = make_float4(value[1], value[5], value[9], value[13]);
  transform.z = make_float4(value[2], value[6], value[10], value[14]);
  return transform;
}

bool is_determinant_matrix(const string &nodedef)
{
  return nodedef == determinant_matrix33_id || nodedef == determinant_matrix44_id;
}

float determinant_matrix33_value(const std::array<float, 9> &m)
{
  return m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) +
         m[2] * (m[3] * m[7] - m[4] * m[6]);
}

float determinant_matrix44_value(const std::array<float, 16> &m)
{
  const auto minor3 = [&](const int skip_col) {
    std::array<float, 9> minor{};
    int dst = 0;
    for (int row = 1; row < 4; row++) {
      for (int col = 0; col < 4; col++) {
        if (col == skip_col) {
          continue;
        }
        minor[size_t(dst++)] = m[size_t(row * 4 + col)];
      }
    }
    return determinant_matrix33_value(minor);
  };
  return m[0] * minor3(0) - m[1] * minor3(1) + m[2] * minor3(2) - m[3] * minor3(3);
}

/* MaterialX transforms a ROW vector by a ROW-MAJOR matrix (v*M), so the
 * translation lives in the last ROW (12..14) and the projective part -- the
 * component that must vanish for the transform to be affine -- is the last
 * COLUMN (3, 7, 11, 15). These tested 12..15, the translation, which is the
 * transposed reading: it rejected every matrix that HAS a translation and
 * accepted projective ones. The fixture matrix
 * [2,0,0,0 / 0,3,0,0 / 0,0,4,0 / 5,6,7,1] is a plain scale-plus-translate and
 * was being refused as non-affine. Same root cause as the transformmatrix
 * helpers (same measured transposed-read defect). */
/* Part of the matrix fold/runtime surface; lower_logic.cpp carries its own
 * copy for the constant/dot matrix validations. */
bool matrix44_is_affine(const std::array<float, 16> &m)
{
  return m[3] == 0.0f && m[7] == 0.0f && m[11] == 0.0f && m[15] == 1.0f;
}

bool matrix44_is_affine_delta(const std::array<float, 16> &m)
{
  return m[3] == 0.0f && m[7] == 0.0f && m[11] == 0.0f && m[15] == 0.0f;
}

bool finite_matrix33_value(const std::array<float, 9> &m)
{
  return std::all_of(
      m.begin(), m.end(), [](const float component) { return std::isfinite(component); });
}

/* Finiteness WITHOUT the affine restriction, for callers that constant-fold the
 * matrix into a vector and never build a Transform carrier. */
bool finite_matrix44_components(const std::array<float, 16> &m)
{
  return std::all_of(
      m.begin(), m.end(), [](const float component) { return std::isfinite(component); });
}

bool finite_matrix44_value(const std::array<float, 16> &m)
{
  return std::all_of(
             m.begin(), m.end(), [](const float component) { return std::isfinite(component); }) &&
         matrix44_is_affine(m);
}

bool finite_matrix44_arithmetic_operand(const string &nodedef,
                                        const char *input_name,
                                        const std::array<float, 16> &m)
{
  if (!std::all_of(
          m.begin(), m.end(), [](const float component) { return std::isfinite(component); }))
  {
    return false;
  }
  if ((nodedef == add_matrix44_id || nodedef == subtract_matrix44_id) &&
      string(input_name) == "in2")
  {
    return matrix44_is_affine_delta(m);
  }
  return matrix44_is_affine(m);
}

bool is_matrix33_literal_arithmetic(const string &nodedef)
{
  return nodedef == add_matrix33_id || nodedef == add_matrix33fa_id ||
         nodedef == subtract_matrix33_id || nodedef == subtract_matrix33fa_id ||
         nodedef == multiply_matrix33_id || nodedef == divide_matrix33_id ||
         nodedef == transpose_matrix33_id || nodedef == invertmatrix_matrix33_id;
}

bool is_matrix44_literal_arithmetic(const string &nodedef)
{
  return nodedef == add_matrix44_id || nodedef == add_matrix44fa_id ||
         nodedef == subtract_matrix44_id || nodedef == subtract_matrix44fa_id ||
         nodedef == multiply_matrix44_id || nodedef == divide_matrix44_id ||
         nodedef == transpose_matrix44_id || nodedef == invertmatrix_matrix44_id;
}

bool is_matrix_literal_arithmetic(const string &nodedef)
{
  return is_matrix33_literal_arithmetic(nodedef) || is_matrix44_literal_arithmetic(nodedef);
}

bool is_creatematrix_matrix33(const string &nodedef)
{
  return nodedef == creatematrix_vector3_matrix33_id;
}

bool is_creatematrix_matrix44(const string &nodedef)
{
  return nodedef == creatematrix_vector3_matrix44_id ||
         nodedef == creatematrix_vector4_matrix44_id;
}

bool is_transformmatrix_vector2(const string &nodedef)
{
  return nodedef == transformmatrix_vector2m3_id;
}

bool is_transformmatrix_vector3(const string &nodedef)
{
  return nodedef == transformmatrix_vector3_id || nodedef == transformmatrix_vector3m4_id;
}

bool is_transformmatrix_vector4(const string &nodedef)
{
  return nodedef == transformmatrix_vector4_id;
}

bool matrix_arithmetic_uses_scalar_second(const string &nodedef)
{
  return nodedef == add_matrix33fa_id || nodedef == add_matrix44fa_id ||
         nodedef == subtract_matrix33fa_id || nodedef == subtract_matrix44fa_id;
}

bool matrix_arithmetic_is_unary(const string &nodedef)
{
  return nodedef == transpose_matrix33_id || nodedef == transpose_matrix44_id ||
         nodedef == invertmatrix_matrix33_id || nodedef == invertmatrix_matrix44_id;
}

bool matrix33_node_value(const Node &node,
                         const unordered_map<string, const Node *> &nodes_by_name,
                         std::array<float, 9> *value);

bool matrix44_node_value(const Node &node,
                         const unordered_map<string, const Node *> &nodes_by_name,
                         std::array<float, 16> *value);

bool linked_matrix33_value(const Node &node,
                           const unordered_map<string, const Node *> &nodes_by_name,
                           const char *input_name,
                           std::array<float, 9> *value)
{
  const auto literal = node.matrix33_inputs.find(input_name);
  if (literal != node.matrix33_inputs.end()) {
    *value = literal->second;
    return true;
  }
  const auto link = node.links.find(input_name);
  if (link == node.links.end() || link->second.type != Type::Matrix33) {
    return false;
  }
  const auto source = nodes_by_name.find(link->second.source_node);
  if (source == nodes_by_name.end()) {
    return false;
  }
  const auto output = source->second->outputs.find(link->second.source_output);
  return output != source->second->outputs.end() && output->second == Type::Matrix33 &&
         matrix33_node_value(*source->second, nodes_by_name, value);
}

bool linked_matrix44_value(const Node &node,
                           const unordered_map<string, const Node *> &nodes_by_name,
                           const char *input_name,
                           std::array<float, 16> *value)
{
  const auto literal = node.matrix44_inputs.find(input_name);
  if (literal != node.matrix44_inputs.end()) {
    *value = literal->second;
    return true;
  }
  const auto link = node.links.find(input_name);
  if (link == node.links.end() || link->second.type != Type::Matrix44) {
    return false;
  }
  const auto source = nodes_by_name.find(link->second.source_node);
  if (source == nodes_by_name.end()) {
    return false;
  }
  const auto output = source->second->outputs.find(link->second.source_output);
  return output != source->second->outputs.end() && output->second == Type::Matrix44 &&
         matrix44_node_value(*source->second, nodes_by_name, value);
}

std::array<float, 9> matrix33_literal_arithmetic_value(const Node &node)
{
  const std::array<float, 9> *in1_value = ResolveContext::find(node.matrix33_inputs, "in1");
  const std::array<float, 9> in1 = in1_value ? *in1_value : std::array<float, 9>{};
  std::array<float, 9> result{};
  if (node.nodedef == transpose_matrix33_id) {
    for (int row = 0; row < 3; row++) {
      for (int col = 0; col < 3; col++) {
        result[size_t(row * 3 + col)] = in1[size_t(col * 3 + row)];
      }
    }
    return result;
  }
  if (node.nodedef == invertmatrix_matrix33_id || node.nodedef == divide_matrix33_id) {
    const std::array<float, 9> *in2_divisor = ResolveContext::find(node.matrix33_inputs, "in2");
    const std::array<float, 9> divisor = node.nodedef == invertmatrix_matrix33_id ?
                                             in1 :
                                             (in2_divisor ? *in2_divisor :
                                                            std::array<float, 9>{});
    const float det = determinant_matrix33_value(divisor);
    result = {(divisor[4] * divisor[8] - divisor[5] * divisor[7]) / det,
              (divisor[2] * divisor[7] - divisor[1] * divisor[8]) / det,
              (divisor[1] * divisor[5] - divisor[2] * divisor[4]) / det,
              (divisor[5] * divisor[6] - divisor[3] * divisor[8]) / det,
              (divisor[0] * divisor[8] - divisor[2] * divisor[6]) / det,
              (divisor[2] * divisor[3] - divisor[0] * divisor[5]) / det,
              (divisor[3] * divisor[7] - divisor[4] * divisor[6]) / det,
              (divisor[1] * divisor[6] - divisor[0] * divisor[7]) / det,
              (divisor[0] * divisor[4] - divisor[1] * divisor[3]) / det};
    if (node.nodedef == divide_matrix33_id) {
      const std::array<float, 9> inverse = result;
      for (int row = 0; row < 3; row++) {
        for (int col = 0; col < 3; col++) {
          float sum = 0.0f;
          for (int k = 0; k < 3; k++) {
            sum += in1[size_t(row * 3 + k)] * inverse[size_t(k * 3 + col)];
          }
          result[size_t(row * 3 + col)] = sum;
        }
      }
    }
    return result;
  }
  if (node.nodedef == multiply_matrix33_id) {
    const std::array<float, 9> *in2_value = ResolveContext::find(node.matrix33_inputs, "in2");
    const std::array<float, 9> in2 = in2_value ? *in2_value : std::array<float, 9>{};
    for (int row = 0; row < 3; row++) {
      for (int col = 0; col < 3; col++) {
        float sum = 0.0f;
        for (int k = 0; k < 3; k++) {
          sum += in1[size_t(row * 3 + k)] * in2[size_t(k * 3 + col)];
        }
        result[size_t(row * 3 + col)] = sum;
      }
    }
    return result;
  }
  const bool scalar_second = matrix_arithmetic_uses_scalar_second(node.nodedef);
  const float *scalar_in2 = ResolveContext::find(node.inputs, "in2");
  const float scalar = scalar_second && scalar_in2 ? *scalar_in2 : 0.0f;
  const std::array<float, 9> *in2_literal = ResolveContext::find(node.matrix33_inputs, "in2");
  const std::array<float, 9> in2 =
      scalar_second ?
          std::array<float, 9>{
              scalar, scalar, scalar, scalar, scalar, scalar, scalar, scalar, scalar} :
          (in2_literal ? *in2_literal : std::array<float, 9>{});
  for (int i = 0; i < 9; i++) {
    result[size_t(i)] = (node.nodedef == subtract_matrix33_id ||
                         node.nodedef == subtract_matrix33fa_id) ?
                            in1[size_t(i)] - in2[size_t(i)] :
                            in1[size_t(i)] + in2[size_t(i)];
  }
  return result;
}

bool matrix33_arithmetic_value(const Node &node,
                               const unordered_map<string, const Node *> &nodes_by_name,
                               std::array<float, 9> *value)
{
  std::array<float, 9> in1{};
  if (!linked_matrix33_value(node, nodes_by_name, "in1", &in1)) {
    return false;
  }
  Node resolved = node;
  resolved.links.erase("in1");
  resolved.matrix33_inputs["in1"] = in1;
  if (!matrix_arithmetic_is_unary(node.nodedef) &&
      !matrix_arithmetic_uses_scalar_second(node.nodedef))
  {
    std::array<float, 9> in2{};
    if (!linked_matrix33_value(node, nodes_by_name, "in2", &in2)) {
      return false;
    }
    resolved.links.erase("in2");
    resolved.matrix33_inputs["in2"] = in2;
  }
  *value = matrix33_literal_arithmetic_value(resolved);
  return true;
}

/* General (projective) 4x4 inverse of a row-major matrix by 2x2 sub-determinant
 * expansion, templated over the scalar so it builds the runtime Cycles
 * math-node expression for a varying matrix (static projective inverses are
 * folded by the reader's full16 path). inverse(transpose(M)) ==
 * transpose(inverse(M)), so the row-major layout is preserved. Returns the 16
 * adjugate terms divided by the determinant through `div`. */
template<typename T, typename Mul, typename Add, typename Sub, typename Div>
std::array<T, 16> general_inverse44(
    const std::array<T, 16> &a, const Mul &mul, const Add &add, const Sub &sub, const Div &div)
{
  const auto det2 = [&](int i, int j, int k, int l) {
    return sub(mul(a[size_t(i)], a[size_t(j)]), mul(a[size_t(k)], a[size_t(l)]));
  };
  const T s0 = det2(0, 5, 4, 1), s1 = det2(0, 6, 4, 2), s2 = det2(0, 7, 4, 3);
  const T s3 = det2(1, 6, 5, 2), s4 = det2(1, 7, 5, 3), s5 = det2(2, 7, 6, 3);
  const T c5 = det2(10, 15, 14, 11), c4 = det2(9, 15, 13, 11), c3 = det2(9, 14, 13, 10);
  const T c2 = det2(8, 15, 12, 11), c1 = det2(8, 14, 12, 10), c0 = det2(8, 13, 12, 9);
  const T det = add(add(sub(mul(s0, c5), mul(s1, c4)), add(mul(s2, c3), mul(s3, c2))),
                    sub(mul(s5, c0), mul(s4, c1)));
  /* term(x, p, y, q, z, r) = x*p - y*q + z*r */
  const auto term = [&](const T &x, const T &p, const T &y, const T &q, const T &z, const T &r) {
    return add(sub(mul(x, p), mul(y, q)), mul(z, r));
  };
  const auto neg_term =
      [&](const T &x, const T &p, const T &y, const T &q, const T &z, const T &r) {
        /* -x*p + y*q - z*r */
        return sub(sub(mul(y, q), mul(x, p)), mul(z, r));
      };
  std::array<T, 16> adj = {term(a[5], c5, a[6], c4, a[7], c3),
                           neg_term(a[1], c5, a[2], c4, a[3], c3),
                           term(a[13], s5, a[14], s4, a[15], s3),
                           neg_term(a[9], s5, a[10], s4, a[11], s3),
                           neg_term(a[4], c5, a[6], c2, a[7], c1),
                           term(a[0], c5, a[2], c2, a[3], c1),
                           neg_term(a[12], s5, a[14], s2, a[15], s1),
                           term(a[8], s5, a[10], s2, a[11], s1),
                           term(a[4], c4, a[5], c2, a[7], c0),
                           neg_term(a[0], c4, a[1], c2, a[3], c0),
                           term(a[12], s4, a[13], s2, a[15], s0),
                           neg_term(a[8], s4, a[9], s2, a[11], s0),
                           neg_term(a[4], c3, a[5], c1, a[6], c0),
                           term(a[0], c3, a[1], c1, a[2], c0),
                           neg_term(a[12], s3, a[13], s1, a[14], s0),
                           term(a[8], s3, a[9], s1, a[10], s0)};
  for (T &value : adj) {
    value = div(value, det);
  }
  return adj;
}

std::array<float, 16> matrix44_literal_arithmetic_value(const Node &node)
{
  const std::array<float, 16> *in1_value = ResolveContext::find(node.matrix44_inputs, "in1");
  const std::array<float, 16> in1 = in1_value ? *in1_value : std::array<float, 16>{};
  std::array<float, 16> result{};
  if (node.nodedef == transpose_matrix44_id) {
    for (int row = 0; row < 4; row++) {
      for (int col = 0; col < 4; col++) {
        result[size_t(row * 4 + col)] = in1[size_t(col * 4 + row)];
      }
    }
    return result;
  }
  if (node.nodedef == invertmatrix_matrix44_id || node.nodedef == divide_matrix44_id) {
    const std::array<float, 16> *in2_divisor = ResolveContext::find(node.matrix44_inputs, "in2");
    const std::array<float, 16> divisor = node.nodedef == invertmatrix_matrix44_id ?
                                              in1 :
                                              (in2_divisor ? *in2_divisor :
                                                             std::array<float, 16>{});
    const Transform inverse = transform_inverse(transform_from_matrix44(divisor));
    result = {inverse.x.x,
              inverse.y.x,
              inverse.z.x,
              0.0f,
              inverse.x.y,
              inverse.y.y,
              inverse.z.y,
              0.0f,
              inverse.x.z,
              inverse.y.z,
              inverse.z.z,
              0.0f,
              inverse.x.w,
              inverse.y.w,
              inverse.z.w,
              1.0f};
    if (node.nodedef == divide_matrix44_id) {
      const std::array<float, 16> inverse_matrix = result;
      for (int row = 0; row < 4; row++) {
        for (int col = 0; col < 4; col++) {
          float sum = 0.0f;
          for (int k = 0; k < 4; k++) {
            sum += in1[size_t(row * 4 + k)] * inverse_matrix[size_t(k * 4 + col)];
          }
          result[size_t(row * 4 + col)] = sum;
        }
      }
    }
    return result;
  }
  if (node.nodedef == multiply_matrix44_id) {
    const std::array<float, 16> *in2_value = ResolveContext::find(node.matrix44_inputs, "in2");
    const std::array<float, 16> in2 = in2_value ? *in2_value : std::array<float, 16>{};
    for (int row = 0; row < 4; row++) {
      for (int col = 0; col < 4; col++) {
        float sum = 0.0f;
        for (int k = 0; k < 4; k++) {
          sum += in1[size_t(row * 4 + k)] * in2[size_t(k * 4 + col)];
        }
        result[size_t(row * 4 + col)] = sum;
      }
    }
    return result;
  }
  const bool scalar_second = matrix_arithmetic_uses_scalar_second(node.nodedef);
  const float *scalar_in2 = ResolveContext::find(node.inputs, "in2");
  const float scalar = scalar_second && scalar_in2 ? *scalar_in2 : 0.0f;
  const std::array<float, 16> *in2_literal = ResolveContext::find(node.matrix44_inputs, "in2");
  const std::array<float, 16> in2 = scalar_second ? std::array<float, 16>{scalar,
                                                                          scalar,
                                                                          scalar,
                                                                          scalar,
                                                                          scalar,
                                                                          scalar,
                                                                          scalar,
                                                                          scalar,
                                                                          scalar,
                                                                          scalar,
                                                                          scalar,
                                                                          scalar,
                                                                          scalar,
                                                                          scalar,
                                                                          scalar,
                                                                          scalar} :
                                                    (in2_literal ? *in2_literal :
                                                                   std::array<float, 16>{});
  for (int i = 0; i < 16; i++) {
    result[size_t(i)] = (node.nodedef == subtract_matrix44_id ||
                         node.nodedef == subtract_matrix44fa_id) ?
                            in1[size_t(i)] - in2[size_t(i)] :
                            in1[size_t(i)] + in2[size_t(i)];
  }
  return result;
}

bool matrix44_arithmetic_value(const Node &node,
                               const unordered_map<string, const Node *> &nodes_by_name,
                               std::array<float, 16> *value)
{
  std::array<float, 16> in1{};
  if (!linked_matrix44_value(node, nodes_by_name, "in1", &in1)) {
    return false;
  }
  Node resolved = node;
  resolved.links.erase("in1");
  resolved.matrix44_inputs["in1"] = in1;
  if (!matrix_arithmetic_is_unary(node.nodedef) &&
      !matrix_arithmetic_uses_scalar_second(node.nodedef))
  {
    std::array<float, 16> in2{};
    if (!linked_matrix44_value(node, nodes_by_name, "in2", &in2)) {
      return false;
    }
    resolved.links.erase("in2");
    resolved.matrix44_inputs["in2"] = in2;
  }
  *value = matrix44_literal_arithmetic_value(resolved);
  return true;
}

std::array<float, 9> creatematrix_matrix33_value(const Node &node)
{
  const float3 *in1_row = ResolveContext::find(node.vector3_inputs, "in1");
  const float3 in1 = in1_row ? *in1_row : make_float3(0.0f, 0.0f, 0.0f);
  const float3 *in2_row = ResolveContext::find(node.vector3_inputs, "in2");
  const float3 in2 = in2_row ? *in2_row : make_float3(0.0f, 0.0f, 0.0f);
  const float3 *in3_row = ResolveContext::find(node.vector3_inputs, "in3");
  const float3 in3 = in3_row ? *in3_row : make_float3(0.0f, 0.0f, 0.0f);
  return {in1.x, in1.y, in1.z, in2.x, in2.y, in2.z, in3.x, in3.y, in3.z};
}

std::array<float, 16> creatematrix_matrix44_value(const Node &node)
{
  if (node.nodedef == creatematrix_vector3_matrix44_id) {
    const float3 *in1_row = ResolveContext::find(node.vector3_inputs, "in1");
    const float3 in1 = in1_row ? *in1_row : make_float3(0.0f, 0.0f, 0.0f);
    const float3 *in2_row = ResolveContext::find(node.vector3_inputs, "in2");
    const float3 in2 = in2_row ? *in2_row : make_float3(0.0f, 0.0f, 0.0f);
    const float3 *in3_row = ResolveContext::find(node.vector3_inputs, "in3");
    const float3 in3 = in3_row ? *in3_row : make_float3(0.0f, 0.0f, 0.0f);
    const float3 *in4_row = ResolveContext::find(node.vector3_inputs, "in4");
    const float3 in4 = in4_row ? *in4_row : make_float3(0.0f, 0.0f, 0.0f);
    return {in1.x,
            in1.y,
            in1.z,
            0.0f,
            in2.x,
            in2.y,
            in2.z,
            0.0f,
            in3.x,
            in3.y,
            in3.z,
            0.0f,
            in4.x,
            in4.y,
            in4.z,
            1.0f};
  }
  const float4 *in1_row = ResolveContext::find(node.vector4_inputs, "in1");
  const float4 in1 = in1_row ? *in1_row : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const float4 *in2_row = ResolveContext::find(node.vector4_inputs, "in2");
  const float4 in2 = in2_row ? *in2_row : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const float4 *in3_row = ResolveContext::find(node.vector4_inputs, "in3");
  const float4 in3 = in3_row ? *in3_row : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const float4 *in4_row = ResolveContext::find(node.vector4_inputs, "in4");
  const float4 in4 = in4_row ? *in4_row : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  return {in1.x,
          in1.y,
          in1.z,
          in1.w,
          in2.x,
          in2.y,
          in2.z,
          in2.w,
          in3.x,
          in3.y,
          in3.z,
          in3.w,
          in4.x,
          in4.y,
          in4.z,
          in4.w};
}

bool matrix33_node_value(const Node &node,
                         const unordered_map<string, const Node *> &nodes_by_name,
                         std::array<float, 9> *value)
{
  if (node.nodedef == constant_matrix33_id) {
    const auto literal = node.matrix33_inputs.find("value");
    *value = literal == node.matrix33_inputs.end() ? std::array<float, 9>{} : literal->second;
    return true;
  }
  if (node.nodedef == dot_matrix33_id) {
    return linked_matrix33_value(node, nodes_by_name, "in", value);
  }
  if (is_matrix33_literal_arithmetic(node.nodedef)) {
    return matrix33_arithmetic_value(node, nodes_by_name, value);
  }
  if (is_creatematrix_matrix33(node.nodedef)) {
    /* A connected row makes it a runtime matrix with no static value. */
    if (!node.links.empty()) {
      return false;
    }
    *value = creatematrix_matrix33_value(node);
    return true;
  }
  if (core_is_switch(node.nodedef) && core_switch_output_type(node.nodedef) == Type::Matrix33) {
    const int *which_integer = ResolveContext::find(node.int_inputs, "which");
    const float *which_float = ResolveContext::find(node.inputs, "which");
    if (core_switch_uses_integer_selector(node.nodedef) ? which_integer == nullptr :
                                                          which_float == nullptr)
    {
      return false;
    }
    const int selected = core_switch_uses_integer_selector(node.nodedef) ?
                             core_selected_switch_input_index_from_integer(*which_integer) :
                             core_selected_switch_input_index_from_float(*which_float);
    if (selected == 0) {
      *value = {};
      return true;
    }
    return linked_matrix33_value(node, nodes_by_name, core_switch_input_name(selected).c_str(), value);
  }
  if (core_is_float_predicate_conditional(node.nodedef) &&
      core_float_predicate_conditional_output_type(node.nodedef) == Type::Matrix33)
  {
    const float *value1 = ResolveContext::find(node.inputs, "value1");
    const float *value2 = ResolveContext::find(node.inputs, "value2");
    if (value1 == nullptr || value2 == nullptr) {
      return false;
    }
    const char *selected = core_float_predicate_condition_value(
                               node.nodedef, *value1, *value2) != 0.0f ?
                               "in1" :
                               "in2";
    return linked_matrix33_value(node, nodes_by_name, selected, value);
  }
  if (core_is_integer_predicate_conditional(node.nodedef) &&
      core_integer_predicate_conditional_output_type(node.nodedef) == Type::Matrix33 &&
      node.int_inputs.contains("value1") && node.int_inputs.contains("value2"))
  {
    const int *value1 = ResolveContext::find(node.int_inputs, "value1");
    const int *value2 = ResolveContext::find(node.int_inputs, "value2");
    if (value1 == nullptr || value2 == nullptr) {
      return false;
    }
    const char *selected = core_integer_predicate_condition_value(
                               node.nodedef, *value1, *value2) != 0.0f ?
                               "in1" :
                               "in2";
    return linked_matrix33_value(node, nodes_by_name, selected, value);
  }
  if (core_is_boolean_predicate_conditional(node.nodedef) &&
      core_boolean_predicate_conditional_output_type(node.nodedef) == Type::Matrix33)
  {
    const int *value1 = ResolveContext::find(node.int_inputs, "value1");
    const int *value2 = ResolveContext::find(node.int_inputs, "value2");
    if (value1 == nullptr || value2 == nullptr) {
      return false;
    }
    const char *selected = *value1 == *value2 ? "in1" : "in2";
    return linked_matrix33_value(node, nodes_by_name, selected, value);
  }
  return false;
}

bool matrix44_node_value(const Node &node,
                         const unordered_map<string, const Node *> &nodes_by_name,
                         std::array<float, 16> *value)
{
  if (node.nodedef == constant_matrix44_id) {
    const auto literal = node.matrix44_inputs.find("value");
    *value = literal == node.matrix44_inputs.end() ?
                 std::array<float, 16>{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1} :
                 literal->second;
    return true;
  }
  if (node.nodedef == dot_matrix44_id) {
    return linked_matrix44_value(node, nodes_by_name, "in", value);
  }
  if (is_matrix44_literal_arithmetic(node.nodedef)) {
    return matrix44_arithmetic_value(node, nodes_by_name, value);
  }
  if (is_creatematrix_matrix44(node.nodedef)) {
    /* A creatematrix with a connected row is a runtime (varying) matrix: it
     * has no static value, and its literal rows are incomplete. */
    if (!node.links.empty()) {
      return false;
    }
    *value = creatematrix_matrix44_value(node);
    return true;
  }
  if (core_is_switch(node.nodedef) && core_switch_output_type(node.nodedef) == Type::Matrix44) {
    const int *which_integer = ResolveContext::find(node.int_inputs, "which");
    const float *which_float = ResolveContext::find(node.inputs, "which");
    if (core_switch_uses_integer_selector(node.nodedef) ? which_integer == nullptr :
                                                          which_float == nullptr)
    {
      return false;
    }
    const int selected = core_switch_uses_integer_selector(node.nodedef) ?
                             core_selected_switch_input_index_from_integer(*which_integer) :
                             core_selected_switch_input_index_from_float(*which_float);
    if (selected == 0) {
      *value = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1};
      return true;
    }
    return linked_matrix44_value(node, nodes_by_name, core_switch_input_name(selected).c_str(), value);
  }
  if (core_is_float_predicate_conditional(node.nodedef) &&
      core_float_predicate_conditional_output_type(node.nodedef) == Type::Matrix44)
  {
    const float *value1 = ResolveContext::find(node.inputs, "value1");
    const float *value2 = ResolveContext::find(node.inputs, "value2");
    if (value1 == nullptr || value2 == nullptr) {
      return false;
    }
    const char *selected = core_float_predicate_condition_value(
                               node.nodedef, *value1, *value2) != 0.0f ?
                               "in1" :
                               "in2";
    return linked_matrix44_value(node, nodes_by_name, selected, value);
  }
  if (core_is_integer_predicate_conditional(node.nodedef) &&
      core_integer_predicate_conditional_output_type(node.nodedef) == Type::Matrix44 &&
      node.int_inputs.contains("value1") && node.int_inputs.contains("value2"))
  {
    const int *value1 = ResolveContext::find(node.int_inputs, "value1");
    const int *value2 = ResolveContext::find(node.int_inputs, "value2");
    if (value1 == nullptr || value2 == nullptr) {
      return false;
    }
    const char *selected = core_integer_predicate_condition_value(
                               node.nodedef, *value1, *value2) != 0.0f ?
                               "in1" :
                               "in2";
    return linked_matrix44_value(node, nodes_by_name, selected, value);
  }
  if (core_is_boolean_predicate_conditional(node.nodedef) &&
      core_boolean_predicate_conditional_output_type(node.nodedef) == Type::Matrix44)
  {
    const int *value1 = ResolveContext::find(node.int_inputs, "value1");
    const int *value2 = ResolveContext::find(node.int_inputs, "value2");
    if (value1 == nullptr || value2 == nullptr) {
      return false;
    }
    const char *selected = *value1 == *value2 ? "in1" : "in2";
    return linked_matrix44_value(node, nodes_by_name, selected, value);
  }
  return false;
}

bool matrix33_input_value(const Node &node,
                          const char *input_name,
                          const unordered_map<string, const Node *> &nodes_by_name,
                          std::array<float, 9> *value)
{
  return linked_matrix33_value(node, nodes_by_name, input_name, value);
}

bool matrix44_input_value(const Node &node,
                          const char *input_name,
                          const unordered_map<string, const Node *> &nodes_by_name,
                          std::array<float, 16> *value)
{
  return linked_matrix44_value(node, nodes_by_name, input_name, value);
}

bool transformmatrix_matrix33_input_is_valid(
    const Node &node, const unordered_map<string, const Node *> &nodes_by_name)
{
  std::array<float, 9> value{};
  return matrix33_input_value(node, "mat", nodes_by_name, &value) && finite_matrix33_value(value);
}

bool transformmatrix_matrix44_input_is_valid(
    const Node &node, const unordered_map<string, const Node *> &nodes_by_name)
{
  std::array<float, 16> value{};
  return matrix44_input_value(node, "mat", nodes_by_name, &value) &&
         finite_matrix44_components(value);
}
/* MaterialX transforms a ROW vector by a ROW-MAJOR matrix: out[col] = sum over
 * row of v[row] * m[row * size + col]. These read m[row * size + col] with row
 * and col swapped, i.e. they computed M*v (column vector) -- the transpose.
 *
 * Proven against the fixtures rather than assumed. ND_transformmatrix_vector3
 * sample 1 has v = [-2, 0.5, 4] and matrix rows [2,0,0 / 0,3,0 / 5,7,1]:
 *   v*M = [16, 29.5, 4]     <- MaterialX ground truth, what the oracle expects
 *   M*v = [-4, 1.5, -2.5]   <- what we measured, all three components
 * ND_transformmatrix_vector2M3 reproduces it exactly. Sample 0 passed in every
 * variant only because its matrix is the identity, where both conventions agree
 * -- which is why this read as "matrix nodes are flaky" rather than
 * "transposed". */
float2 transformmatrix_vector2_value(const Node &node,
                                     const unordered_map<string, const Node *> &nodes_by_name)
{
  const float2 *in_value = ResolveContext::find(node.vector2_inputs, "in");
  const float2 value = in_value ? *in_value : make_float2(0.0f, 0.0f);
  std::array<float, 9> matrix{};
  matrix33_input_value(node, "mat", nodes_by_name, &matrix);
  return make_float2(matrix[0] * value.x + matrix[3] * value.y + matrix[6],
                     matrix[1] * value.x + matrix[4] * value.y + matrix[7]);
}

float3 transformmatrix_vector3_value(const Node &node,
                                     const unordered_map<string, const Node *> &nodes_by_name)
{
  const float3 *in_value = ResolveContext::find(node.vector3_inputs, "in");
  const float3 value = in_value ? *in_value : make_float3(0.0f, 0.0f, 0.0f);
  if (node.nodedef == transformmatrix_vector3_id) {
    std::array<float, 9> matrix{};
    matrix33_input_value(node, "mat", nodes_by_name, &matrix);
    return make_float3(matrix[0] * value.x + matrix[3] * value.y + matrix[6] * value.z,
                       matrix[1] * value.x + matrix[4] * value.y + matrix[7] * value.z,
                       matrix[2] * value.x + matrix[5] * value.y + matrix[8] * value.z);
  }
  /* vector3 through a matrix44 is the homogeneous point transform
   * [x, y, z, 1] * M, so the translation comes from the last ROW (12..14). */
  std::array<float, 16> matrix{};
  matrix44_input_value(node, "mat", nodes_by_name, &matrix);
  return make_float3(matrix[0] * value.x + matrix[4] * value.y + matrix[8] * value.z + matrix[12],
                     matrix[1] * value.x + matrix[5] * value.y + matrix[9] * value.z + matrix[13],
                     matrix[2] * value.x + matrix[6] * value.y + matrix[10] * value.z +
                         matrix[14]);
}

float4 transformmatrix_vector4_value(const Node &node,
                                     const unordered_map<string, const Node *> &nodes_by_name)
{
  const float4 *in_value = ResolveContext::find(node.vector4_inputs, "in");
  const float4 value = in_value ? *in_value : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  std::array<float, 16> matrix{};
  matrix44_input_value(node, "mat", nodes_by_name, &matrix);
  return make_float4(
      matrix[0] * value.x + matrix[4] * value.y + matrix[8] * value.z + matrix[12] * value.w,
      matrix[1] * value.x + matrix[5] * value.y + matrix[9] * value.z + matrix[13] * value.w,
      matrix[2] * value.x + matrix[6] * value.y + matrix[10] * value.z + matrix[14] * value.w,
      matrix[3] * value.x + matrix[7] * value.y + matrix[11] * value.z + matrix[15] * value.w);
}

/* Runtime (varying) Matrix44 values.
 *
 * Matrix44 values are otherwise folded to constants at lower() time and only
 * carried by a metadata TextureCoordinateNode. ND_transformmatrix_vector4 is
 * the one consumer that also has a runtime lowering: its result is built from
 * per-element Cycles math nodes, so it can consume a varying input vector and
 * a varying matrix produced by ND_creatematrix_vector4_matrix44 with connected
 * rows and ND_invertmatrix_matrix44 (general 4x4 inverse) over such a matrix.
 * ND_determinant_matrix44 and ND_transformmatrix_vector3M4 consume it
 * through the same pass. Every other Matrix44 consumer (for
 * example the in2 divisor of ND_divide_matrix44) still requires a static
 * value and rejects a runtime one through validate(). */
/* Matrix44 arithmetic whose runtime (varying-operand) form lowers element-wise
 * inside the ND_transformmatrix_vector4 runtime pass. Divide stays static
 * (needs the general inverse of in2; ND_invertmatrix_matrix44 covers that). */
bool matrix44_arithmetic_is_runtime_elementwise(const string &nodedef)
{
  return nodedef == add_matrix44_id || nodedef == subtract_matrix44_id ||
         nodedef == multiply_matrix44_id || nodedef == transpose_matrix44_id;
}

bool matrix44_link_has_static_value(const Node &node,
                                    const char *input_name,
                                    const unordered_map<string, const Node *> &nodes_by_name)
{
  std::array<float, 16> value{};
  return linked_matrix44_value(node, nodes_by_name, input_name, &value);
}

bool matrix44_runtime_source_valid(const Link &link,
                                   const unordered_map<string, const Node *> &nodes_by_name,
                                   const int depth = 0)
{
  if (depth > 64 || link.type != Type::Matrix44) {
    return false;
  }
  const auto source = nodes_by_name.find(link.source_node);
  if (source == nodes_by_name.end()) {
    return false;
  }
  const Node &node = *source->second;
  const auto output = node.outputs.find(link.source_output);
  if (output == node.outputs.end() || output->second != Type::Matrix44) {
    return false;
  }
  std::array<float, 16> value{};
  if (matrix44_node_value(node, nodes_by_name, &value)) {
    return finite_matrix44_components(value);
  }
  if (is_creatematrix_matrix44(node.nodedef)) {
    /* Its own validate() branch checks each row is a literal XOR a link. */
    return true;
  }
  if (node.nodedef == invertmatrix_matrix44_id) {
    const auto in1 = node.links.find("in1");
    return in1 != node.links.end() &&
           matrix44_runtime_source_valid(in1->second, nodes_by_name, depth + 1);
  }
  if (matrix44_arithmetic_is_runtime_elementwise(node.nodedef)) {
    /* add/subtract/multiply/transpose over runtime operands: each matrix
     * operand is a finite literal XOR a link to a static or runtime source;
     * the per-element expression is built in the transformmatrix_vector4
     * runtime pass (MaterialX row-major semantics, as
     * matrix44_literal_arithmetic_value()). */
    const bool unary = node.nodedef == transpose_matrix44_id;
    for (const char *name : {"in1", "in2"}) {
      if (unary && string(name) == "in2") {
        break;
      }
      const auto link = node.links.find(name);
      const auto literal = node.matrix44_inputs.find(name);
      if (link != node.links.end()) {
        if (literal != node.matrix44_inputs.end() ||
            !matrix44_runtime_source_valid(link->second, nodes_by_name, depth + 1))
        {
          return false;
        }
      }
      else if (literal == node.matrix44_inputs.end() ||
               !finite_matrix44_components(literal->second))
      {
        return false;
      }
    }
    return true;
  }
  return false;
}

bool transformmatrix_vector4_is_runtime(const Node &node,
                                        const unordered_map<string, const Node *> &nodes_by_name)
{
  return is_transformmatrix_vector4(node.nodedef) &&
         (node.links.contains("in") ||
          (node.links.contains("mat") &&
           !matrix44_link_has_static_value(node, "mat", nodes_by_name)));
}

/* ND_transformmatrix_vector3M4 with a connected 'in' or a runtime 'mat'
 * (for example a creatematrix of sixteen primvar cells): [x, y, z, 1] * M per element in the runtime
 * Matrix44 pass, the homogeneous point transform
 * transformmatrix_vector3_value() folds for a literal 'in' and a static
 * 'mat'. 'mat' may be a literal, a static link or a runtime Matrix44 source
 * (matrix44_runtime_source_valid()); a literal 'in' with a static 'mat'
 * keeps the static fold. */
bool transformmatrix_vector3m4_is_runtime(const Node &node,
                                          const unordered_map<string, const Node *> &nodes_by_name)
{
  return node.nodedef == transformmatrix_vector3m4_id &&
         (node.links.contains("in") ||
          (node.links.contains("mat") &&
           !matrix44_link_has_static_value(node, "mat", nodes_by_name)));
}

bool matrix44_node_is_runtime(const Node &node,
                              const unordered_map<string, const Node *> &nodes_by_name)
{
  if (is_creatematrix_matrix44(node.nodedef)) {
    return !node.links.empty();
  }
  if (node.nodedef == invertmatrix_matrix44_id) {
    return node.links.contains("in1") &&
           !matrix44_link_has_static_value(node, "in1", nodes_by_name);
  }
  if (matrix44_arithmetic_is_runtime_elementwise(node.nodedef)) {
    for (const char *name : {"in1", "in2"}) {
      if (node.links.contains(name) && !matrix44_link_has_static_value(node, name, nodes_by_name))
      {
        return true;
      }
    }
  }
  return false;
}

/* ND_determinant_matrix44 over a connected 'in' (static or runtime Matrix44
 * source): built per element in the runtime Matrix44 pass with the same
 * first-row cofactor expansion as determinant_matrix44_value(), so a static
 * source folds to a constant and a varying one (creatematrix rows from
 * primvars, an inverse or element-wise arithmetic of such) is evaluated per
 * shading point. A literal 'in' keeps the ValueNode fold in lower(). */
bool matrix44_consumer_is_runtime(const Node &node)
{
  return node.nodedef == determinant_matrix44_id && node.links.contains("in");
}

/* Runtime (varying) Matrix33 values, the Matrix33 counterpart of the runtime
 * Matrix44 route above. A ND_creatematrix_vector3_matrix33 with a connected
 * row has no static value; ND_invertmatrix_matrix33 / ND_transpose_matrix33
 * over such a matrix stay runtime, as does ND_divide_matrix33 with a runtime
 * operand. They lower to identity metadata carriers
 * and are consumed element-wise by the runtime pass of
 * ND_transformmatrix_vector3 (Matrix33 'mat'), ND_transformmatrix_vector2M3
 * and ND_determinant_matrix33, which also accept a connected 'in' vector. */
bool matrix33_link_has_static_value(const Node &node,
                                    const char *input_name,
                                    const unordered_map<string, const Node *> &nodes_by_name)
{
  std::array<float, 9> value{};
  return linked_matrix33_value(node, nodes_by_name, input_name, &value);
}

bool matrix33_runtime_source_valid(const Link &link,
                                   const unordered_map<string, const Node *> &nodes_by_name,
                                   const int depth = 0)
{
  if (depth > 64 || link.type != Type::Matrix33) {
    return false;
  }
  const auto source = nodes_by_name.find(link.source_node);
  if (source == nodes_by_name.end()) {
    return false;
  }
  const Node &node = *source->second;
  const auto output = node.outputs.find(link.source_output);
  if (output == node.outputs.end() || output->second != Type::Matrix33) {
    return false;
  }
  std::array<float, 9> value{};
  if (matrix33_node_value(node, nodes_by_name, &value)) {
    return finite_matrix33_value(value);
  }
  if (is_creatematrix_matrix33(node.nodedef)) {
    /* Its own validate() branch checks each row is a literal XOR a link. */
    return true;
  }
  if (node.nodedef == invertmatrix_matrix33_id || node.nodedef == transpose_matrix33_id) {
    const auto in1 = node.links.find("in1");
    return in1 != node.links.end() &&
           matrix33_runtime_source_valid(in1->second, nodes_by_name, depth + 1);
  }
  if (node.nodedef == divide_matrix33_id) {
    /* in1 * inverse(in2) with a runtime operand: each operand a finite
     * literal XOR a static/runtime Matrix33 link. A static divisor must be
     * nonsingular, as in the static fold; a runtime one is divided by its
     * determinant per shading point (MaterialX mx_inverse). */
    for (const char *name : {"in1", "in2"}) {
      const auto literal = node.matrix33_inputs.find(name);
      const auto operand = node.links.find(name);
      const bool has_literal = literal != node.matrix33_inputs.end();
      if (has_literal == (operand != node.links.end()) ||
          (has_literal ?
               !finite_matrix33_value(literal->second) :
               !matrix33_runtime_source_valid(operand->second, nodes_by_name, depth + 1)))
      {
        return false;
      }
    }
    std::array<float, 9> divisor{};
    return !linked_matrix33_value(node, nodes_by_name, "in2", &divisor) ||
           determinant_matrix33_value(divisor) != 0.0f;
  }
  return false;
}

bool matrix33_node_is_runtime(const Node &node,
                              const unordered_map<string, const Node *> &nodes_by_name)
{
  if (is_creatematrix_matrix33(node.nodedef)) {
    return !node.links.empty();
  }
  if (node.nodedef == invertmatrix_matrix33_id || node.nodedef == transpose_matrix33_id) {
    return node.links.contains("in1") &&
           !matrix33_link_has_static_value(node, "in1", nodes_by_name);
  }
  if (node.nodedef == divide_matrix33_id) {
    /* Runtime when either operand link has no static value. */
    for (const char *name : {"in1", "in2"}) {
      if (node.links.contains(name) && !matrix33_link_has_static_value(node, name, nodes_by_name))
      {
        return true;
      }
    }
  }
  return false;
}

/* Consumers built by the runtime Matrix33 pass: a transform with a connected
 * 'in' or a runtime 'mat', and a determinant of any connected matrix (static
 * links fold to a constant there). */
bool matrix33_consumer_is_runtime(const Node &node,
                                  const unordered_map<string, const Node *> &nodes_by_name)
{
  if (node.nodedef == transformmatrix_vector3_id || node.nodedef == transformmatrix_vector2m3_id) {
    return node.links.contains("in") ||
           (node.links.contains("mat") &&
            !matrix33_link_has_static_value(node, "mat", nodes_by_name));
  }
  if (node.nodedef == determinant_matrix33_id) {
    return node.links.contains("in");
  }
  return false;
}

/* The god validate() chain branch, relocated (validate_link/finite_value
 * resolve through the context shims; `continue` became `return true`). */
bool validate_matrix_literal_arithmetic(const Node &node, const ValidateContext &ctx)
{
  const unordered_map<string, const Node *> *const nodes_by_name = &ctx.nodes_by_name;
  const auto validate_link = [&ctx](const Link &link,
                                    const Type expected_type,
                                    const unordered_map<string, const Node *> &) {
    return ctx.valid_link(link, expected_type);
  };
  (void)validate_link;
  const auto finite_value = [&ctx](const auto &value) { return ctx.finite(value); };
  (void)finite_value;
  {
    if (is_matrix_literal_arithmetic(node.nodedef)) {
      const bool matrix44 = is_matrix44_literal_arithmetic(node.nodedef);
      const bool unary = matrix_arithmetic_is_unary(node.nodedef);
      const bool scalar_second = matrix_arithmetic_uses_scalar_second(node.nodedef);
      const auto output = node.outputs.find("out");
      if (const float *in2_scalar = ValidateContext::find(node.inputs, "in2");
          matrix44 && scalar_second && in2_scalar != nullptr && *in2_scalar != 0.0f)
      {
        return false;
      }
      const auto in1_link = node.links.find("in1");
      const bool has_in1_link = in1_link != node.links.end();
      /* A runtime (varying) input to ND_invertmatrix_matrix44 has no static
       * value; it lowers through ND_transformmatrix_vector4's per-element
       * general-inverse expression instead. Static projective inverses are
       * folded by the reader (full16) into the consumer's literal. */
      const bool runtime_in1 = node.nodedef == invertmatrix_matrix44_id && has_in1_link &&
                               !matrix44_link_has_static_value(node, "in1", *nodes_by_name) &&
                               matrix44_runtime_source_valid(in1_link->second, *nodes_by_name);
      /* add/subtract/multiply/transpose with a runtime operand: no static
       * result exists; it is consumed element-wise by ND_transformmatrix_vector4
       * (directly or through further runtime matrix nodes). Its operands are
       * checked by matrix44_runtime_source_valid() via the consumer, and the
       * literal/link shape below. */
      const bool runtime_elementwise = matrix44_arithmetic_is_runtime_elementwise(node.nodedef) &&
                                       matrix44_node_is_runtime(node, *nodes_by_name);
      /* ND_invertmatrix_matrix33 / ND_transpose_matrix33 over a runtime
       * Matrix33: built by the runtime Matrix33 pass in its consumers. */
      /* ND_divide_matrix33 with a runtime operand (either side): the whole
       * node is checked as a runtime Matrix33 source. */
      Link self33;
      self33.source_node = node.name;
      self33.source_output = "out";
      self33.type = Type::Matrix33;
      const bool runtime33 = matrix33_node_is_runtime(node, *nodes_by_name) &&
                             (node.nodedef == divide_matrix33_id ?
                                  matrix33_runtime_source_valid(self33, *nodes_by_name) :
                                  has_in1_link && matrix33_runtime_source_valid(in1_link->second,
                                                                                *nodes_by_name));
      const std::array<float, 16> *in1_44 = ValidateContext::find(node.matrix44_inputs, "in1");
      const std::array<float, 9> *in1_33 = ValidateContext::find(node.matrix33_inputs, "in1");
      const std::array<float, 16> *in2_44 = ValidateContext::find(node.matrix44_inputs, "in2");
      const std::array<float, 9> *in2_33 = ValidateContext::find(node.matrix33_inputs, "in2");
      const Link *in2_link = ValidateContext::find(node.links, "in2");
      const bool valid_in1 =
          matrix44 ?
              ((node.matrix44_inputs.contains("in1") != has_in1_link) &&
               (has_in1_link ?
                    validate_link(in1_link->second, Type::Matrix44, *nodes_by_name) :
                    in1_44 != nullptr && finite_matrix44_value(*in1_44))) :
              ((node.matrix33_inputs.contains("in1") != has_in1_link) &&
               (has_in1_link ?
                    validate_link(in1_link->second, Type::Matrix33, *nodes_by_name) :
                    in1_33 != nullptr && finite_matrix33_value(*in1_33)));
      const bool valid_matrix_in2 =
          unary || scalar_second ||
          (matrix44 ? ((node.matrix44_inputs.contains("in2") != node.links.contains("in2")) &&
                       (in2_link != nullptr ?
                            validate_link(*in2_link, Type::Matrix44, *nodes_by_name) :
                            in2_44 != nullptr && finite_matrix44_arithmetic_operand(
                                                     node.nodedef, "in2", *in2_44))) :
                      ((node.matrix33_inputs.contains("in2") != node.links.contains("in2")) &&
                       (in2_link != nullptr ?
                            validate_link(*in2_link, Type::Matrix33, *nodes_by_name) :
                            in2_33 != nullptr && finite_matrix33_value(*in2_33))));
      const float *scalar_in2 = ValidateContext::find(node.inputs, "in2");
      const bool valid_scalar = !scalar_second ||
                                (scalar_in2 != nullptr && std::isfinite(*scalar_in2));
      bool nonsingular = true;
      bool valid_result = false;
      if (runtime_in1 || runtime33) {
        /* Singularity of a varying matrix is a per-shading-point property;
         * the runtime expression divides by the determinant like MaterialX. */
        valid_result = valid_in1;
      }
      else if (runtime_elementwise) {
        /* Element-wise result: literal operands only need finite components
         * (no Transform carrier is built), linked ones a static or runtime
         * Matrix44 source. */
        Link self;
        self.source_node = node.name;
        self.source_output = "out";
        self.type = Type::Matrix44;
        valid_result = matrix44_runtime_source_valid(self, *nodes_by_name);
      }
      else if (valid_in1 && valid_matrix_in2 && valid_scalar) {
        if (node.nodedef == invertmatrix_matrix33_id || node.nodedef == divide_matrix33_id) {
          std::array<float, 9> divisor{};
          nonsingular = linked_matrix33_value(node,
                                              *nodes_by_name,
                                              node.nodedef == invertmatrix_matrix33_id ? "in1" :
                                                                                         "in2",
                                              &divisor) &&
                        determinant_matrix33_value(divisor) != 0.0f;
        }
        else if (node.nodedef == invertmatrix_matrix44_id || node.nodedef == divide_matrix44_id) {
          std::array<float, 16> divisor{};
          nonsingular = linked_matrix44_value(node,
                                              *nodes_by_name,
                                              node.nodedef == invertmatrix_matrix44_id ? "in1" :
                                                                                         "in2",
                                              &divisor) &&
                        determinant_matrix44_value(divisor) != 0.0f;
        }
        if (nonsingular) {
          if (matrix44) {
            std::array<float, 16> result{};
            valid_result = matrix44_arithmetic_value(node, *nodes_by_name, &result) &&
                           finite_matrix44_value(result);
          }
          else {
            std::array<float, 9> result{};
            valid_result = matrix33_arithmetic_value(node, *nodes_by_name, &result) &&
                           finite_matrix33_value(result);
          }
        }
      }
      if (output == node.outputs.end() ||
          output->second != (matrix44 ? Type::Matrix44 : Type::Matrix33) ||
          node.outputs.size() != 1 ||
          (!runtime_elementwise && (!valid_in1 || !valid_matrix_in2)) || !valid_scalar ||
          !nonsingular || !valid_result ||
          node.links.size() != size_t(has_in1_link) + size_t(!unary && !scalar_second &&
                                                             node.links.contains("in2")) ||
          node.inputs.size() != size_t(scalar_second) || !node.int_inputs.empty() ||
          !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
          !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
          !node.vector4_inputs.empty() ||
          node.matrix33_inputs.size() !=
              size_t(!matrix44) * (size_t(!has_in1_link) + size_t(!unary && !scalar_second &&
                                                                  !node.links.contains("in2"))) ||
          node.matrix44_inputs.size() !=
              size_t(matrix44) * (size_t(!has_in1_link) + size_t(!unary && !scalar_second &&
                                                                 !node.links.contains("in2"))) ||
          !node.string_inputs.empty() || !node.asset_inputs.empty())
      {
        return false;
      }
      return true;
    }
  }
  return false;
}

/* The god validate() chain branch, relocated (validate_link/finite_value
 * resolve through the context shims; `continue` became `return true`). */
bool validate_creatematrix(const Node &node, const ValidateContext &ctx)
{
  const unordered_map<string, const Node *> *const nodes_by_name = &ctx.nodes_by_name;
  const auto validate_link = [&ctx](const Link &link,
                                    const Type expected_type,
                                    const unordered_map<string, const Node *> &) {
    return ctx.valid_link(link, expected_type);
  };
  (void)validate_link;
  const auto finite_value = [&ctx](const auto &value) { return ctx.finite(value); };
  (void)finite_value;
  {
    if (is_creatematrix_matrix33(node.nodedef) || is_creatematrix_matrix44(node.nodedef)) {
      const bool matrix44 = is_creatematrix_matrix44(node.nodedef);
      const bool vector4_inputs = node.nodedef == creatematrix_vector4_matrix44_id;
      const auto output = node.outputs.find("out");
      const auto valid_vector3 = [&](const char *name) {
        const auto value = node.vector3_inputs.find(name);
        const auto link = node.links.find(name);
        if (link != node.links.end()) {
          /* ND_creatematrix_vector3_matrix44 rows may be connected vector3s; the
           * matrix is then a runtime value with the vector4 form's consumer boundary. */
          /* ND_creatematrix_vector3_matrix33 rows may be connected too; the
           * matrix is then a runtime Matrix33 (matrix33_runtime_source_valid()). */
          return value == node.vector3_inputs.end() &&
                 validate_link(link->second, Type::Vector3, *nodes_by_name);
        }
        return value != node.vector3_inputs.end() && finite_value(value->second);
      };
      /* A static projective (non-affine) Matrix44 has no Transform carrier. It is admitted only
       * when every consumer folds all sixteen cells at lower() time: the 'mat' input of
       * ND_transformmatrix_vector4 / ND_transformmatrix_vector3M4. */
      const auto only_full_matrix_consumers = [&]() {
        for (const Node &consumer : ctx.source_graph->nodes) {
          for (const auto &[input_name, link] : consumer.links) {
            if (link.source_node == node.name &&
                (input_name != "mat" || (consumer.nodedef != transformmatrix_vector4_id &&
                                         consumer.nodedef != transformmatrix_vector3m4_id)))
            {
              return false;
            }
          }
        }
        return true;
      };
      /* ND_creatematrix_vector4_matrix44 rows may each be a literal XOR a
       * connected vector4; with any connected row the matrix is a runtime
       * value only ND_transformmatrix_vector4 (directly or through
       * ND_invertmatrix_matrix44) can consume -- see
       * matrix44_runtime_source_valid(). */
      const auto valid_vector4 = [&](const char *name) {
        const auto value = node.vector4_inputs.find(name);
        const auto link = node.links.find(name);
        if (link != node.links.end()) {
          return value == node.vector4_inputs.end() &&
                 validate_link(link->second, Type::Vector4, *nodes_by_name);
        }
        return value != node.vector4_inputs.end() && finite_value(value->second);
      };
      bool valid_inputs = true;
      for (const char *name : {"in1", "in2", "in3"}) {
        valid_inputs = valid_inputs &&
                       (vector4_inputs ? valid_vector4(name) : valid_vector3(name));
      }
      if (matrix44) {
        valid_inputs = valid_inputs &&
                       (vector4_inputs ? valid_vector4("in4") : valid_vector3("in4"));
      }
      const size_t row_links = node.links.size();
      const bool valid_result =
          valid_inputs &&
          (row_links != 0 ||
           (matrix44 ? (finite_matrix44_value(creatematrix_matrix44_value(node)) ||
                        (finite_matrix44_components(creatematrix_matrix44_value(node)) &&
                         only_full_matrix_consumers())) :
                       finite_matrix33_value(creatematrix_matrix33_value(node))));
      if (output == node.outputs.end() ||
          output->second != (matrix44 ? Type::Matrix44 : Type::Matrix33) ||
          node.outputs.size() != 1 || !valid_result || node.links.size() != row_links ||
          !node.inputs.empty() || !node.int_inputs.empty() || !node.color3_inputs.empty() ||
          !node.float4_inputs.empty() || !node.vector2_inputs.empty() ||
          node.vector3_inputs.size() + (vector4_inputs ? 0 : row_links) !=
              size_t(!vector4_inputs) * size_t(matrix44 ? 4 : 3) ||
          node.vector4_inputs.size() + (vector4_inputs ? row_links : 0) !=
              size_t(vector4_inputs) * 4 ||
          !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
          !node.string_inputs.empty() || !node.asset_inputs.empty())
      {
        return false;
      }
      return true;
    }
  }
  return false;
}

/* The god validate() chain branch, relocated (validate_link/finite_value
 * resolve through the context shims; `continue` became `return true`). */
bool validate_transformmatrix(const Node &node, const ValidateContext &ctx)
{
  const unordered_map<string, const Node *> *const nodes_by_name = &ctx.nodes_by_name;
  const auto validate_link = [&ctx](const Link &link,
                                    const Type expected_type,
                                    const unordered_map<string, const Node *> &) {
    return ctx.valid_link(link, expected_type);
  };
  (void)validate_link;
  const auto finite_value = [&ctx](const auto &value) { return ctx.finite(value); };
  (void)finite_value;
  {
    if (is_transformmatrix_vector2(node.nodedef) || is_transformmatrix_vector3(node.nodedef) ||
        is_transformmatrix_vector4(node.nodedef))
    {
      const Type output_type = is_transformmatrix_vector2(node.nodedef) ? Type::Vector2 :
                               is_transformmatrix_vector3(node.nodedef) ? Type::Vector3 :
                                                                          Type::Vector4;
      const auto output = node.outputs.find("out");
      if (matrix33_consumer_is_runtime(node, *nodes_by_name)) {
        /* Runtime Matrix33 transform: 'in' a finite literal XOR a vector link,
         * 'mat' a finite literal XOR a static/runtime Matrix33 source. */
        const bool vector2 = output_type == Type::Vector2;
        const float2 *in_v2 = ValidateContext::find(node.vector2_inputs, "in");
        const float3 *in_v3 = ValidateContext::find(node.vector3_inputs, "in");
        const auto in_link = node.links.find("in");
        const bool has_in_link = in_link != node.links.end();
        const bool valid_in = has_in_link ?
                                  (!node.vector2_inputs.contains("in") &&
                                   !node.vector3_inputs.contains("in") &&
                                   validate_link(in_link->second,
                                                 vector2 ? Type::Vector2 : Type::Vector3,
                                                 *nodes_by_name)) :
                                  (vector2 ? (in_v2 != nullptr && finite_value(*in_v2)) :
                                             (in_v3 != nullptr && finite_value(*in_v3)));
        const auto mat_link = node.links.find("mat");
        const bool has_mat_link = mat_link != node.links.end();
        const std::array<float, 9> *mat_33 = ValidateContext::find(node.matrix33_inputs, "mat");
        const bool valid_mat = has_mat_link ?
                                   (mat_33 == nullptr &&
                                    matrix33_runtime_source_valid(mat_link->second,
                                                                  *nodes_by_name)) :
                                   (mat_33 != nullptr && finite_matrix33_value(*mat_33));
        if (output == node.outputs.end() || output->second != output_type ||
            node.outputs.size() != 1 || !valid_in || !valid_mat ||
            node.links.size() != size_t(has_in_link) + size_t(has_mat_link) ||
            node.vector2_inputs.size() != size_t(vector2 && !has_in_link) ||
            node.vector3_inputs.size() != size_t(!vector2 && !has_in_link) ||
            node.matrix33_inputs.size() != size_t(!has_mat_link) || !node.inputs.empty() ||
            !node.int_inputs.empty() || !node.color3_inputs.empty() ||
            !node.float4_inputs.empty() || !node.vector4_inputs.empty() ||
            !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
            !node.asset_inputs.empty())
        {
          return false;
        }
        return true;
      }
      if (transformmatrix_vector3m4_is_runtime(node, *nodes_by_name)) {
        const float3 *in_v3m4 = ValidateContext::find(node.vector3_inputs, "in");
        /* 'in' a finite literal XOR a vector3 link; 'mat' a finite literal
         * XOR a link to a static or runtime Matrix44 source (see
         * matrix44_runtime_source_valid(): static values need finite
         * components; the product is built per element, no Transform carrier
         * is built). At least one of them is a runtime link. */
        const auto in_link = node.links.find("in");
        const bool has_in_link = in_link != node.links.end();
        const bool valid_in = has_in_link ?
                                  (!node.vector3_inputs.contains("in") &&
                                   validate_link(in_link->second, Type::Vector3, *nodes_by_name)) :
                                  (in_v3m4 != nullptr && finite_value(*in_v3m4));
        const auto mat_link = node.links.find("mat");
        const bool has_mat_link = mat_link != node.links.end();
        const std::array<float, 16> *mat_44_v3m4 = ValidateContext::find(node.matrix44_inputs,
                                                                         "mat");
        const bool valid_mat = has_mat_link ?
                                   (mat_44_v3m4 == nullptr &&
                                    matrix44_runtime_source_valid(mat_link->second,
                                                                  *nodes_by_name)) :
                                   (mat_44_v3m4 != nullptr &&
                                    finite_matrix44_components(*mat_44_v3m4));
        if (output == node.outputs.end() || output->second != Type::Vector3 ||
            node.outputs.size() != 1 || !valid_in || !valid_mat ||
            node.links.size() != size_t(has_in_link) + size_t(has_mat_link) ||
            node.vector3_inputs.size() != size_t(!has_in_link) ||
            node.matrix44_inputs.size() != size_t(!has_mat_link) || !node.inputs.empty() ||
            !node.int_inputs.empty() || !node.color3_inputs.empty() ||
            !node.float4_inputs.empty() || !node.vector2_inputs.empty() ||
            !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
            !node.string_inputs.empty() || !node.asset_inputs.empty())
        {
          return false;
        }
        return true;
      }
      if (output_type == Type::Vector4 && transformmatrix_vector4_is_runtime(node, *nodes_by_name))
      {
        const float4 *in_v4 = ValidateContext::find(node.vector4_inputs, "in");
        /* Runtime lowering (see matrix44_runtime_source_valid()): 'in' is a
         * finite literal XOR a vector4 link, 'mat' a static literal/link or a
         * runtime Matrix44 source. */
        const auto in_link = node.links.find("in");
        const bool has_in_link = in_link != node.links.end();
        const bool valid_in = has_in_link ?
                                  (!node.vector4_inputs.contains("in") &&
                                   validate_link(in_link->second, Type::Vector4, *nodes_by_name)) :
                                  (in_v4 != nullptr && finite_value(*in_v4));
        const auto mat_link = node.links.find("mat");
        const bool has_mat_link = mat_link != node.links.end();
        const std::array<float, 16> *mat_44_v4 = ValidateContext::find(node.matrix44_inputs,
                                                                       "mat");
        const bool valid_mat = has_mat_link ?
                                   (mat_44_v4 == nullptr &&
                                    matrix44_runtime_source_valid(mat_link->second,
                                                                  *nodes_by_name)) :
                                   (mat_44_v4 != nullptr &&
                                    finite_matrix44_components(*mat_44_v4));
        if (output == node.outputs.end() || output->second != Type::Vector4 ||
            node.outputs.size() != 1 || !valid_in || !valid_mat ||
            node.links.size() != size_t(has_in_link) + size_t(has_mat_link) ||
            node.vector4_inputs.size() != size_t(!has_in_link) ||
            node.matrix44_inputs.size() != size_t(!has_mat_link) || !node.inputs.empty() ||
            !node.int_inputs.empty() || !node.color3_inputs.empty() ||
            !node.float4_inputs.empty() || !node.vector2_inputs.empty() ||
            !node.vector3_inputs.empty() || !node.matrix33_inputs.empty() ||
            !node.string_inputs.empty() || !node.asset_inputs.empty())
        {
          return false;
        }
        return true;
      }
      const float2 *literal_in_v2 = ValidateContext::find(node.vector2_inputs, "in");
      const float3 *literal_in_v3 = ValidateContext::find(node.vector3_inputs, "in");
      const float4 *literal_in_v4 = ValidateContext::find(node.vector4_inputs, "in");
      const bool valid_vector =
          output_type == Type::Vector2 ?
              (literal_in_v2 != nullptr && finite_value(*literal_in_v2)) :
          output_type == Type::Vector3 ?
              (literal_in_v3 != nullptr && finite_value(*literal_in_v3)) :
              (literal_in_v4 != nullptr && finite_value(*literal_in_v4));
      const bool matrix44 = node.nodedef == transformmatrix_vector3m4_id ||
                            node.nodedef == transformmatrix_vector4_id;
      /* transformmatrix folds the matrix into a vector at lower() time, so a
       * projective matrix costs nothing here -- there is no Transform carrier
       * to overflow. MaterialX's reference multiplies and truncates too. */
      const bool has_literal_matrix = matrix44 ? node.matrix44_inputs.contains("mat") :
                                                 node.matrix33_inputs.contains("mat");
      const bool has_linked_matrix = node.links.contains("mat");
      const bool valid_matrix =
          matrix44 ? (has_literal_matrix != has_linked_matrix &&
                      transformmatrix_matrix44_input_is_valid(node, *nodes_by_name)) :
                     (has_literal_matrix != has_linked_matrix &&
                      transformmatrix_matrix33_input_is_valid(node, *nodes_by_name));
      const bool finite_output =
          valid_vector && valid_matrix &&
          (output_type == Type::Vector2 ?
               finite_value(transformmatrix_vector2_value(node, *nodes_by_name)) :
           output_type == Type::Vector3 ?
               finite_value(transformmatrix_vector3_value(node, *nodes_by_name)) :
               finite_value(transformmatrix_vector4_value(node, *nodes_by_name)));
      if (output == node.outputs.end() || output->second != output_type ||
          node.outputs.size() != 1 || !finite_output ||
          node.links.size() != size_t(!has_literal_matrix) || !node.inputs.empty() ||
          !node.int_inputs.empty() || !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
          node.vector2_inputs.size() != size_t(output_type == Type::Vector2) ||
          node.vector3_inputs.size() != size_t(output_type == Type::Vector3) ||
          node.vector4_inputs.size() != size_t(output_type == Type::Vector4) ||
          node.matrix33_inputs.size() != size_t(!matrix44 && has_literal_matrix) ||
          node.matrix44_inputs.size() != size_t(matrix44 && has_literal_matrix) ||
          !node.string_inputs.empty() || !node.asset_inputs.empty())
      {
        return false;
      }
      return true;
    }
  }
  return false;
}

/* The god validate() chain branch, relocated (validate_link/finite_value
 * resolve through the context shims; `continue` became `return true`). */
bool validate_determinant_matrix(const Node &node, const ValidateContext &ctx)
{
  const unordered_map<string, const Node *> *const nodes_by_name = &ctx.nodes_by_name;
  const auto validate_link = [&ctx](const Link &link,
                                    const Type expected_type,
                                    const unordered_map<string, const Node *> &) {
    return ctx.valid_link(link, expected_type);
  };
  (void)validate_link;
  const auto finite_value = [&ctx](const auto &value) { return ctx.finite(value); };
  (void)finite_value;
  {
    if (is_determinant_matrix(node.nodedef)) {
      const bool matrix44 = node.nodedef == determinant_matrix44_id;
      const auto output = node.outputs.find("out");
      if (matrix33_consumer_is_runtime(node, *nodes_by_name)) {
        /* Connected Matrix33 (static or runtime): evaluated by the runtime
         * Matrix33 pass, which folds a static source to a constant. */
        const Link *in_link_33 = ValidateContext::find(node.links, "in");
        if (output == node.outputs.end() || output->second != Type::Float ||
            node.outputs.size() != 1 || node.links.size() != 1 ||
            in_link_33 == nullptr ||
            !matrix33_runtime_source_valid(*in_link_33, *nodes_by_name) ||
            !node.inputs.empty() || !node.int_inputs.empty() || !node.color3_inputs.empty() ||
            !node.float4_inputs.empty() || !node.vector2_inputs.empty() ||
            !node.vector3_inputs.empty() || !node.vector4_inputs.empty() ||
            !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
            !node.string_inputs.empty() || !node.asset_inputs.empty())
        {
          return false;
        }
        return true;
      }
      if (matrix44_consumer_is_runtime(node)) {
        /* Connected Matrix44 (static or runtime): evaluated by the runtime
         * Matrix44 pass, which folds a static source to a constant. Exactly
         * one source: a link and no literal. */
        const Link *in_link_44 = ValidateContext::find(node.links, "in");
        if (output == node.outputs.end() || output->second != Type::Float ||
            node.outputs.size() != 1 || node.links.size() != 1 ||
            in_link_44 == nullptr ||
            !matrix44_runtime_source_valid(*in_link_44, *nodes_by_name) ||
            !node.inputs.empty() || !node.int_inputs.empty() || !node.color3_inputs.empty() ||
            !node.float4_inputs.empty() || !node.vector2_inputs.empty() ||
            !node.vector3_inputs.empty() || !node.vector4_inputs.empty() ||
            !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
            !node.string_inputs.empty() || !node.asset_inputs.empty())
        {
          return false;
        }
        return true;
      }
      const auto finite33 = [&]() {
        const auto value = node.matrix33_inputs.find("in");
        return value != node.matrix33_inputs.end() &&
               std::all_of(value->second.begin(), value->second.end(), [](const float component) {
                 return std::isfinite(component);
               });
      };
      const auto finite44 = [&]() {
        const auto value = node.matrix44_inputs.find("in");
        return value != node.matrix44_inputs.end() && finite_matrix44_components(value->second);
      };
      if (output == node.outputs.end() || output->second != Type::Float ||
          node.outputs.size() != 1 || (matrix44 ? !finite44() : !finite33()) ||
          !node.links.empty() || !node.inputs.empty() || !node.int_inputs.empty() ||
          !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
          !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
          !node.vector4_inputs.empty() || node.matrix33_inputs.size() != size_t(!matrix44) ||
          node.matrix44_inputs.size() != size_t(matrix44) || !node.string_inputs.empty() ||
          !node.asset_inputs.empty())
      {
        return false;
      }
      return true;
    }
  }
  return false;
}

/* The creation pass's six hoisted runtime-matrix adapter branches and the
 * literal matrix chain branches, relocated in their god order (the hoisted
 * adapters ran first; `continue` became `return true`; the shared loop
 * tail's rename-and-register runs for the literal arms, which never set
 * preserve_lowered_name). */
bool lower_create_matrix(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  const unordered_map<string, const Node *> &nodes_by_name = ctx.nodes_by_name;
  unordered_map<string, ShaderNode *> &lowered_nodes = ctx.lowered_nodes;
  {
    if (matrix33_node_is_runtime(node, nodes_by_name)) {
      /* Runtime Matrix33: identity metadata carrier only; its consumers'
       * runtime Matrix33 pass reads the source rows directly. */
      TextureCoordinateNode *matrix = graph->create_node<TextureCoordinateNode>();
      matrix->name = node.name;
      matrix->set_ob_tfm(transform_identity());
      lowered_nodes.emplace(node.name, matrix);
      return true;
    }
    if (matrix33_consumer_is_runtime(node, nodes_by_name)) {
      if (node.nodedef == determinant_matrix33_id) {
        MathNode *value = graph->create_node<MathNode>();
        value->name = node.name;
        value->set_math_type(NODE_MATH_ADD);
        value->set_value2(0.0f);
        lowered_nodes.emplace(node.name, value);
      }
      else {
        CombineXYZNode *vector = graph->create_node<CombineXYZNode>();
        vector->name = node.name;
        vector->set_z(0.0f);
        lowered_nodes.emplace(node.name, vector);
      }
      return true;
    }
    if (matrix44_consumer_is_runtime(node)) {
      /* Value1 is driven (or set, for a static source) by the runtime
       * Matrix44 pass after all producers are lowered. */
      MathNode *value = graph->create_node<MathNode>();
      value->name = node.name;
      value->set_math_type(NODE_MATH_ADD);
      value->set_value2(0.0f);
      lowered_nodes.emplace(node.name, value);
      return true;
    }
    if (matrix44_node_is_runtime(node, nodes_by_name)) {
      /* Runtime Matrix44 (varying creatematrix row, or an inverse of one):
       * no static value exists, so only an identity metadata carrier is
       * registered; ND_transformmatrix_vector4's runtime pass below reads
       * the source rows directly. */
      TextureCoordinateNode *matrix = graph->create_node<TextureCoordinateNode>();
      matrix->name = node.name;
      matrix->set_ob_tfm(transform_identity());
      lowered_nodes.emplace(node.name, matrix);
      return true;
    }
    if (transformmatrix_vector4_is_runtime(node, nodes_by_name)) {
      /* XYZ result plus the parallel ".W" scalar every Vector4 consumer reads
       * (lowered_vector4_w_output()); both are driven by the per-element
       * v*M expression built after all producers are lowered. */
      CombineXYZNode *vector = graph->create_node<CombineXYZNode>();
      vector->name = node.name;
      MathNode *w = graph->create_node<MathNode>();
      w->name = node.name + ".W";
      w->set_math_type(NODE_MATH_ADD);
      w->set_value2(0.0f);
      lowered_nodes.emplace(w->name, w);
      lowered_nodes.emplace(node.name, vector);
      return true;
    }
    if (transformmatrix_vector3m4_is_runtime(node, nodes_by_name)) {
      /* Driven by the per-element [x, y, z, 1] * M expression built in the
       * runtime Matrix44 pass after all producers are lowered. */
      CombineXYZNode *vector = graph->create_node<CombineXYZNode>();
      vector->name = node.name;
      lowered_nodes.emplace(node.name, vector);
      return true;
    }
  }
  ShaderNode *lowered = nullptr;
  {
    if (is_matrix_literal_arithmetic(node.nodedef)) {
      TextureCoordinateNode *matrix = graph->create_node<TextureCoordinateNode>();
      if (is_matrix44_literal_arithmetic(node.nodedef)) {
        std::array<float, 16> value{};
        if (!matrix44_arithmetic_value(node, nodes_by_name, &value)) {
          return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                          "): its literal Matrix44 arithmetic did not fold");
        }
        matrix->set_ob_tfm(transform_from_matrix44(value));
      }
      else {
        std::array<float, 9> value{};
        if (!matrix33_arithmetic_value(node, nodes_by_name, &value)) {
          return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                          "): its literal Matrix33 arithmetic did not fold");
        }
        matrix->set_ob_tfm(transform_from_matrix33(value));
      }
      lowered = matrix;
    }
    else if (is_creatematrix_matrix33(node.nodedef) || is_creatematrix_matrix44(node.nodedef)) {
      TextureCoordinateNode *matrix = graph->create_node<TextureCoordinateNode>();
      if (is_creatematrix_matrix44(node.nodedef) &&
          !matrix44_is_affine(creatematrix_matrix44_value(node)))
      {
        /* Identity metadata only: validate() admits a projective literal solely for consumers
         * that fold all sixteen cells, never through the affine carrier. */
        matrix->set_ob_tfm(transform_identity());
      }
      else {
        matrix->set_ob_tfm(is_creatematrix_matrix44(node.nodedef) ?
                               transform_from_matrix44(creatematrix_matrix44_value(node)) :
                               transform_from_matrix33(creatematrix_matrix33_value(node)));
      }
      lowered = matrix;
    }
    else if (is_transformmatrix_vector2(node.nodedef)) {
      const float2 value = transformmatrix_vector2_value(node, nodes_by_name);
      CombineXYZNode *vector = graph->create_node<CombineXYZNode>();
      vector->set_x(value.x);
      vector->set_y(value.y);
      vector->set_z(0.0f);
      lowered = vector;
    }
    else if (is_transformmatrix_vector3(node.nodedef)) {
      const float3 value = transformmatrix_vector3_value(node, nodes_by_name);
      CombineXYZNode *vector = graph->create_node<CombineXYZNode>();
      vector->set_x(value.x);
      vector->set_y(value.y);
      vector->set_z(value.z);
      lowered = vector;
    }
    else if (is_transformmatrix_vector4(node.nodedef)) {
      const float4 value = transformmatrix_vector4_value(node, nodes_by_name);
      CombineXYZNode *vector = graph->create_node<CombineXYZNode>();
      vector->set_x(value.x);
      vector->set_y(value.y);
      vector->set_z(value.z);
      ValueNode *w = graph->create_node<ValueNode>();
      w->name = node.name + ".W";
      w->set_value(value.w);
      lowered_nodes.emplace(w->name, w);
      lowered = vector;
    }
    else if (is_determinant_matrix(node.nodedef)) {
      ValueNode *value = graph->create_node<ValueNode>();
      const std::array<float, 9> *in_33 = ResolveContext::find(node.matrix33_inputs, "in");
      const std::array<float, 16> *in_44 = ResolveContext::find(node.matrix44_inputs, "in");
      value->set_value(node.nodedef == determinant_matrix33_id ?
                           (in_33 ? determinant_matrix33_value(*in_33) : 0.0f) :
                           (in_44 ? determinant_matrix44_value(*in_44) : 0.0f));
      lowered = value;
    }
  }
  if (lowered == nullptr) {
    /* Unreachable: every registered matrix id has an adapter or literal
     * arm above; fails closed instead of a null dereference. */
    return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                    ") has no Cycles creation lowering");
  }
  lowered->name = node.name;
  lowered_nodes.emplace(node.name, lowered);
  return true;
}


/* lowered_output()'s per-type matrix terms, relocated onto the registry: the
 * Float-section determinant term ("Value", equal to the section tail), the
 * Vector2/Vector3/Vector4-section transformmatrix terms ("Vector") and the
 * generic Matrix33/Matrix44 section ("Object") as the matrix producers used
 * them. Any other link type on a matrix id was unreachable past validate()'s
 * type agreement and now resolves nullptr (fail closed, ledgered). */
ShaderOutput *resolve_output_matrix(const Link &link,
                                    const Node &source,
                                    const ResolveContext &ctx)
{
  ShaderNode *const *lowered_entry = ResolveContext::find(ctx.lowered_nodes, link.source_node);
  if (lowered_entry == nullptr) {
    return nullptr;
  }
  ShaderNode *lowered = *lowered_entry;
  if (is_determinant_matrix(source.nodedef)) {
    return link.type == Type::Float ? lowered->output("Value") : nullptr;
  }
  if (is_transformmatrix_vector2(source.nodedef)) {
    return link.type == Type::Vector2 ? lowered->output("Vector") : nullptr;
  }
  if (is_transformmatrix_vector3(source.nodedef)) {
    return link.type == Type::Vector3 ? lowered->output("Vector") : nullptr;
  }
  if (is_transformmatrix_vector4(source.nodedef)) {
    return link.type == Type::Vector4 ? lowered->output("Vector") : nullptr;
  }
  if (link.type == Type::Matrix33 || link.type == Type::Matrix44) {
    return lowered->output("Object");
  }
  return nullptr;
}

/* The W-sidecar chain's is_transformmatrix_vector4 membership term, on the
 * registry hook: the parallel ".W" scalar created with the Vector4 carrier.
 * The god term's raw map read threw when the companion was missing (an
 * unreachable abort past lower_create); the checked find resolves nullptr
 * through the chain's trailing-nullptr convention instead. */
ShaderOutput *lowered_transformmatrix_vector4_w(const Link &link,
                                                const Node & /*source*/,
                                                const ResolveContext &ctx)
{
  ShaderNode *const *w = ResolveContext::find(ctx.lowered_nodes, link.source_node + ".W");
  return w == nullptr ? nullptr : (*w)->output("Value");
}


/** The normalmap pair (step-15 scope item b; phase3k's measured lowering
 * blocker was the lower_nodes()-local cross-pass helper map, which is now
 * the explicitly-passed LowerContext::normalmap_scale_nodes member). The
 * neighbor allow-list ids below are this TU's copies; their branches and
 * the shared neighbor predicates stay god-side (consulted through the
 * core_ forwarders). */
constexpr const char *normalmap_float_id = "ND_normalmap_float";
constexpr const char *normalmap_vector2_id = "ND_normalmap_vector2";
constexpr const char *image_vector3_id = "ND_image_vector3";
constexpr const char *heighttonormal_vector3_id = "ND_heighttonormal_vector3";
constexpr const char *rotate3d_vector3_id = "ND_rotate3d_vector3";
constexpr const char *mix_vector3_id = "ND_mix_vector3";
constexpr const char *convert_vector2_vector3_id = "ND_convert_vector2_vector3";
constexpr const char *combine3_vector3_id = "ND_combine3_vector3";

/* The god validate() chain branch, relocated (validate_link resolves
 * through the context shim; continue became return true; the neighbor
 * allow-list predicates resolve through the core_ forwarders). */
bool validate_normalmap(const Node &node, const ValidateContext &ctx)
{
  const unordered_map<string, const Node *> *const nodes_by_name = &ctx.nodes_by_name;
  const auto validate_link = [&ctx](const Link &link,
                                    const Type expected_type,
                                    const unordered_map<string, const Node *> &) {
    return ctx.valid_link(link, expected_type);
  };
  {
    if (node.nodedef == normalmap_float_id || node.nodedef == normalmap_vector2_id) {
      const auto scale = node.inputs.find("scale");
      const auto scale_vector = node.vector2_inputs.find("scale");
      const auto input_value = node.vector3_inputs.find("in");
      const auto input_link = node.links.find("in");
      /* A runtime float 'scale' (ND_normalmap_float only, e.g. a
       * connected NG_bump_vector3 scale) is applied by the runtime pre-scale
       * helpers in lower(); it requires a linked 'in' and excludes a literal
       * scale. */
      const auto scale_link = node.links.find("scale");
      const bool runtime_scale = scale_link != node.links.end();
      const auto output = node.outputs.find("out");
      const auto linked_source = input_link == node.links.end() ?
                                     nodes_by_name->end() :
                                     nodes_by_name->find(input_link->second.source_node);
      const bool linked_image = linked_source != nodes_by_name->end() &&
                                linked_source->second->nodedef == image_vector3_id;
      if ((scale != node.inputs.end() && !std::isfinite(scale->second)) ||
          (scale_vector != node.vector2_inputs.end() &&
           (!std::isfinite(scale_vector->second.x) || !std::isfinite(scale_vector->second.y))) ||
          /* A non-uniform vector2 scale pre-scales a literal sample;
           * a pre-scaled non-black sample must not land on the kernel's
           * black (flat-normal) sentinel. */
          (node.nodedef == normalmap_vector2_id && scale_vector != node.vector2_inputs.end() &&
           scale_vector->second.x != scale_vector->second.y &&
           input_value != node.vector3_inputs.end() && !(input_value->second == zero_float3()) &&
           input_value->second.z == 0.0f &&
           0.5f + scale_vector->second.x * (input_value->second.x - 0.5f) == 0.0f &&
           0.5f + scale_vector->second.y * (input_value->second.y - 0.5f) == 0.0f) ||
          ((input_value != node.vector3_inputs.end()) == (input_link != node.links.end())) ||
          (runtime_scale && (node.nodedef != normalmap_float_id || scale != node.inputs.end() ||
                             input_link == node.links.end() ||
                             !validate_link(scale_link->second, Type::Float, *nodes_by_name))) ||
          (input_link != node.links.end() &&
           !validate_link(input_link->second, Type::Vector3, *nodes_by_name)) ||
          (input_link != node.links.end() && !linked_image &&
           linked_source->second->nodedef != "ND_constant_vector3" &&
           linked_source->second->nodedef != "ND_geompropvalue_vector3" &&
           linked_source->second->nodedef != heighttonormal_vector3_id &&
           linked_source->second->nodedef != "ND_normalize_vector3" &&
           linked_source->second->nodedef != "ND_add_vector3" &&
           linked_source->second->nodedef != "ND_subtract_vector3" &&
           linked_source->second->nodedef != "ND_multiply_vector3" &&
           linked_source->second->nodedef != "ND_divide_vector3" &&
           linked_source->second->nodedef != "ND_crossproduct_vector3" &&
           linked_source->second->nodedef != "ND_absval_vector3" &&
           linked_source->second->nodedef != "ND_floor_vector3" &&
           linked_source->second->nodedef != "ND_ceil_vector3" &&
           linked_source->second->nodedef != "ND_fract_vector3" &&
           linked_source->second->nodedef != "ND_sin_vector3" &&
           linked_source->second->nodedef != "ND_cos_vector3" &&
           linked_source->second->nodedef != "ND_tan_vector3" &&
           linked_source->second->nodedef != "ND_min_vector3" &&
           linked_source->second->nodedef != "ND_max_vector3" &&
           linked_source->second->nodedef != "ND_sign_vector3" &&
           linked_source->second->nodedef != "ND_multiply_vector3FA" &&
           linked_source->second->nodedef != rotate3d_vector3_id &&
           linked_source->second->nodedef != "ND_add_vector3FA" &&
           linked_source->second->nodedef != "ND_subtract_vector3FA" &&
           linked_source->second->nodedef != mix_vector3_id &&
           !core_is_contrast_vector3(linked_source->second->nodedef) &&
           !core_is_linear_range_vector3(linked_source->second->nodedef) &&
           !core_is_vector_conditional(linked_source->second->nodedef) &&
           !core_is_vector3_ramp4(linked_source->second->nodedef) &&
           linked_source->second->nodedef != convert_vector2_vector3_id &&
           linked_source->second->nodedef != combine3_vector3_id) ||
          output == node.outputs.end() || output->second != Type::Vector3 ||
          node.inputs.size() > size_t(node.nodedef == normalmap_float_id) ||
          node.vector2_inputs.size() > size_t(node.nodedef == normalmap_vector2_id) ||
          node.vector3_inputs.size() > 1 || node.links.size() > 1 + size_t(runtime_scale) ||
          node.outputs.size() != 1 || !node.int_inputs.empty() || !node.color3_inputs.empty() ||
          !node.string_inputs.empty() || !node.asset_inputs.empty())
      {
        return false;
      }
      return true;
    }
  }
  return false;
}

/* The creation-pass branch, relocated: builds the stock tangent-space
 * NormalMapNode and, for a scaled or runtime-scaled linked sample, the
 * pre-scale helper nodes recorded in ctx.normalmap_scale_nodes for the
 * connect handler; reproduces the shared rename-and-register loop tail. */
bool lower_create_normalmap(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  const unordered_map<string, const Node *> &nodes_by_name = ctx.nodes_by_name;
  unordered_map<string, ShaderNode *> &lowered_nodes = ctx.lowered_nodes;
  if (ctx.normalmap_scale_nodes == nullptr) {
    return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                    "): no cross-pass normalmap scale state");
  }
  ShaderNode *lowered = nullptr;
  {
      if (node.nodedef == normalmap_float_id || node.nodedef == normalmap_vector2_id) {
        /* normalmap_float fed by heighttonormal (NG_bump_vector3) also takes
         * the stock UV-tangent path.
         * Its former MaterialX-only frame built T/B from sd->dPdu/dPdv, which
         * for Cycles triangles are barycentric edge vectors (triangle_dPdudv:
         * dPdu = p1 - p0, dPdv = p2 - p0), not the UV tangent frame
         * Tworld/Bworld that the nodedef defaults to (the measured defect fixed earlier
         * for normalmap_vector2): a UV-ramp bump was right on one triangle of
         * a quad and wrong on the other. heighttonormal encodes its normal in
         * UV axes (x along +u, y along +v), so T/B must be the UV tangent
         * frame. */
        NormalMapNode *stock_normalmap = graph->create_node<NormalMapNode>();
        stock_normalmap->set_space(NODE_NORMAL_MAP_TANGENT);
        stock_normalmap->set_convention(NODE_NORMAL_MAP_CONVENTION_OPENGL);
        stock_normalmap->set_base(NODE_NORMAL_MAP_BASE_DISPLACED);
        ShaderNode *normalmap = stock_normalmap;
        /* ND_normalmap_vector2 no longer uses the MaterialX-frame
         * kernel path. That path builds T/B from sd->dPdu/dPdv, which for
         * Cycles meshes are the per-triangle barycentric derivatives, not the
         * UV tangent frame MaterialX's Tworld/Bworld denote, so a constant
         * normal map rendered differently on the two triangles of a quad
         * (measured as "half right" tiles on normalmap_vector2 and
         * gltf_normalmap). Like normalmap_float, the decoded X/Y scale is now
         * pre-applied to the encoded sample and the standard UV-tangent path
         * runs at unit strength, where it is exactly
         * normalize(x*T + y*B + z*N). */
        /* An unequal vector2 scale is applied by pre-scaling the
         * encoded sample per axis (decoded' = (sx*dx, sy*dy, dz)) with unit
         * strength; equal components keep the uniform strength path. */
        const bool prescale_vector2 = node.nodedef == normalmap_vector2_id;
        const float2 *scale_vector2 = ResolveContext::find(node.vector2_inputs, "scale");
        const float2 vector2_scale = scale_vector2 ? *scale_vector2 :
                                                     make_float2(1.0f, 1.0f);
        stock_normalmap->set_strength(1.0f);
        if (const auto input = node.vector3_inputs.find("in"); input != node.vector3_inputs.end())
        {
          float3 color = input->second;
          if (node.nodedef == normalmap_float_id) {
            if (color == zero_float3()) {
              /* MaterialX treats an all-black encoded sample as the flat normal. */
              color = make_float3(0.5f, 0.5f, 1.0f);
            }
            else if (const auto scale = node.inputs.find("scale");
                     scale != node.inputs.end() && scale->second != 1.0f)
            {
              const float s = scale->second;
              const float offset = 0.5f * (1.0f - s);
              color = make_float3(s * color.x + offset, s * color.y + offset, color.z);
            }
          }
          else if (prescale_vector2 && color == zero_float3()) {
            /* MaterialX treats an all-black encoded sample as the flat normal. */
            color = make_float3(0.5f, 0.5f, 1.0f);
          }
          else if (prescale_vector2) {
            color = make_float3(vector2_scale.x * color.x + 0.5f * (1.0f - vector2_scale.x),
                                vector2_scale.y * color.y + 0.5f * (1.0f - vector2_scale.y),
                                color.z);
          }
          stock_normalmap->set_color(color);
        }
        else if (node.nodedef == normalmap_float_id || prescale_vector2) {
          const float *scale_literal = ResolveContext::find(node.inputs, "scale");
          const float s = scale_literal ? *scale_literal : 1.0f;
          const float2 axis_scale = prescale_vector2 ? vector2_scale : make_float2(s, s);
          /* A runtime scale (validate() admits it only for
           * normalmap_float with a linked 'in') always takes the helpers. */
          const bool runtime_scale = node.links.contains("scale");
          if (axis_scale.x != 1.0f || axis_scale.y != 1.0f || prescale_vector2 || runtime_scale) {
            const auto unique_helper_name = [&](const string &base) {
              string name = base;
              for (size_t suffix = 1;
                   nodes_by_name.contains(name) ||
                   std::any_of(graph->nodes.begin(),
                               graph->nodes.end(),
                               [&](const ShaderNode *existing) { return existing->name == name; });
                   ++suffix)
              {
                name = base + "." + std::to_string(suffix);
              }
              return name;
            };
            VectorMathNode *scaled = graph->create_node<VectorMathNode>();
            scaled->name = unique_helper_name(node.name + ".scaled");
            scaled->set_math_type(NODE_VECTOR_MATH_MULTIPLY_ADD);
            scaled->set_vector2(make_float3(axis_scale.x, axis_scale.y, 1.0f));
            scaled->set_vector3(
                make_float3(0.5f * (1.0f - axis_scale.x), 0.5f * (1.0f - axis_scale.y), 0.0f));
            VectorMathNode *presence = graph->create_node<VectorMathNode>();
            presence->name = unique_helper_name(node.name + ".presence");
            presence->set_math_type(NODE_VECTOR_MATH_DOT_PRODUCT);
            MathNode *nonblack = graph->create_node<MathNode>();
            nonblack->name = unique_helper_name(node.name + ".nonblack");
            nonblack->set_math_type(NODE_MATH_GREATER_THAN);
            nonblack->set_value2(0.0f);
            MixNode *guard = graph->create_node<MixNode>();
            guard->name = unique_helper_name(node.name + ".guard");
            guard->set_mix_type(NODE_MIX_BLEND);
            guard->set_color1(make_float3(0.5f, 0.5f, 1.0f));
            NormalMapScaleNodes helpers{scaled, presence, nonblack, guard};
            if (runtime_scale) {
              /* scaled = (sample - 0.5) * (s, s, 1) + 0.5, i.e. decoded
               * (s*dx, s*dy, dz); the connect pass wires s into axis X/Y. */
              VectorMathNode *centered = graph->create_node<VectorMathNode>();
              centered->name = unique_helper_name(node.name + ".centered");
              centered->set_math_type(NODE_VECTOR_MATH_SUBTRACT);
              centered->set_vector2(make_float3(0.5f, 0.5f, 0.5f));
              CombineXYZNode *axis = graph->create_node<CombineXYZNode>();
              axis->name = unique_helper_name(node.name + ".axis");
              axis->set_x(1.0f);
              axis->set_y(1.0f);
              axis->set_z(1.0f);
              scaled->set_vector3(make_float3(0.5f, 0.5f, 0.5f));
              helpers.centered = centered;
              helpers.axis = axis;
            }
            ctx.normalmap_scale_nodes->emplace(node.name, helpers);
          }
        }
        lowered = normalmap;
      }
  }
  if (lowered == nullptr) {
    return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                    ") has no Cycles creation lowering");
  }
  lowered->name = node.name;
  lowered_nodes.emplace(node.name, lowered);
  return true;
}

/* The connection-pass branch, relocated: wires the linked sample through
 * the recorded pre-scale helpers (or directly), reading the cross-pass
 * state back from ctx.normalmap_scale_nodes. */
bool lower_connect_normalmap(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  const unordered_map<string, const Node *> &nodes_by_name = ctx.nodes_by_name;
  unordered_map<string, ShaderNode *> &lowered_nodes = ctx.lowered_nodes;
  (void)nodes_by_name;
  (void)lowered_nodes;
  if (ctx.normalmap_scale_nodes == nullptr) {
    return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                    "): no cross-pass normalmap scale state");
  }
  const auto lowered_output = [&ctx](const Link &link,
                                     const unordered_map<string, const Node *> &,
                                     const unordered_map<string, ShaderNode *> &) {
    return ctx.resolve_output(link);
  };
  {
    if (node.nodedef == normalmap_float_id || node.nodedef == normalmap_vector2_id) {
      ShaderNode *normalmap = ctx.require_lowered(node.name, node);
      if (normalmap == nullptr) {
        return false;
      }
      if (const auto input = node.links.find("in"); input != node.links.end()) {
        ShaderOutput *source = lowered_output(input->second, nodes_by_name, lowered_nodes);
        if (const NormalMapScaleNodes *helpers_entry = ResolveContext::find(
                *ctx.normalmap_scale_nodes, node.name))
        {
          const NormalMapScaleNodes &helpers = *helpers_entry;
          auto *scaled = helpers.scaled;
          auto *presence = helpers.presence;
          auto *nonblack = helpers.nonblack;
          auto *guard = helpers.guard;
          const auto scale_link = node.links.find("scale");
          if (helpers.centered && scale_link != node.links.end()) {
            /* Runtime float scale. */
            graph->connect(source, helpers.centered->input("Vector1"));
            graph->connect(helpers.centered->output("Vector"), scaled->input("Vector1"));
            ShaderOutput *runtime_scale = lowered_output(
                scale_link->second, nodes_by_name, lowered_nodes);
            graph->connect(runtime_scale, helpers.axis->input("X"));
            graph->connect(runtime_scale, helpers.axis->input("Y"));
            graph->connect(helpers.axis->output("Vector"), scaled->input("Vector2"));
          }
          else {
            graph->connect(source, scaled->input("Vector1"));
          }
          graph->connect(source, presence->input("Vector1"));
          graph->connect(source, presence->input("Vector2"));
          graph->connect(presence->output("Value"), nonblack->input("Value1"));
          graph->connect(nonblack->output("Value"), guard->input("Fac"));
          graph->connect(scaled->output("Vector"), guard->input("Color2"));
          graph->connect(guard->output("Color"), normalmap->input("Color"));
        }
        else {
          graph->connect(source, normalmap->input("Color"));
        }
      }
      return true;
    }
  }
  return true;
}

/* lowered_output()'s Vector3-section term for the pair: the stock
 * NormalMapNode's socket is "Normal". Any other link type was
 * unreachable past validate() type agreement (fail closed, ledgered). */
ShaderOutput *resolve_output_normalmap(const Link &link,
                                       const Node & /*source*/,
                                       const ResolveContext &ctx)
{
  ShaderNode *const *lowered = ResolveContext::find(ctx.lowered_nodes, link.source_node);
  if (lowered == nullptr || link.type != Type::Vector3) {
    return nullptr;
  }
  return (*lowered)->output("Normal");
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

/* The runtime matrix post-passes (ND_transformmatrix_vector4 /
 * ND_transformmatrix_vector3M4 / ND_determinant_matrix44 / the runtime
 * Matrix33 consumers), relocated whole from lower_nodes(): graph.cpp calls
 * this after its connection pass (a core-to-core call, not the
 * god-to-family post-pass seam P10.1 forbids). A false return has routed
 * its reason through the context and the caller rolls back.
 * lowered_output/lowered_vector4_w_output resolve through context shims. */
bool core_lower_runtime_matrix_post_pass(const Graph &source, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  const unordered_map<string, const Node *> &nodes_by_name = ctx.nodes_by_name;
  unordered_map<string, ShaderNode *> &lowered_nodes = ctx.lowered_nodes;
  (void)lowered_nodes;
  const auto lowered_output = [&ctx](const Link &link,
                                     const unordered_map<string, const Node *> &,
                                     const unordered_map<string, ShaderNode *> &) {
    return ctx.resolve_output(link);
  };
  const auto lowered_vector4_w_output = [&ctx](const Link &link,
                                               const unordered_map<string, const Node *> &,
                                               const unordered_map<string, ShaderNode *> &) {
    return ctx.resolve_vector4_w(link);
  };
  (void)lowered_vector4_w_output;
  /* Runtime ND_transformmatrix_vector4: out[col] = sum_row in[row] * M[row*4+col]
   * (MaterialX row vector times row-major matrix, homogeneous, no divide),
   * built from scalar Cycles math nodes. Each scalar is either a folded
   * constant or a ShaderOutput, so static parts collapse at lower() time. */
  {
    struct Scalar {
      ShaderOutput *output = nullptr;
      float value = 0.0f;
    };
    using Matrix = std::array<Scalar, 16>;
    const auto constant = [](const float value) {
      Scalar scalar;
      scalar.value = value;
      return scalar;
    };
    const auto math = [&](const NodeMathType type, const Scalar &a, const Scalar &b) {
      MathNode *node = graph->create_node<MathNode>();
      node->set_math_type(type);
      if (a.output) {
        graph->connect(a.output, node->input("Value1"));
      }
      else {
        node->set_value1(a.value);
      }
      if (b.output) {
        graph->connect(b.output, node->input("Value2"));
      }
      else {
        node->set_value2(b.value);
      }
      Scalar result;
      result.output = node->output("Value");
      return result;
    };
    const auto mul = [&](const Scalar &a, const Scalar &b) {
      if (!a.output && !b.output)
        return constant(a.value * b.value);
      if ((!a.output && a.value == 0.0f) || (!b.output && b.value == 0.0f))
        return constant(0.0f);
      if (!a.output && a.value == 1.0f)
        return b;
      if (!b.output && b.value == 1.0f)
        return a;
      return math(NODE_MATH_MULTIPLY, a, b);
    };
    const auto add = [&](const Scalar &a, const Scalar &b) {
      if (!a.output && !b.output)
        return constant(a.value + b.value);
      if (!a.output && a.value == 0.0f)
        return b;
      if (!b.output && b.value == 0.0f)
        return a;
      return math(NODE_MATH_ADD, a, b);
    };
    const auto sub = [&](const Scalar &a, const Scalar &b) {
      if (!a.output && !b.output)
        return constant(a.value - b.value);
      if (!b.output && b.value == 0.0f)
        return a;
      return math(NODE_MATH_SUBTRACT, a, b);
    };
    const auto div = [&](const Scalar &a, const Scalar &b) {
      if (!a.output && !b.output)
        return constant(a.value / b.value);
      if (!a.output && a.value == 0.0f)
        return constant(0.0f);
      return math(NODE_MATH_MATERIALX_DIVIDE, a, b);
    };
    /* Four components of a Vector4 literal or link (XYZ through SeparateXYZ,
     * W through the parallel ".W" scalar). */
    const auto vector4_components = [&](const Node &node,
                                        const char *input_name,
                                        std::array<Scalar, 4> *components) {
      const auto link = node.links.find(input_name);
      if (link == node.links.end()) {
        const float4 *literal = ResolveContext::find(node.vector4_inputs, input_name);
        if (literal == nullptr) {
          return false;
        }
        const float4 value = *literal;
        *components = {constant(value.x), constant(value.y), constant(value.z), constant(value.w)};
        return true;
      }
      ShaderOutput *xyz = lowered_output(link->second, nodes_by_name, lowered_nodes);
      ShaderOutput *w = lowered_vector4_w_output(link->second, nodes_by_name, lowered_nodes);
      if (xyz == nullptr || w == nullptr) {
        return false;
      }
      SeparateXYZNode *separate = graph->create_node<SeparateXYZNode>();
      graph->connect(xyz, separate->input("Vector"));
      (*components)[0].output = separate->output("X");
      (*components)[1].output = separate->output("Y");
      (*components)[2].output = separate->output("Z");
      (*components)[3].output = w;
      return true;
    };
    unordered_map<string, Matrix> runtime_matrices;
    std::function<bool(const Link &, Matrix *, int)> matrix_value;
    matrix_value = [&](const Link &link, Matrix *matrix, const int depth) -> bool {
      if (depth > 64) {
        return false;
      }
      const Node *const *source_entry = ResolveContext::find(nodes_by_name, link.source_node);
      if (source_entry == nullptr) {
        return false;
      }
      const Node &node = **source_entry;
      std::array<float, 16> folded{};
      if (matrix44_node_value(node, nodes_by_name, &folded)) {
        for (int i = 0; i < 16; i++) {
          (*matrix)[size_t(i)] = constant(folded[size_t(i)]);
        }
        return true;
      }
      if (const auto cached = runtime_matrices.find(node.name); cached != runtime_matrices.end()) {
        *matrix = cached->second;
        return true;
      }
      if (node.nodedef == creatematrix_vector3_matrix44_id) {
        /* Vector3 rows extend to [x y z 0] for in1..in3 and [x y z 1] for in4. */
        int row = 0;
        for (const char *name : {"in1", "in2", "in3", "in4"}) {
          std::array<Scalar, 4> components;
          const auto link = node.links.find(name);
          if (link == node.links.end()) {
            const float3 *row = ResolveContext::find(node.vector3_inputs, name);
            if (row == nullptr) {
              return false;
            }
            components = {constant(row->x), constant(row->y), constant(row->z), constant(0.0f)};
          }
          else {
            ShaderOutput *xyz = lowered_output(link->second, nodes_by_name, lowered_nodes);
            if (xyz == nullptr) {
              return false;
            }
            SeparateXYZNode *separate = graph->create_node<SeparateXYZNode>();
            graph->connect(xyz, separate->input("Vector"));
            components[0].output = separate->output("X");
            components[1].output = separate->output("Y");
            components[2].output = separate->output("Z");
          }
          components[3] = constant(row == 3 ? 1.0f : 0.0f);
          for (int col = 0; col < 4; col++) {
            (*matrix)[size_t(row * 4 + col)] = components[size_t(col)];
          }
          row++;
        }
      }
      else if (node.nodedef == creatematrix_vector4_matrix44_id) {
        int row = 0;
        for (const char *name : {"in1", "in2", "in3", "in4"}) {
          std::array<Scalar, 4> components;
          if (!vector4_components(node, name, &components)) {
            return false;
          }
          for (int col = 0; col < 4; col++) {
            (*matrix)[size_t(row * 4 + col)] = components[size_t(col)];
          }
          row++;
        }
      }
      else if (node.nodedef == invertmatrix_matrix44_id) {
        Matrix input;
        const auto in1 = node.links.find("in1");
        if (in1 == node.links.end() || !matrix_value(in1->second, &input, depth + 1)) {
          return false;
        }
        *matrix = general_inverse44<Scalar>(input, mul, add, sub, div);
      }
      else if (matrix44_arithmetic_is_runtime_elementwise(node.nodedef)) {
        /* Same element semantics as matrix44_literal_arithmetic_value():
         * row-major, multiply = in1 * in2, transpose swaps row/col. */
        const auto operand = [&](const char *name, Matrix *out) {
          const auto link = node.links.find(name);
          if (link != node.links.end()) {
            return matrix_value(link->second, out, depth + 1);
          }
          const auto literal = node.matrix44_inputs.find(name);
          if (literal == node.matrix44_inputs.end()) {
            return false;
          }
          for (int i = 0; i < 16; i++) {
            (*out)[size_t(i)] = constant(literal->second[size_t(i)]);
          }
          return true;
        };
        Matrix a;
        if (!operand("in1", &a)) {
          return false;
        }
        if (node.nodedef == transpose_matrix44_id) {
          for (int row = 0; row < 4; row++) {
            for (int col = 0; col < 4; col++) {
              (*matrix)[size_t(row * 4 + col)] = a[size_t(col * 4 + row)];
            }
          }
        }
        else {
          Matrix b;
          if (!operand("in2", &b)) {
            return false;
          }
          for (int row = 0; row < 4; row++) {
            for (int col = 0; col < 4; col++) {
              const size_t cell = size_t(row * 4 + col);
              if (node.nodedef == add_matrix44_id) {
                (*matrix)[cell] = add(a[cell], b[cell]);
              }
              else if (node.nodedef == subtract_matrix44_id) {
                (*matrix)[cell] = sub(a[cell], b[cell]);
              }
              else {
                Scalar sum = constant(0.0f);
                for (int k = 0; k < 4; k++) {
                  sum = add(sum, mul(a[size_t(row * 4 + k)], b[size_t(k * 4 + col)]));
                }
                (*matrix)[cell] = sum;
              }
            }
          }
        }
      }
      else {
        return false;
      }
      runtime_matrices.emplace(node.name, *matrix);
      return true;
    };
    for (const Node &node : source.nodes) {
      if (!transformmatrix_vector4_is_runtime(node, nodes_by_name)) {
        continue;
      }
      std::array<Scalar, 4> vector;
      Matrix matrix;
      bool ok = vector4_components(node, "in", &vector);
      if (ok) {
        if (const auto mat = node.links.find("mat"); mat != node.links.end()) {
          ok = matrix_value(mat->second, &matrix, 0);
        }
        else if (const std::array<float, 16> *literal = ResolveContext::find(
                     node.matrix44_inputs, "mat"))
        {
          for (int i = 0; i < 16; i++) {
            matrix[size_t(i)] = constant((*literal)[size_t(i)]);
          }
        }
        else {
          ok = false;
        }
      }
      if (!ok) {
        return ctx.fail("MaterialX node '" + node.name +
                    "' (ND_transformmatrix_vector4) has a runtime operand without a lowered "
                    "Vector4 component route");
      }
      ShaderNode *xyz = ctx.require_lowered(node.name, node);
      ShaderNode *w = ctx.require_lowered(node.name + ".W", node);
      if (xyz == nullptr || w == nullptr) {
        return false;
      }
      static const char *sockets[] = {"X", "Y", "Z"};
      for (int col = 0; col < 4; col++) {
        Scalar sum = constant(0.0f);
        for (int row = 0; row < 4; row++) {
          sum = add(sum, mul(vector[size_t(row)], matrix[size_t(row * 4 + col)]));
        }
        if (col < 3) {
          CombineXYZNode *combine = static_cast<CombineXYZNode *>(xyz);
          if (sum.output) {
            graph->connect(sum.output, combine->input(sockets[col]));
          }
          else if (col == 0) {
            combine->set_x(sum.value);
          }
          else if (col == 1) {
            combine->set_y(sum.value);
          }
          else {
            combine->set_z(sum.value);
          }
        }
        else if (sum.output) {
          graph->connect(sum.output, w->input("Value1"));
        }
        else {
          static_cast<MathNode *>(w)->set_value1(sum.value);
        }
      }
    }

    /* ND_transformmatrix_vector3M4 with a connected 'in' and/or a runtime
     * 'mat' (see transformmatrix_vector3m4_is_runtime()): out[col] = sum_row
     * [x, y, z, 1][row] * M[row*4+col] for col 0..2, exactly the homogeneous
     * point transform transformmatrix_vector3_value() folds for a literal
     * 'in' (MaterialX 1.39.4 genglsl mx_transformmatrix_vector3M4:
     * (transform * vec4(val, 1.0)).xyz, no divide by w). A runtime 'mat' is
     * built by matrix_value() (creatematrix rows, inverse, element-wise
     * arithmetic); static cells fold to constants. */
    for (const Node &node : source.nodes) {
      if (!transformmatrix_vector3m4_is_runtime(node, nodes_by_name)) {
        continue;
      }
      std::array<Scalar, 4> vector = {
          constant(0.0f), constant(0.0f), constant(0.0f), constant(1.0f)};
      bool ok = true;
      if (const auto in = node.links.find("in"); in != node.links.end()) {
        ShaderOutput *xyz = lowered_output(in->second, nodes_by_name, lowered_nodes);
        ok = xyz != nullptr;
        if (ok) {
          SeparateXYZNode *separate = graph->create_node<SeparateXYZNode>();
          graph->connect(xyz, separate->input("Vector"));
          vector[0] = Scalar{separate->output("X")};
          vector[1] = Scalar{separate->output("Y")};
          vector[2] = Scalar{separate->output("Z")};
        }
      }
      else if (const float3 *in_literal = ResolveContext::find(node.vector3_inputs, "in")) {
        vector[0] = constant(in_literal->x);
        vector[1] = constant(in_literal->y);
        vector[2] = constant(in_literal->z);
      }
      else {
        ok = false;
      }
      Matrix matrix;
      if (ok) {
        if (const auto mat = node.links.find("mat"); mat != node.links.end()) {
          ok = matrix_value(mat->second, &matrix, 0);
        }
        else if (const std::array<float, 16> *literal = ResolveContext::find(
                     node.matrix44_inputs, "mat"))
        {
          for (int i = 0; i < 16; i++) {
            matrix[size_t(i)] = constant((*literal)[size_t(i)]);
          }
        }
        else {
          ok = false;
        }
      }
      if (!ok) {
        return ctx.fail("MaterialX node '" + node.name +
                    "' (ND_transformmatrix_vector3M4) has a runtime operand without a lowered "
                    "vector3 or Matrix44 route");
      }
      CombineXYZNode *combine = static_cast<CombineXYZNode *>(
          ctx.require_lowered(node.name, node));
      if (combine == nullptr) {
        return false;
      }
      static const char *sockets[] = {"X", "Y", "Z"};
      for (int col = 0; col < 3; col++) {
        Scalar sum = constant(0.0f);
        for (int row = 0; row < 4; row++) {
          sum = add(sum, mul(vector[size_t(row)], matrix[size_t(row * 4 + col)]));
        }
        if (sum.output) {
          graph->connect(sum.output, combine->input(sockets[col]));
        }
        else if (col == 0) {
          combine->set_x(sum.value);
        }
        else if (col == 1) {
          combine->set_y(sum.value);
        }
        else {
          combine->set_z(sum.value);
        }
      }
    }

    /* ND_determinant_matrix44 over a connected Matrix44 (see
     * matrix44_consumer_is_runtime()): first-row cofactor expansion of the
     * row-major matrix, term for term as determinant_matrix44_value(), so a
     * static source folds to the same constant the literal path produces. */
    for (const Node &node : source.nodes) {
      if (!matrix44_consumer_is_runtime(node)) {
        continue;
      }
      Matrix matrix;
      const auto in = node.links.find("in");
      if (in == node.links.end() || !matrix_value(in->second, &matrix, 0)) {
        return ctx.fail("MaterialX node '" + node.name +
                    "' (ND_determinant_matrix44) has a runtime Matrix44 operand without a "
                    "lowered component route");
      }
      const auto det33 = [&](const std::array<Scalar, 9> &m) {
        return add(sub(mul(m[0], sub(mul(m[4], m[8]), mul(m[5], m[7]))),
                       mul(m[1], sub(mul(m[3], m[8]), mul(m[5], m[6])))),
                   mul(m[2], sub(mul(m[3], m[7]), mul(m[4], m[6]))));
      };
      const auto minor3 = [&](const int skip_col) {
        std::array<Scalar, 9> minor;
        int dst = 0;
        for (int row = 1; row < 4; row++) {
          for (int col = 0; col < 4; col++) {
            if (col != skip_col) {
              minor[size_t(dst++)] = matrix[size_t(row * 4 + col)];
            }
          }
        }
        return det33(minor);
      };
      const Scalar det = sub(add(sub(mul(matrix[0], minor3(0)), mul(matrix[1], minor3(1))),
                                 mul(matrix[2], minor3(2))),
                             mul(matrix[3], minor3(3)));
      MathNode *result = static_cast<MathNode *>(ctx.require_lowered(node.name, node));
      if (result == nullptr) {
        return false;
      }
      if (det.output) {
        graph->connect(det.output, result->input("Value1"));
      }
      else {
        result->set_value1(det.value);
      }
    }

    /* Runtime Matrix33 consumers (see matrix33_runtime_source_valid()):
     * MaterialX row vector times row-major 3x3, out[col] = sum_row
     * v[row] * M[row*3+col]; vector2M3 uses the homogeneous [x y 1] row;
     * determinant is the 3x3 cofactor expansion. */
    using Matrix9 = std::array<Scalar, 9>;
    unordered_map<string, Matrix9> runtime_matrices33;
    /* inverse = adjugate / determinant (MaterialX mx_inverse). */
    const auto inverse33 = [&](const Matrix9 &a) {
      const auto cofactor = [&](const int r0, const int c0, const int r1, const int c1) {
        return sub(mul(a[size_t(r0 * 3 + c0)], a[size_t(r1 * 3 + c1)]),
                   mul(a[size_t(r0 * 3 + c1)], a[size_t(r1 * 3 + c0)]));
      };
      const Scalar c00 = cofactor(1, 1, 2, 2);
      const Scalar c01 = cofactor(1, 2, 2, 0);
      const Scalar c02 = cofactor(1, 0, 2, 1);
      const Scalar det = add(add(mul(a[0], c00), mul(a[1], c01)), mul(a[2], c02));
      const Scalar adjugate[9] = {c00,
                                  cofactor(0, 2, 2, 1),
                                  cofactor(0, 1, 1, 2),
                                  c01,
                                  cofactor(0, 0, 2, 2),
                                  cofactor(0, 2, 1, 0),
                                  c02,
                                  cofactor(0, 1, 2, 0),
                                  cofactor(0, 0, 1, 1)};
      Matrix9 inverse;
      for (int i = 0; i < 9; i++) {
        inverse[size_t(i)] = div(adjugate[i], det);
      }
      return inverse;
    };
    std::function<bool(const Link &, Matrix9 *, int)> matrix33_runtime_value;
    matrix33_runtime_value = [&](const Link &link, Matrix9 *matrix, const int depth) -> bool {
      if (depth > 64) {
        return false;
      }
      const Node *const *source_entry = ResolveContext::find(nodes_by_name, link.source_node);
      if (source_entry == nullptr) {
        return false;
      }
      const Node &node = **source_entry;
      std::array<float, 9> folded{};
      if (matrix33_node_value(node, nodes_by_name, &folded)) {
        for (int i = 0; i < 9; i++) {
          (*matrix)[size_t(i)] = constant(folded[size_t(i)]);
        }
        return true;
      }
      if (const auto cached = runtime_matrices33.find(node.name);
          cached != runtime_matrices33.end())
      {
        *matrix = cached->second;
        return true;
      }
      if (is_creatematrix_matrix33(node.nodedef)) {
        int row = 0;
        for (const char *name : {"in1", "in2", "in3"}) {
          const auto row_link = node.links.find(name);
          if (row_link == node.links.end()) {
            const float3 *row_value = ResolveContext::find(node.vector3_inputs, name);
            if (row_value == nullptr) {
              return false;
            }
            (*matrix)[size_t(row * 3 + 0)] = constant(row_value->x);
            (*matrix)[size_t(row * 3 + 1)] = constant(row_value->y);
            (*matrix)[size_t(row * 3 + 2)] = constant(row_value->z);
          }
          else {
            ShaderOutput *xyz = lowered_output(row_link->second, nodes_by_name, lowered_nodes);
            if (xyz == nullptr) {
              return false;
            }
            SeparateXYZNode *separate = graph->create_node<SeparateXYZNode>();
            graph->connect(xyz, separate->input("Vector"));
            (*matrix)[size_t(row * 3 + 0)].output = separate->output("X");
            (*matrix)[size_t(row * 3 + 1)].output = separate->output("Y");
            (*matrix)[size_t(row * 3 + 2)].output = separate->output("Z");
          }
          row++;
        }
      }
      else if (node.nodedef == invertmatrix_matrix33_id || node.nodedef == transpose_matrix33_id) {
        Matrix9 a;
        const auto in1 = node.links.find("in1");
        if (in1 == node.links.end() || !matrix33_runtime_value(in1->second, &a, depth + 1)) {
          return false;
        }
        if (node.nodedef == transpose_matrix33_id) {
          for (int row = 0; row < 3; row++) {
            for (int col = 0; col < 3; col++) {
              (*matrix)[size_t(row * 3 + col)] = a[size_t(col * 3 + row)];
            }
          }
        }
        else {
          *matrix = inverse33(a);
        }
      }
      else if (node.nodedef == divide_matrix33_id) {
        /* MaterialX 1.39.4 genglsl IM_divide_matrix33 is
         * mx_inverse(in2) * in1 (column-major GLSL) = in1 * inverse(in2) in
         * the row-major row-vector convention, as the static fold
         * (matrix33_literal_arithmetic_value()) computes it. */
        Matrix9 operands[2];
        int index = 0;
        for (const char *name : {"in1", "in2"}) {
          const auto operand = node.links.find(name);
          if (operand == node.links.end()) {
            const std::array<float, 9> *literal = ResolveContext::find(node.matrix33_inputs,
                                                                       name);
            if (literal == nullptr) {
              return false;
            }
            for (int i = 0; i < 9; i++) {
              operands[index][size_t(i)] = constant((*literal)[size_t(i)]);
            }
          }
          else if (!matrix33_runtime_value(operand->second, &operands[index], depth + 1)) {
            return false;
          }
          index++;
        }
        const Matrix9 inverse = inverse33(operands[1]);
        for (int row = 0; row < 3; row++) {
          for (int col = 0; col < 3; col++) {
            Scalar sum = constant(0.0f);
            for (int k = 0; k < 3; k++) {
              sum = add(sum, mul(operands[0][size_t(row * 3 + k)], inverse[size_t(k * 3 + col)]));
            }
            (*matrix)[size_t(row * 3 + col)] = sum;
          }
        }
      }
      else {
        return false;
      }
      runtime_matrices33.emplace(node.name, *matrix);
      return true;
    };
    for (const Node &node : source.nodes) {
      if (!matrix33_consumer_is_runtime(node, nodes_by_name)) {
        continue;
      }
      Matrix9 matrix;
      const char *matrix_input = node.nodedef == determinant_matrix33_id ? "in" : "mat";
      bool ok = true;
      if (const auto mat = node.links.find(matrix_input); mat != node.links.end()) {
        ok = matrix33_runtime_value(mat->second, &matrix, 0);
      }
      else if (const std::array<float, 9> *literal = ResolveContext::find(node.matrix33_inputs,
                                                                          matrix_input))
      {
        for (int i = 0; i < 9; i++) {
          matrix[size_t(i)] = constant((*literal)[size_t(i)]);
        }
      }
      else {
        ok = false;
      }
      if (!ok) {
        return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                    ") has a runtime Matrix33 operand without a lowered component route");
      }
      if (node.nodedef == determinant_matrix33_id) {
        const Scalar det = add(
            add(mul(matrix[0], sub(mul(matrix[4], matrix[8]), mul(matrix[5], matrix[7]))),
                mul(matrix[1], sub(mul(matrix[5], matrix[6]), mul(matrix[3], matrix[8])))),
            mul(matrix[2], sub(mul(matrix[3], matrix[7]), mul(matrix[4], matrix[6]))));
        MathNode *result = static_cast<MathNode *>(ctx.require_lowered(node.name, node));
        if (result == nullptr) {
          return false;
        }
        if (det.output) {
          graph->connect(det.output, result->input("Value1"));
        }
        else {
          result->set_value1(det.value);
        }
        continue;
      }
      const bool vector2 = node.nodedef == transformmatrix_vector2m3_id;
      std::array<Scalar, 3> vector;
      if (const auto in = node.links.find("in"); in != node.links.end()) {
        ShaderOutput *xyz = lowered_output(in->second, nodes_by_name, lowered_nodes);
        if (xyz == nullptr) {
          return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                      ") has a connected 'in' without a lowered vector route");
        }
        SeparateXYZNode *separate = graph->create_node<SeparateXYZNode>();
        graph->connect(xyz, separate->input("Vector"));
        vector = {Scalar{separate->output("X")},
                  Scalar{separate->output("Y")},
                  vector2 ? constant(1.0f) : Scalar{separate->output("Z")}};
      }
      else if (vector2) {
        const float2 *in_literal = ResolveContext::find(node.vector2_inputs, "in");
        if (in_literal == nullptr) {
          return false;
        }
        vector = {constant(in_literal->x), constant(in_literal->y), constant(1.0f)};
      }
      else {
        const float3 *in_literal = ResolveContext::find(node.vector3_inputs, "in");
        if (in_literal == nullptr) {
          return false;
        }
        vector = {constant(in_literal->x), constant(in_literal->y), constant(in_literal->z)};
      }
      CombineXYZNode *combine = static_cast<CombineXYZNode *>(
          ctx.require_lowered(node.name, node));
      if (combine == nullptr) {
        return false;
      }
      static const char *sockets[] = {"X", "Y", "Z"};
      for (int col = 0; col < (vector2 ? 2 : 3); col++) {
        Scalar sum = constant(0.0f);
        for (int row = 0; row < 3; row++) {
          sum = add(sum, mul(vector[size_t(row)], matrix[size_t(row * 3 + col)]));
        }
        if (sum.output) {
          graph->connect(sum.output, combine->input(sockets[col]));
        }
        else if (col == 0) {
          combine->set_x(sum.value);
        }
        else if (col == 1) {
          combine->set_y(sum.value);
        }
        else {
          combine->set_z(sum.value);
        }
      }
    }
  }
  return true;
}


void register_core_matrix_nodedefs(NodeDefRegistry &registry)
{
  /* All 25 ids share the fused creation handler (runtime adapters first, in
   * the hoisted order, then the literal arms) and the per-type resolver; no
   * connect branch existed for any of them (the runtime post-pass wires the
   * runtime forms), so lower_connect stays null and the ids fall through the
   * connection chain unchanged, exactly as before. */
  NodeDefHandlers handlers;
  handlers.lower_create = lower_create_matrix;
  handlers.resolve_output = resolve_output_matrix;

  handlers.validate = validate_matrix_literal_arithmetic;
  for (const char *id : {add_matrix33_id,
                         add_matrix33fa_id,
                         add_matrix44_id,
                         add_matrix44fa_id,
                         subtract_matrix33_id,
                         subtract_matrix33fa_id,
                         subtract_matrix44_id,
                         subtract_matrix44fa_id,
                         multiply_matrix33_id,
                         multiply_matrix44_id,
                         divide_matrix33_id,
                         divide_matrix44_id,
                         transpose_matrix33_id,
                         transpose_matrix44_id,
                         invertmatrix_matrix33_id,
                         invertmatrix_matrix44_id})
  {
    registry.add(id, handlers);
  }

  handlers.validate = validate_creatematrix;
  for (const char *id : {creatematrix_vector3_matrix33_id,
                         creatematrix_vector3_matrix44_id,
                         creatematrix_vector4_matrix44_id})
  {
    registry.add(id, handlers);
  }

  handlers.validate = validate_transformmatrix;
  for (const char *id : {transformmatrix_vector2m3_id,
                         transformmatrix_vector3_id,
                         transformmatrix_vector3m4_id})
  {
    registry.add(id, handlers);
  }
  /* D2: reset the per-id sidecar hook after the id that owns it. */
  handlers.lowered_vector4_w = lowered_transformmatrix_vector4_w;
  registry.add(transformmatrix_vector4_id, handlers);
  handlers.lowered_vector4_w = nullptr;

  handlers.validate = validate_determinant_matrix;
  for (const char *id : {determinant_matrix33_id, determinant_matrix44_id}) {
    registry.add(id, handlers);
  }
}


void register_core_normalmap_nodedefs(NodeDefRegistry &registry)
{
  NodeDefHandlers handlers;
  handlers.validate = validate_normalmap;
  handlers.lower_create = lower_create_normalmap;
  handlers.lower_connect = lower_connect_normalmap;
  handlers.resolve_output = resolve_output_normalmap;
  for (const char *id : {normalmap_float_id, normalmap_vector2_id}) {
    registry.add(id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
