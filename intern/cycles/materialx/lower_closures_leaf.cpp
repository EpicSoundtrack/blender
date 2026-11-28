/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/graph.h"
#include "materialx/nodedef_families.h"
#include "materialx/nodedef_registry.h"

#include <algorithm>
#include <cmath>

#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "scene/shader_nodes_materialx.h"
#include "util/set.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* Leaf closure producers: the direct pbrlib BSDF leaves, the hair leaf, the
 * exact generalized-schlick conductor subset, and the directly lowered LAMA
 * leaf BSDFs (the LAMA family migrates with the closure surface as one unit;
 * every LAMA leaf branch below is fused with its non-LAMA closure twin). */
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
constexpr const char *lama_sss_id = "ND_lama_sss";
constexpr const char *lama_sheen_id = "ND_lama_sheen";
constexpr const char *lama_conductor_id = "ND_lama_conductor";
constexpr const char *lama_iridescence_id = "ND_lama_iridescence";

/* graph.cpp's is_lama_leaf_bsdf, renamed on move: usdshade_reader.cpp carries
 * a same-named file-static with DIFFERENT membership (six ids, adding
 * conductor + iridescence) that stays there with the closure walker spine.
 * This four-id variant is the direct-lowered LAMA leaf set. */
bool is_lama_direct_leaf_bsdf(const string &nodedef)
{
  return nodedef == lama_diffuse_id || nodedef == lama_translucent_id || nodedef == lama_sss_id ||
         nodedef == lama_sheen_id;
}

bool is_lama_microfacet_surface_bsdf(const string &nodedef)
{
  return nodedef == lama_conductor_id || nodedef == lama_iridescence_id;
}

/* MaterialX shadergen references M_FLOAT_EPS for dielectric alpha clamping;
 * stdlib/genglsl/lib/mx_math.glsl defines that value as 1e-8. */
constexpr float materialx_shadergen_float_eps = 1.0e-8f;
constexpr float lama_iridescence_alpha_floor = 1.0e-6f;

bool is_direct_bsdf_producer(const string &nodedef)
{
  return nodedef == burley_diffuse_bsdf_id || nodedef == oren_nayar_diffuse_bsdf_id ||
         nodedef == translucent_bsdf_id || nodedef == sheen_bsdf_id ||
         nodedef == subsurface_bsdf_id || nodedef == conductor_bsdf_id ||
         nodedef == dielectric_bsdf_id || is_lama_direct_leaf_bsdf(nodedef);
}

bool is_bsdf_producer(const string &nodedef)
{
  return is_direct_bsdf_producer(nodedef) || nodedef == chiang_hair_bsdf_id;
}

float chiang_longitudinal_variance_from_roughness(const float roughness)
{
  return sqr(0.726f * roughness + 0.812f * sqr(roughness) + 3.700f * std::pow(roughness, 20.0f));
}

float chiang_azimuthal_scale_from_roughness(const float roughness)
{
  return 0.265f * roughness + 1.194f * sqr(roughness) + 5.372f * std::pow(roughness, 22.0f);
}

float invert_monotonic_roughness(const float target, float (*fn)(float))
{
  float lo = 0.001f;
  float hi = 1.0f;
  for (int i = 0; i < 32; ++i) {
    const float mid = 0.5f * (lo + hi);
    if (fn(mid) < target) {
      lo = mid;
    }
    else {
      hi = mid;
    }
  }
  return 0.5f * (lo + hi);
}

/* File-local copy: graph.cpp keeps its finite_float2 for the staying
 * latlongimage validate branch. */
bool finite_float2(const float2 &value)
{
  return std::isfinite(value.x) && std::isfinite(value.y);
}

struct ConductorAlphaControls {
  float roughness;
  float anisotropy;
  float rotation;
};

bool conductor_alpha_controls(const float2 alpha, ConductorAlphaControls *controls = nullptr)
{
  /* MaterialX passes physical alphas in authored order. Metallic transports
   * them directly; legacy perceptual controls remain diagnostic/default data. */
  if (!finite_float2(alpha) || alpha.x <= 0.0f || alpha.y <= 0.0f || alpha.x > 1.0f ||
      alpha.y > 1.0f)
  {
    return false;
  }
  const float larger = max(alpha.x, alpha.y);
  const float smaller = min(alpha.x, alpha.y);
  const float ratio = smaller / larger;
  if (controls != nullptr) {
    controls->roughness = std::sqrt(std::sqrt(alpha.x * alpha.y));
    controls->anisotropy = (1.0f - ratio) / 0.9f;
    controls->rotation = 0.0f;
  }
  return true;
}

bool glass_alpha_subset_ok(const float2 alpha)
{
  if (!finite_float2(alpha)) {
    return false;
  }
  /* Preserve the established isotropic floor/clamp behavior. Unequal physical
   * axes admit the full SDK [0,1] range, without a perceptual aspect-ratio cap. */
  return alpha.x == alpha.y ||
         (alpha.x >= 0.0f && alpha.y >= 0.0f && alpha.x <= 1.0f && alpha.y <= 1.0f);
}

void configure_materialx_glass(ShaderGraph *graph,
                               MaterialXGlassBsdfNode *glass,
                               const Node &node,
                               const float2 alpha,
                               const float alpha_floor,
                               const char *tangent_name,
                               const float rotation)
{
  const float alpha_x = std::clamp(alpha.x, alpha_floor, 1.0f);
  const float alpha_y = std::clamp(alpha.y, alpha_floor, 1.0f);
  glass->set_alpha_x(alpha_x);
  glass->set_alpha_y(alpha_y);
  glass->set_roughness(std::sqrt(alpha_x));
  /* SDK MDL/GLSL rotation matrices consume scalar columns, reversing their
   * row-spelled Rodrigues coefficients. Lama's negative angle therefore
   * composes to the positive authored rotation in the native frame. */
  float cycles_rotation = std::fmod(rotation, 1.0f);
  if (cycles_rotation < 0.0f) {
    cycles_rotation += 1.0f;
  }
  glass->set_rotation(cycles_rotation);
  if (const auto tangent = node.vector3_inputs.find(tangent_name);
      tangent != node.vector3_inputs.end())
  {
    glass->set_tangent(tangent->second);
  }
  else if (!node.links.contains(tangent_name) && alpha_x != alpha_y) {
    TangentNode *default_tangent = graph->create_node<TangentNode>();
    default_tangent->name = node.name + "." + tangent_name;
    default_tangent->set_direction_type(NODE_TANGENT_UVMAP);
    graph->connect(default_tangent->output("Tangent"), glass->input("Tangent"));
  }
}

bool approx_equal(const float a, const float b, const float eps = 1.0e-5f)
{
  return fabsf(a - b) <= eps * max(max(fabsf(a), fabsf(b)), 1.0f);
}

bool is_default_white(const float3 &value)
{
  return value.x == 1.0f && value.y == 1.0f && value.z == 1.0f;
}

/* ND_lama_diffuse energyCompensation: only the literal end points 0 and 1 (see the
 * oren_nayar/lama_diffuse comment in the validate handler). isfinite first: under
 * fast-math a NaN can compare equal to 0. */
bool lama_diffuse_energy_compensation_ok(const float value)
{
  return std::isfinite(value) && (value == 0.0f || value == 1.0f);
}

/* energyCompensation 0 selects MaterialX's uncompensated oren_nayar lobe;
 * Cycles' Oren-Nayar closure is always energy-compensated
 * (kernel/closure/bsdf_oren_nayar.h), so 0 is admitted only where both lobes are
 * Lambert: a literal (or unauthored, nodedef default 0) roughness of exactly 0.
 * Callers refuse a linked roughness separately. */
bool lama_diffuse_energy_compensation_zero_ok(const Node &node)
{
  const auto energy = node.inputs.find("energyCompensation");
  if (energy == node.inputs.end() || energy->second != 0.0f) {
    return true;
  }
  const auto roughness = node.inputs.find("roughness");
  return !node.links.contains("roughness") &&
         (roughness == node.inputs.end() || roughness->second == 0.0f);
}

bool chiang_roughness_subset_ok(const Node &node)
{
  const bool explicit_r = node.vector2_inputs.contains("roughness_R");
  const bool explicit_tt = node.vector2_inputs.contains("roughness_TT");
  const bool explicit_trt = node.vector2_inputs.contains("roughness_TRT");
  if (explicit_r != explicit_tt || explicit_r != explicit_trt) {
    return false;
  }
  if (!explicit_r) {
    /* All three absent: the MaterialX nodedef defaults R=(0.1,0.1),
     * TT=(0.05,0.05), TRT=(0.2,0.2) (variance-domain v and azimuthal s, see
     * mx_chiang_hair_roughness). Cycles derives TT/TRT from R with fixed
     * ratios v*0.25 / v*4 and one shared radial roughness, so the default is
     * lowered from roughness_R as a documented APPROXIMATION: TT/TRT
     * longitudinal variance land at 0.025/0.4 instead of 0.05/0.2 and the
     * azimuthal widths of TT/TRT follow R. Explicitly authored triples must
     * still follow the Cycles ratios exactly (below). */
    return true;
  }
  const float2 *roughness_r = ValidateContext::find(node.vector2_inputs, "roughness_R");
  const float2 *roughness_tt = ValidateContext::find(node.vector2_inputs, "roughness_TT");
  const float2 *roughness_trt = ValidateContext::find(node.vector2_inputs, "roughness_TRT");
  if (roughness_r == nullptr || roughness_tt == nullptr || roughness_trt == nullptr) {
    return false;
  }
  if (!finite_float2(*roughness_r) || !finite_float2(*roughness_tt) ||
      !finite_float2(*roughness_trt))
  {
    return false;
  }
  /* The MaterialX->USD conversion authors every nodedef default explicitly,
   * so the exact default triple is the same documented approximation as the
   * all-absent case above. */
  if (roughness_r->x == 0.1f && roughness_r->y == 0.1f && roughness_tt->x == 0.05f &&
      roughness_tt->y == 0.05f && roughness_trt->x == 0.2f && roughness_trt->y == 0.2f)
  {
    return true;
  }
  /* MaterialX's chiang_hair_bsdf accepts independent post-remap
   * longitudinal/azimuthal roughness per lobe. Cycles' Chiang closure, as
   * exposed through PrincipledHairBsdfNode, has one longitudinal roughness,
   * one radial roughness, and hard-coded lobe variance ratios:
   *   R=m0_roughness, TT=0.25*v, TRT=4*v
   * (kernel/closure/bsdf_principled_hair_chiang.h). The only honest native
   * subset is therefore MaterialX data that already follows those exact
   * ratios and uses one shared azimuthal scale. */
  return approx_equal(roughness_tt->x, 0.25f * roughness_r->x) &&
         approx_equal(roughness_trt->x, 4.0f * roughness_r->x) &&
         approx_equal(roughness_tt->y, roughness_r->y) &&
         approx_equal(roughness_trt->y, roughness_r->y);
}

/* ND_sheen_bsdf `mode` -> Cycles SheenBsdfNode distribution.
 *
 * "zeltner" (Zeltner/Burley/Chiang 2022 LTC volumetric sheen) IS Cycles'
 * "microfiber" CLOSURE_BSDF_SHEEN_ID -- exact.
 *
 * "conty_kulla" (MaterialX's DEFAULT; Conty & Kulla 2017, "Production
 * Friendly Microfacet Sheen BRDF": a sin^(1/r) "Charlie" microfacet
 * distribution with a fitted shadowing term) has no Cycles closure. It is
 * lowered to "microfiber" with a REMAPPED roughness, see graph.cpp's
 * sheen_conty_kulla_microfiber_roughness(). The two models do not share a
 * roughness scale: at the same r, microfiber's directional albedo is far below
 * Conty-Kulla's (r = 0.1369, NdotV 1/0.7/0.5/0.3/0.1: Conty-Kulla
 * 0.017/0.081/0.174/0.357/0.772 (MaterialX fit), Cycles microfiber table
 * 0.000/0.000/0.000/0.002/0.145), so passing r through rendered ND_lama_sheen
 * ~41x too dark (measured 2026-11-16). Any other mode string fails closed. */
bool sheen_mode_supported(const string &mode)
{
  return mode == "zeltner" || mode == "conty_kulla";
}

/* True when an ND_sheen_bsdf / ND_lama_sheen lowers through the Conty-Kulla
 * remap: ND_sheen_bsdf with mode "conty_kulla" or no mode (the NodeDef
 * default), and ND_lama_sheen, whose reference nodegraph (bxdf/lama/
 * lama_sheen.mtlx) uses a mode-less sheen_bsdf leaf. mode "zeltner" IS Cycles
 * microfiber and keeps the authored roughness unchanged. */
bool sheen_uses_conty_kulla(const Node &node)
{
  const auto mode = node.string_inputs.find("mode");
  return mode == node.string_inputs.end() || mode->second != "zeltner";
}

/* Cycles microfiber roughness for an ND_sheen_bsdf / ND_lama_sheen whose
 * roughness is not linked: the NodeDef default when unauthored (0.3 / 0.1),
 * LAMA's reference remap pow(0.9 * r + 0.1, 2), then the Conty-Kulla remap
 * unless mode is "zeltner". The Conty-Kulla fit itself stays in graph.cpp
 * (the standard_surface and gltf lowerings consume it too) and is reached
 * through its core_ forwarder. */
float sheen_microfiber_literal_roughness(const Node &node)
{
  const bool lama = node.nodedef == lama_sheen_id;
  const float *roughness_value = LowerContext::find(node.inputs, "roughness");
  float roughness = roughness_value != nullptr ? *roughness_value : (lama ? 0.1f : 0.3f);
  if (lama) {
    roughness = sqr(0.9f * roughness + 0.1f);
  }
  return sheen_uses_conty_kulla(node) ? core_sheen_conty_kulla_microfiber_roughness(roughness) :
                                        roughness;
}

/* ---------------------------------------------------------------------- */
/* validate() handler. One handler for the whole leaf family: the branch
 * sequence below reproduces the god chain's branch order and head conditions
 * for these ids exactly (schlick -> guarded chiang -> guarded direct-leaf ->
 * guarded LAMA microfacet -> is_bsdf_producer -> the chain's trailing
 * unsupported-node rejection). */

bool validate_closures_leaf(const Node &node, const ValidateContext &ctx)
{
  /* ND_generalized_schlick_bsdf as a generic <surface> closure.
   * MaterialX 1.39 (pbrlib/genglsl/lib/mx_microfacet_specular.glsl
   * mx_fresnel_hoffman_schlick) evaluates
   *   F(x) = mix(F0, F90, (1-x)^e) - a*x*(1-x)^6,
   *   a = mix(F0, F90, (6/7)^e) * (1 - F82) / ((1/7)*(6/7)^6)
   * with GGX. Cycles' F82-tint conductor (MaterialXMetallicBsdfNode,
   * CLOSURE_BSDF_F82_CONDUCTOR; kernel/closure/bsdf_util.h fresnel_f82 /
   * fresnel_f82tint_B) is F_schlick(F0, F90 = 1, e = 5) - B*x*(1-x)^6 with B
   * solved so F(1/7) = F_schlick(1/7) * tint -- the identical expression when
   * F90 = 1 and e = 5, with tint = color82. Admitted therefore only as that
   * exact subset: literal color0/color82 in [0,1] (Cycles saturates both),
   * color90 = (1,1,1), exponent = 5, scatter_mode "R", distribution ggx,
   * no thin film, literal weight in [0,1], GGX alphas accepted by
   * conductor_alpha_controls(); normal may be linked, tangent literal only.
   * GGX multiple-scattering energy compensation is implementation specific
   * (MaterialX analytic fit vs. Cycles multi-GGX tables) in both renderers. */
  if (node.nodedef == generalized_schlick_bsdf_id) {
    const auto output = node.outputs.find("out");
    const auto in_unit = [&](const float3 &c) {
      return ctx.finite(c) && c.x >= 0.0f && c.y >= 0.0f && c.z >= 0.0f && c.x <= 1.0f &&
             c.y <= 1.0f && c.z <= 1.0f;
    };
    const auto color_ok = [&](const char *name) {
      const auto it = node.color3_inputs.find(name);
      return it == node.color3_inputs.end() || in_unit(it->second);
    };
    const auto float_is = [&](const char *name, const float value) {
      const auto it = node.inputs.find(name);
      return it == node.inputs.end() || it->second == value;
    };
    const auto string_is = [&](const char *name, const char *value) {
      const auto it = node.string_inputs.find(name);
      return it == node.string_inputs.end() || it->second == value;
    };
    const auto normal = node.links.find("normal");
    const auto roughness = node.vector2_inputs.find("roughness");
    const float *weight_value = ctx.find(node.inputs, "weight");
    const float weight = weight_value != nullptr ? *weight_value : 1.0f;
    const auto color90 = node.color3_inputs.find("color90");
    const float *thinfilm_ior_value = ctx.find(node.inputs, "thinfilm_ior");
    bool ok = output != node.outputs.end() && output->second == Type::SurfaceShader &&
              node.outputs.size() == 1 && color_ok("color0") && color_ok("color82") &&
              (color90 == node.color3_inputs.end() || is_default_white(color90->second)) &&
              float_is("exponent", 5.0f) && float_is("thinfilm_thickness", 0.0f) &&
              std::isfinite(weight) && weight >= 0.0f && weight <= 1.0f &&
              (thinfilm_ior_value == nullptr || std::isfinite(*thinfilm_ior_value)) &&
              string_is("scatter_mode", "R") && string_is("distribution", "ggx") &&
              (roughness == node.vector2_inputs.end() ||
               conductor_alpha_controls(roughness->second)) &&
              (normal == node.links.end() ||
               (normal->second.type == Type::Vector3 &&
                ctx.valid_link(normal->second, Type::Vector3))) &&
              node.links.size() == size_t(normal != node.links.end()) &&
              node.int_inputs.empty() && node.float4_inputs.empty() &&
              node.vector4_inputs.empty() && node.matrix33_inputs.empty() &&
              node.matrix44_inputs.empty() && node.asset_inputs.empty();
    for (const auto &[name, value] : node.inputs) {
      ok = ok && (name == "weight" || name == "exponent" || name == "thinfilm_thickness" ||
                  name == "thinfilm_ior");
    }
    for (const auto &[name, value] : node.color3_inputs) {
      ok = ok && (name == "color0" || name == "color82" || name == "color90");
    }
    for (const auto &[name, value] : node.vector2_inputs) {
      ok = ok && name == "roughness";
    }
    for (const auto &[name, value] : node.vector3_inputs) {
      ok = ok && (name == "normal" || name == "tangent") && ctx.finite(value);
    }
    for (const auto &[name, value] : node.string_inputs) {
      ok = ok && (name == "scatter_mode" || name == "distribution");
    }
    if (!ok) {
      return false;
    }
    return true;
  }
  const Type *out_type = ctx.find(node.outputs, "out");
  if (node.nodedef == chiang_hair_bsdf_id && out_type != nullptr &&
      *out_type == Type::SurfaceShader)
  {
    const auto output = node.outputs.find("out");
    const float *ior_value = ctx.find(node.inputs, "ior");
    const float *cuticle_value = ctx.find(node.inputs, "cuticle_angle");
    const float3 *absorption_value = ctx.find(node.vector3_inputs, "absorption_coefficient");
    const bool has_ior = ior_value != nullptr;
    const bool has_cuticle = cuticle_value != nullptr;
    const bool has_absorption = absorption_value != nullptr;
    /* A literal normal is admitted and unused (Cycles' hair frame comes from the
     * curve). A LINKED normal is refused: PrincipledHairBsdfNode has no Normal socket
     * (scene/shader_nodes.cpp), so there is nothing to connect it to. */
    const bool has_normal = node.vector3_inputs.contains("normal");
    const float3 *tint_r_value = ctx.find(node.color3_inputs, "tint_R");
    const float3 *tint_tt_value = ctx.find(node.color3_inputs, "tint_TT");
    const float3 *tint_trt_value = ctx.find(node.color3_inputs, "tint_TRT");
    const float3 tint_r = tint_r_value != nullptr ? *tint_r_value : make_float3(1.0f, 1.0f, 1.0f);
    const float3 tint_tt = tint_tt_value != nullptr ? *tint_tt_value :
                                                      make_float3(1.0f, 1.0f, 1.0f);
    const float3 tint_trt = tint_trt_value != nullptr ? *tint_trt_value :
                                                        make_float3(1.0f, 1.0f, 1.0f);
    const auto absorption = node.links.find("absorption_coefficient");
    const bool ok =
        output != node.outputs.end() && output->second == Type::SurfaceShader &&
        node.outputs.size() == 1 && (!has_ior || std::isfinite(*ior_value)) &&
        (!has_cuticle || std::isfinite(*cuticle_value)) &&
        (!has_absorption || ctx.finite(*absorption_value)) && !node.links.contains("normal") &&
        (absorption == node.links.end() ||
         (absorption->second.type == Type::Vector3 &&
          ctx.valid_link(absorption->second, Type::Vector3))) &&
        !node.links.contains("curve_direction") && !node.links.contains("tint_R") &&
        !node.links.contains("tint_TT") && !node.links.contains("tint_TRT") &&
        !node.links.contains("roughness_R") && !node.links.contains("roughness_TT") &&
        !node.links.contains("roughness_TRT") && !node.links.contains("cuticle_angle") &&
        chiang_roughness_subset_ok(node) && is_default_white(tint_r) &&
        is_default_white(tint_tt) && is_default_white(tint_trt) &&
        node.links.size() == size_t(absorption != node.links.end()) &&
        node.inputs.size() == size_t(has_ior) + size_t(has_cuticle) &&
        node.color3_inputs.size() == size_t(node.color3_inputs.contains("tint_R")) +
                                         size_t(node.color3_inputs.contains("tint_TT")) +
                                         size_t(node.color3_inputs.contains("tint_TRT")) &&
        node.vector3_inputs.size() == size_t(has_absorption) + size_t(has_normal) &&
        (node.vector2_inputs.size() == 3 || node.vector2_inputs.empty()) &&
        node.int_inputs.empty() && node.float4_inputs.empty() && node.vector4_inputs.empty() &&
        node.matrix33_inputs.empty() && node.matrix44_inputs.empty() &&
        node.string_inputs.empty() && node.asset_inputs.empty();
    if (!ok) {
      return false;
    }
    return true;
  }

  /* oren_nayar_diffuse_bsdf_id and the directly lowered LAMA leaf BSDFs
   * are dual-purpose: plain Type::BSDF closure-producer leaves when used
   * standalone, versus this Type::SurfaceShader-typed flavor when
   * read_connected_surface_closure() constructs them as upstream closures
   * for a generic <surface>'s bsdf socket. */
  if (is_direct_bsdf_producer(node.nodedef) && out_type != nullptr &&
      *out_type == Type::SurfaceShader && node.nodedef != burley_diffuse_bsdf_id)
  {
    const auto output = node.outputs.find("out");
    const auto color = node.links.find("color");
    const auto roughness = node.links.find("roughness");
    const auto radius = node.links.find("radius");
    const auto ior = node.links.find("ior");
    const auto extinction = node.links.find("extinction");
    const auto tint = node.links.find("tint");
    const auto thinfilm_thickness = node.links.find("thinfilm_thickness");
    const auto thinfilm_ior = node.links.find("thinfilm_ior");
    const auto sss_radius = node.links.find("sssRadius");
    const auto sss_scale = node.links.find("sssScale");
    const auto sss_unit_length = node.links.find("sssUnitLength");
    const auto sss_anisotropy = node.links.find("sssAnisotropy");
    const auto weight = node.links.find("weight");
    const auto normal = node.links.find("normal");
    const auto tangent = node.links.find("tangent");
    const float3 *color_value = ctx.find(node.color3_inputs, "color");
    const float *roughness_value = ctx.find(node.inputs, "roughness");
    const float *weight_value = ctx.find(node.inputs, "weight");
    const int *energy_compensation_value = ctx.find(node.int_inputs, "energy_compensation");
    const float *lama_energy_value = ctx.find(node.inputs, "energyCompensation");
    const float3 *radius_value = ctx.find(node.color3_inputs, "radius");
    const float3 *ior_color_value = ctx.find(node.color3_inputs, "ior");
    const float3 *extinction_value = ctx.find(node.color3_inputs, "extinction");
    const float3 *tint_value = ctx.find(node.color3_inputs, "tint");
    const float3 *sss_radius_value = ctx.find(node.color3_inputs, "sssRadius");
    const float *sss_scale_value = ctx.find(node.inputs, "sssScale");
    const float *sss_unit_length_value = ctx.find(node.inputs, "sssUnitLength");
    const float *sss_anisotropy_value = ctx.find(node.inputs, "sssAnisotropy");
    const float *anisotropy_value = ctx.find(node.inputs, "anisotropy");
    const float *ior_float_value = ctx.find(node.inputs, "ior");
    const float *thinfilm_thickness_value = ctx.find(node.inputs, "thinfilm_thickness");
    const float *thinfilm_ior_value = ctx.find(node.inputs, "thinfilm_ior");
    const string *mode_value = ctx.find(node.string_inputs, "mode");
    const string *distribution_value = ctx.find(node.string_inputs, "distribution");
    const string *scatter_mode_value = ctx.find(node.string_inputs, "scatter_mode");
    const bool has_color_value = color_value != nullptr;
    const bool has_roughness_value = roughness_value != nullptr;
    const bool has_weight_value = weight_value != nullptr;
    const bool has_energy_compensation_value = energy_compensation_value != nullptr;
    const bool has_lama_energy_value = lama_energy_value != nullptr;
    const bool has_radius_value = radius_value != nullptr;
    const bool has_ior_color_value = ior_color_value != nullptr;
    const bool has_extinction_value = extinction_value != nullptr;
    const bool has_tint_value = tint_value != nullptr;
    const bool has_sss_radius_value = sss_radius_value != nullptr;
    const bool has_sss_scale_value = sss_scale_value != nullptr;
    const bool has_sss_unit_length_value = sss_unit_length_value != nullptr;
    const bool has_sss_anisotropy_value = sss_anisotropy_value != nullptr;
    const bool has_anisotropy_value = anisotropy_value != nullptr;
    const bool has_ior_float_value = ior_float_value != nullptr;
    const bool has_thinfilm_thickness_value = thinfilm_thickness_value != nullptr;
    const bool has_thinfilm_ior_value = thinfilm_ior_value != nullptr;
    const bool has_mode_value = mode_value != nullptr;
    const bool has_distribution_value = distribution_value != nullptr;
    const bool has_scatter_mode_value = scatter_mode_value != nullptr;
    const float2 *roughness_vector2_value = ctx.find(node.vector2_inputs, "roughness");
    if (output == node.outputs.end() || output->second != Type::SurfaceShader ||
        (color != node.links.end() &&
         (has_color_value || color->second.type != Type::Color3 ||
          !ctx.valid_link(color->second, Type::Color3))) ||
        (roughness != node.links.end() &&
         (has_roughness_value || roughness->second.type != Type::Float ||
          !ctx.valid_link(roughness->second, Type::Float))) ||
        (sss_radius != node.links.end() &&
         (has_sss_radius_value || sss_radius->second.type != Type::Color3 ||
          !ctx.valid_link(sss_radius->second, Type::Color3))) ||
        (radius != node.links.end() &&
         (has_radius_value || radius->second.type != Type::Color3 ||
          !ctx.valid_link(radius->second, Type::Color3))) ||
        (ior != node.links.end() &&
         (has_ior_float_value || has_ior_color_value ||
          (node.nodedef == conductor_bsdf_id ? ior->second.type != Type::Color3 :
                                               ior->second.type != Type::Float) ||
          !ctx.valid_link(ior->second,
                          node.nodedef == conductor_bsdf_id ? Type::Color3 : Type::Float))) ||
        (extinction != node.links.end() &&
         (has_extinction_value || extinction->second.type != Type::Color3 ||
          !ctx.valid_link(extinction->second, Type::Color3))) ||
        (tint != node.links.end() &&
         (has_tint_value || tint->second.type != Type::Color3 ||
          !ctx.valid_link(tint->second, Type::Color3))) ||
        (thinfilm_thickness != node.links.end() &&
         (has_thinfilm_thickness_value || thinfilm_thickness->second.type != Type::Float ||
          !ctx.valid_link(thinfilm_thickness->second, Type::Float))) ||
        (thinfilm_ior != node.links.end() &&
         (has_thinfilm_ior_value || thinfilm_ior->second.type != Type::Float ||
          !ctx.valid_link(thinfilm_ior->second, Type::Float))) ||
        (sss_scale != node.links.end() &&
         (has_sss_scale_value || sss_scale->second.type != Type::Float ||
          !ctx.valid_link(sss_scale->second, Type::Float))) ||
        (sss_unit_length != node.links.end() &&
         (has_sss_unit_length_value || sss_unit_length->second.type != Type::Float ||
          !ctx.valid_link(sss_unit_length->second, Type::Float))) ||
        (sss_anisotropy != node.links.end() &&
         (has_sss_anisotropy_value || sss_anisotropy->second.type != Type::Float ||
          !ctx.valid_link(sss_anisotropy->second, Type::Float))) ||
        (weight != node.links.end() &&
         (has_weight_value || weight->second.type != Type::Float ||
          !ctx.valid_link(weight->second, Type::Float))) ||
        (normal != node.links.end() &&
         (normal->second.type != Type::Vector3 ||
          !ctx.valid_link(normal->second, Type::Vector3))) ||
        (tangent != node.links.end() &&
         (tangent->second.type != Type::Vector3 ||
          !ctx.valid_link(tangent->second, Type::Vector3))) ||
        (has_color_value && !ctx.finite(*color_value)) ||
        (has_radius_value && !ctx.finite(*radius_value)) ||
        (has_ior_color_value && !ctx.finite(*ior_color_value)) ||
        (has_extinction_value && !ctx.finite(*extinction_value)) ||
        (has_tint_value && !ctx.finite(*tint_value)) ||
        (has_roughness_value && !std::isfinite(*roughness_value)) ||
        (has_weight_value && !std::isfinite(*weight_value)) ||
        (has_anisotropy_value && !std::isfinite(*anisotropy_value)) ||
        (has_ior_float_value && !std::isfinite(*ior_float_value)) ||
        (has_thinfilm_thickness_value && !std::isfinite(*thinfilm_thickness_value)) ||
        (has_thinfilm_ior_value && !std::isfinite(*thinfilm_ior_value)) ||
        (has_mode_value && !sheen_mode_supported(*mode_value)) ||
        (has_distribution_value && *distribution_value != "ggx") ||
        (node.nodedef == dielectric_bsdf_id &&
         (!has_scatter_mode_value || *scatter_mode_value != "RT")) ||
        (node.nodedef == conductor_bsdf_id &&
         (has_tint_value || tint != node.links.end() || weight != node.links.end() ||
          (has_weight_value && (*weight_value < 0.0f || *weight_value > 1.0f)))) ||
        (node.nodedef == lama_diffuse_id && roughness != node.links.end()) ||
        (has_lama_energy_value &&
         (node.nodedef != lama_diffuse_id ||
          !lama_diffuse_energy_compensation_ok(*lama_energy_value) ||
          !lama_diffuse_energy_compensation_zero_ok(node))) ||
        (node.nodedef == lama_sss_id &&
         (sss_radius != node.links.end() || sss_scale != node.links.end() ||
          sss_unit_length != node.links.end())) ||
        (has_sss_radius_value && !ctx.finite(*sss_radius_value)) ||
        (has_sss_scale_value && !std::isfinite(*sss_scale_value)) ||
        (has_sss_unit_length_value && !std::isfinite(*sss_unit_length_value)) ||
        (has_sss_anisotropy_value && !std::isfinite(*sss_anisotropy_value)) ||
        (has_energy_compensation_value && (node.nodedef != oren_nayar_diffuse_bsdf_id ||
                                           (*energy_compensation_value != 0 &&
                                            *energy_compensation_value != 1))) ||
        node.links.size() !=
            size_t(color != node.links.end()) + size_t(roughness != node.links.end()) +
                size_t(radius != node.links.end()) + size_t(ior != node.links.end()) +
                size_t(extinction != node.links.end()) + size_t(tint != node.links.end()) +
                size_t(thinfilm_thickness != node.links.end()) +
                size_t(thinfilm_ior != node.links.end()) +
                size_t(sss_radius != node.links.end()) + size_t(sss_scale != node.links.end()) +
                size_t(sss_unit_length != node.links.end()) +
                size_t(sss_anisotropy != node.links.end()) + size_t(weight != node.links.end()) +
                size_t(normal != node.links.end()) + size_t(tangent != node.links.end()) ||
        node.color3_inputs.size() != size_t(has_color_value) + size_t(has_radius_value) +
                                         size_t(has_ior_color_value) +
                                         size_t(has_extinction_value) + size_t(has_tint_value) +
                                         size_t(has_sss_radius_value) ||
        node.inputs.size() !=
            size_t(has_roughness_value) + size_t(has_weight_value) +
                size_t(has_lama_energy_value) + size_t(has_sss_scale_value) +
                size_t(has_sss_unit_length_value) + size_t(has_sss_anisotropy_value) +
                size_t(has_anisotropy_value) + size_t(has_ior_float_value) +
                size_t(has_thinfilm_thickness_value) + size_t(has_thinfilm_ior_value) ||
        node.int_inputs.size() != size_t(has_energy_compensation_value) ||
        !node.float4_inputs.empty() ||
        (!node.vector2_inputs.empty() &&
         !((node.nodedef == conductor_bsdf_id || node.nodedef == dielectric_bsdf_id) &&
           node.vector2_inputs.size() == 1 && node.vector2_inputs.contains("roughness"))) ||
        (roughness_vector2_value != nullptr &&
         (node.nodedef == conductor_bsdf_id ?
              !conductor_alpha_controls(*roughness_vector2_value) :
              !glass_alpha_subset_ok(*roughness_vector2_value))) ||
        /* A finite literal `normal` (world space, exclusive of a normal link)
         * is admitted for every closure in this flavor and seeded in the
         * connect pass; a literal tangent stays limited to
         * conductor/dielectric. */
        std::any_of(node.vector3_inputs.begin(),
                    node.vector3_inputs.end(),
                    [&](const auto &input) {
                      if (input.first == "normal") {
                        return normal != node.links.end() || !ctx.finite(input.second);
                      }
                      return !(input.first == "tangent" &&
                               (node.nodedef == conductor_bsdf_id ||
                                node.nodedef == dielectric_bsdf_id) &&
                               ctx.finite(input.second));
                    }) ||
        !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
        !node.matrix44_inputs.empty() ||
        node.string_inputs.size() != size_t(has_mode_value) + size_t(has_distribution_value) +
                                         size_t(has_scatter_mode_value) ||
        !node.asset_inputs.empty() || node.outputs.size() != 1)
    {
      return false;
    }
    return true;
  }
  if (is_lama_microfacet_surface_bsdf(node.nodedef) && out_type != nullptr &&
      *out_type == Type::SurfaceShader)
  {
    const auto output = node.outputs.find("out");
    const auto roughness = node.vector2_inputs.find("roughness");
    const auto normal = node.links.find("normal");
    const auto ior = node.color3_inputs.find("ior");
    const auto extinction = node.color3_inputs.find("extinction");
    const auto thinfilm_thickness = node.inputs.find("thinfilm_thickness");
    const auto thinfilm_ior = node.inputs.find("thinfilm_ior");
    const bool conductor = node.nodedef == lama_conductor_id;
    const bool glass_like = node.nodedef == lama_iridescence_id;
    const bool roughness_ok = roughness == node.vector2_inputs.end() ||
                              (conductor ? conductor_alpha_controls(roughness->second) :
                                           glass_alpha_subset_ok(roughness->second));
    const bool normal_ok = normal == node.links.end() ||
                           (normal->second.type == Type::Vector3 &&
                            ctx.valid_link(normal->second, Type::Vector3));
    const auto tangent = node.links.find("anisotropyDirection");
    const bool tangent_ok = tangent == node.links.end() ||
                            ((conductor || glass_like) &&
                             tangent->second.type == Type::Vector3 &&
                             ctx.valid_link(tangent->second, Type::Vector3));
    const Link *ior_link = ctx.find(node.links, "ior");
    const Link *extinction_link = ctx.find(node.links, "extinction");
    const float3 *anisotropy_direction_value = ctx.find(node.vector3_inputs,
                                                        "anisotropyDirection");
    bool ok = output != node.outputs.end() && output->second == Type::SurfaceShader &&
              node.outputs.size() == 1 && roughness_ok && normal_ok && tangent_ok &&
              node.links.size() ==
                  size_t(normal != node.links.end()) + size_t(node.links.contains("ior")) +
                      size_t(node.links.contains("extinction")) +
                      size_t(tangent != node.links.end()) +
                      /* LamaIridescence film links. */
                      size_t(glass_like && node.links.contains("thinfilm_thickness")) +
                      size_t(glass_like && node.links.contains("thinfilm_ior")) &&
              (ior_link == nullptr || ctx.valid_link(*ior_link, Type::Color3)) &&
              (extinction_link == nullptr || ctx.valid_link(*extinction_link, Type::Color3)) &&
              node.vector2_inputs.size() == size_t(roughness != node.vector2_inputs.end()) &&
              (node.vector3_inputs.empty() ||
               ((conductor || glass_like) && node.vector3_inputs.size() == 1 &&
                anisotropy_direction_value != nullptr &&
                ctx.finite(*anisotropy_direction_value))) &&
              node.int_inputs.empty() && node.float4_inputs.empty() &&
              node.vector4_inputs.empty() && node.matrix33_inputs.empty() &&
              node.matrix44_inputs.empty() && node.string_inputs.empty() &&
              node.asset_inputs.empty();
    if (conductor) {
      const auto tint = node.color3_inputs.find("tint");
      const auto rotation = node.inputs.find("anisotropyRotation");
      ok = ok &&
           ctx.finite(ior == node.color3_inputs.end() ?
                          make_float3(0.180000007153f, 0.419999986887f, 1.37000000477f) :
                          ior->second) &&
           ctx.finite(extinction == node.color3_inputs.end() ?
                          make_float3(3.42000007629f, 2.34999990463f, 1.76999998093f) :
                          extinction->second) &&
           (tint == node.color3_inputs.end() ||
            (ctx.finite(tint->second) && tint->second.x >= 0.0f && tint->second.y >= 0.0f &&
             tint->second.z >= 0.0f)) &&
           node.color3_inputs.size() == size_t(ior != node.color3_inputs.end()) +
                                            size_t(extinction != node.color3_inputs.end()) +
                                            size_t(tint != node.color3_inputs.end()) &&
           !(node.color3_inputs.contains("ior") && node.links.contains("ior")) &&
           !(node.color3_inputs.contains("extinction") && node.links.contains("extinction")) &&
           (rotation == node.inputs.end() || std::isfinite(rotation->second)) &&
           node.inputs.size() == size_t(rotation != node.inputs.end());
    }
    else if (glass_like) {
      const auto rotation = node.inputs.find("anisotropyRotation");
      const Link *thinfilm_thickness_link = ctx.find(node.links, "thinfilm_thickness");
      const Link *thinfilm_ior_link = ctx.find(node.links, "thinfilm_ior");
      ok = ok && (rotation == node.inputs.end() || std::isfinite(rotation->second)) &&
           (thinfilm_thickness == node.inputs.end() ||
            std::isfinite(thinfilm_thickness->second)) &&
           (thinfilm_ior == node.inputs.end() || std::isfinite(thinfilm_ior->second)) &&
           (thinfilm_thickness_link == nullptr ||
            (thinfilm_thickness == node.inputs.end() &&
             ctx.valid_link(*thinfilm_thickness_link, Type::Float))) &&
           (thinfilm_ior_link == nullptr ||
            (thinfilm_ior == node.inputs.end() &&
             ctx.valid_link(*thinfilm_ior_link, Type::Float))) &&
           node.color3_inputs.empty() &&
           node.inputs.size() == size_t(thinfilm_thickness != node.inputs.end()) +
                                     size_t(thinfilm_ior != node.inputs.end()) +
                                     size_t(rotation != node.inputs.end());
    }
    else {
      ok = false;
    }
    if (!ok) {
      return false;
    }
    return true;
  }

  if (is_bsdf_producer(node.nodedef)) {
    const auto output = node.outputs.find("out");
    const bool allows_roughness_vector2 = node.nodedef == conductor_bsdf_id ||
                                          node.nodedef == dielectric_bsdf_id ||
                                          node.nodedef == chiang_hair_bsdf_id;
    const bool valid_vector2_inputs = node.vector2_inputs.empty() ||
                                      (node.nodedef == chiang_hair_bsdf_id ?
                                           std::all_of(node.vector2_inputs.begin(),
                                                       node.vector2_inputs.end(),
                                                       [](const auto &input) {
                                                         return input.first == "roughness_R" ||
                                                                input.first == "roughness_TT" ||
                                                                input.first == "roughness_TRT";
                                                       }) :
                                           (node.vector2_inputs.size() == 1 &&
                                            node.vector2_inputs.contains("roughness")));
    /* ND_oren_nayar_diffuse_bsdf energy_compensation (boolean, stored in
     * int_inputs) is the only admitted integer input: both values lower to
     * the same Cycles closure, see the comment below. */
    const int *energy_compensation_value = ctx.find(node.int_inputs, "energy_compensation");
    const bool int_inputs_ok = node.int_inputs.empty() ||
                               (node.nodedef == oren_nayar_diffuse_bsdf_id &&
                                node.int_inputs.size() == 1 && energy_compensation_value &&
                                (*energy_compensation_value == 0 ||
                                 *energy_compensation_value == 1));
    if (output == node.outputs.end() ||
        (output->second != Type::BSDF &&
         !(node.nodedef == burley_diffuse_bsdf_id && output->second == Type::SurfaceShader)) ||
        node.outputs.size() != 1 || !int_inputs_ok || !node.float4_inputs.empty() ||
        (!node.vector2_inputs.empty() && (!allows_roughness_vector2 || !valid_vector2_inputs)) ||
        !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
        !node.matrix44_inputs.empty() || !node.asset_inputs.empty())
    {
      return false;
    }
    const auto valid_float = [&](const char *name, const float default_value) {
      const auto literal = node.inputs.find(name);
      const auto link = node.links.find(name);
      if (literal == node.inputs.end() && link == node.links.end()) {
        return std::isfinite(default_value);
      }
      return (literal != node.inputs.end()) != (link != node.links.end()) &&
             (literal != node.inputs.end() ? std::isfinite(literal->second) :
                                             ctx.valid_link(link->second, Type::Float));
    };
    const auto valid_color3 = [&](const char *name, const float3 &default_value) {
      const auto literal = node.color3_inputs.find(name);
      const auto link = node.links.find(name);
      if (literal == node.color3_inputs.end() && link == node.links.end()) {
        return std::isfinite(default_value.x) && std::isfinite(default_value.y) &&
               std::isfinite(default_value.z);
      }
      return (literal != node.color3_inputs.end()) != (link != node.links.end()) &&
             (literal != node.color3_inputs.end() ?
                  (std::isfinite(literal->second.x) && std::isfinite(literal->second.y) &&
                   std::isfinite(literal->second.z)) :
                  ctx.valid_link(link->second, Type::Color3));
    };
    const auto valid_vector3_opt = [&](const char *name) {
      /* "normal"/"tangent": optional, defaultgeomprop-driven in MaterialX
       * (Nworld/Tworld). Absent is always valid (Cycles' auto shading
       * normal/generated-tangent attribute takes over). */
      const auto literal = node.vector3_inputs.find(name);
      const auto link = node.links.find(name);
      if (literal == node.vector3_inputs.end() && link == node.links.end()) {
        return true;
      }
      return (literal != node.vector3_inputs.end()) != (link != node.links.end()) &&
             (literal != node.vector3_inputs.end() ?
                  (std::isfinite(literal->second.x) && std::isfinite(literal->second.y) &&
                   std::isfinite(literal->second.z)) :
                  ctx.valid_link(link->second, Type::Vector3));
    };

    /* These leaves fold `weight` into their color-role socket at lower() time,
     * requiring a literal. Direct subsurface instead has an independent scalar
     * closure-weight socket and admits a typed float link. */
    const auto weight_literal_ok = [&](const float default_value) {
      const auto literal = node.inputs.find("weight");
      return !node.links.contains("weight") &&
             (literal == node.inputs.end() ? std::isfinite(default_value) :
                                             std::isfinite(literal->second));
    };

    bool ok = false;
    unordered_set<string> allowed_float;
    unordered_set<string> allowed_color3;
    unordered_set<string> allowed_vector3 = {"normal"};
    unordered_set<string> allowed_string;

    if (node.nodedef == burley_diffuse_bsdf_id) {
      allowed_float = {"weight", "roughness"};
      allowed_color3 = {"color"};
      ok = valid_float("weight", 1.0f) && valid_float("roughness", 0.0f) &&
           valid_color3("color", make_float3(0.18f, 0.18f, 0.18f)) &&
           valid_vector3_opt("normal");
    }
    else if (node.nodedef == oren_nayar_diffuse_bsdf_id || node.nodedef == lama_diffuse_id) {
      allowed_float = node.nodedef == lama_diffuse_id ?
                          unordered_set<string>{"weight", "roughness", "energyCompensation"} :
                          unordered_set<string>{"weight", "roughness"};
      allowed_color3 = {"color"};
      /* energy_compensation: Cycles' MaterialXDiffuseBsdfNode with roughness > 0
       * lowers to CLOSURE_BSDF_OREN_NAYAR_ID (kernel/closure/
       * bsdf_oren_nayar.h), which is Fujii's improved Oren-Nayar plus the
       * OpenPBR energy-preserving multi-scatter term, structurally the same as
       * MaterialX 1.39's mx_oren_nayar_compensated_diffuse
       * (pbrlib/genglsl/lib/mx_microfacet_diffuse.glsl):
       *   A/pi = 1/(pi + sigma*(pi/2 - 2/3)), Eavg = A*(1 + FUJII_CONSTANT_2*sigma),
       *   Ems = color^2*Eavg/(1 - color*(1 - Eavg)) * (1-Ev)(1-El)/(1-Eavg).
       * Measured against the actual CPU closure (test
       * materialx_oren_nayar_reference.compensated_lobe_vs_materialx_1_39_4):
       * single scattering matches the raw-L.V Fujii lobe, but Cycles multiplies the
       * multi-scatter term by the closure weight (= color) as well, i.e. color^3
       * instead of color^2, and the MaterialX GLSL caller clamps L.V to >= eps
       * where Cycles uses the raw dot. Directional albedo Cycles/MaterialX-GLSL
       * stays in [0.927, 1.000] over sigma 0.02-0.5, albedo 0.18-0.99 (pinned by
       * that test). So energy_compensation=true is a close, reviewed APPROXIMATION,
       * not bit-exact. energy_compensation=false
       * (the classic qualitative Oren-Nayar, A/B = 1-0.5s2/(s2+0.33), 0.45s2/(s2+0.09))
       * has no separate Cycles closure and lowers to the same compensated
       * closure as a documented APPROXIMATION (identical at roughness 0). Measured
       * (numerical ports of bsdf_oren_nayar.h and MaterialX 1.39.4 mx_microfacet_diffuse.glsl
       * mx_oren_nayar_diffuse): directional albedo Cycles / MaterialX-uncompensated
       * is in [0.981, 1.595] for roughness 0-1 (N.V 0.1-1, albedo 0.18-0.99), i.e.
       * Cycles is up to ~27% brighter at roughness <= 0.5 and up to ~59% at
       * roughness 1; for roughness > 1 (Cycles clamps sigma to 1, MaterialX does
       * not) it stays below 2 (1.96 at roughness 5, asymptote ~1.990). That is
       * inside the D2 0.5-2x energy band. The point-wise lobe shape is NOT inside it at
       * roughness near 1 (0.32-1.70: Fujii keeps negative t, Cycles adds a retro-reflective
       * multi-scatter term). The envelope is pinned against the actual CPU closure by
       * materialx_oren_nayar_reference.uncompensated_lobe_envelope_vs_materialx_1_39_4.
       * A linked roughness lowers the same way. An exact uncompensated kernel
       * mode is a later upstream-proposal candidate, not implemented.
       *
       * ND_lama_diffuse (libraries/bxdf/lama/lama_diffuse.mtlx) is
       * mix(fg = compensated, bg = uncompensated, mix = energyCompensation) over
       * oren_nayar_diffuse_bsdf(roughness^2 * 0.5). energyCompensation 1 (the nodedef
       * default, also used when unauthored) is admitted with the approximation above.
       * 0 is admitted only at roughness 0, where both lobes are Lambert
       * (lama_diffuse_energy_compensation_zero_ok); 0 at roughness > 0 would render
       * the compensated lobe and is refused. A fractional blend and a linked value
       * stay refused. */
      const float *lama_energy_value = ctx.find(node.inputs, "energyCompensation");
      ok = weight_literal_ok(1.0f) && valid_float("roughness", 0.0f) &&
           valid_color3("color", make_float3(0.18f, 0.18f, 0.18f)) &&
           valid_vector3_opt("normal") &&
           (node.nodedef != lama_diffuse_id ||
            ((lama_energy_value == nullptr ||
              (lama_diffuse_energy_compensation_ok(*lama_energy_value) &&
               lama_diffuse_energy_compensation_zero_ok(node))) &&
             !node.links.contains("energyCompensation") && !node.links.contains("roughness")));
    }
    else if (node.nodedef == translucent_bsdf_id || node.nodedef == lama_translucent_id) {
      allowed_float = {"weight"};
      allowed_color3 = {"color"};
      ok = weight_literal_ok(1.0f) &&
           valid_color3("color",
                        node.nodedef == lama_translucent_id ? make_float3(0.18f, 0.18f, 0.18f) :
                                                              make_float3(1.0f, 1.0f, 1.0f)) &&
           valid_vector3_opt("normal");
    }
    else if (node.nodedef == sheen_bsdf_id || node.nodedef == lama_sheen_id) {
      allowed_float = node.nodedef == lama_sheen_id ?
                          unordered_set<string>{"roughness"} :
                          unordered_set<string>{"weight", "roughness"};
      allowed_color3 = {"color"};
      const bool lama_sheen = node.nodedef == lama_sheen_id;
      if (!lama_sheen) {
        allowed_string = {"mode"};
      }
      const auto mode = node.string_inputs.find("mode");
      /* Cycles has TWO node-graph-reachable sheen/fuzz closures, selected by
       * SheenBsdfNode's `distribution` socket (scene/shader_nodes.cpp,
       * NODE_DEFINE(SheenBsdfNode)): "microfiber" -> CLOSURE_BSDF_SHEEN_ID
       * (Zeltner/Burley/Chiang 2022, kernel/closure/bsdf_sheen.h) and
       * "ashikhmin" -> CLOSURE_BSDF_ASHIKHMIN_VELVET_ID
       * (kernel/closure/bsdf_ashikhmin_velvet.h). Both are SVM-reachable;
       * neither is OSL-gated.
       *
       * Neither is the Conty-Kulla model that MaterialX's default
       * `mode="conty_kulla"` names. Both MaterialX modes therefore map to
       * "microfiber" (see sheen_mode_supported()); an explicit/absent
       * conty_kulla (and LAMA sheen) gets the energy-matched roughness of
       * the Conty-Kulla fit in graph.cpp -- an APPROXIMATION, not
       * exact parity.
       * `mode="ashikhmin"` is not a MaterialX sheen mode, so it has no
       * nodedef to arrive from.
       *
       * LAMA sheen's reference graph explicitly uses this same sheen_bsdf leaf
       * after remapping roughness as pow(0.9 * roughness + 0.1, 2). */
      ok = (lama_sheen || mode == node.string_inputs.end() ||
            sheen_mode_supported(mode->second)) &&
           (!lama_sheen || !node.links.contains("roughness")) &&
           (lama_sheen || weight_literal_ok(1.0f)) &&
           valid_float("roughness", lama_sheen ? 0.1f : 0.3f) &&
           valid_color3("color", make_float3(1.0f, 1.0f, 1.0f)) && valid_vector3_opt("normal");
    }
    else if (node.nodedef == subsurface_bsdf_id || node.nodedef == lama_sss_id) {
      allowed_float = node.nodedef == lama_sss_id ?
                          unordered_set<string>{
                              "weight", "sssScale", "sssUnitLength", "sssAnisotropy"} :
                          unordered_set<string>{"weight", "anisotropy"};
      allowed_color3 = node.nodedef == lama_sss_id ?
                           unordered_set<string>{"color", "sssRadius"} :
                           unordered_set<string>{"color", "radius"};
      ok = (node.nodedef == lama_sss_id ? weight_literal_ok(1.0f) :
                                          valid_float("weight", 1.0f)) &&
           (node.nodedef == lama_sss_id ?
                (valid_float("sssScale", 1.0f) && valid_float("sssUnitLength", 0.00328f) &&
                 valid_float("sssAnisotropy", 0.0f) &&
                 valid_color3("sssRadius", make_float3(0.0f, 0.0f, 0.0f)) &&
                 !node.links.contains("sssRadius") && !node.links.contains("sssScale") &&
                 !node.links.contains("sssUnitLength")) :
                (valid_float("anisotropy", 0.0f) &&
                 valid_color3("radius", make_float3(1.0f, 1.0f, 1.0f)))) &&
           valid_color3("color", make_float3(0.18f, 0.18f, 0.18f)) &&
           valid_vector3_opt("normal");
    }
    else if (node.nodedef == conductor_bsdf_id) {
      allowed_float = {"weight", "thinfilm_thickness", "thinfilm_ior"};
      allowed_color3 = {"ior", "extinction"};
      allowed_vector3 = {"normal", "tangent"};
      allowed_string = {"distribution"};
      const auto distribution = node.string_inputs.find("distribution");
      const auto roughness = node.vector2_inputs.find("roughness");
      const float *weight_literal = ctx.find(node.inputs, "weight");
      const float weight_value = weight_literal != nullptr ? *weight_literal : 1.0f;
      ok = weight_literal_ok(1.0f) && weight_value >= 0.0f && weight_value <= 1.0f &&
           (distribution == node.string_inputs.end() || distribution->second == "ggx") &&
           valid_float("thinfilm_thickness", 0.0f) && valid_float("thinfilm_ior", 1.5f) &&
           valid_color3("ior", make_float3(0.183f, 0.421f, 1.373f)) &&
           valid_color3("extinction", make_float3(3.424f, 2.346f, 1.770f)) &&
           valid_vector3_opt("normal") && valid_vector3_opt("tangent") &&
           (roughness == node.vector2_inputs.end() ||
            conductor_alpha_controls(roughness->second)) &&
           !node.links.contains("roughness");
    }
    else if (node.nodedef == dielectric_bsdf_id) {
      allowed_float = {"weight", "ior", "thinfilm_thickness", "thinfilm_ior"};
      allowed_color3 = {"tint"};
      allowed_vector3 = {"normal", "tangent"};
      allowed_string = {"distribution", "scatter_mode"};
      const auto distribution = node.string_inputs.find("distribution");
      const auto scatter_mode = node.string_inputs.find("scatter_mode");
      const auto roughness = node.vector2_inputs.find("roughness");
      /* Only the explicit scatter_mode="RT" (full glass: reflection +
       * transmission via a single Fresnel-weighted closure) maps onto a
       * real Cycles closure (MaterialXGlassBsdfNode). scatter_mode="R" (the
       * MaterialX default) has no equivalent: GlossyBsdfNode has no IOR/
       * Fresnel input at all (only a flat color tint), so a dielectric
       * reflection-only lobe with a physical IOR can't be represented.
       * scatter_mode="T" (RefractionBsdfNode) is a separate, narrower
       * closure this pass does not attempt. Glass transports both physical
       * alpha axes directly, without a perceptual anisotropy ratio cap. */
      ok = scatter_mode != node.string_inputs.end() && scatter_mode->second == "RT" &&
           (distribution == node.string_inputs.end() || distribution->second == "ggx") &&
           weight_literal_ok(1.0f) && valid_float("ior", 1.5f) &&
           valid_float("thinfilm_thickness", 0.0f) && valid_float("thinfilm_ior", 1.5f) &&
           valid_color3("tint", make_float3(1.0f, 1.0f, 1.0f)) && valid_vector3_opt("normal") &&
           valid_vector3_opt("tangent") &&
           (roughness == node.vector2_inputs.end() ||
            glass_alpha_subset_ok(roughness->second)) &&
           !node.links.contains("roughness");
    }
    else if (node.nodedef == chiang_hair_bsdf_id) {
      allowed_float = {"ior", "cuticle_angle"};
      allowed_color3 = {"tint_R", "tint_TT", "tint_TRT"};
      allowed_vector3 = {"normal", "curve_direction", "absorption_coefficient"};
      const float3 *tint_r_value = ctx.find(node.color3_inputs, "tint_R");
      const float3 *tint_tt_value = ctx.find(node.color3_inputs, "tint_TT");
      const float3 *tint_trt_value = ctx.find(node.color3_inputs, "tint_TRT");
      const float3 tint_r = tint_r_value != nullptr ? *tint_r_value :
                                                      make_float3(1.0f, 1.0f, 1.0f);
      const float3 tint_tt = tint_tt_value != nullptr ? *tint_tt_value :
                                                        make_float3(1.0f, 1.0f, 1.0f);
      const float3 tint_trt = tint_trt_value != nullptr ? *tint_trt_value :
                                                          make_float3(1.0f, 1.0f, 1.0f);
      ok = valid_float("ior", 1.55f) && valid_float("cuticle_angle", 0.5f) &&
           valid_color3("tint_R", make_float3(1.0f, 1.0f, 1.0f)) &&
           valid_color3("tint_TT", make_float3(1.0f, 1.0f, 1.0f)) &&
           valid_color3("tint_TRT", make_float3(1.0f, 1.0f, 1.0f)) &&
           valid_vector3_opt("normal") && valid_vector3_opt("curve_direction") &&
           valid_vector3_opt("absorption_coefficient") &&
           !node.vector3_inputs.contains("curve_direction") && !node.links.contains("tint_R") &&
           !node.links.contains("tint_TT") && !node.links.contains("tint_TRT") &&
           !node.links.contains("roughness_R") && !node.links.contains("roughness_TT") &&
           !node.links.contains("roughness_TRT") && !node.links.contains("cuticle_angle") &&
           !node.links.contains("curve_direction") &&
           /* No Normal socket on PrincipledHairBsdfNode: a linked normal has no
            * target (see the SurfaceShader-typed chiang branch). */
           !node.links.contains("normal") && chiang_roughness_subset_ok(node) &&
           is_default_white(tint_r) && is_default_white(tint_tt) && is_default_white(tint_trt);
    }

    if (!ok ||
        std::any_of(node.inputs.begin(),
                    node.inputs.end(),
                    [&](const auto &input) { return !allowed_float.contains(input.first); }) ||
        std::any_of(node.color3_inputs.begin(),
                    node.color3_inputs.end(),
                    [&](const auto &input) { return !allowed_color3.contains(input.first); }) ||
        std::any_of(node.vector3_inputs.begin(),
                    node.vector3_inputs.end(),
                    [&](const auto &input) { return !allowed_vector3.contains(input.first); }) ||
        std::any_of(node.string_inputs.begin(),
                    node.string_inputs.end(),
                    [&](const auto &input) { return !allowed_string.contains(input.first); }) ||
        std::any_of(node.links.begin(), node.links.end(), [&](const auto &input) {
          return !allowed_float.contains(input.first) && !allowed_color3.contains(input.first) &&
                 !allowed_vector3.contains(input.first);
        }))
    {
      return false;
    }
    return true;
  }
  /* The god chain's trailing unsupported-node rejection for this family's
   * ids (an unguarded LAMA microfacet flavor reaches it, exactly as it fell
   * through every chain branch before the move). */
  return false;
}

/* ---------------------------------------------------------------------- */
/* Creation-pass handler. Branch order reproduces the god chain: the hoisted
 * burley / subsurface|lama_sss / dielectric branches (which matched every
 * flavor of those ids at the loop top), then the creation segment's nested
 * closure arms (SurfaceShader-typed fused leaf arm, then the BSDF-typed
 * is_bsdf_producer arm), then the shared name/registration tail. */

bool lower_create_closures_leaf(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  if (node.nodedef == burley_diffuse_bsdf_id) {
    MaterialXDiffuseBsdfNode *diffuse = graph->create_node<MaterialXDiffuseBsdfNode>();
    diffuse->name = node.name;
    diffuse->set_method(CLOSURE_BSDF_BURLEY_ID);
    if (!node.links.contains("color")) {
      const float3 *color = ctx.find(node.color3_inputs, "color");
      diffuse->set_color(color != nullptr ? *color : make_float3(0.18f, 0.18f, 0.18f));
    }
    if (!node.links.contains("weight")) {
      const float *weight = ctx.find(node.inputs, "weight");
      diffuse->set_closure_weight(weight != nullptr ? *weight : 1.0f);
    }
    if (!node.links.contains("roughness")) {
      const float *roughness = ctx.find(node.inputs, "roughness");
      diffuse->set_roughness(roughness != nullptr ? *roughness : 0.0f);
    }
    if (const float3 *normal_value = ctx.find(node.vector3_inputs, "normal");
        normal_value != nullptr && !is_zero(*normal_value))
    {
      VectorMathNode *normal = graph->create_node<VectorMathNode>();
      normal->name = node.name + ".normal";
      normal->set_math_type(NODE_VECTOR_MATH_ADD);
      normal->set_vector1(*normal_value);
      normal->set_vector2(zero_float3());
      graph->connect(normal->output("Vector"), diffuse->input("Normal"));
    }
    ctx.lowered_nodes.emplace(node.name, diffuse);
    return true;
  }
  if (node.nodedef == subsurface_bsdf_id || node.nodedef == lama_sss_id) {
    const float *weight_value = ctx.find(node.inputs, "weight");
    const float weight = weight_value != nullptr ? *weight_value : 1.0f;
    MaterialXSubsurfaceScatteringNode *sss =
        graph->create_node<MaterialXSubsurfaceScatteringNode>();
    sss->set_method(CLOSURE_BSSRDF_RANDOM_WALK_ID);
    /* MaterialX radius is already a scene-unit distance (ND_lama_sss: its
     * reference graph feeds sssRadius * sssScale * sssUnitLength to
     * subsurface_bsdf); SVM and OSL apply Radius * Scale, so Scale must be 1,
     * not the node's 0.005 default (which shrank the lama radius 200x). */
    sss->set_scale(1.0f);
    if (node.nodedef == lama_sss_id) {
      /* sssIOR is admitted only at its default 1.0 (no TIR on exit); Cycles
       * clamps the entry IOR to >= 1.01 instead of its 1.4 default. */
      sss->set_subsurface_ior(1.0f);
    }
    if (!node.links.contains("color")) {
      const float3 *color_value = ctx.find(node.color3_inputs, "color");
      const float3 color = color_value != nullptr ? *color_value :
                                                    make_float3(0.18f, 0.18f, 0.18f);
      sss->set_color(node.nodedef == subsurface_bsdf_id ? color : color * weight);
    }
    if (node.nodedef == subsurface_bsdf_id && !node.links.contains("weight")) {
      sss->set_closure_weight(weight);
    }
    if (node.nodedef == lama_sss_id) {
      if (!node.links.contains("sssRadius") && !node.links.contains("sssScale") &&
          !node.links.contains("sssUnitLength"))
      {
        const float3 *radius_value = ctx.find(node.color3_inputs, "sssRadius");
        const float3 radius = radius_value != nullptr ? *radius_value :
                                                        make_float3(0.0f, 0.0f, 0.0f);
        const float *scale_value = ctx.find(node.inputs, "sssScale");
        const float scale = scale_value != nullptr ? *scale_value : 1.0f;
        const float *unit_length_value = ctx.find(node.inputs, "sssUnitLength");
        const float unit_length = unit_length_value != nullptr ? *unit_length_value : 0.00328f;
        sss->set_radius(radius * scale * unit_length);
      }
      if (!node.links.contains("sssAnisotropy")) {
        const float *anisotropy = ctx.find(node.inputs, "sssAnisotropy");
        sss->set_subsurface_anisotropy(anisotropy != nullptr ? *anisotropy : 0.0f);
      }
    }
    else {
      if (!node.links.contains("radius")) {
        const float3 *radius = ctx.find(node.color3_inputs, "radius");
        sss->set_radius(radius != nullptr ? *radius : make_float3(1.0f, 1.0f, 1.0f));
      }
      if (!node.links.contains("anisotropy")) {
        const float *anisotropy = ctx.find(node.inputs, "anisotropy");
        sss->set_subsurface_anisotropy(anisotropy != nullptr ? *anisotropy : 0.0f);
      }
    }
    sss->name = node.name;
    ctx.lowered_nodes.emplace(node.name, sss);
    return true;
  }
  if (node.nodedef == dielectric_bsdf_id) {
    const float *weight_value = ctx.find(node.inputs, "weight");
    const float weight = weight_value != nullptr ? *weight_value : 1.0f;
    MaterialXGlassBsdfNode *glass = graph->create_node<MaterialXGlassBsdfNode>();
    glass->set_distribution(CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID);
    if (!node.links.contains("tint")) {
      const float3 *tint_value = ctx.find(node.color3_inputs, "tint");
      const float3 tint = tint_value != nullptr ? *tint_value : make_float3(1.0f, 1.0f, 1.0f);
      glass->set_color(tint * weight);
    }
    if (!node.links.contains("ior")) {
      const float *ior = ctx.find(node.inputs, "ior");
      glass->set_IOR(ior != nullptr ? *ior : 1.5f);
    }
    const float2 *alpha_value = ctx.find(node.vector2_inputs, "roughness");
    const float2 alpha = alpha_value != nullptr ? *alpha_value : make_float2(0.05f, 0.05f);
    configure_materialx_glass(
        graph, glass, node, alpha, materialx_shadergen_float_eps, "tangent", 0.0f);
    if (!node.links.contains("thinfilm_thickness")) {
      const float *thickness = ctx.find(node.inputs, "thinfilm_thickness");
      glass->set_thin_film_thickness(thickness != nullptr ? *thickness : 0.0f);
    }
    if (!node.links.contains("thinfilm_ior")) {
      const float *thinfilm_ior = ctx.find(node.inputs, "thinfilm_ior");
      glass->set_thin_film_ior(thinfilm_ior != nullptr ? *thinfilm_ior : 1.5f);
    }
    glass->name = node.name;
    ctx.lowered_nodes.emplace(node.name, glass);
    return true;
  }

  ShaderNode *lowered = nullptr;
  const Type *out_type = ctx.find(node.outputs, "out");
  /* oren_nayar_diffuse_bsdf_id and direct LAMA leaf BSDFs are dual-purpose
   * -- see the validate handler's matching comment. SurfaceShader-typed LAMA
   * leaves are native closures fed into ND_surface; plain Type::BSDF leaves
   * take the is_bsdf_producer arm below. */
  if (node.nodedef == generalized_schlick_bsdf_id) {
    /* Exact F82-tint conductor subset -- see the validate handler. */
    MaterialXMetallicBsdfNode *metallic = graph->create_node<MaterialXMetallicBsdfNode>();
    metallic->set_fresnel_type(CLOSURE_BSDF_F82_CONDUCTOR);
    metallic->set_distribution(CLOSURE_BSDF_MICROFACET_MULTI_GGX_ID);
    const float3 *color0 = ctx.find(node.color3_inputs, "color0");
    metallic->set_color(color0 != nullptr ? *color0 : one_float3());
    const float3 *color82 = ctx.find(node.color3_inputs, "color82");
    metallic->set_edge_tint(color82 != nullptr ? *color82 : one_float3());
    ConductorAlphaControls alpha_controls;
    const float2 *alpha_value = ctx.find(node.vector2_inputs, "roughness");
    const float2 alpha = alpha_value != nullptr ? *alpha_value : make_float2(0.05f, 0.05f);
    if (!conductor_alpha_controls(alpha, &alpha_controls)) {
      return false;
    }
    metallic->set_alpha_x(alpha.x);
    metallic->set_alpha_y(alpha.y);
    metallic->set_roughness(alpha_controls.roughness);
    metallic->set_anisotropy(alpha_controls.anisotropy);
    metallic->set_rotation(alpha_controls.rotation);
    if (const auto tangent = node.vector3_inputs.find("tangent");
        tangent != node.vector3_inputs.end())
    {
      metallic->set_tangent(tangent->second);
    }
    else if (alpha.x != alpha.y) {
      /* MaterialX Tworld is UV0 -- same default as ND_conductor_bsdf. */
      TangentNode *default_tangent = graph->create_node<TangentNode>();
      default_tangent->name = node.name + ".tangent";
      default_tangent->set_direction_type(NODE_TANGENT_UVMAP);
      graph->connect(default_tangent->output("Tangent"), metallic->input("Tangent"));
    }
    if (const auto input = node.vector3_inputs.find("normal");
        input != node.vector3_inputs.end())
    {
      metallic->set_normal(input->second);
    }
    const float *weight_literal = ctx.find(node.inputs, "weight");
    const float weight_value = weight_literal != nullptr ? *weight_literal : 1.0f;
    if (weight_value != 1.0f) {
      metallic->name = node.name + ".weighted_metallic";
      ctx.lowered_nodes.emplace(metallic->name, metallic);
      TransparentBsdfNode *zero = graph->create_node<TransparentBsdfNode>();
      zero->name = node.name + ".weight_null";
      zero->set_color(zero_float3());
      ctx.lowered_nodes.emplace(zero->name, zero);
      MixClosureNode *mix = graph->create_node<MixClosureNode>();
      mix->set_fac(weight_value);
      graph->connect(zero->output("BSDF"), mix->input("Closure1"));
      graph->connect(metallic->output("BSDF"), mix->input("Closure2"));
      lowered = mix;
    }
    else {
      lowered = metallic;
    }
  }
  else if ((is_bsdf_producer(node.nodedef) || is_lama_microfacet_surface_bsdf(node.nodedef)) &&
           out_type != nullptr && *out_type == Type::SurfaceShader)
  {
    if (node.nodedef == chiang_hair_bsdf_id) {
      PrincipledHairBsdfNode *hair = graph->create_node<PrincipledHairBsdfNode>();
      hair->set_model(NODE_PRINCIPLED_HAIR_CHIANG);
      hair->set_parametrization(NODE_PRINCIPLED_HAIR_DIRECT_ABSORPTION);
      const float2 *roughness_r_value = ctx.find(node.vector2_inputs, "roughness_R");
      const float2 roughness_r = roughness_r_value != nullptr ? *roughness_r_value :
                                                                make_float2(0.1f, 0.1f);
      const float longitudinal = invert_monotonic_roughness(
          roughness_r.x, chiang_longitudinal_variance_from_roughness);
      const float radial = invert_monotonic_roughness(roughness_r.y,
                                                      chiang_azimuthal_scale_from_roughness);
      hair->set_roughness(longitudinal);
      hair->set_radial_roughness(radial);
      hair->set_coat(0.0f);
      hair->set_tint(make_float3(1.0f, 1.0f, 1.0f));
      const float3 *absorption = ctx.find(node.vector3_inputs, "absorption_coefficient");
      hair->set_absorption_coefficient(absorption != nullptr ? *absorption :
                                                               make_float3(0.0f, 0.0f, 0.0f));
      const float *cuticle = ctx.find(node.inputs, "cuticle_angle");
      hair->set_offset(cuticle != nullptr ? *cuticle * M_PI_F - (M_PI_F * 0.5f) : 0.0f);
      if (const auto input = node.inputs.find("ior"); input != node.inputs.end()) {
        hair->set_ior(input->second);
      }
      lowered = hair;
    }
    else if (node.nodedef == translucent_bsdf_id || node.nodedef == lama_translucent_id) {
      TranslucentBsdfNode *translucent = graph->create_node<TranslucentBsdfNode>();
      if (const auto input = node.color3_inputs.find("color");
          input != node.color3_inputs.end())
      {
        translucent->set_color(input->second);
      }
      lowered = translucent;
    }
    else if (node.nodedef == conductor_bsdf_id) {
      MaterialXMetallicBsdfNode *metallic = graph->create_node<MaterialXMetallicBsdfNode>();
      metallic->set_fresnel_type(CLOSURE_BSDF_PHYSICAL_CONDUCTOR);
      metallic->set_distribution(CLOSURE_BSDF_MICROFACET_MULTI_GGX_ID);
      ConductorAlphaControls alpha_controls;
      const float2 *alpha_value = ctx.find(node.vector2_inputs, "roughness");
      const float2 alpha = alpha_value != nullptr ? *alpha_value : make_float2(0.05f, 0.05f);
      if (!conductor_alpha_controls(alpha, &alpha_controls)) {
        return false;
      }
      metallic->set_alpha_x(alpha.x);
      metallic->set_alpha_y(alpha.y);
      metallic->set_roughness(alpha_controls.roughness);
      metallic->set_anisotropy(alpha_controls.anisotropy);
      metallic->set_rotation(alpha_controls.rotation);
      if (const auto tangent = node.vector3_inputs.find("tangent");
          tangent != node.vector3_inputs.end())
      {
        metallic->set_tangent(tangent->second);
      }
      else if (!node.links.contains("tangent") && alpha.x != alpha.y) {
        /* MaterialX Tworld is UV0; Metallic's stock implicit tangent instead
         * uses a generated spherical basis. Match the Lama UV default. */
        TangentNode *default_tangent = graph->create_node<TangentNode>();
        default_tangent->name = node.name + ".tangent";
        default_tangent->set_direction_type(NODE_TANGENT_UVMAP);
        graph->connect(default_tangent->output("Tangent"), metallic->input("Tangent"));
      }
      if (const auto input = node.color3_inputs.find("ior");
          input != node.color3_inputs.end())
      {
        metallic->set_ior(input->second);
      }
      if (const auto input = node.color3_inputs.find("extinction");
          input != node.color3_inputs.end())
      {
        metallic->set_k(input->second);
      }
      if (const auto input = node.inputs.find("thinfilm_thickness");
          input != node.inputs.end())
      {
        metallic->set_thin_film_thickness(input->second);
      }
      if (const auto input = node.inputs.find("thinfilm_ior"); input != node.inputs.end()) {
        metallic->set_thin_film_ior(input->second);
      }
      const float *weight_literal = ctx.find(node.inputs, "weight");
      const float weight_value = weight_literal != nullptr ? *weight_literal : 1.0f;
      if (weight_value != 1.0f) {
        metallic->name = node.name + ".weighted_metallic";
        ctx.lowered_nodes.emplace(metallic->name, metallic);
        TransparentBsdfNode *zero = graph->create_node<TransparentBsdfNode>();
        zero->name = node.name + ".weight_null";
        zero->set_color(zero_float3());
        ctx.lowered_nodes.emplace(zero->name, zero);
        MixClosureNode *mix = graph->create_node<MixClosureNode>();
        mix->set_fac(weight_value);
        graph->connect(zero->output("BSDF"), mix->input("Closure1"));
        graph->connect(metallic->output("BSDF"), mix->input("Closure2"));
        lowered = mix;
      }
      else {
        lowered = metallic;
      }
    }
    else if (node.nodedef == sheen_bsdf_id || node.nodedef == lama_sheen_id) {
      SheenBsdfNode *sheen = graph->create_node<SheenBsdfNode>();
      sheen->set_distribution(CLOSURE_BSDF_SHEEN_ID);
      if (const auto input = node.color3_inputs.find("color");
          input != node.color3_inputs.end())
      {
        sheen->set_color(input->second);
      }
      /* A linked ND_sheen_bsdf roughness is wired (and remapped) with the
       * other links in the connect handler; see
       * sheen_microfiber_literal_roughness(). */
      if (!node.links.contains("roughness")) {
        sheen->set_roughness(sheen_microfiber_literal_roughness(node));
      }
      lowered = sheen;
    }
    else if (node.nodedef == lama_conductor_id) {
      MaterialXMetallicBsdfNode *metallic = graph->create_node<MaterialXMetallicBsdfNode>();
      metallic->set_fresnel_type(CLOSURE_BSDF_PHYSICAL_CONDUCTOR);
      metallic->set_distribution(CLOSURE_BSDF_MICROFACET_MULTI_GGX_ID);
      const float3 *tint = ctx.find(node.color3_inputs, "tint");
      metallic->set_tint(tint != nullptr ? *tint : one_float3());
      const float3 *ior = ctx.find(node.color3_inputs, "ior");
      metallic->set_ior(ior != nullptr ? *ior :
                                         make_float3(0.180000007153f, 0.419999986887f,
                                                     1.37000000477f));
      const float3 *extinction = ctx.find(node.color3_inputs, "extinction");
      metallic->set_k(extinction != nullptr ? *extinction :
                                              make_float3(3.42000007629f, 2.34999990463f,
                                                          1.76999998093f));
      ConductorAlphaControls alpha_controls;
      const float2 *alpha_value = ctx.find(node.vector2_inputs, "roughness");
      const float2 alpha = alpha_value != nullptr ? *alpha_value : make_float2(0.01f, 0.01f);
      if (!conductor_alpha_controls(alpha, &alpha_controls)) {
        return false;
      }
      metallic->set_alpha_x(alpha.x);
      metallic->set_alpha_y(alpha.y);
      metallic->set_roughness(alpha_controls.roughness);
      metallic->set_anisotropy(alpha_controls.anisotropy);
      const float *rotation_value = ctx.find(node.inputs, "anisotropyRotation");
      const float rotation = rotation_value != nullptr ? *rotation_value : 0.0f;
      /* As for Glass, SDK column-major rotation reverses the Lama
       * negative angle; direct alphas already preserve the authored axes. */
      float cycles_rotation = std::fmod(alpha_controls.rotation + rotation, 1.0f);
      if (cycles_rotation < 0.0f) {
        cycles_rotation += 1.0f;
      }
      metallic->set_rotation(cycles_rotation);
      if (const auto tangent = node.vector3_inputs.find("anisotropyDirection");
          tangent != node.vector3_inputs.end())
      {
        metallic->set_tangent(tangent->second);
      }
      else if (!node.links.contains("anisotropyDirection") && alpha.x != alpha.y) {
        /* An unauthored Lama direction defaults to Tworld. Cycles requires
         * a connected tangent for anisotropy; an empty attribute selects
         * the default UV0 tangent, as ND_tangent_vector3(index=0) does. */
        TangentNode *default_tangent = graph->create_node<TangentNode>();
        default_tangent->name = node.name + ".anisotropyDirection";
        default_tangent->set_direction_type(NODE_TANGENT_UVMAP);
        graph->connect(default_tangent->output("Tangent"), metallic->input("Tangent"));
      }
      lowered = metallic;
    }
    else if (node.nodedef == lama_iridescence_id) {
      MaterialXGlassBsdfNode *glass = graph->create_node<MaterialXGlassBsdfNode>();
      glass->set_distribution(CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID);
      glass->set_color(make_float3(1.0f, 1.0f, 1.0f));
      glass->set_IOR(1.0f);
      const float2 *alpha_value = ctx.find(node.vector2_inputs, "roughness");
      const float2 alpha = alpha_value != nullptr ? *alpha_value : make_float2(0.0001f, 0.0001f);
      const float *rotation_value = ctx.find(node.inputs, "anisotropyRotation");
      const float rotation = rotation_value != nullptr ? *rotation_value : 0.0f;
      configure_materialx_glass(graph,
                                glass,
                                node,
                                alpha,
                                lama_iridescence_alpha_floor,
                                "anisotropyDirection",
                                rotation);
      const float *thickness = ctx.find(node.inputs, "thinfilm_thickness");
      glass->set_thin_film_thickness(thickness != nullptr ? *thickness : 600.0f);
      const float *thinfilm_ior = ctx.find(node.inputs, "thinfilm_ior");
      glass->set_thin_film_ior(thinfilm_ior != nullptr ? *thinfilm_ior : 1.3f);
      lowered = glass;
    }
    else {
      MaterialXDiffuseBsdfNode *diffuse = graph->create_node<MaterialXDiffuseBsdfNode>();
      if (const auto input = node.color3_inputs.find("color");
          input != node.color3_inputs.end())
      {
        diffuse->set_color(input->second);
      }
      if (const auto input = node.inputs.find("roughness"); input != node.inputs.end()) {
        const float roughness = node.nodedef == lama_diffuse_id ?
                                    input->second * input->second * 0.5f :
                                    input->second;
        diffuse->set_roughness(roughness);
      }
      if (const auto input = node.inputs.find("weight"); input != node.inputs.end()) {
        diffuse->set_surface_mix_weight(input->second - 1.0f);
      }
      lowered = diffuse;
    }
  }
  else if (is_bsdf_producer(node.nodedef)) {
    /* `weight` is validated literal-only above and folded directly into
     * the color-role socket as a plain multiply -- only when that socket
     * itself is a literal too (a linked color/tint is wired verbatim in
     * the phase-2 connect pass; scaling a *linked* color by a
     * literal weight would need a real multiply node, which none of
     * these nodedefs need in practice since `weight` defaults to 1). */
    const float *weight_value = ctx.find(node.inputs, "weight");
    const float weight = weight_value != nullptr ? *weight_value : 1.0f;
    if (node.nodedef == chiang_hair_bsdf_id) {
      PrincipledHairBsdfNode *hair = graph->create_node<PrincipledHairBsdfNode>();
      hair->set_model(NODE_PRINCIPLED_HAIR_CHIANG);
      hair->set_parametrization(NODE_PRINCIPLED_HAIR_DIRECT_ABSORPTION);
      const float2 *roughness_r_value = ctx.find(node.vector2_inputs, "roughness_R");
      const float2 roughness_r = roughness_r_value != nullptr ? *roughness_r_value :
                                                                make_float2(0.1f, 0.1f);
      const float longitudinal = invert_monotonic_roughness(
          roughness_r.x, chiang_longitudinal_variance_from_roughness);
      const float radial = invert_monotonic_roughness(roughness_r.y,
                                                      chiang_azimuthal_scale_from_roughness);
      hair->set_roughness(longitudinal);
      hair->set_radial_roughness(radial);
      hair->set_coat(0.0f);
      hair->set_tint(make_float3(1.0f, 1.0f, 1.0f));
      const float3 *absorption = ctx.find(node.vector3_inputs, "absorption_coefficient");
      hair->set_absorption_coefficient(absorption != nullptr ? *absorption :
                                                               make_float3(0.0f, 0.0f, 0.0f));
      const float *cuticle = ctx.find(node.inputs, "cuticle_angle");
      hair->set_offset(cuticle != nullptr ? *cuticle * M_PI_F - (M_PI_F * 0.5f) : 0.0f);
      if (const auto input = node.inputs.find("ior"); input != node.inputs.end()) {
        hair->set_ior(input->second);
      }
      lowered = hair;
    }
    else if (node.nodedef == oren_nayar_diffuse_bsdf_id || node.nodedef == lama_diffuse_id) {
      MaterialXDiffuseBsdfNode *diffuse = graph->create_node<MaterialXDiffuseBsdfNode>();
      if (!node.links.contains("color")) {
        const float3 *color_value = ctx.find(node.color3_inputs, "color");
        const float3 color = color_value != nullptr ? *color_value :
                                                      make_float3(0.18f, 0.18f, 0.18f);
        diffuse->set_color(color * weight);
      }
      if (!node.links.contains("roughness")) {
        const float *roughness_value = ctx.find(node.inputs, "roughness");
        const float roughness = roughness_value != nullptr ? *roughness_value : 0.0f;
        diffuse->set_roughness(
            node.nodedef == lama_diffuse_id ? roughness * roughness * 0.5f : roughness);
      }
      lowered = diffuse;
    }
    else if (node.nodedef == translucent_bsdf_id || node.nodedef == lama_translucent_id) {
      TranslucentBsdfNode *translucent = graph->create_node<TranslucentBsdfNode>();
      if (!node.links.contains("color")) {
        const float3 *color_value = ctx.find(node.color3_inputs, "color");
        const float3 color = color_value != nullptr ?
                                 *color_value :
                                 (node.nodedef == lama_translucent_id ?
                                      make_float3(0.18f, 0.18f, 0.18f) :
                                      make_float3(1.0f, 1.0f, 1.0f));
        translucent->set_color(color * weight);
      }
      lowered = translucent;
    }
    else if (node.nodedef == sheen_bsdf_id || node.nodedef == lama_sheen_id) {
      SheenBsdfNode *sheen = graph->create_node<SheenBsdfNode>();
      /* pbrlib sheen mode="zeltner" (exact) and mode="conty_kulla" /
       * absent (the MaterialX default) and LAMA sheen's sheen_bsdf leaf
       * all map to Cycles' CLOSURE_BSDF_SHEEN_ID "microfiber"
       * distribution; Conty-Kulla with the energy-matched roughness of
       * the graph.cpp Conty-Kulla fit (approximated). */
      sheen->set_distribution(CLOSURE_BSDF_SHEEN_ID);
      if (!node.links.contains("color")) {
        const float3 *color_value = ctx.find(node.color3_inputs, "color");
        const float3 color = color_value != nullptr ? *color_value :
                                                      make_float3(1.0f, 1.0f, 1.0f);
        sheen->set_color(color * weight);
      }
      if (!node.links.contains("roughness")) {
        sheen->set_roughness(sheen_microfiber_literal_roughness(node));
      }
      lowered = sheen;
    }
    else if (node.nodedef == conductor_bsdf_id) {
      MaterialXMetallicBsdfNode *metallic = graph->create_node<MaterialXMetallicBsdfNode>();
      metallic->set_fresnel_type(CLOSURE_BSDF_PHYSICAL_CONDUCTOR);
      metallic->set_distribution(CLOSURE_BSDF_MICROFACET_MULTI_GGX_ID);
      if (!node.links.contains("ior")) {
        const float3 *ior = ctx.find(node.color3_inputs, "ior");
        metallic->set_ior(ior != nullptr ? *ior : make_float3(0.183f, 0.421f, 1.373f));
      }
      if (!node.links.contains("extinction")) {
        const float3 *extinction = ctx.find(node.color3_inputs, "extinction");
        metallic->set_k(extinction != nullptr ? *extinction :
                                                make_float3(3.424f, 2.346f, 1.770f));
      }
      ConductorAlphaControls alpha_controls;
      const float2 *alpha_value = ctx.find(node.vector2_inputs, "roughness");
      const float2 alpha = alpha_value != nullptr ? *alpha_value : make_float2(0.05f, 0.05f);
      if (!conductor_alpha_controls(alpha, &alpha_controls)) {
        return false;
      }
      metallic->set_alpha_x(alpha.x);
      metallic->set_alpha_y(alpha.y);
      metallic->set_roughness(alpha_controls.roughness);
      metallic->set_anisotropy(alpha_controls.anisotropy);
      metallic->set_rotation(alpha_controls.rotation);
      if (const auto tangent = node.vector3_inputs.find("tangent");
          tangent != node.vector3_inputs.end())
      {
        metallic->set_tangent(tangent->second);
      }
      else if (!node.links.contains("tangent") && alpha.x != alpha.y) {
        /* Keep the BSDF output's Tworld default identical to SurfaceShader. */
        TangentNode *default_tangent = graph->create_node<TangentNode>();
        default_tangent->name = node.name + ".tangent";
        default_tangent->set_direction_type(NODE_TANGENT_UVMAP);
        graph->connect(default_tangent->output("Tangent"), metallic->input("Tangent"));
      }
      if (!node.links.contains("thinfilm_thickness")) {
        const float *thickness = ctx.find(node.inputs, "thinfilm_thickness");
        metallic->set_thin_film_thickness(thickness != nullptr ? *thickness : 0.0f);
      }
      if (!node.links.contains("thinfilm_ior")) {
        const float *thinfilm_ior = ctx.find(node.inputs, "thinfilm_ior");
        metallic->set_thin_film_ior(thinfilm_ior != nullptr ? *thinfilm_ior : 1.5f);
      }
      const float *weight_literal = ctx.find(node.inputs, "weight");
      const float weight_value = weight_literal != nullptr ? *weight_literal : 1.0f;
      if (weight_value != 1.0f) {
        metallic->name = node.name + ".weighted_metallic";
        ctx.lowered_nodes.emplace(metallic->name, metallic);
        TransparentBsdfNode *zero = graph->create_node<TransparentBsdfNode>();
        zero->name = node.name + ".weight_null";
        zero->set_color(zero_float3());
        ctx.lowered_nodes.emplace(zero->name, zero);
        MixClosureNode *mix = graph->create_node<MixClosureNode>();
        mix->set_fac(weight_value);
        graph->connect(zero->output("BSDF"), mix->input("Closure1"));
        graph->connect(metallic->output("BSDF"), mix->input("Closure2"));
        lowered = mix;
      }
      else {
        lowered = metallic;
      }
    }
  }
  if (lowered == nullptr) {
    /* Unreachable past validate: the only family flavor with no arm above is
     * a LAMA microfacet whose output is not SurfaceShader, which the validate
     * handler refused (the god chain would have fallen into the creation
     * segment's generic fallback; fail closed instead -- REDUCED, ledgered). */
    return false;
  }
  /* The creation segment's shared name/registration tail (none of this
   * family's arms sets preserve_lowered_name). */
  lowered->name = node.name;
  ctx.lowered_nodes.emplace(node.name, lowered);
  return true;
}

/* ---------------------------------------------------------------------- */
/* Connection-pass handler. Branch order reproduces the god chain: the
 * generalized_schlick normal wiring, the SurfaceShader-typed fused
 * producer+microfacet arm, then the BSDF-typed is_bsdf_producer arm. A LAMA
 * microfacet whose output is not SurfaceShader matched no connect branch in
 * the god chain and stays a no-op here. */

bool lower_connect_closures_leaf(const Node &node, const LowerContext &ctx)
{
  ShaderGraph *graph = ctx.graph;
  /* Direct pbrlib/LAMA BSDF leaf dual-purpose connect wiring -- see the
   * matching comments in the validate and create handlers. Only the
   * SurfaceShader-typed (generic <surface> closure-graph) flavor is wired
   * by the fused arm. Direct subsurface uses ClosureWeight; the other leaves
   * retain their linked-weight SurfaceMixWeight delta. The BSDF-typed flavor
   * takes the generic is_bsdf_producer arm below. */
  if (node.nodedef == generalized_schlick_bsdf_id) {
    if (const auto normal = node.links.find("normal"); normal != node.links.end()) {
      const float *weight_value = ctx.find(node.inputs, "weight");
      ShaderNode *bsdf = ctx.require_lowered(weight_value != nullptr && *weight_value != 1.0f ?
                                                 node.name + ".weighted_metallic" :
                                                 node.name,
                                             node);
      if (bsdf == nullptr) {
        return false;
      }
      graph->connect(ctx.resolve_output(normal->second), bsdf->input("Normal"));
    }
    return true;
  }
  const Type *out_type = ctx.find(node.outputs, "out");
  if ((is_bsdf_producer(node.nodedef) || is_lama_microfacet_surface_bsdf(node.nodedef)) &&
      out_type != nullptr && *out_type == Type::SurfaceShader)
  {
    const float *weight_value = ctx.find(node.inputs, "weight");
    ShaderNode *bsdf = ctx.require_lowered(node.nodedef == conductor_bsdf_id &&
                                                   weight_value != nullptr &&
                                                   *weight_value != 1.0f ?
                                               node.name + ".weighted_metallic" :
                                               node.name,
                                           node);
    if (bsdf == nullptr) {
      return false;
    }
    if (const auto color = node.links.find("color"); color != node.links.end()) {
      graph->connect(ctx.resolve_output(color->second), bsdf->input("Color"));
    }
    if (const auto tint = node.links.find("tint"); tint != node.links.end()) {
      graph->connect(ctx.resolve_output(tint->second), bsdf->input("Color"));
    }
    if (const auto roughness = node.links.find("roughness"); roughness != node.links.end()) {
      ShaderOutput *source_output = ctx.resolve_output(roughness->second);
      if (node.nodedef == sheen_bsdf_id && sheen_uses_conty_kulla(node)) {
        core_connect_sheen_conty_kulla_roughness(
            graph, node.name, source_output, bsdf->input("Roughness"));
      }
      else {
        graph->connect(source_output, bsdf->input("Roughness"));
      }
    }
    const char *radius_input = node.nodedef == lama_sss_id ? "sssRadius" : "radius";
    if (const auto radius = node.links.find(radius_input); radius != node.links.end()) {
      graph->connect(ctx.resolve_output(radius->second), bsdf->input("Radius"));
    }
    const char *anisotropy_input = node.nodedef == lama_sss_id ? "sssAnisotropy" : "anisotropy";
    if (const auto anisotropy = node.links.find(anisotropy_input);
        anisotropy != node.links.end())
    {
      graph->connect(ctx.resolve_output(anisotropy->second), bsdf->input("Anisotropy"));
    }
    if (const auto ior = node.links.find("ior"); ior != node.links.end()) {
      graph->connect(ctx.resolve_output(ior->second), bsdf->input("IOR"));
    }
    /* validate() admits a Vector3 link on ND_chiang_hair_bsdf
     * absorption_coefficient for this SurfaceShader flavor too, but only the
     * BSDF-typed connect arm below wired it, so a chiang under a generic
     * <surface> rendered with the unauthored absorption 0. Wire it here;
     * never connect a null socket. */
    if (const auto absorption = node.links.find("absorption_coefficient");
        absorption != node.links.end())
    {
      ShaderInput *absorption_input = bsdf->input("Absorption Coefficient");
      if (absorption_input == nullptr) {
        return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                        ") has a linked absorption_coefficient but its Cycles closure has no "
                        "Absorption Coefficient input");
      }
      graph->connect(ctx.resolve_output(absorption->second), absorption_input);
    }
    if (const auto extinction = node.links.find("extinction"); extinction != node.links.end()) {
      graph->connect(ctx.resolve_output(extinction->second), bsdf->input("Extinction"));
    }
    if (const auto thinfilm_thickness = node.links.find("thinfilm_thickness");
        thinfilm_thickness != node.links.end())
    {
      graph->connect(ctx.resolve_output(thinfilm_thickness->second),
                     bsdf->input("Thin Film Thickness"));
    }
    if (const auto thinfilm_ior = node.links.find("thinfilm_ior");
        thinfilm_ior != node.links.end())
    {
      graph->connect(ctx.resolve_output(thinfilm_ior->second), bsdf->input("Thin Film IOR"));
    }
    if (const auto normal = node.links.find("normal"); normal != node.links.end()) {
      graph->connect(ctx.resolve_output(normal->second), bsdf->input("Normal"));
    }
    else if (const auto literal = node.vector3_inputs.find("normal");
             literal != node.vector3_inputs.end() && !is_zero(literal->second))
    {
      /* An unlinked Normal socket falls back to the shading normal, so the
       * literal is seeded through a constant vector node, as the BSDF-typed
       * leaves already do. */
      VectorMathNode *constant = graph->create_node<VectorMathNode>();
      constant->name = node.name + ".normal";
      constant->set_math_type(NODE_VECTOR_MATH_ADD);
      constant->set_vector1(literal->second);
      constant->set_vector2(zero_float3());
      graph->connect(constant->output("Vector"), bsdf->input("Normal"));
    }
    if (node.nodedef == conductor_bsdf_id || node.nodedef == lama_conductor_id ||
        node.nodedef == dielectric_bsdf_id || node.nodedef == lama_iridescence_id)
    {
      const char *tangent_name = is_lama_direct_leaf_bsdf(node.nodedef) ? "anisotropyDirection" :
                                                                          "tangent";
      if (const auto tangent = node.links.find(tangent_name); tangent != node.links.end()) {
        graph->connect(ctx.resolve_output(tangent->second), bsdf->input("Tangent"));
      }
    }
    if (node.nodedef == lama_iridescence_id) {
      for (const auto &[film_name, socket] :
           {std::pair{"thinfilm_thickness", "Thin Film Thickness"},
            std::pair{"thinfilm_ior", "Thin Film IOR"}})
      {
        if (const auto film = node.links.find(film_name); film != node.links.end()) {
          graph->connect(ctx.resolve_output(film->second), bsdf->input(socket));
        }
      }
    }
    if (const auto weight = node.links.find("weight"); weight != node.links.end()) {
      if (node.nodedef == subsurface_bsdf_id || node.nodedef == burley_diffuse_bsdf_id) {
        graph->connect(ctx.resolve_output(weight->second), bsdf->input("ClosureWeight"));
      }
      else {
        MathNode *weight_delta = graph->create_node<MathNode>();
        weight_delta->name = node.name + ".weight_delta";
        weight_delta->set_math_type(NODE_MATH_SUBTRACT);
        weight_delta->set_value2(1.0f);
        graph->connect(ctx.resolve_output(weight->second), weight_delta->input("Value1"));
        graph->connect(weight_delta->output("Value"), bsdf->input("SurfaceMixWeight"));
      }
    }
    return true;
  }

  if (is_bsdf_producer(node.nodedef)) {
    const float *weight_value = ctx.find(node.inputs, "weight");
    ShaderNode *bsdf = ctx.require_lowered(node.nodedef == conductor_bsdf_id &&
                                                   weight_value != nullptr &&
                                                   *weight_value != 1.0f ?
                                               node.name + ".weighted_metallic" :
                                               node.name,
                                           node);
    if (bsdf == nullptr) {
      return false;
    }
    if (node.nodedef == subsurface_bsdf_id || node.nodedef == burley_diffuse_bsdf_id) {
      if (const auto link = node.links.find("weight"); link != node.links.end()) {
        graph->connect(ctx.resolve_output(link->second), bsdf->input("ClosureWeight"));
      }
    }
    if (const auto link = node.links.find("color"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second), bsdf->input("Color"));
    }
    if (const auto link = node.links.find("tint"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second), bsdf->input("Color"));
    }
    if (const auto link = node.links.find("radius"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second), bsdf->input("Radius"));
    }
    if (const auto link = node.links.find("ior"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second), bsdf->input("IOR"));
    }
    if (const auto link = node.links.find("extinction"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second), bsdf->input("Extinction"));
    }
    if (const auto link = node.links.find("thinfilm_thickness"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second), bsdf->input("Thin Film Thickness"));
    }
    if (const auto link = node.links.find("thinfilm_ior"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second), bsdf->input("Thin Film IOR"));
    }
    if (const auto link = node.links.find("anisotropy"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second), bsdf->input("Anisotropy"));
    }
    if (node.nodedef == oren_nayar_diffuse_bsdf_id || node.nodedef == burley_diffuse_bsdf_id ||
        node.nodedef == sheen_bsdf_id)
    {
      /* Only these two admit a linked (non-literal) "roughness" -- the
       * others' "roughness" is either transformed before the closure (LAMA
       * sheen) or a vector2 anisotropic-roughness input, which validate()
       * requires to be a literal, isotropic value. */
      if (const auto link = node.links.find("roughness"); link != node.links.end()) {
        ShaderOutput *source_output = ctx.resolve_output(link->second);
        if (node.nodedef == sheen_bsdf_id && sheen_uses_conty_kulla(node)) {
          core_connect_sheen_conty_kulla_roughness(
              graph, node.name, source_output, bsdf->input("Roughness"));
        }
        else {
          graph->connect(source_output, bsdf->input("Roughness"));
        }
      }
    }
    if (const auto link = node.links.find("absorption_coefficient"); link != node.links.end()) {
      graph->connect(ctx.resolve_output(link->second), bsdf->input("Absorption Coefficient"));
    }
    if (const auto link = node.links.find("normal"); link != node.links.end()) {
      /* validate() refuses a linked normal on closures without a Normal socket
       * (chiang_hair_bsdf -> PrincipledHairBsdfNode); never hand
       * ShaderGraph::connect a null input if that ever regresses. */
      ShaderInput *normal_input = bsdf->input("Normal");
      if (normal_input == nullptr) {
        return ctx.fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                        ") has a linked normal but its Cycles closure has no Normal input");
      }
      graph->connect(ctx.resolve_output(link->second), normal_input);
    }
    if (node.nodedef == conductor_bsdf_id) {
      if (const auto link = node.links.find("tangent"); link != node.links.end()) {
        graph->connect(ctx.resolve_output(link->second), bsdf->input("Tangent"));
      }
    }
    return true;
  }
  /* A LAMA microfacet BSDF-typed flavor matched no connect branch in the god
   * chain: no-op, exactly as before the move. */
  return true;
}

}  // namespace

void register_closures_leaf_nodedefs(NodeDefRegistry &registry)
{
  /* The leaf closure ids keep NULL resolve_output and sidecar hooks: their
   * outputs resolve through graph.cpp's generic lowered_output() BSDF /
   * SurfaceShader type sections (shared with the unregistered surface
   * models -- annotated there), and no closure id has a sidecar term. */
  NodeDefHandlers handlers;
  handlers.validate = validate_closures_leaf;
  handlers.lower_create = lower_create_closures_leaf;
  handlers.lower_connect = lower_connect_closures_leaf;
  for (const char *nodedef_id : {burley_diffuse_bsdf_id,
                                 oren_nayar_diffuse_bsdf_id,
                                 translucent_bsdf_id,
                                 sheen_bsdf_id,
                                 subsurface_bsdf_id,
                                 conductor_bsdf_id,
                                 dielectric_bsdf_id,
                                 chiang_hair_bsdf_id,
                                 generalized_schlick_bsdf_id,
                                 lama_diffuse_id,
                                 lama_translucent_id,
                                 lama_sss_id,
                                 lama_sheen_id,
                                 lama_conductor_id,
                                 lama_iridescence_id})
  {
    registry.add(nodedef_id, handlers);
  }
}

}  // namespace materialx

CCL_NAMESPACE_END
