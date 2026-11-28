/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* read_core.cpp -- cross-cutting reader machinery carved out of
 * usdshade_reader.cpp by SPLIT-PLAN step 15: the closure-graph walker spine
 * (per-NodeDef dispatch through ReaderHandlers::read_surface_closure), the
 * typed closure-input readers the closure families consume through the core_
 * names, and the VDF/volume terminal surface (read_vdf_coefficients /
 * resolve_volume_terminal_source), consumed by the volume terminal path
 * through core_resolve_volume_terminal_source(). God-file services are
 * consulted through the core_ forwarders defined in usdshade_reader.cpp. */

#include "materialx/read_registry.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <unordered_map>
#include <unordered_set>

#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/token.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/sdf/types.h>
#include <pxr/usd/usd/attribute.h>
#include <pxr/usd/usdShade/connectableAPI.h>
#include <pxr/usd/usdShade/input.h>
#include <pxr/usd/usdShade/nodeGraph.h>
#include <pxr/usd/usdShade/output.h>
#include <pxr/usd/usdShade/shader.h>
#include <pxr/usd/usdShade/utils.h>

#include "materialx/graph.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* Per-TU copies of the NodeDef id constants the moved surfaces read; the
 * reader god file keeps its own copies for its staying branches. */
constexpr const char *absorption_vdf_id = "ND_absorption_vdf";
constexpr const char *add_bsdf_id = "ND_add_bsdf";
constexpr const char *add_edf_id = "ND_add_edf";
constexpr const char *add_vdf_id = "ND_add_vdf";
constexpr const char *anisotropic_vdf_id = "ND_anisotropic_vdf";
constexpr const char *burley_diffuse_bsdf_id = "ND_burley_diffuse_bsdf";
constexpr const char *chiang_hair_bsdf_id = "ND_chiang_hair_bsdf";
constexpr const char *chiang_hair_roughness_id = "ND_chiang_hair_roughness";
constexpr const char *conductor_bsdf_id = "ND_conductor_bsdf";
constexpr const char *convert_color3_vector3_id = "ND_convert_color3_vector3";
constexpr const char *dielectric_bsdf_id = "ND_dielectric_bsdf";
constexpr const char *dot_volumeshader_id = "ND_dot_volumeshader";
constexpr const char *generalized_schlick_bsdf_id = "ND_generalized_schlick_bsdf";
constexpr const char *generalized_schlick_edf_id = "ND_generalized_schlick_edf";
constexpr const char *lama_add_bsdf_id = "ND_lama_add_bsdf";
constexpr const char *lama_add_edf_id = "ND_lama_add_edf";
constexpr const char *lama_conductor_id = "ND_lama_conductor";
constexpr const char *lama_diffuse_id = "ND_lama_diffuse";
constexpr const char *lama_emission_id = "ND_lama_emission";
constexpr const char *lama_iridescence_id = "ND_lama_iridescence";
constexpr const char *lama_mix_bsdf_id = "ND_lama_mix_bsdf";
constexpr const char *lama_mix_edf_id = "ND_lama_mix_edf";
constexpr const char *lama_sheen_id = "ND_lama_sheen";
constexpr const char *lama_sss_id = "ND_lama_sss";
constexpr const char *lama_translucent_id = "ND_lama_translucent";
constexpr const char *mix_bsdf_id = "ND_mix_bsdf";
constexpr const char *mix_color3_id = "ND_mix_color3";
constexpr const char *mix_edf_id = "ND_mix_edf";
constexpr const char *mix_vdf_id = "ND_mix_vdf";
constexpr const char *mix_vector3_id = "ND_mix_vector3";
constexpr const char *mix_volumeshader_id = "ND_mix_volumeshader";
constexpr const char *multiply_bsdfc_id = "ND_multiply_bsdfC";
constexpr const char *multiply_bsdff_id = "ND_multiply_bsdfF";
constexpr const char *multiply_edfc_id = "ND_multiply_edfC";
constexpr const char *multiply_edff_id = "ND_multiply_edfF";
constexpr const char *multiply_vdfc_id = "ND_multiply_vdfC";
constexpr const char *multiply_vdff_id = "ND_multiply_vdfF";
constexpr const char *multiply_vector3_fa_id = "ND_multiply_vector3FA";
constexpr const char *oren_nayar_diffuse_bsdf_id = "ND_oren_nayar_diffuse_bsdf";
constexpr const char *sheen_bsdf_id = "ND_sheen_bsdf";
constexpr const char *subsurface_bsdf_id = "ND_subsurface_bsdf";
constexpr const char *translucent_bsdf_id = "ND_translucent_bsdf";
constexpr const char *uniform_edf_id = "ND_uniform_edf";
constexpr const char *volume_combinator_id = "ND_volume";
constexpr const char *volume_material_id = "ND_volumematerial";

/**
 * volume terminal. Read one literal-or-linked vector3 VDF input
 * (`absorption`, `scattering`) directly into a Color3Input, without
 * requiring a throwaway Node the way the OpenPBR terminal-input helpers do.
 *
 * ND_absorption_vdf/ND_anisotropic_vdf's real MaterialX 1.39 nodedef
 * (pbrlib/pbrlib_defs.mtlx) declares 'absorption'/'scattering' as
 * `vector3`, not `color3` -- UsdMtlx therefore surfaces them as
 * SdfValueTypeNames->Float3 or Vector3f, both USD spellings for the
 * vector3 convention used elsewhere in this reader.
 * A Color3f-typed input here is a genuine type mismatch against the
 * nodedef and fails closed rather than being silently accepted.
 */
bool read_volume_color_input(const pxr::UsdShadeShader &vdf,
                             const char *input_name,
                             Graph *graph,
                             Color3Input *result,
                             string *error_message)
{
  const pxr::UsdShadeInput input = vdf.GetInput(pxr::TfToken(input_name));
  if (!input) {
    result->is_linked = false;
    return true;
  }
  if (!core_is_usd_vector3_type(input.GetTypeName())) {
    core_set_error(error_message, string("MaterialX volume '") + input_name + "' must be a vector3");
    return false;
  }
  if (!input.HasConnectedSource()) {
    pxr::GfVec3f value;
    if (!input.Get(&value)) {
      core_set_error(error_message,
                string("MaterialX volume '") + input_name + "' has no vector3 value");
      return false;
    }
    result->value = make_float3(value[0], value[1], value[2]);
    result->is_linked = false;
    return true;
  }
  std::unordered_set<string> active_shaders;
  if (!core_read_vector3_output(input, graph, &result->link, &active_shaders, 0, error_message)) {
    return false;
  }
  result->is_linked = true;
  return true;
}

/**
 * read ND_uniform_edf's `color` input (real MaterialX 1.39 nodedef:
 * pbrlib/pbrlib_defs.mtlx declares it as color3 -- unlike 'absorption'/
 * 'scattering' above, emission color genuinely is a color3, so this one
 * correctly checks Color3f and reuses read_color_output.
 */
bool read_volume_emission_color(const pxr::UsdShadeShader &edf,
                                Graph *graph,
                                Color3Input *result,
                                string *error_message)
{
  const pxr::UsdShadeInput input = edf.GetInput(pxr::TfToken("color"));
  if (!input) {
    result->is_linked = false;
    return true;
  }
  if (input.GetTypeName() != pxr::SdfValueTypeNames->Color3f) {
    core_set_error(error_message, "MaterialX volume 'edf' color input must be a color3f");
    return false;
  }
  if (!input.HasConnectedSource()) {
    pxr::GfVec3f value;
    if (!input.Get(&value)) {
      core_set_error(error_message, "MaterialX volume 'edf' color input has no color3f value");
      return false;
    }
    result->value = make_float3(value[0], value[1], value[2]);
    result->is_linked = false;
    return true;
  }
  std::unordered_set<string> active_shaders;
  if (!core_read_color_output(input, graph, &result->link, &active_shaders, 0, error_message)) {
    return false;
  }
  result->is_linked = true;
  return true;
}

/** Read one literal-or-linked float VDF input (`anisotropy`). */
bool read_volume_float_input(const pxr::UsdShadeShader &vdf,
                             const char *input_name,
                             const float default_value,
                             Graph *graph,
                             FloatInput *result,
                             string *error_message)
{
  const pxr::UsdShadeInput input = vdf.GetInput(pxr::TfToken(input_name));
  if (!input) {
    result->value = default_value;
    result->is_linked = false;
    return true;
  }
  if (input.GetTypeName() != pxr::SdfValueTypeNames->Float) {
    core_set_error(error_message, string("MaterialX volume '") + input_name + "' must be a float");
    return false;
  }
  if (!input.HasConnectedSource()) {
    if (!input.Get(&result->value)) {
      core_set_error(error_message, string("MaterialX volume '") + input_name + "' has no float value");
      return false;
    }
    result->is_linked = false;
    return true;
  }
  std::unordered_set<string> active_shaders;
  std::unordered_map<string, string> emitted_shaders;
  if (!core_read_float_output(
          input, graph, &result->link, &active_shaders, &emitted_shaders, 0, error_message))
  {
    return false;
  }
  result->is_linked = true;
  return true;
}

/**
 * Closure combinator lowering: a resolved VDF's coefficient bundle, in the
 * same absorption/scattering/anisotropy shape VolumeCoefficientsNode
 * natively carries. `has_scattering` distinguishes "scattering is exactly
 * zero" (an absorption_vdf branch, or a subtree built only from such
 * branches) from "scattering may be non-zero" (an anisotropic_vdf branch),
 * which read_vdf_coefficients() needs to decide whether two operands'
 * anisotropy values can be honestly combined (see ND_add_vdf below).
 */
/* VdfCoefficients lives in read_registry.h (the god volume terminal path
 * consumes it through core_resolve_volume_terminal_source's VolumeTerminal). */

/** Emit a real binary vector3 math node (ND_add_vector3, ND_multiply_vector3)
 *  combining two absorption/scattering operands, each either literal or
 *  already-linked -- mirroring core_read_vector3_output()'s own construction of
 *  the same nodedefs (see its "ND_add_vector3"/"ND_multiply_vector3"
 *  branch) when reading them directly out of an authored MaterialX graph.
 *  Vector3, not Color3: ND_absorption_vdf/ND_anisotropic_vdf's real 1.39
 *  nodedef declares 'absorption'/'scattering' as vector3 (see
 *  read_volume_color_input() above), so this combinator machinery has to
 *  stay in that same type family to combine with what those leaves
 *  actually produce. */
Link combine_vector3(Graph *graph,
                     const char *nodedef,
                     const Color3Input &in1,
                     const Color3Input &in2,
                     const string &synth_path)
{
  Node math;
  math.name = core_unique_node_name(*graph, synth_path, synth_path + "#");
  math.nodedef = nodedef;
  if (in1.is_linked) {
    math.links["in1"] = in1.link;
  }
  else {
    math.vector3_inputs["in1"] = in1.value;
  }
  if (in2.is_linked) {
    math.links["in2"] = in2.link;
  }
  else {
    math.vector3_inputs["in2"] = in2.value;
  }
  math.outputs["out"] = Type::Vector3;
  const Link link{math.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(math));
  return link;
}

/** Emit a real ND_multiply_vector3FA node (vector3 * float scale) scaling an
 *  absorption/scattering operand by a literal or graph-driven weight --
 *  mirrors core_read_vector3_output()'s own construction of the same nodedef,
 *  whose float 'in2' may be a literal or a linked float. */
Link scale_vector3(Graph *graph,
                   const Color3Input &in1,
                   const FloatInput &scale,
                   const string &synth_path)
{
  Node math;
  math.name = core_unique_node_name(*graph, synth_path, synth_path + "#");
  math.nodedef = multiply_vector3_fa_id;
  if (in1.is_linked) {
    math.links["in1"] = in1.link;
  }
  else {
    math.vector3_inputs["in1"] = in1.value;
  }
  if (scale.is_linked) {
    math.links["in2"] = scale.link;
  }
  else {
    math.inputs["in2"] = scale.value;
  }
  math.outputs["out"] = Type::Vector3;
  const Link link{math.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(math));
  return link;
}

/** Emit a real ND_mix_vector3 node lerping two absorption/scattering
 *  operands by a literal weight -- mirrors combine_vector3()/scale_vector3()
 *  above, and core_read_vector3_output()'s own construction of the same nodedef
 *  (see its "ND_mix_vector3" branch, using the real nodedef's "fg"/"bg"/
 *  "mix" input names) when reading it directly out of an authored MaterialX
 *  graph. */
Link mix_vector3(Graph *graph,
                 const Color3Input &fg,
                 const Color3Input &bg,
                 const FloatInput &mix_weight,
                 const string &synth_path)
{
  Node math;
  math.name = core_unique_node_name(*graph, synth_path, synth_path + "#");
  math.nodedef = mix_vector3_id;
  if (fg.is_linked) {
    math.links["fg"] = fg.link;
  }
  else {
    math.vector3_inputs["fg"] = fg.value;
  }
  if (bg.is_linked) {
    math.links["bg"] = bg.link;
  }
  else {
    math.vector3_inputs["bg"] = bg.value;
  }
  /* ND_mix_vector3's validate()/lower() accept exactly one of a literal or a
   * linked float 'mix' (graph.cpp is_mix()), so a graph-driven weight lowers
   * through the same native mix factor socket. */
  if (mix_weight.is_linked) {
    math.links["mix"] = mix_weight.link;
  }
  else {
    math.inputs["mix"] = mix_weight.value;
  }
  math.outputs["out"] = Type::Vector3;
  const Link link{math.name, "out", Type::Vector3};
  graph->nodes.push_back(std::move(math));
  return link;
}

/** Emit a real ND_mix_color3 node lerping two emission-color operands by a
 *  literal or linked weight -- same construction as mix_vector3() above, but Color3
 *  (not Vector3): ND_uniform_edf's real 1.39 nodedef declares 'color' as
 *  color3 (see read_volume_emission_color()'s comment), and graph.cpp's
 *  validate() requires Graph::volume_emission's link to be Type::Color3, so
 *  this has to stay in that type family rather than reusing mix_vector3(). */
Link mix_color3(Graph *graph,
                const Color3Input &fg,
                const Color3Input &bg,
                const FloatInput &mix_weight,
                const string &synth_path)
{
  Node mix;
  mix.name = core_unique_node_name(*graph, synth_path, synth_path + "#");
  mix.nodedef = mix_color3_id;
  if (fg.is_linked) {
    mix.links["fg"] = fg.link;
  }
  else {
    mix.color3_inputs["fg"] = fg.value;
  }
  if (bg.is_linked) {
    mix.links["bg"] = bg.link;
  }
  else {
    mix.color3_inputs["bg"] = bg.value;
  }
  if (mix_weight.is_linked) {
    mix.links["mix"] = mix_weight.link;
  }
  else {
    mix.inputs["mix"] = mix_weight.value;
  }
  mix.outputs["out"] = Type::Color3;
  const Link link{mix.name, "out", Type::Color3};
  graph->nodes.push_back(std::move(mix));
  return link;
}

/** Generalized endpoint resolution for closure combinators: resolve a
 *  connection to one of the VDF NodeDefs this reader has a real, native
 *  mapping for -- the two leaves (ND_anisotropic_vdf, ND_absorption_vdf),
 *  or the additive/scaling/mixing combinators over them (ND_add_vdf,
 *  ND_multiply_vdfF, ND_multiply_vdfC, ND_mix_vdf). ND_layer_vdf is
 *  deliberately not in this list -- see read_vdf_coefficients() callers for
 *  why (an honest, not-yet-attempted boundary, not a silent substitution).
 */
bool resolve_vdf_shader(const pxr::UsdShadeConnectableAPI &source,
                        const pxr::TfToken &source_name,
                        const pxr::UsdShadeAttributeType source_type,
                        const pxr::SdfValueTypeName &expected_type,
                        pxr::UsdShadeShader *vdf,
                        string *matched_id)
{
  static const char *candidates[] = {anisotropic_vdf_id,
                                     absorption_vdf_id,
                                     multiply_vdff_id,
                                     multiply_vdfc_id,
                                     add_vdf_id,
                                     mix_vdf_id};
  for (const char *id : candidates) {
    std::unordered_set<string> active_endpoints;
    if (core_resolve_connected_shader(source,
                                 source_name,
                                 source_type,
                                 id,
                                 expected_type,
                                 vdf,
                                 &active_endpoints,
                                 0,
                                 nullptr))
    {
      *matched_id = id;
      return true;
    }
  }
  return false;
}

/** ND_volume's 'vdf'/'edf' NodeDef defaults are value="" (pbrlib_defs.mtlx):
 *  the empty VDF (no absorption, no scattering) and the empty EDF (no
 *  emission). Such an input is omitted, or authored as an unconnected token
 *  with no value or the empty token -- the same predicate ND_light's empty
 *  'edf' uses. An unconnected input carrying any other opinion (a non-empty
 *  literal, a non-token type) is not the NodeDef default and fails closed.
 *  Batch 34: the same NodeDef default (value="") applies to every closure-
 *  typed combinator operand -- ND_multiply_vdfF/C 'in1', ND_mix_vdf 'fg'/'bg',
 *  ND_mix_volumeshader 'fg'/'bg', ND_dot_volumeshader 'in'. */
bool volume_closure_input_is_empty(const pxr::UsdShadeInput &input)
{
  if (!input) {
    return true;
  }
  if (input.HasConnectedSource() || input.GetTypeName() != pxr::SdfValueTypeNames->Token) {
    return false;
  }
  if (core_composed_connection_count(input.GetAttr()) != 0) {
    return false; /* dangling connection: not empty */
  }
  if (!input.GetAttr().HasAuthoredValueOpinion()) {
    return true;
  }
  pxr::TfToken literal;
  return input.Get(&literal) && literal.IsEmpty();
}

/* The VDF/volume closure surface (read_vdf_coefficients,
 * resolve_volume_terminal_source and their callers): reached only from
 * read_usdshade_graph()'s volume terminal path, which consumes it through
 * core_resolve_volume_terminal_source(). Carved here by step 15 (the
 * phase3m P10.2 deferral 2); no per-NodeDef dispatch surface exists, so it
 * stays whole-surface core machinery rather than registry hooks. */
bool read_vdf_coefficients(const pxr::UsdShadeConnectableAPI &source,
                           const pxr::TfToken &source_name,
                           const pxr::UsdShadeAttributeType source_type,
                           const pxr::SdfValueTypeName &expected_type,
                           Graph *graph,
                           const int depth,
                           VdfCoefficients *result,
                           string *error_message);

/** Read one VDF-typed combinator operand. An omitted operand (or
 *  the authored empty VDF, value="") is the MaterialX empty closure -- zero
 *  absorption, zero scattering, no phase function -- exactly as ND_add_vdf
 *  and ND_volume's 'vdf' already treat it. A connected operand recurses; any
 *  other unconnected opinion or a dangling connection fails closed. */
bool read_vdf_operand(const pxr::UsdShadeShader &vdf,
                      const char *operand_name,
                      const string &node_id,
                      Graph *graph,
                      const int depth,
                      VdfCoefficients *result,
                      string *error_message)
{
  const pxr::UsdShadeInput operand = vdf.GetInput(pxr::TfToken(operand_name));
  if (volume_closure_input_is_empty(operand)) {
    *result = VdfCoefficients();
    return true;
  }
  if (!operand.HasConnectedSource()) {
    core_set_error(error_message,
              node_id + " '" + operand_name +
                  "' VDF input must be connected or the empty VDF (value \"\")");
    return false;
  }
  const auto sources = operand.GetConnectedSources();
  if (sources.size() != 1) {
    core_set_error(error_message,
              node_id + " '" + operand_name + "' input must have exactly one source");
    return false;
  }
  return read_vdf_coefficients(sources[0].source,
                               sources[0].sourceName,
                               sources[0].sourceType,
                               operand.GetTypeName(),
                               graph,
                               depth + 1,
                               result,
                               error_message);
}

/**
 * Real native Cycles lowering for the VDF closure combinators, recursively
 * resolving a VDF connection down to its absorption/scattering/anisotropy
 * coefficients (the shape VolumeCoefficientsNode natively carries):
 *
 *  - ND_multiply_vdfF/ND_multiply_vdfC scale a VDF's absorption and
 *    scattering coefficients by a float/color3 weight -- an exact,
 *    physically-based mapping (scaling extinction/scattering coefficients
 *    is literally what "weighting" a VDF's contribution means). The weight
 *    may be a literal or graph-driven (linked into the same per-component
 *    multiply; a color3 weight via ND_convert_color3_vector3).
 *  - ND_add_vdf sums two VDFs' absorption and scattering coefficients --
 *    also exact (Beer-Lambert extinction/scattering coefficients add under
 *    superposition). Their anisotropy cannot always be combined honestly:
 *    VolumeCoefficientsNode carries exactly one scalar anisotropy (a single
 *    Henyey-Greenstein g) for its whole coefficient bundle, so if both
 *    operands contribute scattering with different (or graph-driven,
 *    unprovable) anisotropy, this fails closed with an explicit error
 *    rather than averaging or arbitrarily picking one -- a genuine
 *    architectural gap in Cycles' volume closure representation, not a
 *    missing mapping.
 *  - ND_mix_vdf lerps two VDFs' absorption and scattering coefficients by a
 *    literal 'mix' weight -- also exact (a linear interpolation of Beer-
 *    Lambert coefficients is a physically well-defined VDF, the same way
 *    ND_mix_vector3 lerps any other vector3 quantity). It hits the exact
 *    same anisotropy-superposition ceiling as ND_add_vdf above when both
 *    operands scatter with differing anisotropy. Its 'mix' weight may be a
 *    literal or a connected float (ND_mix_vector3 links it natively).
 *    ND_add_vdf treats an unconnected operand as the empty closure.
 *
 * ND_layer_vdf is not attempted this pass: its output is BSDF-typed
 * (layering a BSDF "top" over a VDF "base" interior) -- there is no
 * BSDF-typed link anywhere in this IR yet (Type::BSDF does not exist; only
 * terminal SurfaceShader/VolumeShader/LightShader types do), so it has no
 * home to lower into without inventing generic closure plumbing first.
 */
bool read_vdf_coefficients(const pxr::UsdShadeConnectableAPI &source,
                           const pxr::TfToken &source_name,
                           const pxr::UsdShadeAttributeType source_type,
                           const pxr::SdfValueTypeName &expected_type,
                           Graph *graph,
                           const int depth,
                           VdfCoefficients *result,
                           string *error_message)
{
  if (depth > 64) {
    core_set_error(error_message, "MaterialX VDF graph nesting exceeds maximum depth");
    return false;
  }

  pxr::UsdShadeShader vdf;
  string matched_id;
  if (!resolve_vdf_shader(source, source_name, source_type, expected_type, &vdf, &matched_id)) {
    core_set_error(error_message,
              "MaterialX VDF input must connect one of: ND_anisotropic_vdf, ND_absorption_vdf, "
              "ND_multiply_vdfF, ND_multiply_vdfC, ND_add_vdf, ND_mix_vdf (ND_layer_vdf is not "
              "yet supported -- see read_vdf_coefficients())");
    return false;
  }

  if (matched_id == anisotropic_vdf_id || matched_id == absorption_vdf_id) {
    const bool is_anisotropic = matched_id == anisotropic_vdf_id;
    if (!read_volume_color_input(vdf, "absorption", graph, &result->absorption, error_message)) {
      return false;
    }
    if (is_anisotropic) {
      if (!read_volume_color_input(vdf, "scattering", graph, &result->scattering, error_message)) {
        return false;
      }
      if (!read_volume_float_input(
              vdf, "anisotropy", 0.0f, graph, &result->anisotropy, error_message))
      {
        return false;
      }
    }
    else {
      result->scattering = Color3Input();
      result->anisotropy = FloatInput();
    }
    for (const pxr::UsdShadeInput &input : vdf.GetInputs()) {
      const string name = input.GetBaseName().GetString();
      const bool allowed = (name == "absorption") ||
                           (is_anisotropic && (name == "scattering" || name == "anisotropy"));
      if (!allowed) {
        core_set_error(error_message,
                  string(is_anisotropic ? "ND_anisotropic_vdf" : "ND_absorption_vdf") +
                      " has no direct Cycles equivalent: " + name);
        return false;
      }
    }
    result->has_scattering = is_anisotropic;
    return true;
  }

  if (matched_id == multiply_vdff_id || matched_id == multiply_vdfc_id) {
    const bool color_weight = matched_id == multiply_vdfc_id;
    const pxr::UsdShadeInput in2 = vdf.GetInput(pxr::TfToken("in2"));
    if (!in2) {
      core_set_error(error_message, matched_id + " requires a weight ('in2') input");
      return false;
    }
    /* The weight may be a literal or graph-driven (batch 33): scaling Beer-
     * Lambert coefficients is linear in the weight per shading point, so a
     * connected weight is the same exact multiply with its 'in2' socket
     * linked -- the ND_mix_vdf 'mix' precedent. */
    FloatInput scalar_weight;
    scalar_weight.value = 1.0f;
    Color3Input color_weight_input;
    color_weight_input.value = make_float3(1.0f, 1.0f, 1.0f);
    if (color_weight) {
      if (in2.GetTypeName() != pxr::SdfValueTypeNames->Color3f) {
        core_set_error(error_message, "ND_multiply_vdfC 'in2' must be a color3f");
        return false;
      }
      if (in2.HasConnectedSource()) {
        /* ND_multiply_vector3 takes a vector3 'in2': route the color3 weight
         * through the stdlib ND_convert_color3_vector3 (component-exact). */
        Link color_link;
        std::unordered_set<string> active_shaders;
        if (!core_read_color_output(in2, graph, &color_link, &active_shaders, 0, error_message)) {
          return false;
        }
        Node convert;
        const string convert_path = vdf.GetPath().GetString() + ".in2";
        convert.name = core_unique_node_name(*graph, convert_path, convert_path + "#");
        convert.nodedef = convert_color3_vector3_id;
        convert.links["in"] = color_link;
        convert.outputs["out"] = Type::Vector3;
        color_weight_input.link = Link{convert.name, "out", Type::Vector3};
        color_weight_input.is_linked = true;
        graph->nodes.push_back(std::move(convert));
      }
      else {
        pxr::GfVec3f value;
        if (!in2.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
            !std::isfinite(value[2]))
        {
          core_set_error(error_message,
                    "ND_multiply_vdfC requires a finite literal or connected 'in2'");
          return false;
        }
        color_weight_input.value = make_float3(value[0], value[1], value[2]);
      }
    }
    else {
      if (in2.GetTypeName() != pxr::SdfValueTypeNames->Float) {
        core_set_error(error_message, "ND_multiply_vdfF 'in2' must be a float");
        return false;
      }
      if (!read_volume_float_input(vdf, "in2", 1.0f, graph, &scalar_weight, error_message)) {
        return false;
      }
      if (!scalar_weight.is_linked && !std::isfinite(scalar_weight.value)) {
        core_set_error(error_message, "ND_multiply_vdfF requires a finite literal or connected 'in2'");
        return false;
      }
    }
    /* Batch 34: an omitted/empty 'in1' is the empty VDF (NodeDef value=""),
     * so the scaled result is the empty VDF too -- zero coefficients through
     * the same multiply, consistent with ND_add_vdf's empty operand. */
    VdfCoefficients sub;
    if (!read_vdf_operand(vdf, "in1", matched_id, graph, depth, &sub, error_message)) {
      return false;
    }
    const string synth_base = vdf.GetPath().GetString();
    if (color_weight) {
      result->absorption.link = combine_vector3(graph,
                                                "ND_multiply_vector3",
                                                sub.absorption,
                                                color_weight_input,
                                                synth_base + ".absorption");
      result->scattering.link = combine_vector3(graph,
                                                "ND_multiply_vector3",
                                                sub.scattering,
                                                color_weight_input,
                                                synth_base + ".scattering");
    }
    else {
      result->absorption.link = scale_vector3(
          graph, sub.absorption, scalar_weight, synth_base + ".absorption");
      result->scattering.link = scale_vector3(
          graph, sub.scattering, scalar_weight, synth_base + ".scattering");
    }
    result->absorption.is_linked = true;
    result->scattering.is_linked = true;
    result->anisotropy = sub.anisotropy;
    result->has_scattering = sub.has_scattering;

    for (const pxr::UsdShadeInput &input : vdf.GetInputs()) {
      const string name = input.GetBaseName().GetString();
      if (name != "in1" && name != "in2") {
        core_set_error(error_message, matched_id + " has no direct Cycles equivalent: " + name);
        return false;
      }
    }
    return true;
  }

  if (matched_id == add_vdf_id) {
    /* MaterialX VDF inputs have no value: an unconnected 'in1'/'in2' is the
     * empty closure, i.e. zero absorption and zero scattering, which is the
     * additive identity of the coefficient sum below. An authored connection
     * that does not resolve to a source still fails closed. */
    VdfCoefficients a;
    VdfCoefficients b;
    for (const char *name : {"in1", "in2"}) {
      const pxr::UsdShadeInput operand = vdf.GetInput(pxr::TfToken(name));
      VdfCoefficients *coefficients = string(name) == "in1" ? &a : &b;
      if (!operand ||
          (!operand.HasConnectedSource() && !operand.GetAttr().HasAuthoredConnections()))
      {
        *coefficients = VdfCoefficients();
        continue;
      }
      const auto sources = operand.GetConnectedSources();
      if (sources.size() != 1) {
        core_set_error(error_message, "ND_add_vdf inputs must each have exactly one source");
        return false;
      }
      if (!read_vdf_coefficients(sources[0].source,
                                 sources[0].sourceName,
                                 sources[0].sourceType,
                                 operand.GetTypeName(),
                                 graph,
                                 depth + 1,
                                 coefficients,
                                 error_message))
      {
        return false;
      }
    }

    if (a.has_scattering && b.has_scattering) {
      const bool anisotropy_matches = !a.anisotropy.is_linked && !b.anisotropy.is_linked &&
                                      a.anisotropy.value == b.anisotropy.value;
      if (!anisotropy_matches) {
        core_set_error(error_message,
                  "ND_add_vdf: both operands contribute scattering with different (or "
                  "graph-driven) anisotropy -- Cycles' VolumeCoefficientsNode carries a single "
                  "scalar anisotropy for its whole coefficient bundle and cannot represent the "
                  "superposition of two independently-anisotropic phase functions; this is a "
                  "genuine architectural gap, not a missing mapping");
        return false;
      }
      result->anisotropy = a.anisotropy;
    }
    else if (a.has_scattering) {
      result->anisotropy = a.anisotropy;
    }
    else if (b.has_scattering) {
      result->anisotropy = b.anisotropy;
    }
    else {
      result->anisotropy = FloatInput();
    }

    const string synth_base = vdf.GetPath().GetString();
    result->absorption.link = combine_vector3(
        graph, "ND_add_vector3", a.absorption, b.absorption, synth_base + ".absorption");
    result->absorption.is_linked = true;

    result->scattering.link = combine_vector3(
        graph, "ND_add_vector3", a.scattering, b.scattering, synth_base + ".scattering");
    result->scattering.is_linked = true;
    result->has_scattering = a.has_scattering || b.has_scattering;

    for (const pxr::UsdShadeInput &input : vdf.GetInputs()) {
      const string name = input.GetBaseName().GetString();
      if (name != "in1" && name != "in2") {
        core_set_error(error_message, string("ND_add_vdf has no direct Cycles equivalent: ") + name);
        return false;
      }
    }
    return true;
  }

  if (matched_id == mix_vdf_id) {
    /* Batch 34: an omitted/empty 'fg' or 'bg' is the empty VDF (NodeDef
     * value=""): the lerp is then against zero coefficients. */
    VdfCoefficients a;
    VdfCoefficients b;
    if (!read_vdf_operand(vdf, "fg", mix_vdf_id, graph, depth, &a, error_message) ||
        !read_vdf_operand(vdf, "bg", mix_vdf_id, graph, depth, &b, error_message))
    {
      return false;
    }

    const pxr::UsdShadeInput mix_input = vdf.GetInput(pxr::TfToken("mix"));
    if (!mix_input || mix_input.GetTypeName() != pxr::SdfValueTypeNames->Float) {
      core_set_error(error_message, "ND_mix_vdf requires float input 'mix'");
      return false;
    }
    /* A literal or a connected float weight: lerping Beer-Lambert coefficients
     * is linear in the weight per shading point, so a graph-driven factor is
     * the same exact ND_mix_vector3 lerp with its 'mix' socket linked. */
    FloatInput mix_weight;
    if (!read_volume_float_input(vdf, "mix", 0.0f, graph, &mix_weight, error_message)) {
      return false;
    }
    if (!mix_weight.is_linked && !std::isfinite(mix_weight.value)) {
      core_set_error(error_message, "ND_mix_vdf requires a finite literal or connected 'mix' weight");
      return false;
    }

    if (a.has_scattering && b.has_scattering) {
      const bool anisotropy_matches = !a.anisotropy.is_linked && !b.anisotropy.is_linked &&
                                      a.anisotropy.value == b.anisotropy.value;
      if (!anisotropy_matches) {
        core_set_error(error_message,
                  "ND_mix_vdf: both operands contribute scattering with different (or "
                  "graph-driven) anisotropy -- the exact same architectural ceiling as "
                  "ND_add_vdf above (Cycles' VolumeCoefficientsNode carries a single scalar "
                  "anisotropy for its whole coefficient bundle and cannot represent the "
                  "superposition of two independently-anisotropic phase functions)");
        return false;
      }
      result->anisotropy = a.anisotropy;
    }
    else if (a.has_scattering) {
      result->anisotropy = a.anisotropy;
    }
    else if (b.has_scattering) {
      result->anisotropy = b.anisotropy;
    }
    else {
      result->anisotropy = FloatInput();
    }

    const string synth_base = vdf.GetPath().GetString();
    result->absorption.link = mix_vector3(
        graph, a.absorption, b.absorption, mix_weight, synth_base + ".absorption");
    result->absorption.is_linked = true;

    result->scattering.link = mix_vector3(
        graph, a.scattering, b.scattering, mix_weight, synth_base + ".scattering");
    result->scattering.is_linked = true;
    result->has_scattering = a.has_scattering || b.has_scattering;

    for (const pxr::UsdShadeInput &input : vdf.GetInputs()) {
      const string name = input.GetBaseName().GetString();
      if (name != "fg" && name != "bg" && name != "mix") {
        core_set_error(error_message, string("ND_mix_vdf has no direct Cycles equivalent: ") + name);
        return false;
      }
    }
    return true;
  }

  core_set_error(error_message, "MaterialX VDF resolution reached an unhandled matched NodeDef");
  return false;
}

/* VolumeTerminal lives in read_registry.h: the god volume terminal path
 * fills one through core_resolve_volume_terminal_source(). */

bool resolve_volume_terminal_source(const pxr::UsdShadeConnectableAPI &source,
                                    const pxr::TfToken &source_name,
                                    const pxr::UsdShadeAttributeType source_type,
                                    const pxr::SdfValueTypeName &expected_type,
                                    Graph *graph,
                                    const int depth,
                                    VolumeTerminal *result,
                                    string *error_message);

/** Read one volumeshader-typed combinator operand (ND_mix_volumeshader
 *  'fg'/'bg', ND_dot_volumeshader 'in'). An omitted operand or the authored
 *  empty volumeshader (NodeDef value="") is the empty closure: zero
 *  coefficients and zero emission, what ND_volume with an empty 'vdf' and
 *  empty 'edf' already lowers to. A connected operand (of `required_type`,
 *  when given) recurses; anything else fails closed. */
bool read_volume_terminal_operand(const pxr::UsdShadeShader &shader,
                                  const char *operand_name,
                                  const string &node_id,
                                  const pxr::SdfValueTypeName *required_type,
                                  Graph *graph,
                                  const int depth,
                                  VolumeTerminal *result,
                                  string *error_message)
{
  const pxr::UsdShadeInput operand = shader.GetInput(pxr::TfToken(operand_name));
  if (volume_closure_input_is_empty(operand)) {
    *result = VolumeTerminal();
    return true;
  }
  if (!operand.HasConnectedSource() || (required_type && operand.GetTypeName() != *required_type))
  {
    core_set_error(error_message,
              node_id + " '" + operand_name +
                  "' volumeshader input must be connected or the empty volumeshader (value \"\")");
    return false;
  }
  const auto sources = operand.GetConnectedSources();
  if (sources.size() != 1) {
    core_set_error(error_message,
              node_id + " '" + operand_name + "' input must have exactly one source");
    return false;
  }
  return resolve_volume_terminal_source(sources[0].source,
                                        sources[0].sourceName,
                                        sources[0].sourceType,
                                        operand.GetTypeName(),
                                        graph,
                                        depth + 1,
                                        result,
                                        error_message);
}

/**
 * TerminalRouter: volume terminal, generalized for recursion. Accepts
 * a bare VDF connected directly (via read_vdf_coefficients(), covering its
 * own ND_mix_vdf/ND_add_vdf/... combinators), the standard
 * ND_volume(vdf, edf) combinator, or ND_mix_volumeshader(fg, bg, mix)
 * lerping two such volumeshader terminals by a literal or connected weight --
 * the volumeshader-typed sibling of read_vdf_coefficients()'s mix_vdf_id
 * branch, hitting the exact same anisotropy-superposition ceiling. ND_volume's 'edf' (emission)
 * input is an explicit, honest boundary: if authored and connected to anything but ND_uniform_edf,
 * this fails closed rather than silently dropping emission.
 */
bool resolve_volume_terminal_source(const pxr::UsdShadeConnectableAPI &source,
                                    const pxr::TfToken &source_name,
                                    const pxr::UsdShadeAttributeType source_type,
                                    const pxr::SdfValueTypeName &expected_type,
                                    Graph *graph,
                                    const int depth,
                                    VolumeTerminal *result,
                                    string *error_message)
{
  if (depth > 64) {
    core_set_error(error_message, "MaterialX volumeshader graph nesting exceeds maximum depth");
    return false;
  }

  {
    std::unordered_set<string> active_endpoints;
    pxr::UsdShadeShader dot;
    if (core_resolve_connected_shader(source,
                                 source_name,
                                 source_type,
                                 dot_volumeshader_id,
                                 expected_type,
                                 &dot,
                                 &active_endpoints,
                                 0,
                                 nullptr))
    {
      for (const pxr::UsdShadeInput &dot_input : dot.GetInputs()) {
        const string name = dot_input.GetBaseName().GetString();
        if (name != "in" && name != "note") {
          core_set_error(error_message,
                    string(dot_volumeshader_id) + " has no direct Cycles equivalent: " + name);
          return false;
        }
        if (name == "note" && !core_dot_note_is_organizational(dot_input)) {
          core_set_error(error_message,
                    string(dot_volumeshader_id) +
                        " note input must be a literal organization hint");
          return false;
        }
      }
      /* Batch 34: an omitted/empty 'in' is the empty volumeshader (NodeDef
       * value=""); the pass-through then yields the empty closure. */
      return read_volume_terminal_operand(
          dot, "in", dot_volumeshader_id, &expected_type, graph, depth, result, error_message);
    }
  }

  {
    std::unordered_set<string> active_endpoints;
    pxr::UsdShadeShader material;
    if (core_resolve_connected_shader(source,
                                 source_name,
                                 source_type,
                                 volume_material_id,
                                 expected_type,
                                 &material,
                                 &active_endpoints,
                                 0,
                                 nullptr))
    {
      const pxr::UsdShadeInput input = material.GetInput(pxr::TfToken("volumeshader"));
      if (!input || !input.HasConnectedSource()) {
        core_set_error(error_message, "ND_volumematerial requires a connected 'volumeshader' input");
        return false;
      }
      if (input.GetTypeName() != expected_type) {
        core_set_error(error_message,
                  "ND_volumematerial 'volumeshader' input must match the volume terminal type");
        return false;
      }
      for (const pxr::UsdShadeInput &material_input : material.GetInputs()) {
        const string name = material_input.GetBaseName().GetString();
        if (name != "volumeshader") {
          core_set_error(error_message,
                    string(volume_material_id) + " has no direct Cycles equivalent: " + name);
          return false;
        }
      }
      const auto sources = input.GetConnectedSources();
      if (sources.size() != 1) {
        core_set_error(error_message,
                  "ND_volumematerial 'volumeshader' input must have exactly one source");
        return false;
      }
      return resolve_volume_terminal_source(sources[0].source,
                                            sources[0].sourceName,
                                            sources[0].sourceType,
                                            input.GetTypeName(),
                                            graph,
                                            depth + 1,
                                            result,
                                            error_message);
    }
  }

  {
    std::unordered_set<string> active_endpoints;
    pxr::UsdShadeShader mix;
    if (core_resolve_connected_shader(source,
                                 source_name,
                                 source_type,
                                 mix_volumeshader_id,
                                 expected_type,
                                 &mix,
                                 &active_endpoints,
                                 0,
                                 nullptr))
    {
      /* Batch 34: an omitted/empty 'fg' or 'bg' is the empty volumeshader
       * (NodeDef value=""): zero coefficients and zero emission to lerp. */
      VolumeTerminal a;
      VolumeTerminal b;
      if (!read_volume_terminal_operand(
              mix, "fg", mix_volumeshader_id, nullptr, graph, depth, &a, error_message) ||
          !read_volume_terminal_operand(
              mix, "bg", mix_volumeshader_id, nullptr, graph, depth, &b, error_message))
      {
        return false;
      }

      /* stdlib default mix = 0.0 when omitted. A literal or a connected float
       * weight (batch 33, the ND_mix_vdf precedent): the coefficient and
       * emission lerps are linear in the weight per shading point, so a
       * graph-driven factor links the same ND_mix_vector3/ND_mix_color3
       * 'mix' sockets. */
      FloatInput mix_weight;
      const pxr::UsdShadeInput mix_input = mix.GetInput(pxr::TfToken("mix"));
      if (mix_input) {
        if (mix_input.GetTypeName() != pxr::SdfValueTypeNames->Float) {
          core_set_error(error_message, "ND_mix_volumeshader requires float input 'mix'");
          return false;
        }
        if (!read_volume_float_input(mix, "mix", 0.0f, graph, &mix_weight, error_message)) {
          return false;
        }
        if (!mix_weight.is_linked && !std::isfinite(mix_weight.value)) {
          core_set_error(error_message,
                    "ND_mix_volumeshader requires a finite literal or connected 'mix' weight");
          return false;
        }
      }

      const VdfCoefficients &ca = a.coefficients;
      const VdfCoefficients &cb = b.coefficients;
      if (ca.has_scattering && cb.has_scattering) {
        const bool anisotropy_matches = !ca.anisotropy.is_linked && !cb.anisotropy.is_linked &&
                                        ca.anisotropy.value == cb.anisotropy.value;
        if (!anisotropy_matches) {
          core_set_error(error_message,
                    "ND_mix_volumeshader: both operands contribute scattering with different "
                    "(or graph-driven) anisotropy -- the exact same architectural ceiling as "
                    "ND_mix_vdf/ND_add_vdf (Cycles' VolumeCoefficientsNode carries a single "
                    "scalar anisotropy for its whole coefficient bundle)");
          return false;
        }
        result->coefficients.anisotropy = ca.anisotropy;
      }
      else if (ca.has_scattering) {
        result->coefficients.anisotropy = ca.anisotropy;
      }
      else if (cb.has_scattering) {
        result->coefficients.anisotropy = cb.anisotropy;
      }
      else {
        result->coefficients.anisotropy = FloatInput();
      }

      const string synth_base = mix.GetPath().GetString();
      result->coefficients.absorption.link = mix_vector3(
          graph, ca.absorption, cb.absorption, mix_weight, synth_base + ".absorption");
      result->coefficients.absorption.is_linked = true;
      result->coefficients.scattering.link = mix_vector3(
          graph, ca.scattering, cb.scattering, mix_weight, synth_base + ".scattering");
      result->coefficients.scattering.is_linked = true;
      result->coefficients.has_scattering = ca.has_scattering || cb.has_scattering;

      result->emission.link = mix_color3(
          graph, a.emission, b.emission, mix_weight, synth_base + ".emission");
      result->emission.is_linked = true;

      for (const pxr::UsdShadeInput &input : mix.GetInputs()) {
        const string name = input.GetBaseName().GetString();
        if (name != "fg" && name != "bg" && name != "mix") {
          core_set_error(error_message,
                    string("ND_mix_volumeshader has no direct Cycles equivalent: ") + name);
          return false;
        }
      }
      return true;
    }
  }

  bool matched_combinator = false;
  {
    std::unordered_set<string> active_endpoints;
    pxr::UsdShadeShader combinator;
    matched_combinator = core_resolve_connected_shader(source,
                                                  source_name,
                                                  source_type,
                                                  volume_combinator_id,
                                                  expected_type,
                                                  &combinator,
                                                  &active_endpoints,
                                                  0,
                                                  nullptr);
    if (matched_combinator) {
      const pxr::UsdShadeInput edf_input = combinator.GetInput(pxr::TfToken("edf"));
      /* Batch 19: an omitted 'edf' (or the authored empty EDF) is the
       * NodeDef default -- no emission; anything else unconnected is not. */
      if (!volume_closure_input_is_empty(edf_input) && !edf_input.HasConnectedSource()) {
        core_set_error(error_message,
                  "ND_volume 'edf' input must be connected or the empty EDF (value \"\")");
        return false;
      }
      if (edf_input && edf_input.HasConnectedSource()) {
        /* ND_uniform_edf (pbrlib/pbrlib_defs.mtlx) is the one EDF NodeDef
         * with a real, direct Cycles equivalent: its 'color' input maps
         * onto VolumeCoefficientsNode's existing "Emission Coefficients"
         * socket (previously always hardcoded to zero by lower(), see
         * graph.cpp). Any other EDF (directional_light, etc.) has no such
         * mapping and fails closed, same as unsupported VDFs. */
        const auto edf_sources = edf_input.GetConnectedSources();
        if (edf_sources.size() != 1) {
          core_set_error(error_message, "ND_volume 'edf' input must have exactly one source");
          return false;
        }
        pxr::UsdShadeShader edf;
        std::unordered_set<string> active_endpoints_edf;
        if (!core_resolve_connected_shader(edf_sources[0].source,
                                      edf_sources[0].sourceName,
                                      edf_sources[0].sourceType,
                                      uniform_edf_id,
                                      edf_input.GetTypeName(),
                                      &edf,
                                      &active_endpoints_edf,
                                      0,
                                      nullptr))
        {
          core_set_error(error_message,
                    "ND_volume 'edf' input has no direct Cycles equivalent: only "
                    "ND_uniform_edf is supported");
          return false;
        }
        if (!read_volume_emission_color(edf, graph, &result->emission, error_message)) {
          return false;
        }
        for (const pxr::UsdShadeInput &input : edf.GetInputs()) {
          const string name = input.GetBaseName().GetString();
          if (name != "color") {
            core_set_error(error_message,
                      string("ND_uniform_edf has no direct Cycles equivalent: ") + name);
            return false;
          }
        }
      }
      const pxr::UsdShadeInput vdf_input = combinator.GetInput(pxr::TfToken("vdf"));
      /* Batch 19 (b17x packet v contracts D/K): ND_volume's 'vdf' NodeDef
       * default is value="" -- the empty VDF, a medium with zero absorption,
       * zero scattering (and so no phase function). Leave result->coefficients
       * at its zero default, exactly what the empty <volumematerial/> terminal
       * lowers to; any 'edf' emission read above still applies. */
      const bool empty_vdf = volume_closure_input_is_empty(vdf_input);
      if (!empty_vdf && !vdf_input.HasConnectedSource()) {
        core_set_error(error_message,
                  "ND_volume 'vdf' input must be connected or the empty VDF (value \"\")");
        return false;
      }
      pxr::UsdShadeSourceInfoVector vdf_sources;
      if (!empty_vdf) {
        vdf_sources = vdf_input.GetConnectedSources();
      }
      if (!empty_vdf && vdf_sources.size() != 1) {
        core_set_error(error_message, "ND_volume 'vdf' input must have exactly one source");
        return false;
      }
      if (!empty_vdf && !read_vdf_coefficients(vdf_sources[0].source,
                                               vdf_sources[0].sourceName,
                                               vdf_sources[0].sourceType,
                                               vdf_input.GetTypeName(),
                                               graph,
                                               0,
                                               &result->coefficients,
                                               error_message))
      {
        return false;
      }
      for (const pxr::UsdShadeInput &input : combinator.GetInputs()) {
        const string name = input.GetBaseName().GetString();
        if (name != "vdf" && name != "edf") {
          core_set_error(error_message, string("ND_volume has no direct Cycles equivalent: ") + name);
          return false;
        }
      }
    }
  }
  if (!matched_combinator) {
    if (!read_vdf_coefficients(source,
                               source_name,
                               source_type,
                               expected_type,
                               graph,
                               0,
                               &result->coefficients,
                               error_message))
    {
      return false;
    }
  }
  return true;
}

/* --- Generic <surface> closure-graph readers --- */
/* Typed closure-input readers (consumed by the closure reader families
 * through their core_ forwarders and by the staying generic-surface and
 * terminal readers below; they stay with the walker spine until a
 * read_core.cpp is carved out). */
bool read_surface_float_input(const pxr::UsdShadeShader &shader,
                              const char *nodedef,
                              const char *input_name,
                              Graph *graph,
                              Node *node,
                              std::unordered_map<string, string> *emitted_float_shaders,
                              std::unordered_map<string, string> *emitted_color4_shaders,
                              string *error_message)
{
  const pxr::UsdShadeInput input = shader.GetInput(pxr::TfToken(input_name));
  if (!input) {
    return true;
  }
  if (input.GetTypeName() != pxr::SdfValueTypeNames->Float) {
    core_set_error(error_message, string(nodedef) + " input '" + input_name + "' must be a float");
    return false;
  }
  if (string(nodedef) == burley_diffuse_bsdf_id && !input.GetAttr().HasAuthoredValueOpinion() &&
      core_composed_connection_count(input.GetAttr()) == 0)
  {
    return true;
  }
  if (input.HasConnectedSource()) {
    Link source;
    std::unordered_set<string> active_shaders;
    if (!core_read_float_output(input,
                           graph,
                           &source,
                           &active_shaders,
                           emitted_float_shaders,
                           emitted_color4_shaders,
                           0,
                           error_message))
    {
      return false;
    }
    node->links[input_name] = source;
    return true;
  }
  float value;
  if (!input.Get(&value) || !std::isfinite(value)) {
    core_set_error(error_message,
              string(nodedef) + " input '" + input_name + "' must be a finite float");
    return false;
  }
  node->inputs[input_name] = value;
  return true;
}

bool read_surface_color_input(const pxr::UsdShadeShader &shader,
                              const char *nodedef,
                              const char *input_name,
                              Graph *graph,
                              Node *node,
                              std::unordered_map<string, string> *emitted_float_shaders,
                              std::unordered_map<string, string> *emitted_color4_shaders,
                              string *error_message)
{
  const pxr::UsdShadeInput input = shader.GetInput(pxr::TfToken(input_name));
  if (!input) {
    return true;
  }
  if (input.GetTypeName() != pxr::SdfValueTypeNames->Color3f) {
    core_set_error(error_message, string(nodedef) + " input '" + input_name + "' must be a color3f");
    return false;
  }
  if (string(nodedef) == burley_diffuse_bsdf_id && !input.GetAttr().HasAuthoredValueOpinion() &&
      core_composed_connection_count(input.GetAttr()) == 0)
  {
    return true;
  }
  if (input.HasConnectedSource()) {
    Link source;
    std::unordered_set<string> active_shaders;
    if (!core_read_color_output(input,
                           graph,
                           &source,
                           &active_shaders,
                           emitted_color4_shaders,
                           0,
                           error_message,
                           emitted_float_shaders))
    {
      return false;
    }
    node->links[input_name] = source;
    return true;
  }
  pxr::GfVec3f value;
  if (!input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
      !std::isfinite(value[2]))
  {
    core_set_error(error_message,
              string(nodedef) + " input '" + input_name + "' must be a finite color3f");
    return false;
  }
  node->color3_inputs[input_name] = make_float3(value[0], value[1], value[2]);
  return true;
}

bool read_surface_vector3_input(const pxr::UsdShadeShader &shader,
                                const char *nodedef,
                                const char *input_name,
                                Graph *graph,
                                Node *node,
                                string *error_message)
{
  const pxr::UsdShadeInput input = shader.GetInput(pxr::TfToken(input_name));
  if (!input) {
    return true;
  }
  if (!core_is_usd_vector3_type(input.GetTypeName())) {
    core_set_error(error_message, string(nodedef) + " input '" + input_name + "' must be a vector3");
    return false;
  }
  // A declared, unvalued Nworld/Tworld port retains its MaterialX geometry default.
  if (!input.GetAttr().HasAuthoredValueOpinion() &&
      core_composed_connection_count(input.GetAttr()) == 0)
  {
    return true;
  }
  if (input.HasConnectedSource()) {
    Link source;
    std::unordered_set<string> active_shaders;
    if (!core_read_vector3_output(input, graph, &source, &active_shaders, 0, error_message)) {
      return false;
    }
    node->links[input_name] = source;
    return true;
  }
  pxr::GfVec3f value;
  if (!input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
      !std::isfinite(value[2]))
  {
    core_set_error(error_message,
              string(nodedef) + " input '" + input_name + "' must be a finite vector3");
    return false;
  }
  node->vector3_inputs[input_name] = make_float3(value[0], value[1], value[2]);
  return true;
}

/* Follow a USDShade connection through NodeGraph outputs/interface inputs. Ends either
 * at a Shader output (*shader, *output_name set) or at an unconnected NodeGraph
 * interface input/output carrying a literal (*literal set). */
bool b51_resolve_connection(const pxr::UsdShadeConnectionSourceInfo &start,
                            pxr::UsdShadeShader *shader,
                            pxr::TfToken *output_name,
                            pxr::UsdAttribute *literal)
{
  pxr::UsdShadeConnectionSourceInfo info = start;
  for (int depth = 0; depth < 64; depth++) {
    const pxr::UsdPrim prim = info.source.GetPrim();
    if (!prim) {
      return false;
    }
    const pxr::UsdShadeNodeGraph node_graph(prim);
    if (node_graph && !pxr::UsdShadeShader(prim)) {
      pxr::UsdAttribute attribute;
      pxr::UsdShadeSourceInfoVector sources;
      if (info.sourceType == pxr::UsdShadeAttributeType::Output) {
        const pxr::UsdShadeOutput output = node_graph.GetOutput(info.sourceName);
        if (!output) {
          return false;
        }
        attribute = output.GetAttr();
        sources = output.GetConnectedSources();
      }
      else if (info.sourceType == pxr::UsdShadeAttributeType::Input) {
        const pxr::UsdShadeInput input = node_graph.GetInput(info.sourceName);
        if (!input) {
          return false;
        }
        attribute = input.GetAttr();
        sources = input.GetConnectedSources();
      }
      else {
        return false;
      }
      if (sources.empty()) {
        *literal = attribute;
        return true;
      }
      if (sources.size() != 1) {
        return false;
      }
      info = sources[0];
      continue;
    }
    const pxr::UsdShadeShader source_shader(prim);
    if (!source_shader || info.sourceType != pxr::UsdShadeAttributeType::Output) {
      return false;
    }
    *shader = source_shader;
    *output_name = info.sourceName;
    return true;
  }
  return false;
}

/* ND_chiang_hair_bsdf roughness_R/TT/TRT linked from ND_chiang_hair_roughness.
 *
 * MaterialX 1.39.4 pbrlib/genglsl/mx_chiang_hair_bsdf.glsl mx_chiang_hair_roughness:
 *   lr = clamp(longitudinal, 0.001, 1), ar = clamp(azimuthal, 0.001, 1),
 *   v = (0.726 lr + 0.812 lr^2 + 3.7 lr^20)^2, s = 0.265 ar + 1.194 ar^2 + 5.372 ar^22,
 *   R = (v, s), TT = (v scale_TT^2, s), TRT = (v scale_TRT^2, s);
 * mx_chiang_hair_bsdf then clamps every lobe's (v, s) to [0.001, 1] and uses TRT for
 * TRRT+. Cycles (kernel/closure/bsdf_principled_hair_chiang.h) clamps Roughness/Radial
 * Roughness to [0.001, 1], applies the same v/s polynomials and hard-codes R = v,
 * TT = 0.25 v, TRT = TRRT = 4 v with one shared s, WITHOUT a per-lobe clamp. The two
 * agree exactly only when scale_TT = 0.5 and scale_TRT = 2.0 (the nodedef defaults) and
 * every lobe already lies inside [0.001, 1]: 0.25 v >= 0.001, 4 v <= 1,
 * 0.001 <= s <= 1. That subset is folded here into the literal (v, s) triple the
 * existing literal path lowers (chiang_roughness_subset_ok accepts it by ratio; lower()
 * recovers the controls by 32-step bisection, so the result is exact to float
 * precision). The controls must be literal so the bounds can be proven; an unauthored
 * control on the shader takes the ND_chiang_hair_roughness nodedef default, while a
 * connection to an unvalued NodeGraph interface input is refused. Everything else is
 * refused by name.
 * Returns true without touching *node when no roughness input is connected. */
bool read_chiang_hair_linked_roughness(const pxr::UsdShadeShader &hair,
                                       Node *node,
                                       string *error_message)
{
  static const char *const lobes[3] = {"roughness_R", "roughness_TT", "roughness_TRT"};
  const string prefix = string(chiang_hair_roughness_id) + " -> " + chiang_hair_bsdf_id + ": ";
  int connected = 0;
  for (const char *lobe : lobes) {
    const pxr::UsdShadeInput input = hair.GetInput(pxr::TfToken(lobe));
    connected += (input && input.HasConnectedSource()) ? 1 : 0;
  }
  if (connected == 0) {
    return true;
  }
  if (connected != 3) {
    core_set_error(error_message,
              prefix +
                  "all three of roughness_R/TT/TRT must be connected to the matching "
                  "outputs of one node (a partial link is not exact)");
    return false;
  }
  pxr::UsdShadeShader roughness_shader;
  for (const char *lobe : lobes) {
    const pxr::UsdShadeInput input = hair.GetInput(pxr::TfToken(lobe));
    const auto sources = input.GetConnectedSources();
    pxr::UsdShadeShader shader;
    pxr::TfToken output_name;
    pxr::UsdAttribute literal;
    pxr::TfToken id;
    if (input.GetTypeName() != pxr::SdfValueTypeNames->Float2 || sources.size() != 1 ||
        !b51_resolve_connection(sources[0], &shader, &output_name, &literal) || !shader ||
        !shader.GetShaderId(&id) || id.GetString() != chiang_hair_roughness_id)
    {
      core_set_error(error_message,
                prefix + "input '" + lobe +
                    "' must be one vector2 connection to an ND_chiang_hair_roughness output");
      return false;
    }
    const pxr::UsdShadeOutput resolved_output = shader.GetOutput(output_name);
    if (!resolved_output || resolved_output.GetTypeName() != pxr::SdfValueTypeNames->Float2) {
      core_set_error(error_message,
                prefix + "input '" + lobe + "' must connect to a vector2 (float2) output");
      return false;
    }
    if (output_name.GetString() != lobe) {
      core_set_error(error_message,
                prefix + "input '" + lobe + "' must connect to output '" + lobe + "', not '" +
                    output_name.GetString() + "'");
      return false;
    }
    if (roughness_shader && roughness_shader.GetPath() != shader.GetPath()) {
      core_set_error(error_message, prefix + "roughness_R/TT/TRT must all come from the same node");
      return false;
    }
    roughness_shader = shader;
  }

  const auto read_control = [&](const char *name, const float fallback, float *value) {
    *value = fallback;
    const pxr::UsdShadeInput input = roughness_shader.GetInput(pxr::TfToken(name));
    if (!input) {
      return true;
    }
    pxr::UsdAttribute attribute = input.GetAttr();
    if (input.HasConnectedSource()) {
      const auto sources = input.GetConnectedSources();
      pxr::UsdShadeShader shader;
      pxr::TfToken output_name;
      pxr::UsdAttribute literal;
      if (sources.size() != 1 ||
          !b51_resolve_connection(sources[0], &shader, &output_name, &literal) || shader ||
          !literal)
      {
        core_set_error(error_message,
                  prefix + "requires a literal '" + name +
                      "' (a computed value cannot be proven to stay inside the exact subset)");
        return false;
      }
      if (!literal.HasAuthoredValue()) {
        /* An unvalued interface input's default is the enclosing graph's, which is not
         * provably this nodedef's default: refuse rather than guess. */
        core_set_error(error_message,
                  prefix + "requires a literal '" + name +
                      "' (connected to an interface input without a value)");
        return false;
      }
      attribute = literal;
    }
    if (attribute.GetTypeName() != pxr::SdfValueTypeNames->Float) {
      core_set_error(error_message, prefix + "input '" + name + "' must be a float");
      return false;
    }
    if (!attribute.HasAuthoredValue()) {
      return true;
    }
    if (!attribute.Get(value) || !std::isfinite(*value)) {
      core_set_error(error_message, prefix + "requires a literal finite '" + name + "'");
      return false;
    }
    return true;
  };
  float longitudinal, azimuthal, scale_tt, scale_trt;
  if (!read_control("longitudinal", 0.1f, &longitudinal) ||
      !read_control("azimuthal", 0.2f, &azimuthal) || !read_control("scale_TT", 0.5f, &scale_tt) ||
      !read_control("scale_TRT", 2.0f, &scale_trt))
  {
    return false;
  }
  if (scale_tt != 0.5f) {
    core_set_error(error_message,
              prefix + "scale_TT must be 0.5: Cycles fixes the TT variance at 0.25 R");
    return false;
  }
  if (scale_trt != 2.0f) {
    core_set_error(error_message,
              prefix + "scale_TRT must be 2.0: Cycles fixes the TRT variance at 4 R");
    return false;
  }
  for (const pxr::UsdShadeInput &input : roughness_shader.GetInputs()) {
    const string name = input.GetBaseName().GetString();
    if (name != "longitudinal" && name != "azimuthal" && name != "scale_TT" && name != "scale_TRT")
    {
      core_set_error(error_message, prefix + "unknown input '" + name + "'");
      return false;
    }
  }
  const float lr = std::clamp(longitudinal, 0.001f, 1.0f);
  const float ar = std::clamp(azimuthal, 0.001f, 1.0f);
  const float v_root = 0.726f * lr + 0.812f * lr * lr + 3.7f * std::pow(lr, 20.0f);
  const float v = v_root * v_root;
  const float s = 0.265f * ar + 1.194f * ar * ar + 5.372f * std::pow(ar, 22.0f);
  const float v_tt = v * scale_tt * scale_tt;
  const float v_trt = v * scale_trt * scale_trt;
  if (!(v_tt >= 0.001f && v_trt <= 1.0f && s >= 0.001f && s <= 1.0f)) {
    core_set_error(error_message,
              prefix + "per-lobe (v, s) must lie inside MaterialX's [0.001, 1] clamp (TT v " +
                  std::to_string(v_tt) + ", TRT v " + std::to_string(v_trt) + ", s " +
                  std::to_string(s) + "); Cycles does not clamp per lobe");
    return false;
  }
  node->vector2_inputs["roughness_R"] = make_float2(v, s);
  node->vector2_inputs["roughness_TT"] = make_float2(v_tt, s);
  node->vector2_inputs["roughness_TRT"] = make_float2(v_trt, s);
  return true;
}

bool read_surface_vector2_literal_input(const pxr::UsdShadeShader &shader,
                                        const char *nodedef,
                                        const char *input_name,
                                        Node *node,
                                        string *error_message)
{
  const pxr::UsdShadeInput input = shader.GetInput(pxr::TfToken(input_name));
  if (!input) {
    return true;
  }
  if (input.GetTypeName() != pxr::SdfValueTypeNames->Float2 || input.HasConnectedSource()) {
    core_set_error(error_message,
              string(nodedef) + " input '" + input_name +
                  "' must be a literal vector2 in this delivery phase");
    return false;
  }
  pxr::GfVec2f value;
  if (!input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1])) {
    core_set_error(error_message,
              string(nodedef) + " input '" + input_name + "' must be a finite vector2");
    return false;
  }
  node->vector2_inputs[input_name] = make_float2(value[0], value[1]);
  return true;
}

bool read_surface_string_literal_input(const pxr::UsdShadeShader &shader,
                                       const char *nodedef,
                                       const char *input_name,
                                       Node *node,
                                       string *error_message)
{
  const pxr::UsdShadeInput input = shader.GetInput(pxr::TfToken(input_name));
  if (!input) {
    return true;
  }
  if (input.GetTypeName() != pxr::SdfValueTypeNames->String || input.HasConnectedSource()) {
    core_set_error(error_message,
              string(nodedef) + " input '" + input_name + "' must be a literal string");
    return false;
  }
  string value;
  if (!input.Get(&value)) {
    core_set_error(error_message, string(nodedef) + " input '" + input_name + "' has no string value");
    return false;
  }
  node->string_inputs[input_name] = value;
  return true;
}

bool read_surface_boolean_input(const pxr::UsdShadeShader &shader,
                                const char *nodedef,
                                const char *input_name,
                                Node *node,
                                string *error_message)
{
  const pxr::UsdShadeInput input = shader.GetInput(pxr::TfToken(input_name));
  if (!input) {
    return true;
  }
  if (input.GetTypeName() != pxr::SdfValueTypeNames->Bool || input.HasConnectedSource()) {
    core_set_error(error_message,
              string(nodedef) + " input '" + input_name + "' must be a literal boolean");
    return false;
  }
  bool value = false;
  if (!input.Get(&value)) {
    core_set_error(error_message,
              string(nodedef) + " input '" + input_name + "' must have a boolean value");
    return false;
  }
  node->int_inputs[input_name] = value ? 1 : 0;
  return true;
}

const char *surface_closure_kind_name(const SurfaceClosureKind kind)
{
  return kind == SurfaceClosureKind::BSDF ? "BSDF" : "EDF";
}

/* STAYS (phase3m): surface_closure_kind() below still reads this six-id
 * membership. graph.cpp's former four-id file-static of the same name moved
 * to lower_closures_leaf.cpp renamed is_lama_direct_leaf_bsdf; the two were
 * never merged (different memberships). */
bool is_lama_leaf_bsdf(const string &nodedef)
{
  return nodedef == lama_diffuse_id || nodedef == lama_translucent_id || nodedef == lama_sss_id ||
         nodedef == lama_sheen_id || nodedef == lama_conductor_id ||
         nodedef == lama_iridescence_id;
}

/* The walker spine's admission gate (carved here by step 15 with the
 * spine). Its membership is the union of the ids the closure reader families
 * register with read_surface_closure handlers; a drift between the two
 * fails closed at the walker's dispatch rejection. */
bool surface_closure_kind(const string &nodedef, SurfaceClosureKind *kind)
{
  if (nodedef == burley_diffuse_bsdf_id || nodedef == oren_nayar_diffuse_bsdf_id ||
      nodedef == translucent_bsdf_id || nodedef == sheen_bsdf_id ||
      nodedef == subsurface_bsdf_id || nodedef == conductor_bsdf_id ||
      nodedef == dielectric_bsdf_id || nodedef == chiang_hair_bsdf_id ||
      nodedef == generalized_schlick_bsdf_id || is_lama_leaf_bsdf(nodedef) ||
      nodedef == mix_bsdf_id || nodedef == add_bsdf_id || nodedef == multiply_bsdff_id ||
      nodedef == multiply_bsdfc_id || nodedef == lama_add_bsdf_id || nodedef == lama_mix_bsdf_id)
  {
    *kind = SurfaceClosureKind::BSDF;
    return true;
  }
  if (nodedef == uniform_edf_id || nodedef == lama_emission_id || nodedef == mix_edf_id ||
      nodedef == add_edf_id || nodedef == lama_add_edf_id || nodedef == lama_mix_edf_id ||
      nodedef == multiply_edff_id || nodedef == multiply_edfc_id ||
      nodedef == generalized_schlick_edf_id)
  {
    *kind = SurfaceClosureKind::EDF;
    return true;
  }
  return false;
}

bool read_connected_surface_closure(const pxr::UsdShadeInput &input,
                                    const SurfaceClosureKind expected_kind,
                                    Graph *graph,
                                    Link *result,
                                    std::unordered_map<string, string> *emitted_float_shaders,
                                    std::unordered_map<string, string> *emitted_color4_shaders,
                                    std::unordered_map<string, string> *emitted_closure_shaders,
                                    std::unordered_set<string> *active_closure_shaders,
                                    string *error_message)
{
  /* An absent or unconnected EDF operand of a combinator is
   * MaterialX's empty EDF (value ""), i.e. no emission. Lower it as an exact
   * zero-color ND_uniform_edf. An authored non-empty token stays refused. */
  if (expected_kind == SurfaceClosureKind::EDF &&
      (!input || (input.GetTypeName() == pxr::SdfValueTypeNames->Token &&
                  !input.HasConnectedSource() && core_composed_connection_count(input.GetAttr()) == 0)))
  {
    pxr::TfToken literal;
    if (!input || !input.GetAttr().HasAuthoredValueOpinion() ||
        (input.Get(&literal) && literal.IsEmpty()))
    {
      Node zero;
      const string base_name = input ? input.GetPrim().GetName().GetString() + "." +
                                           input.GetBaseName().GetString() :
                                       string("empty_edf");
      zero.name = core_unique_node_name(*graph, base_name + ".empty_edf", base_name + ".empty_edf");
      zero.nodedef = uniform_edf_id;
      zero.color3_inputs["color"] = make_float3(0.0f, 0.0f, 0.0f);
      zero.outputs["out"] = Type::SurfaceShader;
      *result = {zero.name, "out", Type::SurfaceShader};
      graph->nodes.push_back(std::move(zero));
      return true;
    }
  }
  if (!input) {
    core_set_error(error_message,
              string("ND_surface requires a connected ") +
                  surface_closure_kind_name(expected_kind) + " closure input");
    return false;
  }
  if (input.GetTypeName() != pxr::SdfValueTypeNames->Token) {
    core_set_error(error_message, "ND_surface closure input must be a token");
    return false;
  }
  if (!input.HasConnectedSource()) {
    core_set_error(error_message,
              string("ND_surface requires a connected ") +
                  surface_closure_kind_name(expected_kind) + " closure input");
    return false;
  }

  pxr::UsdShadeShader closure;
  if (!core_connected_shader(input, nullptr, &closure, error_message)) {
    return false;
  }

  const string shader_path = closure.GetPath().GetString();
  if (const auto emitted = emitted_closure_shaders->find(shader_path);
      emitted != emitted_closure_shaders->end())
  {
    *result = {emitted->second, "out", Type::SurfaceShader};
    return true;
  }
  if (!active_closure_shaders->insert(shader_path).second) {
    core_set_error(error_message, "MaterialX surface closure graph connection is cyclic");
    return false;
  }
  const auto finish = [&](const bool success) {
    active_closure_shaders->erase(shader_path);
    return success;
  };

  pxr::TfToken closure_id;
  closure.GetShaderId(&closure_id);
  const string nodedef = closure_id.GetString();
  SurfaceClosureKind actual_kind;
  if (!surface_closure_kind(nodedef, &actual_kind) || actual_kind != expected_kind) {
    core_set_error(error_message,
              "ND_surface closure input has no direct Cycles equivalent: " + nodedef +
                  " cannot lower as " + surface_closure_kind_name(expected_kind));
    return finish(false);
  }

  Node closure_node;
  closure_node.name = core_unique_node_name(
      *graph, closure.GetPrim().GetName().GetString(), closure.GetPath().GetString());
  closure_node.nodedef = nodedef;
  closure_node.outputs["out"] = Type::SurfaceShader;
  /* Per-NodeDef closure dispatch (read_closures_leaf.cpp /
   * read_closures_lama.cpp / read_closures_combine.cpp): the handler fills
   * closure_node; this walker keeps the admission prologue above and the
   * record/append tail below. Every id admitted by surface_closure_kind()
   * is registered with a read_surface_closure handler, so the rejection arm
   * is unreachable unless the gate and the registrations drift apart -- then
   * it fails closed with the id named. */
  if (const ReaderHandlers *handlers = reader_registry().find(nodedef);
      handlers && handlers->read_surface_closure)
  {
    const SurfaceClosureContext closure_ctx{graph,
                                            expected_kind,
                                            emitted_float_shaders,
                                            emitted_color4_shaders,
                                            emitted_closure_shaders,
                                            active_closure_shaders,
                                            error_message};
    if (!handlers->read_surface_closure(closure, closure_node, closure_ctx)) {
      return finish(false);
    }
  }
  else {
    core_set_error(error_message,
              "ND_surface closure input has no direct Cycles equivalent: " + nodedef +
                  " has no registered surface-closure reader");
    return finish(false);
  }

  *result = {closure_node.name, "out", Type::SurfaceShader};
  emitted_closure_shaders->emplace(shader_path, closure_node.name);
  graph->nodes.push_back(std::move(closure_node));
  return finish(true);
}

}  // namespace

/* The step-15 home of the walker/typed-input shared services declared in
 * read_registry.h (the forwarders moved here with their bodies). */

bool core_resolve_volume_terminal_source(const pxr::UsdShadeConnectableAPI &source,
                                         const pxr::TfToken &source_name,
                                         const pxr::UsdShadeAttributeType source_type,
                                         const pxr::SdfValueTypeName &expected_type,
                                         Graph *graph,
                                         const int depth,
                                         VolumeTerminal *result,
                                         string *error_message)
{
  return resolve_volume_terminal_source(
      source, source_name, source_type, expected_type, graph, depth, result, error_message);
}

bool core_read_connected_surface_closure(
    const pxr::UsdShadeInput &input,
    const SurfaceClosureKind expected_kind,
    Graph *graph,
    Link *result,
    std::unordered_map<string, string> *emitted_float_shaders,
    std::unordered_map<string, string> *emitted_color4_shaders,
    std::unordered_map<string, string> *emitted_closure_shaders,
    std::unordered_set<string> *active_closure_shaders,
    string *error_message)
{
  return read_connected_surface_closure(input,
                                        expected_kind,
                                        graph,
                                        result,
                                        emitted_float_shaders,
                                        emitted_color4_shaders,
                                        emitted_closure_shaders,
                                        active_closure_shaders,
                                        error_message);
}

bool core_read_surface_float_input(const pxr::UsdShadeShader &shader,
                                   const char *nodedef,
                                   const char *input_name,
                                   Graph *graph,
                                   Node *node,
                                   std::unordered_map<string, string> *emitted_float_shaders,
                                   std::unordered_map<string, string> *emitted_color4_shaders,
                                   string *error_message)
{
  return read_surface_float_input(shader,
                                  nodedef,
                                  input_name,
                                  graph,
                                  node,
                                  emitted_float_shaders,
                                  emitted_color4_shaders,
                                  error_message);
}

bool core_read_surface_color_input(const pxr::UsdShadeShader &shader,
                                   const char *nodedef,
                                   const char *input_name,
                                   Graph *graph,
                                   Node *node,
                                   std::unordered_map<string, string> *emitted_float_shaders,
                                   std::unordered_map<string, string> *emitted_color4_shaders,
                                   string *error_message)
{
  return read_surface_color_input(shader,
                                  nodedef,
                                  input_name,
                                  graph,
                                  node,
                                  emitted_float_shaders,
                                  emitted_color4_shaders,
                                  error_message);
}

bool core_read_surface_vector3_input(const pxr::UsdShadeShader &shader,
                                     const char *nodedef,
                                     const char *input_name,
                                     Graph *graph,
                                     Node *node,
                                     string *error_message)
{
  return read_surface_vector3_input(shader, nodedef, input_name, graph, node, error_message);
}

bool core_read_surface_boolean_input(const pxr::UsdShadeShader &shader,
                                     const char *nodedef,
                                     const char *input_name,
                                     Node *node,
                                     string *error_message)
{
  return read_surface_boolean_input(shader, nodedef, input_name, node, error_message);
}

bool core_read_surface_string_literal_input(const pxr::UsdShadeShader &shader,
                                            const char *nodedef,
                                            const char *input_name,
                                            Node *node,
                                            string *error_message)
{
  return read_surface_string_literal_input(shader, nodedef, input_name, node, error_message);
}

bool core_read_surface_vector2_literal_input(const pxr::UsdShadeShader &shader,
                                             const char *nodedef,
                                             const char *input_name,
                                             Node *node,
                                             string *error_message)
{
  return read_surface_vector2_literal_input(shader, nodedef, input_name, node, error_message);
}

bool core_read_chiang_hair_linked_roughness(const pxr::UsdShadeShader &hair,
                                            Node *node,
                                            string *error_message)
{
  return read_chiang_hair_linked_roughness(hair, node, error_message);
}

}  // namespace materialx

CCL_NAMESPACE_END
