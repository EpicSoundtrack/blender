/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <array>

#include "util/map.h"
#include "util/string.h"
#include "util/types.h"
#include "util/vector.h"

CCL_NAMESPACE_BEGIN

class ShaderGraph;

namespace materialx {

enum class Type {
  Float,
  Vector2,
  Vector3,
  Color3,
  Color4,
  /** Task 4: four-component observation. A vector4 (non-color-role
   *  float4) IR type, distinct from Color4 -- same four-component shape,
   *  but carries no color-role semantics (no color-space handling,
   *  distinct native tag/payload). */
  Vector4,
  /** Task 5: boolean/integer exact-domain observation. Tagged, non-float-
   *  coerced device observers -- see graph.cpp's `lower()` for the native
   *  (non-`ValueNode`) representation each uses. */
  Boolean,
  Integer,
  /** Task 6: matrix boundary. Both map to Cycles' real native `Transform`
   *  (an affine 4x3 -- 12 explicit float components) device representation
   *  with zero data loss for the domain each actually authenticates:
   *  Matrix33's 9 linear components with translation forced to zero, and
   *  Matrix44's first 12 components with the last row constrained to
   *  exactly {0, 0, 0, 1} (a genuinely affine 4x4) -- any non-affine
   *  Matrix44 is an explicit, rejected boundary, not silently truncated.
   *  See graph.cpp's `lower()` and `validate()`. */
  Matrix33,
  Matrix44,
  /** BSDF closure-producer observation: a real Cycles closure value (e.g.
   *  MaterialXDiffuseBsdfNode's "BSDF" output, or MaterialXSubsurfaceScatteringNode's
   *  "BSSRDF" output) produced by a leaf BSDF nodedef (oren_nayar_diffuse_
   *  bsdf, translucent_bsdf, sheen_bsdf, subsurface_bsdf, conductor_bsdf,
   *  dielectric_bsdf). Not yet consumed by any terminal/combinator in this
   *  pass -- `lowered_output()` resolves it to the correct closure output
   *  socket so a future add_bsdf/mix_bsdf/layer_bsdf or <surface> terminal
   *  lowerer can look it up via the existing generic Link/lowered_nodes
   *  machinery. */
  BSDF,
  SurfaceShader,
  /** Task 3: metadata-driven terminal routing. A volume terminal closure
   *  (packaged through ND_volume, or a VDF connected directly to the
   *  material volume terminal). */
  VolumeShader,
  /** Task 3: a lightshader terminal. Never lowered into a Surface/Volume
   *  material output -- see Graph::has_light. */
  LightShader,
};

struct Link {
  string source_node;
  string source_output;
  Type type;
};

/**
 * A single manifest-bound output-port descriptor (Phase 1: generic admission
 * and typed output selection).
 *
 * Replaces per-NodeDef admission allowlists: any NodeDef reachable from an
 * authored material terminal is admissible as long as its selected output
 * authenticates exactly against this descriptor (node path, NodeDef
 * identifier, output name, and declared type). Only float, color3, vector2,
 * and vector3 are supported in Phase 1; wider device ABI (Color4,
 * SurfaceShader, ...) is out of scope here.
 */
struct SelectedOutput {
  string node_path;
  string nodedef;
  string output_name;
  Type type;
};

struct FloatInput {
  float value = 0.0f;
  Link link;
  bool is_linked = false;
};

/** Task 3: a color3 terminal input that is either a literal value or a
 *  connected sub-graph, mirroring FloatInput for volume closure inputs
 *  (ND_absorption_vdf/ND_anisotropic_vdf "absorption"/"scattering"). */
struct Color3Input {
  float3 value = make_float3(0.0f, 0.0f, 0.0f);
  Link link;
  bool is_linked = false;
};

struct Node {
  string name;
  string nodedef;
  unordered_map<string, float> inputs;
  unordered_map<string, int> int_inputs;
  unordered_map<string, float3> color3_inputs;
  unordered_map<string, float4> float4_inputs;
  unordered_map<string, float2> vector2_inputs;
  unordered_map<string, float3> vector3_inputs;
  /** Task 4: four-component observation. Dedicated storage for Vector4
   *  literals, distinct from `float4_inputs` (which is Color4's storage) --
   *  keeps the existing Color4 generic-guard checks in `validate()`
   *  untouched. */
  unordered_map<string, float4> vector4_inputs;
  /** Task 6: matrix literals, stored row-major (matrix33: 3 rows of 3;
   *  matrix44: 4 rows of 4, with the last column constrained to exactly
   *  {0, 0, 0, 1} by validate() -- see `Type::Matrix33`/`Type::Matrix44`
   *  above). */
  unordered_map<string, std::array<float, 9>> matrix33_inputs;
  unordered_map<string, std::array<float, 16>> matrix44_inputs;
  unordered_map<string, string> string_inputs;
  unordered_map<string, string> asset_inputs;
  unordered_map<string, Link> links;
  unordered_map<string, Type> outputs;
  /** Authored default/fallback values for runtime geometry/primvar readers.
   *  Used when a named attribute is absent so MaterialX <geompropvalue> and
   *  <UsdPrimvarReader> honor their typed `default`/`fallback` input instead
   *  of reading Cycles' zero-valued missing-attribute sentinel. */
  unordered_map<string, float> fallback_inputs;
  unordered_map<string, int> fallback_int_inputs;
  unordered_map<string, float3> fallback_color3_inputs;
  unordered_map<string, float4> fallback_float4_inputs;
  unordered_map<string, float2> fallback_vector2_inputs;
  unordered_map<string, float3> fallback_vector3_inputs;
  unordered_map<string, float4> fallback_vector4_inputs;
};

struct Graph {
  vector<Node> nodes;
  FloatInput displacement;
  FloatInput displacement_scale = {1.0f};
  bool has_displacement = false;
  /**
   * Real ND_displacement_vector3 lowering. MaterialX's vector3 displacement
   * constructor (pbrlib/pbrlib_defs.mtlx: "Vector displacement in (dPdu,
   * dPdv, N) tangent/normal space", Z along the normal; kept in that MaterialX
   * component order here -- lower() swizzles it to Cycles' (tangent, normal,
   * bitangent) VectorDisplacementNode order) populates this instead of the scalar
   * `displacement` field above, discriminated by `displacement_is_vector3`.
   * `displacement_scale` is shared by both variants -- ND_displacement_float
   * and ND_displacement_vector3 both declare the same float 'scale' input.
   */
  Color3Input displacement_vector3;
  bool displacement_is_vector3 = false;

  /**
   * Task 3: metadata-driven terminal routing.
   *
   * Volume terminal, packaged from ND_volume's "vdf" input (or a VDF node
   * connected directly to the material volume terminal) -- one of
   * ND_absorption_vdf (absorption only) or ND_anisotropic_vdf (absorption +
   * scattering + anisotropy). Preserved atomically alongside any co-authored
   * surface/displacement terminals: read_usdshade_graph() only commits
   * `has_volume` (and any other authored slot) after every authored slot on
   * the material has independently validated.
   */
  Color3Input volume_absorption;
  Color3Input volume_scattering;
  FloatInput volume_anisotropy;
  /** Task 3: ND_volume's optional 'edf' input, when it resolves to a
   *  supported ND_uniform_edf (its 'color' input). Zero (no emission) when
   *  no edf is connected -- mirrors VolumeCoefficientsNode's own default. */
  Color3Input volume_emission;
  bool has_volume = false;

  /**
   * Task 3: a discovered lightshader terminal. Lightshaders are never
   * folded into the Surface material output -- they are routed through the
   * light path, which is outside the Cycles ShaderGraph this compiler
   * lowers into. `lower()` never connects a light terminal to
   * `graph->output()`; the descriptor here exists so a caller can bind it
   * to the correct Light-object shading slot instead.
   */
  bool has_light = false;
  string light_node_name;
  string light_nodedef;
};

bool validate(const Graph &source);

/* The reason lower() reports when a failing lowering recorded none.
 * Defined here so the lowering entry and the source registry share one text. */
inline constexpr char unrecorded_lowering_failure_reason[] =
    "MaterialX graph could not be lowered (no reason was recorded)";

/* `error_message`, when supplied, names the node validate() rejected. Without it
 * a failure is indistinguishable from any other, and Cycles logs the reason and
 * then renders an EMPTY graph (scene/shader.cpp), so an unnamed rejection
 * surfaces to the user only as a silently wrong image. A failing lower() never
 * leaves a supplied `error_message` empty: when no reason was recorded it holds
 * `unrecorded_lowering_failure_reason`. */
bool lower(const Graph &source, ShaderGraph *graph, string *error_message = nullptr);

/* Restore `graph` to its state before a lowering that started with
 * `original_node_count` nodes: every node past that count is unlinked from
 * every other node (the links INTO surviving nodes, such as the output node's
 * Surface input, included) and then removed, so no surviving node keeps a
 * link to a node that no longer exists. Nothing happens for a null graph or
 * when the graph has no node past the count, so calling it again, or after a
 * lowering that already rolled itself back, is harmless. lower() applies it to
 * its own failures. */
void roll_back_lowered_nodes(ShaderGraph *graph, size_t original_node_count);

}  // namespace materialx

CCL_NAMESPACE_END
