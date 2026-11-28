/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/usdshade_reader.h"

#include "materialx/read_registry.h"

#ifdef WITH_MATERIALX
#  include <MaterialXCore/Document.h>
#  include <MaterialXCore/Interface.h>
#  include <MaterialXFormat/Util.h>
#  include <pxr/base/plug/plugin.h>
#  include <pxr/base/plug/registry.h>
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <climits>
#include <cmath>
#include <functional>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

#include <pxr/base/gf/matrix3d.h>
#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/token.h>
#include <pxr/usd/sdf/assetPath.h>
#include <pxr/usd/sdf/layer.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/sdf/types.h>
#include <pxr/usd/usd/attribute.h>
#include <pxr/usd/usd/editContext.h>
#include <pxr/usd/usd/prim.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usd/timeCode.h>
#include <pxr/usd/usdShade/input.h>
#include <pxr/usd/usdShade/nodeGraph.h>
#include <pxr/usd/usdShade/output.h>
#include <pxr/usd/usdShade/shader.h>
#include <pxr/usd/usdShade/utils.h>

#include "util/path.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

size_t composed_connection_count(const pxr::UsdAttribute &attribute)
{
  /* Inspect composed paths: GetConnectedSources filters out invalid endpoints,
   * and HasConnectedSource can hide a dangling path behind a literal fallback.
   * An empty stronger-layer disconnect remains a valid literal/default route. */
  pxr::SdfPathVector connections;
  attribute.GetConnections(&connections);
  return connections.size();
}

bool is_usd_vector3_type(const pxr::SdfValueTypeName &type)
{
  return type == pxr::SdfValueTypeNames->Float3 || type == pxr::SdfValueTypeNames->Vector3f;
}

bool usd_value_types_match(const pxr::SdfValueTypeName &actual,
                           const pxr::SdfValueTypeName &expected)
{
  return actual == expected || (is_usd_vector3_type(actual) && is_usd_vector3_type(expected));
}

constexpr const char *open_pbr_surface_id = "ND_open_pbr_surface_surfaceshader";
constexpr const char *add_float_id = "ND_add_float";
constexpr const char *subtract_float_id = "ND_subtract_float";
constexpr const char *multiply_float_id = "ND_multiply_float";
constexpr const char *power_float_id = "ND_power_float";
constexpr const char *modulo_float_id = "ND_modulo_float";
constexpr const char *ifgreater_float_id = "ND_ifgreater_float";
constexpr const char *ifgreater_color3_id = "ND_ifgreater_color3";
constexpr const char *ifequal_color3_id = "ND_ifequal_color3";
constexpr const char *ifgreater_vector3_id = "ND_ifgreater_vector3";
/* MaterialX stdlib_defs.mtlx declares float-predicate vector2/color4
 * conditional siblings; graph.cpp lowers them with the same real predicate
 * select pattern as the existing float/color3/vector3 family. */
constexpr const char *ifgreater_vector2_id = "ND_ifgreater_vector2";
constexpr const char *ifgreater_color4_id = "ND_ifgreater_color4";
constexpr const char *ifgreater_vector4_id = "ND_ifgreater_vector4";
/* MaterialX stdlib_defs.mtlx also declares integer-predicate conditional
 * siblings in nodegroup="conditional"; genosl/stdlib_genosl_impl.mtlx maps
 * them to mx_ternary(value1 OP value2, in1, in2).  Reader support is scoped
 * to literal Int value1/value2 so graph.cpp can lower the predicate exactly
 * over int32 rather than approximating through float sockets. */
constexpr const char *ifgreater_float_i_id = "ND_ifgreater_floatI";
constexpr const char *ifgreatereq_float_i_id = "ND_ifgreatereq_floatI";
constexpr const char *ifequal_float_i_id = "ND_ifequal_floatI";
constexpr const char *ifgreater_integer_i_id = "ND_ifgreater_integerI";
constexpr const char *ifgreatereq_integer_i_id = "ND_ifgreatereq_integerI";
constexpr const char *ifequal_integer_i_id = "ND_ifequal_integerI";
constexpr const char *ifgreater_color3_i_id = "ND_ifgreater_color3I";
constexpr const char *ifgreatereq_color3_i_id = "ND_ifgreatereq_color3I";
constexpr const char *ifequal_color3_i_id = "ND_ifequal_color3I";
constexpr const char *ifgreater_color4_i_id = "ND_ifgreater_color4I";
constexpr const char *ifgreatereq_color4_i_id = "ND_ifgreatereq_color4I";
constexpr const char *ifequal_color4_i_id = "ND_ifequal_color4I";
constexpr const char *ifgreater_vector2_i_id = "ND_ifgreater_vector2I";
constexpr const char *ifgreatereq_vector2_i_id = "ND_ifgreatereq_vector2I";
constexpr const char *ifequal_vector2_i_id = "ND_ifequal_vector2I";
constexpr const char *ifgreater_vector3_i_id = "ND_ifgreater_vector3I";
constexpr const char *ifgreatereq_vector3_i_id = "ND_ifgreatereq_vector3I";
constexpr const char *ifequal_vector3_i_id = "ND_ifequal_vector3I";
constexpr const char *ifgreater_vector4_i_id = "ND_ifgreater_vector4I";
constexpr const char *ifgreatereq_vector4_i_id = "ND_ifgreatereq_vector4I";
constexpr const char *ifequal_vector4_i_id = "ND_ifequal_vector4I";
constexpr const char *ifgreater_boolean_i_id = "ND_ifgreater_booleanI";
constexpr const char *ifgreatereq_boolean_i_id = "ND_ifgreatereq_booleanI";
constexpr const char *ifequal_boolean_i_id = "ND_ifequal_booleanI";
/* MaterialX stdlib_defs.mtlx declares boolean-predicate ifequal siblings
 * (ND_ifequal_*B); genosl/stdlib_genosl_impl.mtlx maps them to
 * mx_ternary(value1 == value2, in1, in2).  Reader support mirrors graph.cpp:
 * value1/value2 are authentic Bool inputs and result arms keep their typed
 * output family. */
constexpr const char *ifequal_float_b_id = "ND_ifequal_floatB";
constexpr const char *ifequal_integer_b_id = "ND_ifequal_integerB";
constexpr const char *ifequal_color3_b_id = "ND_ifequal_color3B";
constexpr const char *ifequal_color4_b_id = "ND_ifequal_color4B";
constexpr const char *ifequal_vector2_b_id = "ND_ifequal_vector2B";
constexpr const char *ifequal_vector3_b_id = "ND_ifequal_vector3B";
constexpr const char *ifequal_vector4_b_id = "ND_ifequal_vector4B";
constexpr const char *ifequal_boolean_b_id = "ND_ifequal_booleanB";
/* Matrix-valued conditional NodeDefs are exact only for literal predicates and
 * literal matrix arms in this reader.  That folds mx_ternary to one native
 * Matrix33/affine-Matrix44 Transform without inventing a matrix-mix socket. */
constexpr const char *ifgreater_matrix33_id = "ND_ifgreater_matrix33";
constexpr const char *ifgreatereq_matrix33_id = "ND_ifgreatereq_matrix33";
constexpr const char *ifequal_matrix33_id = "ND_ifequal_matrix33";
constexpr const char *ifgreater_matrix44_id = "ND_ifgreater_matrix44";
constexpr const char *ifgreatereq_matrix44_id = "ND_ifgreatereq_matrix44";
constexpr const char *ifequal_matrix44_id = "ND_ifequal_matrix44";
constexpr const char *ifgreater_matrix33_i_id = "ND_ifgreater_matrix33I";
constexpr const char *ifgreatereq_matrix33_i_id = "ND_ifgreatereq_matrix33I";
constexpr const char *ifequal_matrix33_i_id = "ND_ifequal_matrix33I";
constexpr const char *ifgreater_matrix44_i_id = "ND_ifgreater_matrix44I";
constexpr const char *ifgreatereq_matrix44_i_id = "ND_ifgreatereq_matrix44I";
constexpr const char *ifequal_matrix44_i_id = "ND_ifequal_matrix44I";
constexpr const char *ifequal_matrix33_b_id = "ND_ifequal_matrix33B";
constexpr const char *ifequal_matrix44_b_id = "ND_ifequal_matrix44B";
/* MaterialX stdlib_defs.mtlx switch nodes select one of ten typed inputs.
 * Match graph.cpp's scoped native lowering: a literal selector chooses one
 * literal arm, avoiding a runtime ten-way matrix/vector switch that Cycles
 * does not expose. */
constexpr const char *switch_float_id = "ND_switch_float";
constexpr const char *switch_color3_id = "ND_switch_color3";
constexpr const char *switch_color4_id = "ND_switch_color4";
constexpr const char *switch_vector2_id = "ND_switch_vector2";
constexpr const char *switch_vector3_id = "ND_switch_vector3";
constexpr const char *switch_vector4_id = "ND_switch_vector4";
constexpr const char *switch_matrix33_id = "ND_switch_matrix33";
constexpr const char *switch_matrix44_id = "ND_switch_matrix44";
constexpr const char *switch_float_i_id = "ND_switch_floatI";
constexpr const char *switch_color3_i_id = "ND_switch_color3I";
constexpr const char *switch_color4_i_id = "ND_switch_color4I";
constexpr const char *switch_vector2_i_id = "ND_switch_vector2I";
constexpr const char *switch_vector3_i_id = "ND_switch_vector3I";
constexpr const char *switch_vector4_i_id = "ND_switch_vector4I";
constexpr const char *switch_matrix33_i_id = "ND_switch_matrix33I";
constexpr const char *switch_matrix44_i_id = "ND_switch_matrix44I";
constexpr const char *mix_float_id = "ND_mix_float";
constexpr const char *plus_float_id = "ND_plus_float";
constexpr const char *minus_float_id = "ND_minus_float";
constexpr const char *difference_float_id = "ND_difference_float";
constexpr const char *burn_float_id = "ND_burn_float";
constexpr const char *dodge_float_id = "ND_dodge_float";
constexpr const char *screen_float_id = "ND_screen_float";
constexpr const char *overlay_float_id = "ND_overlay_float";
constexpr const char *mix_color3_id = "ND_mix_color3";
constexpr const char *plus_color3_id = "ND_plus_color3";
constexpr const char *minus_color3_id = "ND_minus_color3";
constexpr const char *difference_color3_id = "ND_difference_color3";
constexpr const char *burn_color3_id = "ND_burn_color3";
constexpr const char *dodge_color3_id = "ND_dodge_color3";
constexpr const char *screen_color3_id = "ND_screen_color3";
constexpr const char *overlay_color3_id = "ND_overlay_color3";
constexpr const char *mix_color3_color3_id = "ND_mix_color3_color3";
/* MaterialX stdlib_defs.mtlx compositing mix siblings (ND_mix_color4*,
 * ND_mix_vector2*, ND_mix_vector3_vector3) use the same input contract as
 * the existing mix_color3 family; genosl/stdlib_genosl_impl.mtlx maps them
 * to sourcecode="mix({{bg}}, {{fg}}, {{mix}})". */
constexpr const char *mix_vector2_id = "ND_mix_vector2";
constexpr const char *mix_vector2_vector2_id = "ND_mix_vector2_vector2";
constexpr const char *mix_vector3_id = "ND_mix_vector3";
constexpr const char *mix_vector3_vector3_id = "ND_mix_vector3_vector3";
/* MaterialX stdlib_defs.mtlx compositing vector4 mix siblings use Float4
 * operands/factor and genosl/stdlib_genosl_impl.mtlx implements mix(bg, fg, mix). */
constexpr const char *mix_vector4_id = "ND_mix_vector4";
constexpr const char *mix_vector4_vector4_id = "ND_mix_vector4_vector4";
/* MaterialX stdlib_defs.mtlx compositing mask nodes: inside = in * mask,
 * outside = in * (1 - mask), for float/color3/color4. */
constexpr const char *inside_float_id = "ND_inside_float";
constexpr const char *outside_float_id = "ND_outside_float";
constexpr const char *inside_color3_id = "ND_inside_color3";
constexpr const char *outside_color3_id = "ND_outside_color3";
constexpr const char *divide_float_id = "ND_divide_float";
constexpr const char *atan2_float_id = "ND_atan2_float";
/* MaterialX stdlib_defs.mtlx declares ND_safepower_float and stdlib_ng.mtlx
 * NG_safepower_float implements sign(in1) * pow(abs(in1), in2). */
/* MaterialX stdlib_defs.mtlx declares ND_trianglewave_float and stdlib_ng.mtlx
 * NG_trianglewave_float implements 0.5 - abs(modulo(abs(in), 1.0) - 0.5). */
constexpr const char *trianglewave_float_id = "ND_trianglewave_float";
constexpr const char *smoothstep_float_id = "ND_smoothstep_float";
/* MaterialX stdlib_defs.mtlx adjustment remap/range Color4/Vector4 siblings
 * share the exact linear componentwise formula of the already-supported
 * color3/vector3 family; stdlib_ng.mtlx additionally applies gamma for range,
 * which this reader admits only at identity gamma=1 before graph.cpp lowers it. */
constexpr const char *contrast_float_id = "ND_contrast_float";
constexpr const char *checkerboard_color3_id = "ND_checkerboard_color3";
/* MaterialX stdlib_ng.mtlx NG_grid_color3 is an exact procedural2d graph over
 * texcoord/uvtiling/uvoffset/thickness/staggered. graph.cpp lowers that graph
 * to native Cycles math nodes plus a Color3 broadcast. */
constexpr const char *grid_color3_id = "ND_grid_color3";
/* MaterialX stdlib_ng.mtlx NG_crosshatch_color3 shares grid's tiled/staggered
 * coordinate prelude, then graph.cpp lowers two diagonal line masks natively. */
constexpr const char *crosshatch_color3_id = "ND_crosshatch_color3";
constexpr const char *tiledcircles_color3_id = "ND_tiledcircles_color3";
constexpr const char *tiledcloverleafs_color3_id = "ND_tiledcloverleafs_color3";
constexpr const char *tiledhexagons_color3_id = "ND_tiledhexagons_color3";
/* MaterialX stdlib_ng.mtlx defines ND_circle_float and ND_line_float as
 * procedural2d scalar masks over texcoord/center/radius inputs. graph.cpp
 * lowers their exact vector-distance nodegraphs with native Cycles math. */
constexpr const char *circle_float_id = "ND_circle_float";
constexpr const char *cloverleaf_float_id = "ND_cloverleaf_float";
constexpr const char *hexagon_float_id = "ND_hexagon_float";
constexpr const char *line_float_id = "ND_line_float";
/* MaterialX cmlib_defs.mtlx/cmlib_ng.mtlx define the default colortransform
 * family; graph.cpp lowers each exact nodegraph and Color4 alpha passthrough. */
/* Real application nodedefs from stdlib_defs.mtlx. Cycles has native scene-time
 * shader outputs for both values, so the reader only authenticates the exact
 * MaterialX signatures and the unused literal fps input on ND_time_float. */
/* MaterialX stdlib_defs.mtlx declares both randomcolor variants in the
 * procedural3d group; stdlib_ng.mtlx expands them through seeded randomfloat
 * lanes and hsvtorgb, and graph.cpp mirrors that nodegraph. */
constexpr const char *randomcolor_float_id = "ND_randomcolor_float";
constexpr const char *randomcolor_integer_id = "ND_randomcolor_integer";
/* MaterialX stdlib_defs.mtlx declares ND_luminance_color4 in the adjustment group;
 * graph.cpp lowers its real genglsl formula by dotting RGB and preserving alpha. */
/* MaterialX stdlib_defs.mtlx saturate nodes mix luminance(in) toward in by a
 * literal float amount, with color4 preserving alpha. */
/* MaterialX stdlib_ng.mtlx expands hsvadjust as RGB->HSV, hue add,
 * saturation/value multiply, then HSV->RGB; graph.cpp lowers the same graph. */
/* MaterialX colorcorrect lowers to explicit adjustment arithmetic in graph.cpp;
 * reader admits literal scalar controls only, with Color4 alpha pass-through. */
constexpr const char *convert_float_color3_id = "ND_convert_float_color3";
constexpr const char *convert_color3_vector3_id = "ND_convert_color3_vector3";
constexpr const char *convert_vector3_color3_id = "ND_convert_vector3_color3";
constexpr const char *convert_float_vector3_id = "ND_convert_float_vector3";
constexpr const char *convert_vector2_color3_id = "ND_convert_vector2_color3";
constexpr const char *convert_boolean_color3_id = "ND_convert_boolean_color3";
constexpr const char *convert_integer_color3_id = "ND_convert_integer_color3";
constexpr const char *convert_integer_float_id = "ND_convert_integer_float";
constexpr const char *convert_boolean_integer_id = "ND_convert_boolean_integer";
constexpr const char *convert_boolean_vector2_id = "ND_convert_boolean_vector2";
constexpr const char *convert_integer_vector2_id = "ND_convert_integer_vector2";
constexpr const char *convert_boolean_vector3_id = "ND_convert_boolean_vector3";
constexpr const char *convert_integer_vector3_id = "ND_convert_integer_vector3";
constexpr const char *convert_boolean_vector4_id = "ND_convert_boolean_vector4";
constexpr const char *convert_integer_vector4_id = "ND_convert_integer_vector4";
constexpr const char *convert_vector4_color3_id = "ND_convert_vector4_color3";
/* A generic, untyped `<convert>` node -- i.e. one whose UsdShade `info:id`
 * literally reads "ND_convert" rather than a specific typed nodedef id such
 * as "ND_convert_vector3_color3". Real MaterialX documents that author a
 * bare `<convert type="color3">` element with no explicit `nodedef=`
 * attribute (letting the type checker resolve the concrete nodedef from the
 * node's connected `in` source type and its own declared output type)
 * translate to exactly this id when structurally carried over to USD (see
 * mtlx_to_usda.py: `nodedef = child.get("nodedef") or ("ND_" + child.tag)`).
 * This reader must perform the same real type resolution at read time: look
 * at the declared USD type of the `in` input and dispatch to whichever
 * already-verified typed color3 conversion applies. */
constexpr const char *combine3_color3_id = "ND_combine3_color3";
constexpr const char *separate3_color3_id = "ND_separate3_color3";
constexpr const char *constant_float_id = "ND_constant_float";
constexpr const char *constant_color3_id = "ND_constant_color3";
constexpr const char *multiply_color3_id = "ND_multiply_color3";
constexpr const char *absval_color3_id = "ND_absval_color3";
constexpr const char *floor_color3_id = "ND_floor_color3";
constexpr const char *ceil_color3_id = "ND_ceil_color3";
constexpr const char *fract_color3_id = "ND_fract_color3";
constexpr const char *round_color3_id = "ND_round_color3";
constexpr const char *sign_color3_id = "ND_sign_color3";
constexpr const char *add_color3_fa_id = "ND_add_color3FA";
constexpr const char *subtract_color3_fa_id = "ND_subtract_color3FA";
constexpr const char *multiply_color3_fa_id = "ND_multiply_color3FA";
constexpr const char *divide_color3_fa_id = "ND_divide_color3FA";
constexpr const char *min_color3_fa_id = "ND_min_color3FA";
constexpr const char *max_color3_fa_id = "ND_max_color3FA";
constexpr const char *modulo_color3fa_id = "ND_modulo_color3FA";
constexpr const char *power_color3fa_id = "ND_power_color3FA";
constexpr const char *clamp_color3_id = "ND_clamp_color3";
constexpr const char *clamp_color3fa_id = "ND_clamp_color3FA";
constexpr const char *safepower_color3fa_id = "ND_safepower_color3FA";
constexpr const char *extract_color3_id = "ND_extract_color3";
constexpr const char *geompropvalue_float_id = "ND_geompropvalue_float";
constexpr const char *geompropvalue_vector2_id = "ND_geompropvalue_vector2";
/** MaterialX stdlib_defs.mtlx declares ND_geompropvalue_boolean/integer/vector4
 *  with uniform string "geomprop", typed "default", and typed "out". Cycles'
 *  AttributeNode reads Blender attributes for float/bool/int/vector payloads;
 *  Blender's attribute sync converts bool and int custom data to float storage
 *  (see intern/cycles/blender/attribute_convert.h), matching MaterialX's own
 *  bool/int -> float -> color3 convert nodegraphs for display use. */
/**
 * geometric_primvar_source_admission: real stdlib_defs.mtlx nodedefs for the
 * geometric-source family (<tangent>/<bitangent>, <texcoord>, <bump>) plus
 * usd_preview_surface.mtlx's <UsdPrimvarReader> family, and nprlib_defs.mtlx's
 * <viewdirection>. `ND_normal_vector3`/`ND_position_vector3` are declared
 * further below (already-committed geometric-source-readers work) and are
 * NOT redeclared here. Of this batch, only `ND_UsdPrimvarReader_float`,
 * `ND_UsdPrimvarReader_vector2`, `ND_UsdPrimvarReader_vector3`,
 * `ND_texcoord_vector2`, `ND_texcoord_vector3`, `ND_tangent_vector3`, and
 * `ND_viewdirection_vector3`
 * get a real, verified Cycles lowering below (AttributeNode / UVMapNode /
 * GeometryNode "Incoming" respectively -- see read_float_output() /
 * read_vector2_output() / read_vector3_output() below and graph.cpp's
 * mirrored validate()/lower()/lowered_output() branches). `ND_bitangent_vector3`
 * / `ND_bump_vector3` are deliberately left
 * unadmitted and fail closed with a named reason (see their dedicated checks
 * in read_vector3_output() below) -- Cycles' TangentNode has no bitangent
 * output and no established index-to-attribute-name convention exists for
 * MaterialX's UV-indexed tangent/bitangent, and Cycles' BumpNode needs
 * derivative-sampled height inputs (sample_center/sample_x/sample_y) this
 * reader's single-value Link model does not yet support; neither is a
 * verified honest mapping, so neither gets a proxy/substitute lowering.
 */
constexpr const char *tangent_vector3_id = "ND_tangent_vector3";
/** nprlib_defs.mtlx ND_viewdirection_vector3: `space` defaults to "world"
 *  (unlike normal/position/tangent/bitangent, whose stdlib default is
 *  "object"). Its genosl implementation is `transform({{space}}, I)` with
 *  OSL's I pointing from the viewer TO the shading point (genglsl:
 *  normalize(P - viewPosition)). Cycles binds its own OSL I and GeometryNode
 *  "Incoming" to sd->wi, which points the other way, so graph.cpp lowers
 *  viewdirection as -Incoming (batch 12). */
constexpr const char *viewdirection_vector3_id = "ND_viewdirection_vector3";
/* nprlib_defs.mtlx ND_facingratio_float plus nprlib_ng.mtlx
 * NG_facingratio_float define the exact NPR facing-ratio graph: dot product
 * of viewdirection and normal, optional faceforward abs/-dot selection, and
 * optional invert as 1 - facing. */
constexpr const char *facingratio_float_id = "ND_facingratio_float";
constexpr const char *gooch_shade_id = "ND_gooch_shade";
constexpr const char *bump_vector3_id = "ND_bump_vector3";
/** Geometric-source observation (real gap closed): `ND_normal_vector3` and
 *  `ND_position_vector3` (stdlib_defs.mtlx, nodegroup="geometric"). Both
 *  declare a `space` parameter with enum {model, object, world}; only
 *  `space="world"` has a verified honest native Cycles equivalent in this
 *  pass (Cycles' GeometryNode has no space parameter at all -- its
 *  Position/Normal outputs are always world space, per
 *  kernel/osl/shaders/node_geometry.osl: `Position = P; Normal = N;` where
 *  P/N are Cycles' world-space shading position/normal). `space="object"`
 *  and `space="model"` are deliberately out of scope here (object-space
 *  would need a follow-up that chains a VectorTransformNode the same way
 *  `is_space_transform` already does; model-space -- USD's bind-pose local
 *  space -- has no Cycles equivalent at all) and fail closed with a named
 *  reason rather than silently substituting the world-space value. */
constexpr const char *normal_vector3_id = "ND_normal_vector3";
/* The image_color3/image_float readers moved to read_textures.cpp, but the
 * glTF texture composers below still synthesize nodes under these ids. */
constexpr const char *image_float_id = "ND_image_float";
constexpr const char *image_color3_id = "ND_image_color3";
constexpr const char *image_color4_id = "ND_image_color4";
/* stdlib ND_latlongimage composes exact vector math to equirectangular UVs
 * and samples a color3 image; graph.cpp lowers that nodegraph natively. */
constexpr const char *latlongimage_id = "ND_latlongimage";
/* MaterialX stdlib_defs.mtlx convolution2d blur nodes declare inputs
 * (in, size, uniform filtertype) and output out. stdlib_ng.mtlx explicitly
 * says its blur nodegraphs are pass-throughs, not a real blur implementation;
 * graph.cpp therefore admits only the exact size=0 identity case. The reader
 * mirrors that boundary for blur, and for heighttonormal admits only the exact
 * constant-height subset where dFdx(height)=dFdy(height)=0 and the encoded
 * normal is flat for any finite literal scale. */
constexpr const char *blur_float_id = "ND_blur_float";
constexpr const char *blur_color3_id = "ND_blur_color3";
constexpr const char *blur_color4_id = "ND_blur_color4";
constexpr const char *blur_vector2_id = "ND_blur_vector2";
constexpr const char *blur_vector3_id = "ND_blur_vector3";
constexpr const char *blur_vector4_id = "ND_blur_vector4";
constexpr const char *heighttonormal_vector3_id = "ND_heighttonormal_vector3";
constexpr const char *constant_color4_id = "ND_constant_color4";
/** Task 4: four-component observation, Vector4 side. */
/* MaterialX stdlib_defs.mtlx / stdlib_ng.mtlx Vector4 channel adapters:
 * convert_vector3_vector4 copies XYZ and fixes W to 1.0; convert_vector4_vector3
 * drops W; extract_vector4 selects one indexed component. */
constexpr const char *extract_vector4_id = "ND_extract_vector4";
/* convert_boolean_vector4_id and convert_integer_vector4_id are declared
 * above alongside the other bool/int vector converts. */
/** Task 5: boolean/integer exact-domain observation. */
constexpr const char *constant_integer_id = "ND_constant_integer";
constexpr const char *constant_string_id = "ND_constant_string";
constexpr const char *constant_filename_id = "ND_constant_filename";
/* Real boolean conditional operators from stdlib_defs.mtlx (nodegroup
 * conditional). genosl implements and/or/not as native operators, while xor's
 * stdlib_ng nodegraph expands to (in1 && !in2) || (in2 && !in1). */
constexpr const char *logical_and_id = "ND_logical_and";
constexpr const char *logical_or_id = "ND_logical_or";
constexpr const char *logical_xor_id = "ND_logical_xor";
constexpr const char *logical_not_id = "ND_logical_not";
/** MaterialX 1.39 value-typed <dot> identity family. */
constexpr const char *dot_float_id = "ND_dot_float";
constexpr const char *dot_color3_id = "ND_dot_color3";
constexpr const char *dot_color4_id = "ND_dot_color4";
constexpr const char *dot_vector2_id = "ND_dot_vector2";
constexpr const char *dot_vector3_id = "ND_dot_vector3";
constexpr const char *dot_vector4_id = "ND_dot_vector4";
constexpr const char *dot_boolean_id = "ND_dot_boolean";
constexpr const char *dot_integer_id = "ND_dot_integer";
constexpr const char *dot_matrix33_id = "ND_dot_matrix33";
constexpr const char *dot_matrix44_id = "ND_dot_matrix44";
constexpr const char *dot_string_id = "ND_dot_string";
constexpr const char *dot_filename_id = "ND_dot_filename";
/** Task 6: matrix boundary. */
constexpr const char *constant_matrix33_id = "ND_constant_matrix33";
constexpr const char *constant_matrix44_id = "ND_constant_matrix44";
/* Determinant nodes are scalar-valued and graph.cpp lowers exact literal
 * matrix inputs to a native ValueNode, with Matrix44 held to the affine subset. */
constexpr const char *determinant_matrix44_id = "ND_determinant_matrix44";
/* Literal Matrix33 arithmetic is read only for finite literal operands in the
 * native Transform-backed matrix subset. */
constexpr const char *add_matrix44_id = "ND_add_matrix44";
constexpr const char *add_matrix44fa_id = "ND_add_matrix44FA";
constexpr const char *subtract_matrix44_id = "ND_subtract_matrix44";
constexpr const char *subtract_matrix44fa_id = "ND_subtract_matrix44FA";
constexpr const char *multiply_matrix44_id = "ND_multiply_matrix44";
constexpr const char *divide_matrix44_id = "ND_divide_matrix44";
constexpr const char *transpose_matrix44_id = "ND_transpose_matrix44";
constexpr const char *invertmatrix_matrix44_id = "ND_invertmatrix_matrix44";
/* Literal matrix constructors/transforms, admitted only for finite literal
 * operands inside the native affine Matrix44 boundary. */
constexpr const char *transformmatrix_vector2m3_id = "ND_transformmatrix_vector2M3";
constexpr const char *transformmatrix_vector3_id = "ND_transformmatrix_vector3";
constexpr const char *transformmatrix_vector4_id = "ND_transformmatrix_vector4";
/* MaterialX stdlib_defs.mtlx declares these two randomfloat nodes in
 * nodegroup="procedural"; stdlib_ng.mtlx defines them as cellnoise2d over
 * (input, seed), remapped and clamped to min/max. */
constexpr const char *randomfloat_float_id = "ND_randomfloat_float";
constexpr const char *randomfloat_integer_id = "ND_randomfloat_integer";
/* MaterialX stdlib_defs.mtlx declares ND_clamp_color4 with Color4 low/high
 * bounds, the per-channel sibling of the already-supported scalar-bound
 * ND_clamp_color4FA. */
constexpr const char *add_color4_id = "ND_add_color4";
constexpr const char *multiply_color4_id = "ND_multiply_color4";
constexpr const char *image_vector3_id = "ND_image_vector3";
constexpr const char *extract_color4_id = "ND_extract_color4";
constexpr const char *convert_color4_color3_id = "ND_convert_color4_color3";
/* MaterialX stdlib_defs.mtlx / stdlib_ng.mtlx declare these Color4 channel
 * adapters as exact scalar/color component assembly: float/bool/int broadcast
 * through convert-to-float, combine2_color4CF preserves Color3 RGB plus a
 * scalar alpha, and combine4_color4 maps four scalar inputs to RGBA. */
/* MaterialX stdlib_defs.mtlx declares ND_separate4_color4 as a Color4 input
 * split into outr/outg/outb/outa floats; graph.cpp lowers RGB with
 * SeparateColor and resolves A through the existing Color4 sidecar. */
constexpr const char *separate4_color4_id = "ND_separate4_color4";
/* MaterialX stdlib_defs.mtlx declares the non-color-role Vector4 channel
 * constructors/separator below; genosl/genglsl implementations assemble and
 * extract exactly {x,y,z,w}. Cycles carries them as XYZ plus a W sidecar. */
constexpr const char *separate4_vector4_id = "ND_separate4_vector4";
/* MaterialX stdlib_defs.mtlx Vector4 MATH siblings: component-wise add,
 * subtract, multiply, divide, min, max, modulo, and power, plus vector/scalar
 * FA variants and clamp. The matching stdlib/genglsl/stdlib_genglsl_impl.mtlx
 * implementations are direct component-wise expressions (vendored 1.39 lines
 * 204-281, 339-350, and 417-440), so read them into graph.cpp's exact
 * Vector4 XYZ-plus-W-sidecar lowering rather than a proxy node. */
/* MaterialX stdlib_defs.mtlx/genglsl/genosl define these Vector4 MATH siblings
 * as direct component-wise functions (vendored stdlib_defs.mtlx lines 2386-2459;
 * genglsl lines 371-394, 396-402; genosl lines 360-383). graph.cpp lowers
 * their XYZ plus W-sidecar arithmetic exactly. */
/* MaterialX stdlib_defs.mtlx declares Vector4 normalize/magnitude/distance/dotproduct
 * in nodegroup="math"; genglsl/genosl stdlib implementations are direct
 * normalize/length/distance/dot sourcecode over all four components. */
/* MaterialX stdlib_defs.mtlx declares ND_convert_color3_color4 as a
 * color3-to-color4 adapter; stdlib_ng.mtlx's NG_convert_color3_color4
 * separates the source RGB and combines it with literal alpha 1.0. */
/* Real MaterialX nodedefs from the vendored libraries/bxdf/usd_preview_surface.mtlx:
 * ND_UsdUVTexture_23 (node="UsdUVTexture", version "2.3", isdefaultversion="true") has
 * inputs file/st/wrapS/wrapT/fallback/scale/bias and outputs r,g,b,a,rgb.
 * ND_UsdUVTexture (version "2.2", inherit="ND_UsdUVTexture_23") adds only a color4
 * "rgba" output on top of the same inputs. Both nodedefs' reference implementation
 * (IMP_UsdUVTexture_23 / IMP_UsdUVTexture_22) is identical: an <image> node (type
 * color4; file/fallback/st/wrapS/wrapT feed image/default/texcoord/uaddressmode/
 * vaddressmode) multiplied by 'scale', then biased by 'bias'. This reader composes
 * that graph from the already-verified ND_image_color4 / ND_multiply_color4 /
 * ND_add_color4 / ND_convert_color4_color3 lowerers (see
 * compose_usd_uv_texture_color4() below) instead of adding a new native node kind.
 * Previously Cycles had no native lowering for this node at all (zero occurrences of
 * "UsdUVTexture" anywhere in intern/cycles/materialx/) -- see
 * docs/findings/materialx/place2d-cycles-ovrtx-disagreement.md for the real
 * CYCLES-vs-OVRTX place2d/UsdUVTexture disagreement this closes the gap for. */
constexpr const char *usd_uv_texture_id = "ND_UsdUVTexture";
constexpr const char *usd_uv_texture_23_id = "ND_UsdUVTexture_23";
constexpr const char *normalmap_float_id = "ND_normalmap_float";
constexpr const char *normalmap_vector2_id = "ND_normalmap_vector2";
constexpr const char *hextilednormalmap_vector3_id = "ND_hextilednormalmap_vector3";
constexpr const char *constant_vector3_id = "ND_constant_vector3";
/** USD Preview Surface's bundled usd_preview_surface.mtlx declares
 *  ND_UsdPrimvarReader_boolean/integer/vector4 as node="UsdPrimvarReader" with
 *  uniform string "varname", typed "fallback", and typed "out"; its own
 *  implementation nodegraphs forward varname/fallback to the matching
 *  ND_geompropvalue_* node. */
constexpr const char *constant_vector2_id = "ND_constant_vector2";
constexpr const char *combine2_vector2_id = "ND_combine2_vector2";
/* USD's shader registry exposes UsdTransform2d as both a MaterialX nodedef
 * (ND_UsdTransform2d in usd_preview_surface.mtlx) and a bare USD shader id
 * (UsdTransform2d in shaderDefs.usda).  Its MaterialX implementation is a
 * place2d node with texcoord=in, scale=scale, rotate=rotation,
 * offset=translation, and the implicit SRT operation order. */
constexpr const char *usd_transform2d_shader_id = "UsdTransform2d";
constexpr const char *place2d_vector2_id = "ND_place2d_vector2";
constexpr const char *separate2_vector2_id = "ND_separate2_vector2";
/* Retained ramps-family id: ND_ramp is still named by
 * texcoord_uv0_default_procedural(); the family's reader lives in
 * read_ramps.cpp. */
constexpr const char *ramp_id = "ND_ramp";
constexpr const char *splitlr_float_id = "ND_splitlr_float";
constexpr const char *splittb_float_id = "ND_splittb_float";
constexpr const char *splitlr_color3_id = "ND_splitlr_color3";
constexpr const char *splittb_color3_id = "ND_splittb_color3";
constexpr const char *splitlr_color4_id = "ND_splitlr_color4";
constexpr const char *splittb_color4_id = "ND_splittb_color4";
constexpr const char *splitlr_vector2_id = "ND_splitlr_vector2";
constexpr const char *splittb_vector2_id = "ND_splittb_vector2";
constexpr const char *splitlr_vector3_id = "ND_splitlr_vector3";
constexpr const char *splittb_vector3_id = "ND_splittb_vector3";
constexpr const char *splitlr_vector4_id = "ND_splitlr_vector4";
constexpr const char *splittb_vector4_id = "ND_splittb_vector4";
constexpr const char *combine3_vector3_id = "ND_combine3_vector3";
constexpr const char *separate3_vector3_id = "ND_separate3_vector3";
constexpr const char *acos_vector3_id = "ND_acos_vector3";
constexpr const char *asin_vector3_id = "ND_asin_vector3";
constexpr const char *multiply_vector3_fa_id = "ND_multiply_vector3FA";
constexpr const char *subtract_vector3_fa_id = "ND_subtract_vector3FA";
constexpr const char *crossproduct_vector3_id = "ND_crossproduct_vector3";
constexpr const char *dotproduct_vector3_id = "ND_dotproduct_vector3";
/* Real MaterialX 1.39 nodedefs (pbrlib/pbrlib_defs.mtlx, lines ~381-404) --
 * see graph.cpp's matching declaration comment for the full reference
 * implementation citation (pbrlib/genosl/mx_roughness_anisotropy.osl and
 * pbrlib/pbrlib_ng.mtlx's IMP_glossiness_anisotropy) and why the "if
 * (anisotropy > 0.0)" branch collapses into one unconditional expression.
 * ND_roughness_anisotropy(float roughness=0.0, float anisotropy=0.0) -> vector2
 * ND_glossiness_anisotropy(float glossiness=1.0, float anisotropy=0.0) -> vector2 */
constexpr const char *roughness_anisotropy_id = "ND_roughness_anisotropy";
constexpr const char *glossiness_anisotropy_id = "ND_glossiness_anisotropy";
/* Real MaterialX 1.39 nodedef (pbrlib/pbrlib_defs.mtlx, ~line 391) -- see
 * graph.cpp's matching declaration comment for the full reference
 * implementation citation (pbrlib/genosl/mx_roughness_dual.osl) and why the
 * "if (roughness.y < 0.0)" branch is a genuine runtime sentinel select
 * (unlike roughness_anisotropy's collapsible branch above), requiring the
 * same real compare+select primitive as ifgreater_float_id.
 * ND_roughness_dual(vector2 roughness=0,0) -> vector2 out */
constexpr const char *roughness_dual_id = "ND_roughness_dual";
/* pbrlib/pbrlib_defs.mtlx declares ND_chiang_hair_absorption_from_color with
 * color3 'color', float 'azimuthal_roughness', and vector3 output named
 * 'absorption'. graph.cpp lowers the real genglsl/MDL arithmetic exactly. */
constexpr const char *chiang_hair_absorption_from_color_id =
    "ND_chiang_hair_absorption_from_color";
/* pbrlib/pbrlib_defs.mtlx declares ND_chiang_hair_roughness with float
 * longitudinal/azimuthal/scale_TT/scale_TRT inputs and vector2 outputs
 * roughness_R/roughness_TT/roughness_TRT. graph.cpp lowers the exact
 * genglsl/MDL arithmetic nodegraph; this reader preserves whichever real
 * named output a USDShade connection selected. */
constexpr const char *chiang_hair_roughness_id = "ND_chiang_hair_roughness";
/* pbrlib/pbrlib_defs.mtlx declares ND_artistic_ior with color3 inputs
 * reflectivity/edge_color and two color3 outputs named ior/extinction;
 * graph.cpp lowers the real mx_artistic_ior.glsl arithmetic exactly. */
constexpr const char *artistic_ior_id = "ND_artistic_ior";
/* pbrlib/pbrlib_defs.mtlx declares ND_deon_hair_absorption_from_melanin with
 * float melanin inputs, color3 melanin-color constants, and vector3 output
 * absorption; graph.cpp lowers mx_deon_hair_absorption_from_melanin(). */
constexpr const char *deon_hair_absorption_from_melanin_id =
    "ND_deon_hair_absorption_from_melanin";
/* libraries/bxdf/open_pbr_surface.mtlx declares ND_open_pbr_anisotropy as a
 * direct nodegraph expansion over float roughness/anisotropy (see graph.cpp's
 * matching declaration comment for the exact arithmetic chain). */
constexpr const char *open_pbr_anisotropy_id = "ND_open_pbr_anisotropy";
/* MaterialX pbrlib/pbrlib_defs.mtlx declares ND_blackbody as
 * blackbody(float temperature=5000.0) -> color3. Cycles exposes a native
 * BlackbodyNode with the same temperature input; graph.cpp lowers it directly. */
constexpr const char *blackbody_id = "ND_blackbody";
/* Real MaterialX 1.39 nodedefs (pbrlib/pbrlib_defs.mtlx): both are
 * constructor nodes (node="displacement") for the displacementshader type,
 * distinguished by the type of their 'displacement' input -- float for
 * ND_displacement_float, vector3 for ND_displacement_vector3. There is no
 * "ND_displacementshader" nodedef in real MaterialX; a material's
 * displacement output connects directly to one of these two. */
constexpr const char *displacement_float_id = "ND_displacement_float";
constexpr const char *displacement_vector3_id = "ND_displacement_vector3";
constexpr const char *mix_displacementshader_id = "ND_mix_displacementshader";
const pxr::TfToken mtlx_render_context("mtlx", pxr::TfToken::Immortal);

/* Task 3: metadata-driven terminal routing. */
constexpr const char *standard_surface_id = "ND_standard_surface_surfaceshader";
/* libraries/bxdf/standard_surface.mtlx declares two nodedefs for the same
 * "standard_surface" node: ND_standard_surface_surfaceshader_100 (version
 * "1.0.0") and ND_standard_surface_surfaceshader (version "1.0.1",
 * isdefaultversion="true", inherit="ND_standard_surface_surfaceshader_100").
 * The 1.0.1 nodedef only overrides the *default values* of two inputs
 * (base: 1.0 vs 0.8; base_color: 0.8,0.8,0.8 vs 1,1,1) -- every input name,
 * type, and the rest of the field set are identical between the two
 * versions, and both share the same NG_standard_surface_surfaceshader_100
 * implementation nodegraph. A document that authors every input explicitly
 * (as this delivery phase already requires for the fields graph.cpp reads)
 * is therefore semantically identical under either nodedef id -- so the
 * already-verified standard_surface lowerer below is reused verbatim by
 * treating the _100 id as the same surface model, with no new field logic. */
constexpr const char *standard_surface_100_id = "ND_standard_surface_surfaceshader_100";
constexpr const char *surface_unlit_id = "ND_surface_unlit";
/* Real ND_convert_*_surfaceshader semantic lowerers. Verified directly
 * against the real bundled libraries/stdlib/stdlib_ng.mtlx functional
 * nodegraph implementations (NG_convert_<type>_surfaceshader) -- these are
 * NOT genglsl/genosl-backed nodes; MaterialX defines their semantics purely
 * as a nodegraph. Every one of the eight graphs is, structurally, "build an
 * <surface_unlit> node fed only by `emission_color` (the converted `in`
 * value, or its RGB channels for color4/vector4) and, for color4/vector4
 * only, `opacity` (the source's alpha/w channel)" -- transmission and the
 * scalar `emission` weight are left at ND_surface_unlit's own defaults
 * (0 and 1 respectively) in every one of the eight reference graphs. This
 * reader therefore reuses graph.cpp's existing, already-verified
 * ND_surface_unlit lowerer verbatim by constructing the equivalent `unlit`
 * Node below -- there is no separate lowering path in graph.cpp for these
 * eight ids. Connected `in` inputs are read through the same typed value
 * graph resolvers used by ordinary material fields, then wired into the
 * constructed surface_unlit node's emission_color (and opacity for
 * color4/vector4). */
constexpr const char *convert_color3_surfaceshader_id = "ND_convert_color3_surfaceshader";
constexpr const char *convert_color4_surfaceshader_id = "ND_convert_color4_surfaceshader";
constexpr const char *convert_float_surfaceshader_id = "ND_convert_float_surfaceshader";
constexpr const char *convert_vector2_surfaceshader_id = "ND_convert_vector2_surfaceshader";
constexpr const char *convert_vector3_surfaceshader_id = "ND_convert_vector3_surfaceshader";
constexpr const char *convert_vector4_surfaceshader_id = "ND_convert_vector4_surfaceshader";
constexpr const char *convert_integer_surfaceshader_id = "ND_convert_integer_surfaceshader";
constexpr const char *convert_boolean_surfaceshader_id = "ND_convert_boolean_surfaceshader";
bool is_convert_to_surfaceshader_id(const string &nodedef)
{
  return nodedef == convert_color3_surfaceshader_id ||
         nodedef == convert_color4_surfaceshader_id || nodedef == convert_float_surfaceshader_id ||
         nodedef == convert_vector2_surfaceshader_id ||
         nodedef == convert_vector3_surfaceshader_id ||
         nodedef == convert_vector4_surfaceshader_id ||
         nodedef == convert_integer_surfaceshader_id ||
         nodedef == convert_boolean_surfaceshader_id;
}
/* Real terminal admission, verified against the real bundled
 * libraries/bxdf/usd_preview_surface.mtlx and libraries/bxdf/gltf_pbr.mtlx
 * nodedefs -- see graph.cpp's usd_preview_surface_id / gltf_pbr_id
 * comments for exactly which of their real inputs get a real Cycles
 * Principled BSDF lowering versus being admitted only at their inert
 * default value in this delivery phase. */
constexpr const char *usd_preview_surface_id = "ND_UsdPreviewSurface_surfaceshader";
constexpr const char *gltf_pbr_id = "ND_gltf_pbr_surfaceshader";
/* MaterialX libraries/bxdf/gltf_pbr.mtlx declares small glTF texture helper
 * nodegraphs as wrappers around the stdlib image family.  The reader admits
 * the exact identity-transform subset and composes the already-native image
 * plus literal factor multiply, avoiding a proxy Cycles node. The supplemental
 * ND_gltf_colorimage wrapper is the same identity-transform glTF color4 image
 * helper modulated by uniform color and geomcolor, then exposed as RGB/alpha
 * outputs. */
constexpr const char *gltf_image_color3_id = "ND_gltf_image_color3_color3_1_0";
constexpr const char *gltf_image_color4_id = "ND_gltf_image_color4_color4_1_0";
constexpr const char *gltf_image_float_id = "ND_gltf_image_float_float_1_0";
constexpr const char *gltf_image_vector3_id = "ND_gltf_image_vector3_vector3_1_0";
constexpr const char *gltf_normalmap_vector3_id = "ND_gltf_normalmap_vector3_1_0";
constexpr const char *gltf_iridescence_thickness_float_id =
    "ND_gltf_iridescence_thickness_float_1_0";
constexpr const char *gltf_anisotropy_image_id = "ND_gltf_anisotropy_image";
constexpr const char *gltf_colorimage_id = "ND_gltf_colorimage";
/* MaterialX 1.39 libraries/bxdf/translation/ translation nodedefs.
 * graph.cpp admits only exact identity/pass-through outputs from these
 * nodegraphs; computed conversion outputs remain fail-closed. */
constexpr const char *open_pbr_to_standard_surface_id = "ND_open_pbr_surface_to_standard_surface";
constexpr const char *standard_surface_to_usd_id = "ND_standard_surface_to_UsdPreviewSurface";
constexpr const char *standard_surface_to_gltf_pbr_id = "ND_standard_surface_to_gltf_pbr";
constexpr const char *standard_surface_to_open_pbr_id = "ND_standard_surface_to_open_pbr_surface";
/* Real terminal admission for libraries/bxdf/disney_principled.mtlx's
 * ND_disney_principled -- see graph.cpp's disney_principled_id comment for
 * the real Cycles Principled BSDF field-by-field lowering. */
constexpr const char *disney_principled_id = "ND_disney_principled";
/* Generic <surface> closure-composition terminal -- see graph.cpp's
 * generic_surface_id comment for its deliberately scoped upstream closure
 * set. */
constexpr const char *generic_surface_id = "ND_surface";
constexpr const char *mix_surfaceshader_id = "ND_mix_surfaceshader";
constexpr const char *lama_surface_id = "ND_lama_surface";
/* MaterialX 1.39 stdlib_defs.mtlx declares the dot shader family as
 * organization-only identity nodes: input "in" and output "out" have the
 * same shader type, and every genosl/genglsl/genmdl implementation is
 * sourcecode="{{in}}". The reader elides them at USDShade connection
 * boundaries rather than creating semantic Cycles nodes. */
constexpr const char *dot_surfaceshader_id = "ND_dot_surfaceshader";
constexpr const char *dot_displacementshader_id = "ND_dot_displacementshader";
constexpr const char *dot_lightshader_id = "ND_dot_lightshader";
constexpr const char *dot_volumeshader_id = "ND_dot_volumeshader";
constexpr const char *volume_combinator_id = "ND_volume";
constexpr const char *absorption_vdf_id = "ND_absorption_vdf";
constexpr const char *anisotropic_vdf_id = "ND_anisotropic_vdf";
constexpr const char *burley_diffuse_bsdf_id = "ND_burley_diffuse_bsdf";
constexpr const char *oren_nayar_diffuse_bsdf_id = "ND_oren_nayar_diffuse_bsdf";
constexpr const char *translucent_bsdf_id = "ND_translucent_bsdf";
constexpr const char *sheen_bsdf_id = "ND_sheen_bsdf";
constexpr const char *subsurface_bsdf_id = "ND_subsurface_bsdf";
constexpr const char *conductor_bsdf_id = "ND_conductor_bsdf";
constexpr const char *dielectric_bsdf_id = "ND_dielectric_bsdf";
constexpr const char *chiang_hair_bsdf_id = "ND_chiang_hair_bsdf";
constexpr const char *generalized_schlick_bsdf_id = "ND_generalized_schlick_bsdf";
constexpr const char *uniform_edf_id = "ND_uniform_edf";
/* LAMA (Layered Material) nodedefs from MaterialX's libraries/bxdf/lama directory.
 * This reader lowers the subset whose reference nodegraphs reduce to native
 * pbrlib leaves/combinators already represented in graph.cpp; true vertical
 * layering and generalized/iridescent Fresnel variants remain rejected below.
 *
 * The LAMA reader surface STAYS with the closure walker (measured
 * 2026-11-28): no LAMA id has a branch in any of the ten typed
 * read_*_output() chains, so there is nothing a ReaderRegistry entry could
 * replace. All LAMA reader code lives in read_connected_surface_closure()
 * (the LAMA leaf arm plus the edf/mix/add arms fused with their non-LAMA
 * closure twins) and in read_usdshade_graph()'s terminal enumerator (the
 * ND_lama_surface locals and commit path, interleaved with the generic- and
 * mix-surface terminal admission). It moves as one unit with the closures
 * family split, which owns decomposing the closure walker. */
constexpr const char *lama_diffuse_id = "ND_lama_diffuse";
constexpr const char *lama_translucent_id = "ND_lama_translucent";
constexpr const char *lama_emission_id = "ND_lama_emission";
constexpr const char *lama_sss_id = "ND_lama_sss";
constexpr const char *lama_sheen_id = "ND_lama_sheen";
constexpr const char *lama_conductor_id = "ND_lama_conductor";
constexpr const char *lama_iridescence_id = "ND_lama_iridescence";
constexpr const char *lama_add_bsdf_id = "ND_lama_add_bsdf";
constexpr const char *lama_add_edf_id = "ND_lama_add_edf";
constexpr const char *lama_mix_bsdf_id = "ND_lama_mix_bsdf";
constexpr const char *lama_mix_edf_id = "ND_lama_mix_edf";
/* Closure combinator lowering: VDF-typed combinators over the
 * absorption_vdf/anisotropic_vdf leaves above. See read_vdf_coefficients()
 * for the real native mapping and its honest limits. */
constexpr const char *multiply_vdff_id = "ND_multiply_vdfF";
constexpr const char *multiply_vdfc_id = "ND_multiply_vdfC";
constexpr const char *add_vdf_id = "ND_add_vdf";
/* ND_mix_vdf (pbrlib/pbrlib_defs.mtlx): a real, native lerp of two VDFs'
 * absorption/scattering coefficients -- see read_vdf_coefficients()'s
 * mix_vdf_id branch for why this hits the exact same anisotropy-
 * superposition ceiling as add_vdf_id above (a genuine Cycles
 * VolumeCoefficientsNode limit, not a missing mapping) and nothing more.
 * ND_layer_vdf remains unsupported: its output is BSDF-typed (layering a
 * BSDF "top" over a VDF "base" interior) and there is no BSDF-typed link in
 * this IR yet. */
constexpr const char *mix_vdf_id = "ND_mix_vdf";
/* ND_mix_volumeshader (pbrlib/pbrlib_defs.mtlx): the volumeshader-typed
 * sibling of mix_vdf_id above, mixing two volumeshader terminals (each
 * either a bare VDF or an ND_volume(vdf, edf) combinator) rather than two
 * VDFs directly -- see resolve_volume_terminal_source()'s mix_volumeshader_id
 * branch. */
constexpr const char *mix_volumeshader_id = "ND_mix_volumeshader";
/* MaterialX 1.39 stdlib_defs.mtlx ND_surfacematerial is the material-binding
 * wrapper for surfaceshader/backsurfaceshader/displacementshader inputs. This
 * compiler already stores surface and displacement terminals directly, so a
 * surfacematerial found at the material surface output is unwrapped to those
 * slots rather than lowered as a fabricated material-valued node. A connected
 * backsurfaceshader is read and validated but does not shade the back face
 * (user ruling 2026-11-22 Q9: front on both faces); see
 * read_two_sided_surface_material(). */
constexpr const char *surface_material_id = "ND_surfacematerial";
/* MaterialX 1.39 pbrlib/pbrlib_defs.mtlx declares ND_light as a lightshader
 * constructor over an EDF plus literal intensity/exposure. The reader only
 * records authenticated light terminals for a caller-side light-object binding
 * (Graph::has_light), so this is an exact discovery/unwrapping step rather
 * than a ShaderGraph material-output lowering. */
constexpr const char *light_shader_id = "ND_light";
/* MaterialX 1.39 libraries/lights/lights_defs.mtlx declares direct
 * lightshader terminal nodes for point, directional, and spot lights. This
 * reader still only authenticates the terminal for caller-side Light binding,
 * but authored inputs must match those real nodedef shapes instead of
 * accepting arbitrary parameters. */
constexpr const char *point_light_id = "ND_point_light";
constexpr const char *directional_light_id = "ND_directional_light";
constexpr const char *spot_light_id = "ND_spot_light";
/* MaterialX 1.39 stdlib_defs.mtlx ND_volumematerial is the material-binding
 * wrapper for one volumeshader input, analogous to ND_surfacematerial for
 * surface/backsurface/displacement. This compiler's Graph already stores the
 * volume terminal fields directly, so the reader unwraps volumematerial at a
 * volume terminal instead of adding a new material-valued IR node. */
constexpr const char *volume_material_id = "ND_volumematerial";
/* Closure combinators for the generic <surface> terminal's admitted
 * upstream closure set (bsdf/edf variants -- see generic_surface_id
 * above). */
constexpr const char *mix_bsdf_id = "ND_mix_bsdf";
constexpr const char *mix_edf_id = "ND_mix_edf";
constexpr const char *add_bsdf_id = "ND_add_bsdf";
constexpr const char *add_edf_id = "ND_add_edf";
/* BSDF-typed multiply combinators over the generic <surface> terminal's
 * admitted upstream closure set (mirrors multiply_vdff_id/multiply_vdfc_id
 * above, one level up the closure hierarchy) -- see graph.cpp's
 * multiply_bsdff_id/multiply_bsdfc_id lowering (is_bsdf_combinator() and its
 * validate()/lower() cases) for the real MixClosureNode mapping and its
 * literal-only, uniform-tint limits. */
constexpr const char *multiply_bsdff_id = "ND_multiply_bsdfF";
constexpr const char *multiply_bsdfc_id = "ND_multiply_bsdfC";
/* EDF-typed sibling of multiply_bsdff_id/multiply_bsdfc_id above (pbrlib/
 * pbrlib_defs.mtlx ND_multiply_edfF/ND_multiply_edfC) -- read_connected_
 * surface_closure()'s multiply_bsdff_id/multiply_bsdfc_id branch already
 * threads its `expected_kind` parameter generically, so this reuses that
 * same branch for the EDF flavor (see graph.cpp's multiply_edff_id/
 * multiply_edfc_id validate()/lower() for the SurfaceShader-typed,
 * no-other-flavor IR side). */
constexpr const char *multiply_edff_id = "ND_multiply_edfF";
constexpr const char *multiply_edfc_id = "ND_multiply_edfC";
/* ND_generalized_schlick_edf (pbrlib/pbrlib_defs.mtlx) modifies a base EDF by
 * a directional generalized Schlick factor. This reader admits only the exact
 * constant scalar subset (color0 == color90 and uniform RGB), which graph.cpp
 * lowers using the same real MixClosureNode scalar weighting as multiply_edf*;
 * directional/color-varying cases are rejected by name. */
constexpr const char *generalized_schlick_edf_id = "ND_generalized_schlick_edf";
/* Custom USD attribute (single-hop) recording that a NodeDef inherits from
 * another. There is no live MaterialX/Sdr registry wired into this reader
 * yet -- only explicitly authored version/inherit metadata is honored. This
 * is a documented boundary, not a full NodeDefProvider registry lookup. */
constexpr const char *nodedef_inherit_attr = "info:mtlx:inherit";

bool read_vector2_output(const pxr::UsdShadeInput &input,
                         Graph *graph,
                         Link *result,
                         std::unordered_set<string> *active_shaders,
                         int depth,
                         string *error_message,
                         const pxr::UsdShadeOutput *selected = nullptr);

bool is_translation_nodedef(const string &nodedef)
{
  return nodedef == open_pbr_to_standard_surface_id || nodedef == standard_surface_to_usd_id ||
         nodedef == standard_surface_to_gltf_pbr_id || nodedef == standard_surface_to_open_pbr_id;
}

const char *translation_float_passthrough_input(const string &nodedef, const string &output_name)
{
  /* Exact identity outputs from MaterialX 1.39 libraries/bxdf/translation/:
   * open_pbr_to_standard_surface: base_out <- base_weight;
   * standard_surface_to_UsdPreviewSurface: roughness_out <- specular_roughness;
   * standard_surface_to_gltf_pbr: metallic_out <- metalness;
   * standard_surface_to_open_pbr_surface: emission_luminance_out <- emission. */
  if (nodedef == open_pbr_to_standard_surface_id && output_name == "base_out") {
    return "base_weight";
  }
  if (nodedef == standard_surface_to_usd_id && output_name == "roughness_out") {
    return "specular_roughness";
  }
  if (nodedef == standard_surface_to_gltf_pbr_id && output_name == "metallic_out") {
    return "metalness";
  }
  if (nodedef == standard_surface_to_open_pbr_id && output_name == "emission_luminance_out") {
    return "emission";
  }
  return nullptr;
}

/* NodeDefs whose outputs other than "out" are legitimate connection sources.
 * The MaterialX 1.39 library nodes this reader supports with more than one
 * declared output: the channel separators, the hair parameterization helpers,
 * artistic_ior, the USD/glTF texture bundle nodes, UsdTransform2d, and the
 * bxdf translation graphs. Every other supported NodeDef declares exactly one
 * output ("out"), so any other output name on such a prim is user-authored
 * and refused. Shared by resolve_connected_shader() and
 * resolve_manifest_outputs() so both paths enforce the same gate. */
bool is_multi_output_source_nodedef(const string &nodedef)
{
  return nodedef == separate3_vector3_id || nodedef == separate3_color3_id ||
         nodedef == separate2_vector2_id || nodedef == separate4_color4_id ||
         nodedef == separate4_vector4_id || nodedef == chiang_hair_roughness_id ||
         nodedef == chiang_hair_absorption_from_color_id || nodedef == artistic_ior_id ||
         nodedef == deon_hair_absorption_from_melanin_id || nodedef == usd_uv_texture_id ||
         nodedef == usd_uv_texture_23_id || nodedef == usd_transform2d_shader_id ||
         nodedef == gltf_colorimage_id || nodedef == gltf_anisotropy_image_id ||
         is_translation_nodedef(nodedef);
}

void set_error(string *error_message, const string &message)
{
  if (error_message) {
    *error_message = message;
  }
}

bool resolve_connected_shader(const pxr::UsdShadeConnectableAPI &source,
                              const pxr::TfToken &source_name,
                              const pxr::UsdShadeAttributeType source_type,
                              const char *expected_id,
                              const pxr::SdfValueTypeName &expected_type,
                              pxr::UsdShadeShader *shader,
                              std::unordered_set<string> *active_endpoints,
                              const int depth,
                              string *error_message,
                              const char *expected_output_name = "out",
                              pxr::UsdAttribute *literal_attribute = nullptr)
{
  if (depth > 64) {
    set_error(error_message, "USDShade NodeGraph nesting exceeds maximum depth");
    return false;
  }

  const pxr::UsdPrim source_prim = source.GetPrim();
  if (!source_prim) {
    set_error(error_message, "USDShade connection source has no prim");
    return false;
  }

  const char *endpoint_kind = source_type == pxr::UsdShadeAttributeType::Input ? "input" :
                                                                                 "output";
  const string endpoint = source_prim.GetPath().GetString() + "." + endpoint_kind + ":" +
                          source_name.GetString();
  if (!active_endpoints->insert(endpoint).second) {
    set_error(error_message, string("USDShade NodeGraph connection is cyclic at ") + endpoint);
    return false;
  }
  const auto finish = [&](const bool success) {
    active_endpoints->erase(endpoint);
    return success;
  };

  if (source_type == pxr::UsdShadeAttributeType::Input) {
    const pxr::UsdShadeNodeGraph source_graph(source_prim);
    if (!source_graph) {
      set_error(error_message,
                string("USDShade interface input source is not a NodeGraph: ") + endpoint);
      return finish(false);
    }
    const pxr::UsdShadeInput input = source_graph.GetInput(source_name);
    if (!input) {
      set_error(error_message,
                string("USDShade NodeGraph interface input does not exist: ") + endpoint);
      return finish(false);
    }
    if (!usd_value_types_match(input.GetTypeName(), expected_type)) {
      set_error(error_message,
                string("USDShade NodeGraph interface input type mismatch at ") + endpoint);
      return finish(false);
    }
    const auto sources = input.GetConnectedSources();
    const size_t connection_count = composed_connection_count(input.GetAttr());
    if (connection_count == 0 && literal_attribute) {
      /* Value consumers may use the composed interface default. Shader/closure
       * consumers retain the strict connected-source contract. Validate the
       * consumed value in the existing typed reader, never rewrite the stage. */
      *literal_attribute = input.GetAttr();
      return finish(true);
    }
    if (sources.size() != 1 || connection_count != 1) {
      set_error(error_message,
                string("USDShade NodeGraph interface input must connect exactly one source: ") +
                    endpoint);
      return finish(false);
    }
    return finish(resolve_connected_shader(sources[0].source,
                                           sources[0].sourceName,
                                           sources[0].sourceType,
                                           expected_id,
                                           expected_type,
                                           shader,
                                           active_endpoints,
                                           depth + 1,
                                           error_message,
                                           expected_output_name,
                                           literal_attribute));
  }

  if (source_type != pxr::UsdShadeAttributeType::Output) {
    set_error(error_message,
              string("USDShade connection has an invalid endpoint type at ") + endpoint);
    return finish(false);
  }

  const pxr::UsdShadeNodeGraph source_graph(source_prim);
  if (source_graph) {
    const pxr::UsdShadeOutput output = source_graph.GetOutput(source_name);
    if (!output) {
      set_error(error_message, string("USDShade NodeGraph output does not exist: ") + endpoint);
      return finish(false);
    }
    if (!usd_value_types_match(output.GetTypeName(), expected_type)) {
      set_error(error_message, string("USDShade NodeGraph output type mismatch at ") + endpoint);
      return finish(false);
    }
    const auto sources = output.GetConnectedSources();
    const size_t connection_count = composed_connection_count(output.GetAttr());
    if (connection_count == 0 && literal_attribute) {
      /* A container output may carry a composed default just like its input.
       * Only typed value consumers opt in; shader/closure callers still require
       * a connected shader. The typed reader validates the consumed attribute. */
      *literal_attribute = output.GetAttr();
      return finish(true);
    }
    if (sources.size() != 1 || connection_count != 1) {
      set_error(error_message,
                string("USDShade NodeGraph output must connect exactly one source: ") + endpoint);
      return finish(false);
    }
    return finish(resolve_connected_shader(sources[0].source,
                                           sources[0].sourceName,
                                           sources[0].sourceType,
                                           expected_id,
                                           expected_type,
                                           shader,
                                           active_endpoints,
                                           depth + 1,
                                           error_message,
                                           expected_output_name,
                                           literal_attribute));
  }

  const pxr::UsdShadeShader source_shader(source_prim);
  const pxr::UsdShadeOutput source_output = source_shader.GetOutput(source_name);
  if (!source_shader || !source_output) {
    set_error(error_message,
              string("USDShade connection requires a shader output at ") + endpoint);
    return finish(false);
  }
  if (!usd_value_types_match(source_output.GetTypeName(), expected_type)) {
    set_error(error_message, string("USDShade shader output type mismatch at ") + endpoint);
    return finish(false);
  }

  pxr::TfToken source_id;
  if (!source_shader.GetShaderId(&source_id) ||
      (source_name.GetString() != string(expected_output_name) &&
       !is_multi_output_source_nodedef(source_id.GetString())) ||
      (expected_id != nullptr && source_id.GetString() != expected_id))
  {
    set_error(error_message,
              expected_id ?
                  string("USDShade connection requires ") + expected_id + " at " + endpoint :
                  string("USDShade connection has an invalid shader source at ") + endpoint);
    return finish(false);
  }

  *shader = source_shader;
  return finish(true);
}

bool connected_shader(const pxr::UsdShadeInput &input,
                      const char *expected_id,
                      pxr::UsdShadeShader *shader,
                      string *error_message,
                      const char *expected_output_name = "out",
                      pxr::UsdAttribute *literal_attribute = nullptr)
{
  if (!input || !input.HasConnectedSource()) {
    /* Name the input. This message is by far the most common lowering
     * rejection, and without the path it says only that SOMETHING in the graph
     * wanted a connection -- which is not enough to act on. */
    set_error(error_message,
              input ? string("MaterialX input has no connected source: ") +
                          input.GetAttr().GetPath().GetString() :
                      string("MaterialX input has no connected source"));
    return false;
  }

  const auto sources = input.GetConnectedSources();
  if (sources.size() != 1 || composed_connection_count(input.GetAttr()) != 1) {
    set_error(error_message, "MaterialX input must connect exactly one source");
    return false;
  }

  std::unordered_set<string> active_endpoints;
  if (!resolve_connected_shader(sources[0].source,
                                sources[0].sourceName,
                                sources[0].sourceType,
                                expected_id,
                                input.GetTypeName(),
                                shader,
                                &active_endpoints,
                                0,
                                error_message,
                                expected_output_name,
                                literal_attribute))
  {
    if (error_message) {
      *error_message = string("MaterialX input '") + input.GetBaseName().GetString() +
                       "': " + *error_message;
    }
    return false;
  }
  return true;
}

string unique_node_name(const Graph &graph, const string &base_name, const string &shader_path);
bool color4_is_finite(const pxr::GfVec4f &value);
const char *value_dot_id_for_type(const pxr::SdfValueTypeName &type);

struct IdentityDotResolution {
  pxr::UsdShadeShader shader;
  pxr::UsdAttribute literal;
  string dot_nodedef;
  string dot_name;
  string dot_path;
  bool is_literal = false;
  bool is_default = false;
};

/* Batch 15: a dot's `note` is an organisation hint with no value effect. A
 * literal note, or a note connected once to a string-typed shader output
 * (e.g. ND_constant_string, as next-dot-displacement linked-note authors it),
 * is ignored; any other connection stays refused. */
bool dot_note_is_organizational(const pxr::UsdShadeInput &note)
{
  if (!note.HasConnectedSource()) {
    return true;
  }
  if (note.GetTypeName() != pxr::SdfValueTypeNames->String ||
      note.GetAttr().GetNumTimeSamples() != 0 || composed_connection_count(note.GetAttr()) != 1)
  {
    return false;
  }
  const auto sources = note.GetConnectedSources();
  if (sources.size() != 1 || sources[0].sourceType != pxr::UsdShadeAttributeType::Output) {
    return false;
  }
  const pxr::UsdShadeShader producer(sources[0].source.GetPrim());
  if (!producer) {
    return false;
  }
  const pxr::UsdShadeOutput output = producer.GetOutput(sources[0].sourceName);
  return output && output.GetTypeName() == pxr::SdfValueTypeNames->String;
}

bool resolve_identity_dot(const pxr::UsdShadeShader &dot,
                          const char *dot_id,
                          const pxr::SdfValueTypeName &expected_type,
                          IdentityDotResolution *resolution,
                          string *error_message,
                          const int depth = 0)
{
  if (depth > 64) {
    set_error(error_message, string(dot_id) + " nesting exceeds maximum depth");
    return false;
  }
  const bool matrix_dot = string(dot_id) == dot_matrix33_id || string(dot_id) == dot_matrix44_id;
  const bool sdk_default_dot = matrix_dot || string(dot_id) == dot_float_id ||
                               string(dot_id) == dot_vector2_id ||
                               string(dot_id) == dot_vector3_id ||
                               string(dot_id) == dot_vector4_id ||
                               string(dot_id) == dot_color3_id ||
                               string(dot_id) == dot_color4_id ||
                               string(dot_id) == dot_integer_id ||
                               string(dot_id) == dot_boolean_id;
  const pxr::UsdShadeInput input = dot.GetInput(pxr::TfToken("in"));
  /* Batch 16: ND_dot_displacementshader declares in value="" and the SDK
   * GenOsl emits that null default as `displacementshader Dot_in_tmp =
   * vector(0.0)` -- a zero offset. Only an absent, or unconnected and
   * unvalued/empty-token, 'in' is this default. */
  const bool displacement_dot = string(dot_id) == dot_displacementshader_id;
  if (!input && !sdk_default_dot && !displacement_dot) {
    set_error(error_message, string(dot_id) + " requires an 'in' input");
    return false;
  }
  if (input && !usd_value_types_match(input.GetTypeName(), expected_type)) {
    set_error(error_message, string(dot_id) + " 'in' type does not match its shader output type");
    return false;
  }
  const pxr::UsdShadeOutput output = dot.GetOutput(pxr::TfToken("out"));
  if (!output || !usd_value_types_match(output.GetTypeName(), expected_type)) {
    set_error(error_message, string(dot_id) + " requires a correctly typed output 'out'");
    return false;
  }
  for (const pxr::UsdShadeInput &dot_input : dot.GetInputs()) {
    const string name = dot_input.GetBaseName().GetString();
    if (name != "in" && name != "note") {
      set_error(error_message, string(dot_id) + " has no direct Cycles equivalent: " + name);
      return false;
    }
    if (name == "note" && !dot_note_is_organizational(dot_input)) {
      set_error(error_message, string(dot_id) + " note input must be a literal organization hint");
      return false;
    }
  }
  if (displacement_dot) {
    pxr::TfToken empty_token;
    const bool null_default = !input || (composed_connection_count(input.GetAttr()) == 0 &&
                                         input.GetAttr().GetNumTimeSamples() == 0 &&
                                         (!input.GetAttr().HasAuthoredValueOpinion() ||
                                          (input.Get(&empty_token) && empty_token.IsEmpty())));
    if (null_default) {
      resolution->dot_nodedef = dot_id;
      resolution->dot_name = dot.GetPrim().GetName().GetString();
      resolution->dot_path = dot.GetPath().GetString();
      resolution->is_literal = true;
      resolution->is_default = true;
      return true;
    }
  }
  /* Pinned SDK matrix-dot defaults are identity; Float and Vector dots default to zero.
   * Normalize only the reader result, never the authored USD. */
  if (sdk_default_dot && (!input || (!input.GetAttr().HasAuthoredValueOpinion() &&
                                     composed_connection_count(input.GetAttr()) == 0)))
  {
    resolution->dot_nodedef = dot_id;
    resolution->dot_name = dot.GetPrim().GetName().GetString();
    resolution->dot_path = dot.GetPath().GetString();
    resolution->is_literal = true;
    resolution->is_default = true;
    return true;
  }
  if (composed_connection_count(input.GetAttr()) == 0) {
    resolution->literal = input.GetAttr();
    resolution->dot_nodedef = dot_id;
    resolution->dot_name = dot.GetPrim().GetName().GetString();
    resolution->dot_path = dot.GetPath().GetString();
    resolution->is_literal = true;
    return true;
  }
  const auto sources = input.GetConnectedSources();
  if (sources.size() != 1 || composed_connection_count(input.GetAttr()) != 1) {
    set_error(error_message, string(dot_id) + " 'in' input must have exactly one source");
    return false;
  }
  std::unordered_set<string> active_endpoints;
  pxr::UsdShadeShader shader;
  pxr::UsdAttribute interface_literal;
  if (!resolve_connected_shader(sources[0].source,
                                sources[0].sourceName,
                                sources[0].sourceType,
                                nullptr,
                                input.GetTypeName(),
                                &shader,
                                &active_endpoints,
                                0,
                                error_message,
                                "out",
                                &interface_literal))
  {
    return false;
  }
  if (interface_literal) {
    resolution->literal = interface_literal;
    resolution->dot_nodedef = dot_id;
    resolution->dot_name = dot.GetPrim().GetName().GetString();
    resolution->dot_path = dot.GetPath().GetString();
    resolution->is_literal = true;
    return true;
  }
  pxr::TfToken resolved_id;
  if (shader.GetShaderId(&resolved_id) && resolved_id.GetString() == dot_id) {
    return resolve_identity_dot(
        shader, dot_id, expected_type, resolution, error_message, depth + 1);
  }
  resolution->shader = shader;
  resolution->is_literal = false;
  return true;
}

bool resolve_identity_dot_shader(const pxr::UsdShadeShader &dot,
                                 const char *dot_id,
                                 const pxr::SdfValueTypeName &expected_type,
                                 pxr::UsdShadeShader *shader,
                                 string *error_message,
                                 const int depth = 0,
                                 bool *null_displacement_default = nullptr)
{
  IdentityDotResolution resolution;
  if (!resolve_identity_dot(dot, dot_id, expected_type, &resolution, error_message, depth)) {
    return false;
  }
  if (null_displacement_default && resolution.is_literal && resolution.is_default &&
      resolution.dot_nodedef == dot_displacementshader_id)
  {
    *null_displacement_default = true;
    *shader = pxr::UsdShadeShader();
    return true;
  }
  if (resolution.is_literal) {
    set_error(error_message, string(dot_id) + " resolved to a literal 'in' input, not a shader");
    return false;
  }
  *shader = resolution.shader;
  return true;
}

bool read_value_dot_literal_output(const IdentityDotResolution &resolution,
                                   const pxr::SdfValueTypeName &expected_type,
                                   const Type type,
                                   Graph *graph,
                                   Link *result,
                                   string *error_message)
{
  if (resolution.literal && resolution.literal.GetNumTimeSamples() != 0) {
    set_error(error_message,
              string("MaterialX consumed literal attribute does not support time samples: ") +
                  resolution.literal.GetPath().GetString());
    return false;
  }
  Node dot;
  dot.name = unique_node_name(*graph, resolution.dot_name, resolution.dot_path);
  dot.nodedef = resolution.dot_nodedef;
  if (expected_type == pxr::SdfValueTypeNames->Float) {
    float value = 0.0f;
    if ((!resolution.is_default && !resolution.literal.Get(&value)) || !std::isfinite(value)) {
      set_error(error_message,
                resolution.dot_nodedef + " requires finite literal float input 'in'");
      return false;
    }
    dot.inputs["in"] = value;
  }
  else if (expected_type == pxr::SdfValueTypeNames->Color3f) {
    pxr::GfVec3f value(0.0f);
    if ((!resolution.is_default && !resolution.literal.Get(&value)) || !std::isfinite(value[0]) ||
        !std::isfinite(value[1]) || !std::isfinite(value[2]))
    {
      set_error(error_message,
                resolution.dot_nodedef + " requires finite literal color3 input 'in'");
      return false;
    }
    dot.color3_inputs["in"] = make_float3(value[0], value[1], value[2]);
  }
  else if (expected_type == pxr::SdfValueTypeNames->Color4f) {
    pxr::GfVec4f value(0.0f);
    if ((!resolution.is_default && !resolution.literal.Get(&value)) || !color4_is_finite(value)) {
      set_error(error_message,
                resolution.dot_nodedef + " requires finite literal color4 input 'in'");
      return false;
    }
    dot.float4_inputs["in"] = make_float4(value[0], value[1], value[2], value[3]);
  }
  else if (expected_type == pxr::SdfValueTypeNames->Float2) {
    pxr::GfVec2f value(0.0f);
    if ((!resolution.is_default && !resolution.literal.Get(&value)) || !std::isfinite(value[0]) ||
        !std::isfinite(value[1]))
    {
      set_error(error_message,
                resolution.dot_nodedef + " requires finite literal vector2 input 'in'");
      return false;
    }
    dot.vector2_inputs["in"] = make_float2(value[0], value[1]);
  }
  else if (is_usd_vector3_type(expected_type)) {
    pxr::GfVec3f value(0.0f);
    if ((!resolution.is_default && !resolution.literal.Get(&value)) || !std::isfinite(value[0]) ||
        !std::isfinite(value[1]) || !std::isfinite(value[2]))
    {
      set_error(error_message,
                resolution.dot_nodedef + " requires finite literal vector3 input 'in'");
      return false;
    }
    dot.vector3_inputs["in"] = make_float3(value[0], value[1], value[2]);
  }
  else if (expected_type == pxr::SdfValueTypeNames->Float4) {
    pxr::GfVec4f value(0.0f);
    if ((!resolution.is_default && !resolution.literal.Get(&value)) || !color4_is_finite(value)) {
      set_error(error_message,
                resolution.dot_nodedef + " requires finite literal vector4 input 'in'");
      return false;
    }
    dot.vector4_inputs["in"] = make_float4(value[0], value[1], value[2], value[3]);
  }
  else if (expected_type == pxr::SdfValueTypeNames->Bool) {
    bool value = false;
    if ((!resolution.is_default && !resolution.literal.Get(&value))) {
      set_error(error_message, resolution.dot_nodedef + " requires literal boolean input 'in'");
      return false;
    }
    dot.int_inputs["in"] = value ? 1 : 0;
  }
  else if (expected_type == pxr::SdfValueTypeNames->Int) {
    int value = 0;
    if ((!resolution.is_default && !resolution.literal.Get(&value))) {
      set_error(error_message, resolution.dot_nodedef + " requires literal integer input 'in'");
      return false;
    }
    dot.int_inputs["in"] = value;
  }
  else {
    set_error(error_message, resolution.dot_nodedef + " literal input type is not supported");
    return false;
  }
  dot.outputs["out"] = type;
  *result = {dot.name, "out", type};
  graph->nodes.push_back(std::move(dot));
  return true;
}

bool connected_shader_eliding_identity_dot(const pxr::UsdShadeInput &input,
                                           const char *dot_id,
                                           pxr::UsdShadeShader *shader,
                                           string *error_message,
                                           bool *null_displacement_default = nullptr)
{
  if (!input || !input.HasConnectedSource()) {
    /* Name the input. This message is by far the most common lowering
     * rejection, and without the path it says only that SOMETHING in the graph
     * wanted a connection -- which is not enough to act on. */
    set_error(error_message,
              input ? string("MaterialX input has no connected source: ") +
                          input.GetAttr().GetPath().GetString() :
                      string("MaterialX input has no connected source"));
    return false;
  }
  pxr::UsdShadeShader first;
  if (!connected_shader(input, nullptr, &first, error_message)) {
    return false;
  }
  pxr::TfToken first_id;
  if (first.GetShaderId(&first_id) && first_id.GetString() == dot_id) {
    return resolve_identity_dot_shader(
        first, dot_id, input.GetTypeName(), shader, error_message, 0, null_displacement_default);
  }
  *shader = first;
  return true;
}

bool read_value_source_eliding_identity_dot(const pxr::UsdShadeInput &input,
                                            const Type type,
                                            Graph *graph,
                                            Link *literal_result,
                                            pxr::UsdShadeShader *shader,
                                            string *error_message)
{
  const char *dot_id = value_dot_id_for_type(input.GetTypeName());
  if (!dot_id) {
    return connected_shader(input, nullptr, shader, error_message);
  }

  pxr::UsdShadeShader first;
  pxr::UsdAttribute interface_literal;
  if (!connected_shader(input, nullptr, &first, error_message, "out", &interface_literal)) {
    return false;
  }
  if (interface_literal) {
    IdentityDotResolution resolution;
    resolution.literal = interface_literal;
    resolution.dot_nodedef = dot_id;
    const pxr::TfToken literal_name =
        pxr::UsdShadeUtils::GetBaseNameAndType(interface_literal.GetName()).first;
    resolution.dot_name = interface_literal.GetPrim().GetName().GetString() + "_" +
                          literal_name.GetString();
    resolution.dot_path = interface_literal.GetPath().GetString();
    resolution.is_literal = true;
    return read_value_dot_literal_output(
        resolution, input.GetTypeName(), type, graph, literal_result, error_message);
  }
  pxr::TfToken first_id;
  if (first.GetShaderId(&first_id) && first_id.GetString() == dot_id) {
    IdentityDotResolution resolution;
    if (!resolve_identity_dot(first, dot_id, input.GetTypeName(), &resolution, error_message)) {
      return false;
    }
    if (resolution.is_literal) {
      return read_value_dot_literal_output(
          resolution, input.GetTypeName(), type, graph, literal_result, error_message);
    }
    *shader = resolution.shader;
    return true;
  }
  *shader = first;
  return true;
}

bool shader_has_exact_signature(const pxr::UsdShadeShader &shader,
                                const std::initializer_list<const char *> expected_inputs,
                                const std::initializer_list<const char *> expected_outputs,
                                string *error_message);

const char *value_dot_id_for_type(const pxr::SdfValueTypeName &type)
{
  if (type == pxr::SdfValueTypeNames->Float) {
    return dot_float_id;
  }
  if (type == pxr::SdfValueTypeNames->Color3f) {
    return dot_color3_id;
  }
  if (type == pxr::SdfValueTypeNames->Color4f) {
    return dot_color4_id;
  }
  if (type == pxr::SdfValueTypeNames->Float2) {
    return dot_vector2_id;
  }
  if (is_usd_vector3_type(type)) {
    return dot_vector3_id;
  }
  if (type == pxr::SdfValueTypeNames->Float4) {
    return dot_vector4_id;
  }
  if (type == pxr::SdfValueTypeNames->Bool) {
    return dot_boolean_id;
  }
  if (type == pxr::SdfValueTypeNames->Int) {
    return dot_integer_id;
  }
  if (type == pxr::SdfValueTypeNames->Matrix3d) {
    return dot_matrix33_id;
  }
  if (type == pxr::SdfValueTypeNames->Matrix4d) {
    return dot_matrix44_id;
  }
  return nullptr;
}

/* Resolve a manifest-selected shader output into the producing shader the
 * typed readers dispatch on, eliding an identity dot exactly like
 * read_value_source_eliding_identity_dot() does for a connected input.
 * This is a pure UsdShade query: nothing is authored anywhere. */
bool selected_value_source_eliding_identity_dot(const pxr::UsdShadeOutput &selected,
                                                const Type type,
                                                Graph *graph,
                                                Link *literal_result,
                                                pxr::UsdShadeShader *shader,
                                                string *error_message)
{
  const pxr::UsdShadeShader first(selected.GetPrim());
  if (!first) {
    set_error(error_message,
              "Selected output does not belong to a shader: " +
                  selected.GetAttr().GetPath().GetString());
    return false;
  }
  const char *dot_id = value_dot_id_for_type(selected.GetTypeName());
  if (!dot_id) {
    *shader = first;
    return true;
  }
  pxr::TfToken first_id;
  if (first.GetShaderId(&first_id) && first_id.GetString() == dot_id) {
    IdentityDotResolution resolution;
    if (!resolve_identity_dot(first, dot_id, selected.GetTypeName(), &resolution, error_message)) {
      return false;
    }
    if (resolution.is_literal) {
      return read_value_dot_literal_output(
          resolution, selected.GetTypeName(), type, graph, literal_result, error_message);
    }
    *shader = resolution.shader;
    return true;
  }
  *shader = first;
  return true;
}

/* The source output name a typed reader dispatches on when its value arrives
 * through a connected input. Identical to the historical inline idiom. */
string connected_source_output_name(const pxr::UsdShadeInput &input)
{
  const auto sources = input.GetConnectedSources();
  return sources.size() == 1 ? sources[0].sourceName.GetString() : "out";
}

bool blur_id_type(const string &nodedef, pxr::SdfValueTypeName *type = nullptr)
{
  pxr::SdfValueTypeName result;
  if (nodedef == blur_float_id) {
    result = pxr::SdfValueTypeNames->Float;
  }
  else if (nodedef == blur_color3_id) {
    result = pxr::SdfValueTypeNames->Color3f;
  }
  else if (nodedef == blur_color4_id) {
    result = pxr::SdfValueTypeNames->Color4f;
  }
  else if (nodedef == blur_vector2_id) {
    result = pxr::SdfValueTypeNames->Float2;
  }
  else if (nodedef == blur_vector3_id) {
    result = pxr::SdfValueTypeNames->Float3;
  }
  else if (nodedef == blur_vector4_id) {
    result = pxr::SdfValueTypeNames->Float4;
  }
  else {
    return false;
  }
  if (type) {
    *type = result;
  }
  return true;
}

bool validate_degenerate_blur_shader(const pxr::UsdShadeShader &shader,
                                     const string &nodedef,
                                     const pxr::SdfValueTypeName &value_type,
                                     string *error_message)
{
  if (!shader_has_exact_signature(shader, {"in", "size", "filtertype"}, {"out"}, error_message)) {
    return false;
  }
  const pxr::UsdShadeOutput output = shader.GetOutput(pxr::TfToken("out"));
  if (!output || !usd_value_types_match(output.GetTypeName(), value_type)) {
    set_error(error_message, nodedef + " requires a correctly typed output 'out'");
    return false;
  }
  const pxr::UsdShadeInput value = shader.GetInput(pxr::TfToken("in"));
  if (!value || !usd_value_types_match(value.GetTypeName(), value_type)) {
    set_error(error_message,
              nodedef + " requires correctly typed literal or connected input 'in'");
    return false;
  }
  const pxr::UsdShadeInput size = shader.GetInput(pxr::TfToken("size"));
  float size_value = 0.0f;
  if (!size || size.GetTypeName() != pxr::SdfValueTypeNames->Float || size.HasConnectedSource() ||
      !size.Get(&size_value) || size_value != 0.0f)
  {
    set_error(error_message, nodedef + " requires literal size 0.0 for exact identity lowering");
    return false;
  }
  const pxr::UsdShadeInput filter = shader.GetInput(pxr::TfToken("filtertype"));
  string filter_value;
  if (!filter || filter.GetTypeName() != pxr::SdfValueTypeNames->String ||
      filter.HasConnectedSource() || !filter.Get(&filter_value) ||
      (filter_value != "box" && filter_value != "gaussian"))
  {
    set_error(error_message, nodedef + " requires literal filtertype 'box' or 'gaussian'");
    return false;
  }
  return true;
}

bool read_identity_dot_string_input(const pxr::UsdShadeShader &shader,
                                    const string &nodedef,
                                    const pxr::SdfValueTypeName &value_type,
                                    const char *value_name,
                                    string *value,
                                    string *error_message)
{
  if (!shader_has_exact_signature(shader, {"in", "note"}, {"out"}, error_message)) {
    return false;
  }
  const pxr::UsdShadeOutput output = shader.GetOutput(pxr::TfToken("out"));
  if (!output || output.GetTypeName() != value_type) {
    set_error(error_message, nodedef + " requires correctly typed output 'out'");
    return false;
  }
  const pxr::UsdShadeInput input = shader.GetInput(pxr::TfToken("in"));
  if (!input || input.GetTypeName() != value_type || input.HasConnectedSource() ||
      !input.Get(value))
  {
    set_error(error_message, nodedef + " requires literal " + value_name + " input 'in'");
    return false;
  }
  const pxr::UsdShadeInput note = shader.GetInput(pxr::TfToken("note"));
  string note_value;
  if (!note || note.GetTypeName() != pxr::SdfValueTypeNames->String || note.HasConnectedSource() ||
      !note.Get(&note_value))
  {
    set_error(error_message, nodedef + " requires literal organization string input 'note'");
    return false;
  }
  return true;
}

/* Batch 13: a document-relative asset path is resolved by USD against the
 * directory of the layer that authored it (SdfAssetPath::GetResolvedPath on a
 * file-backed layer), with the same escape refusal as the add-on's
 * asset_resolution.resolve_external_asset: no URI scheme, no "", "." or ".."
 * component, no backslash/control character and no percent-encoded separator
 * or dot. A refused or unresolvable relative path is returned verbatim, so
 * every caller's existing path_is_relative() check still refuses it
 * (fail-closed). Absolute paths (the add-on's managed transport) are
 * unchanged. An anonymous layer (the native authority pipeline imports USDA
 * text) has no directory and therefore still refuses relative paths. */
bool document_relative_asset_is_safe(const string &authored)
{
  if (authored.empty() || authored.front() == '/' || authored.find('\\') != string::npos) {
    return false;
  }
  for (const char c : authored) {
    if (static_cast<unsigned char>(c) < 0x20 || c == 0x7f) {
      return false;
    }
  }
  /* URI scheme: ^[A-Za-z][A-Za-z0-9+.-]*: */
  if (std::isalpha(static_cast<unsigned char>(authored.front()))) {
    for (const char c : authored) {
      if (c == ':') {
        return false;
      }
      if (!std::isalnum(static_cast<unsigned char>(c)) && c != '+' && c != '.' && c != '-') {
        break;
      }
    }
  }
  string lowered = authored;
  for (char &c : lowered) {
    c = char(std::tolower(static_cast<unsigned char>(c)));
  }
  for (const char *encoded : {"%2e", "%2f", "%5c", "%25"}) {
    if (lowered.find(encoded) != string::npos) {
      return false;
    }
  }
  size_t begin = 0;
  while (true) {
    const size_t end = authored.find('/', begin);
    const string part = authored.substr(begin, end == string::npos ? string::npos : end - begin);
    if (part.empty() || part == "." || part == "..") {
      return false;
    }
    if (end == string::npos) {
      return true;
    }
    begin = end + 1;
  }
}

string asset_file_path(const pxr::SdfAssetPath &asset_path)
{
  const string &authored = asset_path.GetAssetPath();
  if (!authored.empty() && path_is_relative(authored) &&
      !document_relative_asset_is_safe(authored))
  {
    return authored;
  }
  const string &resolved = asset_path.GetResolvedPath();
  return resolved.empty() ? authored : resolved;
}

bool read_identity_dot_filename_input(const pxr::UsdShadeShader &shader,
                                      const string &nodedef,
                                      string *file_path,
                                      string *error_message,
                                      const bool allow_empty = false)
{
  if (!shader_has_exact_signature(shader, {"in", "note"}, {"out"}, error_message)) {
    return false;
  }
  const pxr::UsdShadeOutput output = shader.GetOutput(pxr::TfToken("out"));
  if (!output || output.GetTypeName() != pxr::SdfValueTypeNames->Asset) {
    set_error(error_message, nodedef + " requires Asset output 'out'");
    return false;
  }
  const pxr::UsdShadeInput input = shader.GetInput(pxr::TfToken("in"));
  pxr::SdfAssetPath asset_path;
  if (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Asset ||
      input.HasConnectedSource() || !input.Get(&asset_path))
  {
    set_error(error_message, nodedef + " requires literal filename input 'in'");
    return false;
  }
  const pxr::UsdShadeInput note = shader.GetInput(pxr::TfToken("note"));
  string note_value;
  if (!note || note.GetTypeName() != pxr::SdfValueTypeNames->String || note.HasConnectedSource() ||
      !note.Get(&note_value))
  {
    set_error(error_message, nodedef + " requires literal organization string input 'note'");
    return false;
  }
  *file_path = asset_file_path(asset_path);
  if (file_path->empty() && !allow_empty) {
    set_error(error_message, nodedef + " requires a non-empty literal filename input 'in'");
    return false;
  }
  return true;
}

bool read_constant_string_input(const pxr::UsdShadeShader &shader,
                                const string &nodedef,
                                string *value,
                                string *error_message)
{
  if (!shader_has_exact_signature(shader, {"value"}, {"out"}, error_message)) {
    return false;
  }
  const pxr::UsdShadeOutput output = shader.GetOutput(pxr::TfToken("out"));
  if (!output || output.GetTypeName() != pxr::SdfValueTypeNames->String) {
    set_error(error_message, nodedef + " requires String output 'out'");
    return false;
  }
  const pxr::UsdShadeInput input = shader.GetInput(pxr::TfToken("value"));
  if (!input || input.GetTypeName() != pxr::SdfValueTypeNames->String ||
      input.HasConnectedSource() || !input.Get(value))
  {
    set_error(error_message, nodedef + " requires literal string input 'value'");
    return false;
  }
  return true;
}

bool read_constant_filename_input(const pxr::UsdShadeShader &shader,
                                  const string &nodedef,
                                  string *file_path,
                                  string *error_message,
                                  const bool allow_empty = false)
{
  if (!shader_has_exact_signature(shader, {"value"}, {"out"}, error_message)) {
    return false;
  }
  const pxr::UsdShadeOutput output = shader.GetOutput(pxr::TfToken("out"));
  if (!output || output.GetTypeName() != pxr::SdfValueTypeNames->Asset) {
    set_error(error_message, nodedef + " requires Asset output 'out'");
    return false;
  }
  const pxr::UsdShadeInput input = shader.GetInput(pxr::TfToken("value"));
  pxr::SdfAssetPath asset_path;
  if (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Asset ||
      input.HasConnectedSource() || !input.Get(&asset_path))
  {
    set_error(error_message, nodedef + " requires literal filename input 'value'");
    return false;
  }
  *file_path = asset_file_path(asset_path);
  if (file_path->empty() && !allow_empty) {
    set_error(error_message, nodedef + " requires a non-empty literal filename input 'value'");
    return false;
  }
  return true;
}

bool read_uniform_filename_text(const pxr::UsdShadeInput &input,
                                const pxr::SdfValueTypeName &type,
                                const bool allow_empty,
                                string *value,
                                std::unordered_set<string> *active,
                                const int depth,
                                string *error_message,
                                bool require_static = false);

bool read_string_value_input(const pxr::UsdShadeInput &input,
                             const string &consumer_nodedef,
                             const char *input_name,
                             const bool require_non_empty,
                             string *value,
                             string *error_message)
{
  std::unordered_set<string> active;
  if (!read_uniform_filename_text(input,
                                  pxr::SdfValueTypeNames->String,
                                  !require_non_empty,
                                  value,
                                  &active,
                                  0,
                                  error_message))
  {
    return false;
  }
  if (require_non_empty && value->empty()) {
    set_error(error_message,
              consumer_nodedef + " requires non-empty string input '" + input_name + "'");
    return false;
  }
  return true;
}

/* Uniform integer selector (tangent/bitangent 'index'): an authored literal, or
 * a connection to an ND_constant_integer with a static literal 'value' or to a
 * typed interface literal. An unauthored, unconnected input keeps *value (the
 * NodeDef default). Anything varying fails closed. */
bool read_uniform_integer_selector(const pxr::UsdShadeInput &input,
                                   const string &consumer_nodedef,
                                   const char *input_name,
                                   int *value,
                                   string *error_message)
{
  const auto fail = [&]() {
    set_error(error_message,
              consumer_nodedef + " '" + input_name +
                  "' must be a literal or ND_constant_integer non-negative integer");
    return false;
  };
  if (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Int ||
      input.GetAttr().GetNumTimeSamples() != 0)
  {
    return fail();
  }
  if (!input.HasConnectedSource()) {
    if (composed_connection_count(input.GetAttr()) != 0) {
      return fail();
    }
    if (!input.GetAttr().HasAuthoredValueOpinion()) {
      return *value >= 0 || fail();
    }
    return (input.Get(value) && *value >= 0) || fail();
  }
  if (composed_connection_count(input.GetAttr()) != 1) {
    return fail();
  }
  pxr::UsdShadeShader source;
  pxr::UsdAttribute interface_literal;
  if (!connected_shader(input, nullptr, &source, error_message, "out", &interface_literal)) {
    return false;
  }
  if (interface_literal) {
    return (interface_literal.GetTypeName() == pxr::SdfValueTypeNames->Int &&
            composed_connection_count(interface_literal) == 0 &&
            interface_literal.GetNumTimeSamples() == 0 && interface_literal.Get(value) &&
            *value >= 0) ||
           fail();
  }
  pxr::TfToken id;
  if (!source.GetShaderId(&id) || id.GetString() != "ND_constant_integer") {
    return fail();
  }
  const pxr::UsdShadeInput literal = source.GetInput(pxr::TfToken("value"));
  if (!literal || literal.GetTypeName() != pxr::SdfValueTypeNames->Int ||
      literal.HasConnectedSource() || composed_connection_count(literal.GetAttr()) != 0 ||
      literal.GetAttr().GetNumTimeSamples() != 0)
  {
    return fail();
  }
  if (!literal.GetAttr().HasAuthoredValueOpinion()) {
    *value = 0; /* stdlib_defs.mtlx ND_constant_integer value default. */
    return true;
  }
  return (literal.Get(value) && *value >= 0) || fail();
}


/* Resolve only SDK filename/string constant and organization nodes. Uniform value
 * inputs may be linked; empty connection opinions are not unresolved links. */
bool read_uniform_filename_text(const pxr::UsdShadeInput &input,
                                const pxr::SdfValueTypeName &type,
                                const bool allow_empty,
                                string *value,
                                std::unordered_set<string> *active,
                                const int depth,
                                string *error_message,
                                const bool require_static)
{
  if (!input || input.GetTypeName() != type || depth > 32 ||
      (require_static && input.GetAttr().GetNumTimeSamples() != 0) ||
      composed_connection_count(input.GetAttr()) > 1 ||
      (composed_connection_count(input.GetAttr()) != 0 && !input.HasConnectedSource()))
  {
    set_error(error_message,
              "Uniform filename/note input has invalid type, connection, time samples, or depth");
    return false;
  }
  if (!input.HasConnectedSource()) {
    bool got = false;
    if (type == pxr::SdfValueTypeNames->Asset) {
      pxr::SdfAssetPath path;
      got = input.Get(&path);
      if (got) {
        *value = asset_file_path(path);
      }
    }
    else {
      got = input.Get(value);
    }
    if (!got && allow_empty && !input.GetAttr().HasAuthoredValueOpinion()) {
      value->clear();
      got = true;
    }
    if (!got || (!allow_empty && value->empty())) {
      set_error(error_message, "Uniform filename/note input has no admissible literal value");
      return false;
    }
    return true;
  }
  pxr::UsdShadeShader source;
  pxr::UsdAttribute interface_literal;
  if (!connected_shader(input, nullptr, &source, error_message, "out", &interface_literal))
    return false;
  if (interface_literal) {
    if (interface_literal.GetTypeName() != type ||
        (require_static && interface_literal.GetNumTimeSamples() != 0) ||
        composed_connection_count(interface_literal) != 0)
    {
      set_error(error_message, "Uniform filename/note interface is not a typed literal");
      return false;
    }
    if (type == pxr::SdfValueTypeNames->Asset) {
      pxr::SdfAssetPath path;
      if (!interface_literal.Get(&path))
        return false;
      *value = asset_file_path(path);
    }
    else if (!interface_literal.Get(value))
      return false;
    return true;
  }
  const string key = source.GetPath().GetString();
  if (!active->insert(key).second) {
    set_error(error_message, "Uniform filename/note cycle");
    return false;
  }
  auto done = [&](const bool result) {
    active->erase(key);
    return result;
  };
  pxr::TfToken id;
  source.GetShaderId(&id);
  const string nid = id.GetString();
  const bool filename = type == pxr::SdfValueTypeNames->Asset;
  const bool constant = nid == (filename ? constant_filename_id : constant_string_id);
  const bool dot = nid == (filename ? dot_filename_id : dot_string_id);
  if ((!constant && !dot) ||
      !shader_has_exact_signature(source,
                                  dot ? std::initializer_list<const char *>{"in", "note"} :
                                        std::initializer_list<const char *>{"value"},
                                  {"out"},
                                  error_message) ||
      source.GetOutput(pxr::TfToken("out")).GetTypeName() != type)
  {
    set_error(error_message,
              "Uniform filename/note producer must have exact constant/dot signature");
    return done(false);
  }
  if (require_static &&
      (source.GetIdAttr().GetNumTimeSamples() != 0 ||
       source.GetOutput(pxr::TfToken("out")).GetAttr().GetNumTimeSamples() != 0 ||
       composed_connection_count(source.GetOutput(pxr::TfToken("out")).GetAttr()) != 0))
  {
    set_error(error_message, "Uniform note producer requires static ID and output");
    return done(false);
  }
  if (dot) {
    string note;
    if (!read_uniform_filename_text(source.GetInput(pxr::TfToken("note")),
                                    pxr::SdfValueTypeNames->String,
                                    true,
                                    &note,
                                    active,
                                    depth + 1,
                                    error_message,
                                    require_static))
      return done(false);
  }
  return done(read_uniform_filename_text(source.GetInput(pxr::TfToken(dot ? "in" : "value")),
                                         type,
                                         allow_empty,
                                         value,
                                         active,
                                         depth + 1,
                                         error_message,
                                         require_static));
}

/* Batch 29: ported verbatim from candidate next-uniform-string-native-v1 (host 65dd8b6c). */
/* Descriptor-only Float-consumer admission. Public String connection remains intact.
 * Python's canonical/private verifier proves exact descriptor derivation; this
 * boundary independently validates typed ownership and static selector closure. */
/* The geometric/primvar family reads in read_geometric.cpp; this resolver
 * stays here because it rides on the file-internal string/filename
 * constant-resolution services (read_uniform_filename_text, the extended
 * connected_shader), reached from the family file through
 * core_read_projected_uniform_float_name(). */
bool read_projected_uniform_float_name(const pxr::UsdShadeShader &consumer,
                                       string *value,
                                       bool *handled,
                                       string *error_message)
{
  const char *keys[] = {"mx_private_uniform_geomprop",
                        "mx_public_uniform_source",
                        "mx_public_graph_sha256",
                        "mx_projection_descriptor_sha256",
                        "mx_public_uniform_consumer"};
  *handled = false;
  for (const char *key : keys) {
    *handled |= bool(consumer.GetInput(pxr::TfToken(key)));
  }
  if (!*handled)
    return true;
  auto fail = [&]() {
    set_error(error_message, "Invalid private uniform String Float-consumer descriptor");
    return false;
  };
  string fields[5];
  for (int i = 0; i < 5; ++i) {
    const auto field = consumer.GetInput(pxr::TfToken(keys[i]));
    if (!field || field.GetTypeName() != pxr::SdfValueTypeNames->String ||
        field.GetAttr().GetNumTimeSamples() != 0 ||
        composed_connection_count(field.GetAttr()) != 0 || !field.Get(&fields[i]) ||
        fields[i].empty())
      return fail();
  }
  auto hex = [](const string &text, const size_t length) {
    if (text.size() != length)
      return false;
    for (const char c : text)
      if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')))
        return false;
    return true;
  };
  if (fields[0].rfind("__mx_usf_", 0) != 0 || !hex(fields[0].substr(9), 40) ||
      !hex(fields[2], 64) || !hex(fields[3], 64) || fields[4] != consumer.GetPath().GetString())
    return fail();
  const auto input = consumer.GetInput(pxr::TfToken("geomprop"));
  const auto out = consumer.GetOutput(pxr::TfToken("out"));
  if (!input || input.GetTypeName() != pxr::SdfValueTypeNames->String ||
      input.GetAttr().GetNumTimeSamples() != 0 ||
      composed_connection_count(input.GetAttr()) != 1 || !out ||
      out.GetTypeName() != pxr::SdfValueTypeNames->Float ||
      out.GetAttr().GetNumTimeSamples() != 0 || composed_connection_count(out.GetAttr()) != 0 ||
      consumer.GetIdAttr().GetNumTimeSamples() != 0 ||
      composed_connection_count(consumer.GetIdAttr()) != 0)
    return fail();
  const bool consumer_default = bool(consumer.GetInput(pxr::TfToken("default")));
  if (!shader_has_exact_signature(
          consumer,
          consumer_default ?
              std::initializer_list<const char *>{
                  "geomprop", "default", keys[0], keys[1], keys[2], keys[3], keys[4]} :
              std::initializer_list<const char *>{
                  "geomprop", keys[0], keys[1], keys[2], keys[3], keys[4]},
          {"out"},
          error_message))
    return false;
  pxr::UsdShadeShader producer;
  if (!connected_shader(input, nullptr, &producer, error_message, "out"))
    return false;
  pxr::TfToken id;
  if (!producer.GetShaderId(&id))
    return fail();
  const string nid = id.GetString();
  const bool geomprop = nid == "ND_geompropvalueuniform_string";
  if (!geomprop && nid != "ND_UsdPrimvarReader_string")
    return fail();
  const auto producer_out = producer.GetOutput(pxr::TfToken("out"));
  if (!producer_out || producer_out.GetTypeName() != pxr::SdfValueTypeNames->String ||
      producer_out.GetAttr().GetNumTimeSamples() != 0 ||
      composed_connection_count(producer_out.GetAttr()) != 0 ||
      producer.GetIdAttr().GetNumTimeSamples() != 0 ||
      composed_connection_count(producer.GetIdAttr()) != 0 ||
      fields[1] != producer_out.GetAttr().GetPath().GetString())
    return fail();
  /* Initial exact source contract uses a direct producer output. Do not silently
   * admit animated container/interface routes without their own validation. */
  pxr::SdfPathVector direct_connections;
  input.GetAttr().GetConnections(&direct_connections);
  if (direct_connections.size() != 1 ||
      direct_connections.front() != producer_out.GetAttr().GetPath())
    return fail();
  const char *query_name = geomprop ? "geomprop" : "varname";
  const char *default_name = geomprop ? "default" : "fallback";
  const auto query = producer.GetInput(pxr::TfToken(query_name));
  const auto fallback = producer.GetInput(pxr::TfToken(default_name));
  if (!shader_has_exact_signature(
          producer,
          query ? (fallback ? std::initializer_list<const char *>{query_name, default_name} :
                              std::initializer_list<const char *>{query_name}) :
                  (fallback ? std::initializer_list<const char *>{default_name} :
                              std::initializer_list<const char *>{}),
          {"out"},
          error_message))
    return false;
  std::unordered_set<string> active{producer.GetPath().GetString()};
  string query_text, fallback_text;
  if ((query && !read_uniform_filename_text(query,
                                            pxr::SdfValueTypeNames->String,
                                            true,
                                            &query_text,
                                            &active,
                                            0,
                                            error_message,
                                            true)) ||
      (fallback && !read_uniform_filename_text(fallback,
                                               pxr::SdfValueTypeNames->String,
                                               true,
                                               &fallback_text,
                                               &active,
                                               0,
                                               error_message,
                                               true)))
    return false;
  *value = fields[0];
  return true;
}

bool read_filename_value_input(const pxr::UsdShadeInput &input,
                               const string &consumer_nodedef,
                               const char *input_name,
                               string *file_path,
                               string *error_message,
                               const bool allow_empty = false)
{
  std::unordered_set<string> active;
  return read_uniform_filename_text(input,
                                    pxr::SdfValueTypeNames->Asset,
                                    allow_empty || !input.HasConnectedSource(),
                                    file_path,
                                    &active,
                                    0,
                                    error_message);
}

bool connected_shader_eliding_value_dot(const pxr::UsdShadeInput &input,
                                        pxr::UsdShadeShader *shader,
                                        string *error_message)
{
  const char *dot_id = value_dot_id_for_type(input.GetTypeName());
  if (!dot_id) {
    return connected_shader(input, nullptr, shader, error_message);
  }
  return connected_shader_eliding_identity_dot(input, dot_id, shader, error_message);
}

bool resolve_terminal_source_eliding_identity_dot(const pxr::UsdShadeConnectableAPI &source,
                                                  const pxr::TfToken &source_name,
                                                  const pxr::UsdShadeAttributeType source_type,
                                                  const char *dot_id,
                                                  const pxr::SdfValueTypeName &expected_type,
                                                  pxr::UsdShadeShader *shader,
                                                  string *error_message,
                                                  bool *null_displacement_default = nullptr)
{
  std::unordered_set<string> active_endpoints;
  if (!resolve_connected_shader(source,
                                source_name,
                                source_type,
                                nullptr,
                                expected_type,
                                shader,
                                &active_endpoints,
                                0,
                                error_message))
  {
    return false;
  }
  pxr::TfToken first_id;
  if (shader->GetShaderId(&first_id) && first_id.GetString() == dot_id) {
    return resolve_identity_dot_shader(
        *shader, dot_id, expected_type, shader, error_message, 0, null_displacement_default);
  }
  return true;
}

/**
 * Task 3 NodeDefProvider (bounded): true if `shader` explicitly declares,
 * via the single-hop custom attribute `info:mtlx:inherit`, that it inherits
 * from `base_id`. This lets a versioned/customized NodeDef (a different
 * `info:id`) still be admitted for a terminal category that requires
 * `base_id`, without a live MaterialX/Sdr registry lookup. Only one level
 * of inheritance is followed; this is a documented boundary, not a full
 * registry-driven inheritance chain.
 */
bool nodedef_inherits_from(const pxr::UsdShadeShader &shader, const char *base_id)
{
  const pxr::UsdAttribute inherit_attr = shader.GetPrim().GetAttribute(
      pxr::TfToken(nodedef_inherit_attr));
  if (!inherit_attr) {
    return false;
  }
  string inherits;
  if (!inherit_attr.Get(&inherits)) {
    return false;
  }
  return inherits == string(base_id);
}

/**
 * Generic, allowlist-free downward traversal used only by the Phase 1
 * manifest-bound resolver (Task 2) to authenticate that a node is actually
 * part of the graph feeding an authored material terminal.
 *
 * Unlike `resolve_connected_shader`, this does not require a specific
 * NodeDef, output name, or declared type at any hop: it records every
 * UsdShadeShader prim path reachable by following every connected source of
 * every input, starting from one terminal connection. It fails closed only
 * on cyclic connections or nesting beyond the shared depth limit; anything
 * else it cannot resolve is simply not reachable rather than an error, since
 * the manifest authenticates the specific selected node/output separately.
 */
bool collect_reachable_shader_paths(const pxr::UsdShadeConnectableAPI &source,
                                    const pxr::TfToken &source_name,
                                    const pxr::UsdShadeAttributeType source_type,
                                    std::unordered_set<string> *visited_endpoints,
                                    std::unordered_set<string> *reachable_shader_paths,
                                    const int depth,
                                    string *error_message)
{
  if (depth > 64) {
    set_error(error_message, "USDShade NodeGraph nesting exceeds maximum depth");
    return false;
  }
  const pxr::UsdPrim source_prim = source.GetPrim();
  if (!source_prim) {
    return true;
  }
  const char *endpoint_kind = source_type == pxr::UsdShadeAttributeType::Input ? "input" :
                                                                                 "output";
  const string endpoint = source_prim.GetPath().GetString() + "." + endpoint_kind + ":" +
                          source_name.GetString();
  if (!visited_endpoints->insert(endpoint).second) {
    /* Already explored (shared DAG node or a cycle guarded elsewhere by the
     * typed readers themselves); do not re-descend or fail here. */
    return true;
  }

  if (source_type == pxr::UsdShadeAttributeType::Input) {
    const pxr::UsdShadeNodeGraph source_graph(source_prim);
    if (!source_graph) {
      return true;
    }
    const pxr::UsdShadeInput input = source_graph.GetInput(source_name);
    if (!input) {
      return true;
    }
    for (const auto &connected : input.GetConnectedSources()) {
      if (!collect_reachable_shader_paths(connected.source,
                                          connected.sourceName,
                                          connected.sourceType,
                                          visited_endpoints,
                                          reachable_shader_paths,
                                          depth + 1,
                                          error_message))
      {
        return false;
      }
    }
    return true;
  }

  const pxr::UsdShadeNodeGraph source_graph(source_prim);
  if (source_graph) {
    const pxr::UsdShadeOutput output = source_graph.GetOutput(source_name);
    if (!output) {
      return true;
    }
    for (const auto &connected : output.GetConnectedSources()) {
      if (!collect_reachable_shader_paths(connected.source,
                                          connected.sourceName,
                                          connected.sourceType,
                                          visited_endpoints,
                                          reachable_shader_paths,
                                          depth + 1,
                                          error_message))
      {
        return false;
      }
    }
    return true;
  }

  const pxr::UsdShadeShader source_shader(source_prim);
  if (!source_shader) {
    return true;
  }
  reachable_shader_paths->insert(source_prim.GetPath().GetString());
  for (const pxr::UsdShadeInput &input : source_shader.GetInputs()) {
    if (!input.HasConnectedSource()) {
      continue;
    }
    for (const auto &connected : input.GetConnectedSources()) {
      if (!collect_reachable_shader_paths(connected.source,
                                          connected.sourceName,
                                          connected.sourceType,
                                          visited_endpoints,
                                          reachable_shader_paths,
                                          depth + 1,
                                          error_message))
      {
        return false;
      }
    }
  }
  return true;
}

bool is_randomfloat(const string &nodedef)
{
  return nodedef == randomfloat_float_id || nodedef == randomfloat_integer_id;
}

/* The conditionals/switch family reads in read_conditionals.cpp (which
 * carries its own copies of the predicates below that it needs). These
 * originals STAY: the matrix33/matrix44 typed chains have no registry hook,
 * so their family branches remain in this file, and the staying shared
 * services (read_*_predicate_operands, read_conditional_value_operand,
 * read_linked/literal_switch_output, read_matrix33/44_conditional_operand)
 * and the surface-interop rewrites still dispatch through them. */
bool is_matrix33_conditional(const string &nodedef)
{
  return nodedef == ifgreater_matrix33_id || nodedef == ifgreatereq_matrix33_id ||
         nodedef == ifequal_matrix33_id;
}

bool is_matrix44_conditional(const string &nodedef)
{
  return nodedef == ifgreater_matrix44_id || nodedef == ifgreatereq_matrix44_id ||
         nodedef == ifequal_matrix44_id;
}

bool is_integer_predicate_conditional(const string &nodedef)
{
  return nodedef == ifgreater_float_i_id || nodedef == ifgreatereq_float_i_id ||
         nodedef == ifequal_float_i_id || nodedef == ifgreater_integer_i_id ||
         nodedef == ifgreatereq_integer_i_id || nodedef == ifequal_integer_i_id ||
         nodedef == ifgreater_color3_i_id || nodedef == ifgreatereq_color3_i_id ||
         nodedef == ifequal_color3_i_id || nodedef == ifgreater_color4_i_id ||
         nodedef == ifgreatereq_color4_i_id || nodedef == ifequal_color4_i_id ||
         nodedef == ifgreater_vector2_i_id || nodedef == ifgreatereq_vector2_i_id ||
         nodedef == ifequal_vector2_i_id || nodedef == ifgreater_vector3_i_id ||
         nodedef == ifgreatereq_vector3_i_id || nodedef == ifequal_vector3_i_id ||
         nodedef == ifgreater_vector4_i_id || nodedef == ifgreatereq_vector4_i_id ||
         nodedef == ifequal_vector4_i_id || nodedef == ifgreater_matrix33_i_id ||
         nodedef == ifgreatereq_matrix33_i_id || nodedef == ifequal_matrix33_i_id ||
         nodedef == ifgreater_matrix44_i_id || nodedef == ifgreatereq_matrix44_i_id ||
         nodedef == ifequal_matrix44_i_id || nodedef == ifgreater_boolean_i_id ||
         nodedef == ifgreatereq_boolean_i_id || nodedef == ifequal_boolean_i_id;
}

bool is_boolean_predicate_conditional(const string &nodedef)
{
  return nodedef == ifequal_float_b_id || nodedef == ifequal_integer_b_id ||
         nodedef == ifequal_color3_b_id || nodedef == ifequal_color4_b_id ||
         nodedef == ifequal_vector2_b_id || nodedef == ifequal_vector3_b_id ||
         nodedef == ifequal_vector4_b_id || nodedef == ifequal_matrix33_b_id ||
         nodedef == ifequal_matrix44_b_id || nodedef == ifequal_boolean_b_id;
}

bool is_switch(const string &nodedef)
{
  return nodedef == switch_float_id || nodedef == switch_color3_id ||
         nodedef == switch_color4_id || nodedef == switch_vector2_id ||
         nodedef == switch_vector3_id || nodedef == switch_vector4_id ||
         nodedef == switch_matrix33_id || nodedef == switch_matrix44_id ||
         nodedef == switch_float_i_id || nodedef == switch_color3_i_id ||
         nodedef == switch_color4_i_id || nodedef == switch_vector2_i_id ||
         nodedef == switch_vector3_i_id || nodedef == switch_vector4_i_id ||
         nodedef == switch_matrix33_i_id || nodedef == switch_matrix44_i_id;
}

bool switch_uses_integer_selector(const string &nodedef)
{
  return nodedef == switch_float_i_id || nodedef == switch_color3_i_id ||
         nodedef == switch_color4_i_id || nodedef == switch_vector2_i_id ||
         nodedef == switch_vector3_i_id || nodedef == switch_vector4_i_id ||
         nodedef == switch_matrix33_i_id || nodedef == switch_matrix44_i_id;
}

Type switch_output_type(const string &nodedef)
{
  if (nodedef == switch_color3_id || nodedef == switch_color3_i_id) {
    return Type::Color3;
  }
  if (nodedef == switch_color4_id || nodedef == switch_color4_i_id) {
    return Type::Color4;
  }
  if (nodedef == switch_vector2_id || nodedef == switch_vector2_i_id) {
    return Type::Vector2;
  }
  if (nodedef == switch_vector3_id || nodedef == switch_vector3_i_id) {
    return Type::Vector3;
  }
  if (nodedef == switch_vector4_id || nodedef == switch_vector4_i_id) {
    return Type::Vector4;
  }
  if (nodedef == switch_matrix33_id || nodedef == switch_matrix33_i_id) {
    return Type::Matrix33;
  }
  if (nodedef == switch_matrix44_id || nodedef == switch_matrix44_i_id) {
    return Type::Matrix44;
  }
  return Type::Float;
}

int selected_switch_input_index_from_float(const float which)
{
  for (int input = 1; input <= 10; input++) {
    if (float(input) > which) {
      return input;
    }
  }
  return 0;
}

int selected_switch_input_index_from_integer(const int which)
{
  for (int input = 1; input <= 10; input++) {
    if (input > which) {
      return input;
    }
  }
  return 0;
}

string switch_input_name(const int index)
{
  return string("in") + std::to_string(index);
}

Type integer_predicate_conditional_output_type(const string &nodedef)
{
  if (nodedef == ifgreater_integer_i_id || nodedef == ifgreatereq_integer_i_id ||
      nodedef == ifequal_integer_i_id)
  {
    return Type::Integer;
  }
  if (nodedef == ifgreater_boolean_i_id || nodedef == ifgreatereq_boolean_i_id ||
      nodedef == ifequal_boolean_i_id)
  {
    return Type::Boolean;
  }
  if (nodedef == ifgreater_color3_i_id || nodedef == ifgreatereq_color3_i_id ||
      nodedef == ifequal_color3_i_id)
  {
    return Type::Color3;
  }
  if (nodedef == ifgreater_color4_i_id || nodedef == ifgreatereq_color4_i_id ||
      nodedef == ifequal_color4_i_id)
  {
    return Type::Color4;
  }
  if (nodedef == ifgreater_vector2_i_id || nodedef == ifgreatereq_vector2_i_id ||
      nodedef == ifequal_vector2_i_id)
  {
    return Type::Vector2;
  }
  if (nodedef == ifgreater_vector3_i_id || nodedef == ifgreatereq_vector3_i_id ||
      nodedef == ifequal_vector3_i_id)
  {
    return Type::Vector3;
  }
  if (nodedef == ifgreater_vector4_i_id || nodedef == ifgreatereq_vector4_i_id ||
      nodedef == ifequal_vector4_i_id)
  {
    return Type::Vector4;
  }
  if (nodedef == ifgreater_matrix33_i_id || nodedef == ifgreatereq_matrix33_i_id ||
      nodedef == ifequal_matrix33_i_id)
  {
    return Type::Matrix33;
  }
  if (nodedef == ifgreater_matrix44_i_id || nodedef == ifgreatereq_matrix44_i_id ||
      nodedef == ifequal_matrix44_i_id)
  {
    return Type::Matrix44;
  }
  return Type::Float;
}

Type boolean_predicate_conditional_output_type(const string &nodedef)
{
  if (nodedef == ifequal_integer_b_id) {
    return Type::Integer;
  }
  if (nodedef == ifequal_boolean_b_id) {
    return Type::Boolean;
  }
  if (nodedef == ifequal_color3_b_id) {
    return Type::Color3;
  }
  if (nodedef == ifequal_color4_b_id) {
    return Type::Color4;
  }
  if (nodedef == ifequal_vector2_b_id) {
    return Type::Vector2;
  }
  if (nodedef == ifequal_vector3_b_id) {
    return Type::Vector3;
  }
  if (nodedef == ifequal_vector4_b_id) {
    return Type::Vector4;
  }
  if (nodedef == ifequal_matrix33_b_id) {
    return Type::Matrix33;
  }
  if (nodedef == ifequal_matrix44_b_id) {
    return Type::Matrix44;
  }
  return Type::Float;
}

bool is_logical_boolean(const string &nodedef)
{
  return nodedef == logical_and_id || nodedef == logical_or_id || nodedef == logical_xor_id ||
         nodedef == logical_not_id;
}

bool logical_boolean_is_unary(const string &nodedef)
{
  return nodedef == logical_not_id;
}

bool is_inside_outside_float(const string &nodedef)
{
  return nodedef == inside_float_id || nodedef == outside_float_id;
}

bool is_inside_outside_color3(const string &nodedef)
{
  return nodedef == inside_color3_id || nodedef == outside_color3_id;
}

bool is_color_blend(const string &nodedef)
{
  return nodedef == plus_color3_id || nodedef == minus_color3_id ||
         nodedef == difference_color3_id || nodedef == burn_color3_id ||
         nodedef == dodge_color3_id || nodedef == screen_color3_id || nodedef == overlay_color3_id;
}

bool is_color_unary_math(const string &nodedef)
{
  return nodedef == absval_color3_id || nodedef == floor_color3_id || nodedef == ceil_color3_id ||
         nodedef == fract_color3_id || nodedef == round_color3_id || nodedef == sign_color3_id;
}

bool is_color_scalar_math(const string &nodedef)
{
  return nodedef == add_color3_fa_id || nodedef == subtract_color3_fa_id ||
         nodedef == multiply_color3_fa_id || nodedef == divide_color3_fa_id ||
         nodedef == min_color3_fa_id || nodedef == max_color3_fa_id;
}

bool is_color_scalar_component_math(const string &nodedef)
{
  return nodedef == modulo_color3fa_id || nodedef == power_color3fa_id ||
         nodedef == safepower_color3fa_id;
}

bool is_procedural2d_scalar_shape(const string &nodedef)
{
  return nodedef == circle_float_id || nodedef == cloverleaf_float_id ||
         nodedef == hexagon_float_id || nodedef == line_float_id;
}

bool is_scalar_split(const string &nodedef)
{
  return nodedef == splitlr_float_id || nodedef == splittb_float_id;
}

bool is_color3_split(const string &nodedef)
{
  return nodedef == splitlr_color3_id || nodedef == splittb_color3_id;
}

bool is_color4_split(const string &nodedef)
{
  return nodedef == splitlr_color4_id || nodedef == splittb_color4_id;
}

bool is_vector2_split(const string &nodedef)
{
  return nodedef == splitlr_vector2_id || nodedef == splittb_vector2_id;
}

bool is_vector3_split(const string &nodedef)
{
  return nodedef == splitlr_vector3_id || nodedef == splittb_vector3_id;
}

bool is_vector4_split(const string &nodedef)
{
  return nodedef == splitlr_vector4_id || nodedef == splittb_vector4_id;
}

bool color4_is_finite(const pxr::GfVec4f &value)
{
  return std::isfinite(value[0]) && std::isfinite(value[1]) && std::isfinite(value[2]) &&
         std::isfinite(value[3]);
}


/**
 * ND_texcoord_vector2/_vector3 (stdlib_defs.mtlx) have no 'geomprop' input --
 * only a uniform integer "index" (default 0), the same shape as
 * ND_geomcolor_*. Cycles' UVMapNode lowering (reused via
 * ND_geompropvalue_vector2 for the vector2 case, see graph.cpp) needs a
 * named UV primvar. Cycles' empty UVMap attribute reads ATTR_STD_UV, which is
 * the renderer-side default UV set used for MaterialX's UV0. Additional sets
 * follow Blender's USD numbered suffix convention ("st1", "st2", ...).
 */
string texcoord_attribute_name(const int index)
{
  return index == 0 ? string() : string("st") + std::to_string(index);
}





string unique_node_name(const Graph &graph, const string &base_name, const string &shader_path)
{
  const auto is_used = [&](const string &candidate) {
    for (const Node &node : graph.nodes) {
      if (node.name == candidate) {
        return true;
      }
    }
    return false;
  };

  if (!is_used(base_name)) {
    return base_name;
  }
  if (!is_used(shader_path)) {
    return shader_path;
  }
  for (size_t suffix = 2;; suffix++) {
    const string candidate = shader_path + "#" + std::to_string(suffix);
    if (!is_used(candidate)) {
      return candidate;
    }
  }
}

bool read_float_output(const pxr::UsdShadeInput &input,
                       Graph *graph,
                       Link *result,
                       std::unordered_set<string> *active_shaders,
                       std::unordered_map<string, string> *emitted_shaders,
                       std::unordered_map<string, string> *emitted_color4_shaders,
                       int depth,
                       string *error_message,
                       const pxr::UsdShadeOutput *selected = nullptr);

bool read_float_output(const pxr::UsdShadeInput &input,
                       Graph *graph,
                       Link *result,
                       std::unordered_set<string> *active_shaders,
                       std::unordered_map<string, string> *emitted_shaders,
                       int depth,
                       string *error_message);

bool read_vector3_output(const pxr::UsdShadeInput &input,
                         Graph *graph,
                         Link *result,
                         std::unordered_set<string> *active_shaders,
                         int depth,
                         string *error_message,
                         const pxr::UsdShadeOutput *selected = nullptr);

bool read_normalmap_output(const pxr::UsdShadeInput &input,
                           Graph *graph,
                           Link *result,
                           std::unordered_map<string, string> *emitted_shaders,
                           string *error_message,
                           const pxr::UsdShadeShader *selected_shader = nullptr);

bool read_default_basis_bump_output(const pxr::UsdShadeInput &input,
                                    Graph *graph,
                                    Link *result,
                                    std::unordered_map<string, string> *emitted_shaders,
                                    string *error_message,
                                    const pxr::UsdShadeShader *selected_shader = nullptr);

/**
 * Read a vector3 / vector2 / color3 input that may be authored EITHER as a
 * literal OR as a connection.
 *
 * Both spellings are legal MaterialX and neither is more canonical, but many
 * branches historically called `read_*_output()` unconditionally -- which
 * requires a connected source -- and so rejected perfectly valid graphs with
 * "MaterialX input has no connected source". These mirror `read_float_operand`:
 * a connection is resolved through the matching `read_*_output`, a literal is
 * stored in the Node's own literal map, and non-finite literals are refused.
 * `graph.cpp` validates "exactly one of literal or link" for these types.
 */
bool read_vector3_operand(const pxr::UsdShadeShader &shader,
                          const string &nodedef,
                          const char *input_name,
                          Graph *graph,
                          Node *node,
                          std::unordered_set<string> *active_shaders,
                          int depth,
                          string *error_message);

bool read_vector2_operand(const pxr::UsdShadeShader &shader,
                          const string &nodedef,
                          const char *input_name,
                          Graph *graph,
                          Node *node,
                          std::unordered_set<string> *active_shaders,
                          int depth,
                          string *error_message);

bool read_color3_operand(const pxr::UsdShadeShader &shader,
                         const string &nodedef,
                         const char *input_name,
                         Graph *graph,
                         Node *node,
                         std::unordered_set<string> *active_shaders,
                         std::unordered_map<string, string> *emitted_color4_shaders,
                         int depth,
                         string *error_message);

bool read_color_output(const pxr::UsdShadeInput &input,
                       Graph *graph,
                       Link *result,
                       std::unordered_set<string> *active_shaders,
                       std::unordered_map<string, string> *emitted_color4_shaders,
                       int depth,
                       string *error_message,
                       std::unordered_map<string, string> *emitted_float_shaders = nullptr,
                       const pxr::UsdShadeOutput *selected = nullptr);

bool read_color_output(const pxr::UsdShadeInput &input,
                       Graph *graph,
                       Link *result,
                       std::unordered_set<string> *active_shaders,
                       int depth,
                       string *error_message);

bool read_color4_output(const pxr::UsdShadeInput &input,
                        Graph *graph,
                        Link *result,
                        std::unordered_set<string> *active_shaders,
                        std::unordered_map<string, string> *emitted_shaders,
                        int depth,
                        string *error_message,
                        const pxr::UsdShadeOutput *selected = nullptr);

/** Task 4: four-component observation, Vector4 side. Mirrors
 *  `read_color4_output`'s signature exactly; scoped to literal/attribute
 *  Vector4 producers plus scalar bool/int conversion adapters whose XYZ
 *  broadcast and W=0 semantics come directly from stdlib_ng.mtlx. */
bool read_vector4_output(const pxr::UsdShadeInput &input,
                         Graph *graph,
                         Link *result,
                         std::unordered_set<string> *active_shaders,
                         std::unordered_map<string, string> *emitted_shaders,
                         int depth,
                         string *error_message,
                         const pxr::UsdShadeOutput *selected = nullptr);

/** Task 5: boolean/integer exact-domain observation. Both are scoped to
 *  their literal `ND_constant_*` NodeDef only in this pass -- see the
 *  definitions for the documented boundary. */
bool read_boolean_output(const pxr::UsdShadeInput &input,
                         Graph *graph,
                         Link *result,
                         std::unordered_set<string> *active_shaders,
                         std::unordered_map<string, string> *emitted_shaders,
                         int depth,
                         string *error_message,
                         const pxr::UsdShadeOutput *selected = nullptr);

bool read_integer_output(const pxr::UsdShadeInput &input,
                         Graph *graph,
                         Link *result,
                         std::unordered_set<string> *active_shaders,
                         std::unordered_map<string, string> *emitted_shaders,
                         int depth,
                         string *error_message,
                         const pxr::UsdShadeOutput *selected = nullptr);


/** Task 6: matrix boundary. Both scoped to their literal `ND_constant_*`
 *  NodeDef only; Matrix44 additionally rejects any non-affine literal
 *  (last row not exactly {0, 0, 0, 1}) at this same read step. */
bool read_matrix33_output(const pxr::UsdShadeInput &input,
                          Graph *graph,
                          Link *result,
                          std::unordered_set<string> *active_shaders,
                          std::unordered_map<string, string> *emitted_shaders,
                          int depth,
                          string *error_message,
                          const pxr::UsdShadeOutput *selected = nullptr);

/* Batch 14 (b11x V1): try to read a CONNECTED ND_divide_matrix44 'in2' as a
 * static affine literal through the full16 fold. Returns 1 when the literal
 * was stored in node->matrix44_inputs["in2"], -1 when the fold failed loudly
 * (error set), and 0 to keep the original reader route (unconnected, runtime
 * or projective divisor). */
int fold_static_affine_divisor44(const pxr::UsdShadeShader &shader,
                                 Node *node,
                                 int depth,
                                 string *error_message);

bool read_matrix44_output(const pxr::UsdShadeInput &input,
                          Graph *graph,
                          Link *result,
                          std::unordered_set<string> *active_shaders,
                          std::unordered_map<string, string> *emitted_shaders,
                          int depth,
                          string *error_message,
                          const pxr::UsdShadeOutput *selected = nullptr);

bool read_float_operand(const pxr::UsdShadeShader &shader,
                        const string &nodedef,
                        const char *input_name,
                        Graph *graph,
                        Node *node,
                        std::unordered_set<string> *active_shaders,
                        std::unordered_map<string, string> *emitted_shaders,
                        std::unordered_map<string, string> *emitted_color4_shaders,
                        int depth,
                        string *error_message);

bool read_vector4_operand(const pxr::UsdShadeShader &shader,
                          const string &nodedef,
                          const char *input_name,
                          Graph *graph,
                          Node *node,
                          std::unordered_set<string> *active_shaders,
                          const int depth,
                          string *error_message);

ProceduralControl procedural_control_state(const pxr::UsdShadeInput &input)
{
  if (!input) {
    return ProceduralControl::Default;
  }
  const pxr::UsdAttribute attr = input.GetAttr();
  if (attr.GetNumTimeSamples() != 0) {
    return ProceduralControl::Invalid;
  }
  const size_t connections = composed_connection_count(attr);
  if (connections != 0) {
    return (connections == 1 && input.HasConnectedSource()) ? ProceduralControl::Connected :
                                                              ProceduralControl::Invalid;
  }
  if (attr.HasAuthoredConnections()) {
    return ProceduralControl::Invalid;
  }
  return attr.HasAuthoredValueOpinion() ? ProceduralControl::Literal : ProceduralControl::Default;
}

/* Optional float-reader bookkeeping of the caller. */
struct ProceduralFloatContext {
  std::unordered_set<string> *active_shaders = nullptr;
  std::unordered_map<string, string> *emitted_shaders = nullptr;
  std::unordered_map<string, string> *emitted_color4_shaders = nullptr;
};

/* Float control (scalar amplitude, pivot, lacunarity, diminish, ...):
 * literal, connected or NodeDef default. */
bool read_procedural_float_control(const pxr::UsdShadeShader &source,
                                   const string &nodedef,
                                   const char *name,
                                   const float default_value,
                                   const bool require_positive,
                                   Graph *graph,
                                   Node *node,
                                   const int depth,
                                   string *error_message,
                                   const ProceduralFloatContext &context = {})
{
  const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken(name));
  const string message = nodedef +
                         " requires a finite literal, connected or omitted float input '" + name +
                         "'";
  if (input && input.GetTypeName() != pxr::SdfValueTypeNames->Float) {
    set_error(error_message, message);
    return false;
  }
  switch (procedural_control_state(input)) {
    case ProceduralControl::Default:
      node->inputs[name] = default_value;
      return true;
    case ProceduralControl::Literal: {
      float value;
      if (!input.Get(&value) || !std::isfinite(value) || (require_positive && value <= 0.0f)) {
        set_error(error_message, message);
        return false;
      }
      node->inputs[name] = value;
      return true;
    }
    case ProceduralControl::Connected: {
      /* Share the caller's float bookkeeping when it has one, so a source
       * feeding several controls (or several nodes) lowers once. */
      std::unordered_set<string> local_active;
      std::unordered_map<string, string> local_emitted;
      std::unordered_map<string, string> local_emitted_color4;
      Link link;
      if (!read_float_output(input,
                             graph,
                             &link,
                             context.active_shaders ? context.active_shaders : &local_active,
                             context.emitted_shaders ? context.emitted_shaders : &local_emitted,
                             context.emitted_color4_shaders ? context.emitted_color4_shaders :
                                                              &local_emitted_color4,
                             depth,
                             error_message))
      {
        return false;
      }
      node->links[name] = link;
      return true;
    }
    case ProceduralControl::Invalid:
      break;
  }
  set_error(error_message, message);
  return false;
}

/* Only NodeDef-declared inputs may be authored; any of them may be omitted
 * (the NodeDef default applies). Outputs must match exactly. */
bool shader_inputs_within_signature(const pxr::UsdShadeShader &shader,
                                    const string &nodedef,
                                    const std::initializer_list<const char *> declared_inputs,
                                    const std::initializer_list<const char *> expected_outputs,
                                    string *error_message)
{
  const std::unordered_set<string> declared(declared_inputs.begin(), declared_inputs.end());
  for (const pxr::UsdShadeInput &input : shader.GetInputs()) {
    if (!declared.contains(input.GetBaseName().GetString())) {
      set_error(error_message,
                nodedef + " has an unsupported input '" + input.GetBaseName().GetString() + "'");
      return false;
    }
  }
  std::unordered_set<string> actual_outputs;
  for (const pxr::UsdShadeOutput &output : shader.GetOutputs()) {
    actual_outputs.insert(output.GetBaseName().GetString());
  }
  if (actual_outputs !=
      std::unordered_set<string>(expected_outputs.begin(), expected_outputs.end()))
  {
    set_error(error_message, nodedef + " does not match its exact MaterialX signature");
    return false;
  }
  return true;
}

/* The value of an input connected directly to a literal ND_constant_*
 * shader. A constant node yields exactly its value, so folding it is the
 * MaterialX semantics, not an approximation. */
bool constant_source_value(const pxr::UsdShadeInput &input, pxr::VtValue *value)
{
  const auto sources = input.GetConnectedSources();
  if (sources.size() != 1 || composed_connection_count(input.GetAttr()) != 1) {
    return false;
  }
  const pxr::UsdShadeShader shader(sources[0].source.GetPrim());
  pxr::TfToken id;
  if (!shader || !shader.GetShaderId(&id) || id.GetString().rfind("ND_constant_", 0) != 0 ||
      shader.GetInputs().size() != 1 || shader.GetOutputs().size() != 1)
  {
    return false;
  }
  const pxr::UsdShadeInput constant = shader.GetInput(pxr::TfToken("value"));
  if (!constant || composed_connection_count(constant.GetAttr()) != 0 ||
      constant.GetAttr().HasAuthoredConnections() || constant.GetAttr().GetNumTimeSamples() != 0 ||
      !constant.GetAttr().HasAuthoredValueOpinion())
  {
    return false;
  }
  return constant.GetAttr().Get(value);
}

/* A control the lowering needs as a compile-time value (a selector, seed or
 * a parameter with no socket): literal, driven by a constant node, or
 * omitted. A varying connection is refused with a message naming it. */
template<typename T>
bool read_uniform_procedural_control(const pxr::UsdShadeShader &source,
                                     const string &nodedef,
                                     const char *name,
                                     const pxr::SdfValueTypeName &type,
                                     const T &default_value,
                                     T *result,
                                     string *error_message)
{
  const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken(name));
  const string message = nodedef + " requires a literal, constant-connected or omitted input '" +
                         name + "'";
  if (input && !usd_value_types_match(input.GetTypeName(), type)) {
    set_error(error_message, message);
    return false;
  }
  switch (procedural_control_state(input)) {
    case ProceduralControl::Default:
      *result = default_value;
      return true;
    case ProceduralControl::Literal:
      if (input.Get(result)) {
        return true;
      }
      break;
    case ProceduralControl::Connected: {
      pxr::VtValue value;
      if (constant_source_value(input, &value) && value.IsHolding<T>()) {
        *result = value.UncheckedGet<T>();
        return true;
      }
      break;
    }
    case ProceduralControl::Invalid:
      break;
  }
  set_error(error_message, message);
  return false;
}

bool read_open_pbr_to_standard_surface_output(
    const pxr::UsdShadeShader &source,
    const string &output_name,
    Graph *graph,
    Link *result,
    std::unordered_set<string> *active_shaders,
    std::unordered_map<string, string> *emitted_float_shaders,
    std::unordered_map<string, string> *emitted_color4_shaders,
    std::unordered_map<string, string> *emitted_boolean_shaders,
    const int depth,
    string *error_message);

bool read_standard_surface_to_open_pbr_output(
    const pxr::UsdShadeShader &source,
    const string &output_name,
    Graph *graph,
    Link *result,
    std::unordered_set<string> *active_shaders,
    std::unordered_map<string, string> *emitted_float_shaders,
    std::unordered_map<string, string> *emitted_color4_shaders,
    std::unordered_map<string, string> *emitted_boolean_shaders,
    const int depth,
    string *error_message);

bool read_integer_predicate_operands(const pxr::UsdShadeShader &shader,
                                     const string &nodedef,
                                     Node *node,
                                     string *error_message);

bool read_integer_predicate_operands(const pxr::UsdShadeShader &shader,
                                     const string &nodedef,
                                     Graph *graph,
                                     Node *node,
                                     int depth,
                                     string *error_message);

bool read_matrix33_conditional_operand(const pxr::UsdShadeShader &shader,
                                       const string &nodedef,
                                       const char *input_name,
                                       Node *node,
                                       string *error_message,
                                       const char *usd_input_name = nullptr);

bool read_matrix33_conditional_operand(const pxr::UsdShadeShader &shader,
                                       const string &nodedef,
                                       const char *input_name,
                                       Graph *graph,
                                       Node *node,
                                       std::unordered_set<string> *active_shaders,
                                       std::unordered_map<string, string> *emitted_shaders,
                                       int depth,
                                       string *error_message,
                                       const char *usd_input_name = nullptr);

bool read_matrix44_conditional_operand(const pxr::UsdShadeShader &shader,
                                       const string &nodedef,
                                       const char *input_name,
                                       Node *node,
                                       string *error_message,
                                       bool allow_affine_delta = false,
                                       bool allow_projective = false,
                                       const char *usd_input_name = nullptr);

bool read_matrix44_conditional_operand(const pxr::UsdShadeShader &shader,
                                       const string &nodedef,
                                       const char *input_name,
                                       Graph *graph,
                                       Node *node,
                                       std::unordered_set<string> *active_shaders,
                                       std::unordered_map<string, string> *emitted_shaders,
                                       int depth,
                                       string *error_message,
                                       bool allow_affine_delta = false,
                                       bool allow_projective = false,
                                       const char *usd_input_name = nullptr);

bool read_float_predicate_operands(const pxr::UsdShadeShader &shader,
                                   const string &nodedef,
                                   Graph *graph,
                                   Node *node,
                                   std::unordered_set<string> *active_float_shaders,
                                   std::unordered_map<string, string> *emitted_float_shaders,
                                   std::unordered_map<string, string> *emitted_color4_shaders,
                                   int depth,
                                   string *error_message);

bool read_boolean_predicate_operands(const pxr::UsdShadeShader &shader,
                                     const string &nodedef,
                                     Graph *graph,
                                     Node *node,
                                     std::unordered_set<string> *active_boolean_shaders,
                                     std::unordered_map<string, string> *emitted_boolean_shaders,
                                     const int depth,
                                     string *error_message);

RuntimeMatrixSelect read_runtime_matrix_select_consumer(const pxr::UsdShadeShader &consumer,
                                                        const string &nodedef,
                                                        Type vector_type,
                                                        Graph *graph,
                                                        std::unordered_set<string> *active_shaders,
                                                        int depth,
                                                        Link *result,
                                                        string *error_message);

bool read_conditional_value_operand(const pxr::UsdShadeShader &shader,
                                    const string &nodedef,
                                    const char *input_name,
                                    Type type,
                                    Graph *graph,
                                    Node *node,
                                    std::unordered_set<string> *active_shaders,
                                    std::unordered_map<string, string> *emitted_color4_shaders,
                                    std::unordered_map<string, string> *emitted_vector4_shaders,
                                    int depth,
                                    string *error_message);

bool read_linked_switch_output(const pxr::UsdShadeShader &shader,
                               const string &nodedef,
                               Type type,
                               Graph *graph,
                               Node *node,
                               string *error_message,
                               std::unordered_set<string> *active_vector4_shaders,
                               std::unordered_map<string, string> *emitted_vector4_shaders,
                               int depth);

bool read_literal_switch_output(
    const pxr::UsdShadeShader &shader,
    const string &nodedef,
    Type type,
    Graph *graph,
    Node *node,
    string *error_message,
    std::unordered_set<string> *active_vector4_shaders = nullptr,
    std::unordered_map<string, string> *emitted_vector4_shaders = nullptr,
    int depth = 0);

bool read_literal_vector2_input(const pxr::UsdShadeShader &shader,
                                const string &nodedef,
                                const char *input_name,
                                Node *node,
                                string *error_message)
{
  const pxr::UsdShadeInput input = shader.GetInput(pxr::TfToken(input_name));
  pxr::GfVec2f value;
  if (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Float2 ||
      input.HasConnectedSource() || !input.Get(&value) || !std::isfinite(value[0]) ||
      !std::isfinite(value[1]))
  {
    set_error(error_message,
              nodedef + " requires literal finite vector2 input '" + input_name + "'");
    return false;
  }
  node->vector2_inputs[input_name] = make_float2(value[0], value[1]);
  return true;
}

bool read_literal_vector3_input(const pxr::UsdShadeShader &shader,
                                const string &nodedef,
                                const char *input_name,
                                Node *node,
                                string *error_message)
{
  const pxr::UsdShadeInput input = shader.GetInput(pxr::TfToken(input_name));
  pxr::GfVec3f value;
  if (!input || !is_usd_vector3_type(input.GetTypeName()) ||
      composed_connection_count(input.GetAttr()) != 0 || !input.Get(&value) ||
      !std::isfinite(value[0]) || !std::isfinite(value[1]) || !std::isfinite(value[2]))
  {
    set_error(error_message,
              nodedef + " requires literal finite vector3 input '" + input_name + "'");
    return false;
  }
  node->vector3_inputs[input_name] = make_float3(value[0], value[1], value[2]);
  return true;
}

bool read_literal_vector4_input(const pxr::UsdShadeShader &shader,
                                const string &nodedef,
                                const char *input_name,
                                Node *node,
                                string *error_message)
{
  const pxr::UsdShadeInput input = shader.GetInput(pxr::TfToken(input_name));
  pxr::GfVec4f value;
  if (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Float4 ||
      input.HasConnectedSource() || !input.Get(&value) || !color4_is_finite(value))
  {
    set_error(error_message,
              nodedef + " requires literal finite vector4 input '" + input_name + "'");
    return false;
  }
  node->vector4_inputs[input_name] = make_float4(value[0], value[1], value[2], value[3]);
  return true;
}

bool shader_has_exact_signature(const pxr::UsdShadeShader &shader,
                                const std::initializer_list<const char *> expected_inputs,
                                const std::initializer_list<const char *> expected_outputs,
                                string *error_message)
{
  std::unordered_set<string> actual_inputs;
  std::unordered_set<string> actual_outputs;
  for (const pxr::UsdShadeInput &input : shader.GetInputs()) {
    actual_inputs.insert(input.GetBaseName().GetString());
  }
  for (const pxr::UsdShadeOutput &output : shader.GetOutputs()) {
    actual_outputs.insert(output.GetBaseName().GetString());
  }
  const std::unordered_set<string> required_inputs(expected_inputs.begin(), expected_inputs.end());
  const std::unordered_set<string> required_outputs(expected_outputs.begin(),
                                                    expected_outputs.end());
  if (actual_inputs != required_inputs || actual_outputs != required_outputs) {
    set_error(error_message, "MaterialX node does not have the exact required signature");
    return false;
  }
  return true;
}

/* MaterialX 1.39.4 stdlib defaults for the eight admitted Float2 math / combine
 * NodeDefs only. An absent or typed-unvalued operand is D; authored malformed
 * values/connections must never be replaced by a default. */
bool inspect_vector2_math_combine_sdk_default(const pxr::UsdShadeShader &shader,
                                              const string &nodedef,
                                              const char *input_name,
                                              bool *use_default,
                                              float *default_value,
                                              string *error_message)
{
  const bool atan2 = nodedef == "ND_atan2_vector2";
  const bool unary = nodedef == "ND_acos_vector2" || nodedef == "ND_asin_vector2" ||
                     nodedef == "ND_normalize_vector2" || nodedef == "ND_ln_vector2";
  const bool combine2 = nodedef == combine2_vector2_id;
  const bool combine3 = nodedef == combine3_vector3_id || nodedef == combine3_color3_id;
  if (!atan2 && !unary && !combine2 && !combine3)
    return false;
  const auto output = shader.GetOutput(pxr::TfToken("out"));
  const bool valid_output = output &&
                            (nodedef == combine3_color3_id ?
                                 output.GetTypeName() == pxr::SdfValueTypeNames->Color3f :
                             nodedef == combine3_vector3_id ?
                                 is_usd_vector3_type(output.GetTypeName()) :
                                 output.GetTypeName() == pxr::SdfValueTypeNames->Float2);
  if (!valid_output || shader.GetOutputs().size() != 1) {
    set_error(error_message, nodedef + " requires one correctly typed output 'out'");
    return false;
  }
  for (const auto &operand : shader.GetInputs()) {
    const string name = operand.GetBaseName().GetString();
    const bool valid = unary ? name == "in" :
                       atan2 ? (name == "iny" || name == "inx") :
                               (name == "in1" || name == "in2" || (combine3 && name == "in3"));
    if (!valid) {
      set_error(error_message, nodedef + " has an unsupported input role '" + name + "'");
      return false;
    }
  }
  const auto input = shader.GetInput(pxr::TfToken(input_name));
  *default_value = nodedef == "ND_ln_vector2" || (atan2 && string(input_name) == "iny") ? 1.0f :
                                                                                          0.0f;
  *use_default = !input;
  if (!input)
    return true;
  const auto expected_type = combine2 || combine3 ? pxr::SdfValueTypeNames->Float :
                                                    pxr::SdfValueTypeNames->Float2;
  if (input.GetTypeName() != expected_type) {
    if (combine2 || combine3) {
      set_error(error_message,
                nodedef + " requires float inputs 'in1', 'in2'" + (combine3 ? ", and 'in3'" : ""));
    }
    else {
      set_error(error_message, nodedef + " requires vector2 input '" + input_name + "'");
    }
    return false;
  }
  const auto attr = input.GetAttr();
  pxr::SdfPathVector connections;
  const bool resolved = attr.GetConnections(&connections);
  if (attr.GetNumTimeSamples() != 0 || (!resolved && attr.HasAuthoredConnections()) ||
      (!connections.empty() && (connections.size() != 1 || !input.HasConnectedSource())))
  {
    set_error(error_message, nodedef + " has time samples or an invalid input connection");
    return false;
  }
  if (attr.HasAuthoredValueOpinion()) {
    pxr::VtValue authored;
    if (!attr.Get(&authored)) {
      set_error(error_message, nodedef + " has a blocked input value");
      return false;
    }
  }
  if (connections.empty() && attr.HasAuthoredValueOpinion()) {
    bool finite;
    if (expected_type == pxr::SdfValueTypeNames->Float) {
      float value;
      finite = input.Get(&value) && std::isfinite(value);
    }
    else {
      pxr::GfVec2f value;
      finite = input.Get(&value) && std::isfinite(value[0]) && std::isfinite(value[1]);
    }
    if (!finite) {
      set_error(error_message, nodedef + " requires finite literal input '" + input_name + "'");
      return false;
    }
  }
  *use_default = !attr.HasAuthoredValueOpinion() && connections.empty();
  return true;
}

bool read_constant_color4_output(const pxr::UsdShadeShader &source,
                                 pxr::GfVec4f *value,
                                 string *error_message)
{
  const pxr::UsdShadeInput value_input = source.GetInput(pxr::TfToken("value"));
  const size_t input_count = source.GetInputs().size();
  const size_t output_count = source.GetOutputs().size();
  *value = pxr::GfVec4f(0.0f, 0.0f, 0.0f, 0.0f);
  if ((value_input &&
       (value_input.GetTypeName() != pxr::SdfValueTypeNames->Color4f ||
        value_input.HasConnectedSource() || value_input.GetAttr().HasAuthoredConnections() ||
        value_input.GetAttr().GetNumTimeSamples() != 0 ||
        (value_input.GetAttr().HasAuthoredValueOpinion() && !value_input.Get(value)))) ||
      !color4_is_finite(*value) || input_count != size_t(value_input ? 1 : 0) ||
      output_count != 1 || !source.GetOutput(pxr::TfToken("out")) ||
      source.GetOutput(pxr::TfToken("out")).GetTypeName() != pxr::SdfValueTypeNames->Color4f)
  {
    set_error(error_message, "ND_constant_color4 requires a finite color4 value or SDK default");
    return false;
  }
  return true;
}

/** Task 4: the Vector4 analogue of `read_constant_color4_output`. Vector4
 *  is the non-color-role float4 USD type (`Float4`, not `Color4f`) --
 *  everything else about the literal/finiteness/exact-signature
 *  authentication is identical. */
bool read_constant_vector4_output(const pxr::UsdShadeShader &source,
                                  pxr::GfVec4f *value,
                                  string *error_message)
{
  const pxr::UsdShadeInput value_input = source.GetInput(pxr::TfToken("value"));
  const size_t input_count = source.GetInputs().size();
  const size_t output_count = source.GetOutputs().size();
  *value = pxr::GfVec4f(0.0f, 0.0f, 0.0f, 0.0f);
  if ((value_input && (value_input.GetTypeName() != pxr::SdfValueTypeNames->Float4 ||
                       value_input.HasConnectedSource() || !value_input.Get(value))) ||
      !color4_is_finite(*value) || input_count != size_t(value_input ? 1 : 0) ||
      output_count != 1 || !source.GetOutput(pxr::TfToken("out")) ||
      source.GetOutput(pxr::TfToken("out")).GetTypeName() != pxr::SdfValueTypeNames->Float4)
  {
    set_error(error_message,
              "ND_constant_vector4 requires a literal finite vector4 'value' input");
    return false;
  }
  return true;
}



/* File colorspace of a non-color (float) image input. MaterialX 1.39.4
 * applies no color transform to image data without an authored colorspace,
 * so unauthored is "raw" (lowered to Cycles data, as
 * read_image_vector_controls and read_hextilednormalmap_shader do). An
 * authored raw / lin_rec709 / srgb_texture colorspace is kept; anything else
 * is refused. */
bool read_non_color_file_colorspace(const pxr::UsdShadeInput &file,
                                    const string &nodedef,
                                    const string &input_name,
                                    string *colorspace,
                                    string *error_message)
{
  *colorspace = "raw";
  if (!file) {
    return true;
  }
  const pxr::TfToken authored = file.GetAttr().GetColorSpace();
  if (authored.IsEmpty()) {
    return true;
  }
  const string value = authored.GetString();
  if (value != "raw" && value != "srgb_texture" && value != "lin_rec709") {
    set_error(error_message,
              nodedef + " has unsupported authored colorspace '" + value + "' on '" + input_name +
                  "'");
    return false;
  }
  *colorspace = value;
  return true;
}




/* The image/tiledimage sampler readers live in read_textures.cpp and the
 * hex-tiled ones in read_textures_hextiled.cpp. This texcoord transport
 * and read_image_sdk_empty_filename below stay behind because non-family
 * readers share them (the glTF texture/normal-map composers and the
 * UsdUVTexture color4 composer); both family files reach them through the
 * core_read_image_vector_texcoord / core_read_image_sdk_empty_filename
 * forwarders. */
bool read_image_vector_texcoord(const pxr::UsdShadeShader &source,
                                const string &nodedef,
                                Graph *graph,
                                Link *result,
                                const int depth,
                                string *error_message)
{
  const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken("texcoord"));
  if (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Float2 ||
      input.GetAttr().GetNumTimeSamples() != 0)
  {
    set_error(error_message, nodedef + " requires static vector2 texcoord");
    return false;
  }
  if (composed_connection_count(input.GetAttr()) != 0) {
    std::unordered_set<string> active_shaders;
    return read_vector2_output(input, graph, result, &active_shaders, depth, error_message);
  }
  Node coordinate;
  if (!read_literal_vector2_input(source, nodedef, "texcoord", &coordinate, error_message)) {
    return false;
  }
  /* Preserve the image's linked-coordinate IR contract for literal UVs. */
  coordinate.name = unique_node_name(*graph,
                                     source.GetPrim().GetName().GetString() + ".texcoord",
                                     input.GetAttr().GetPath().GetString());
  coordinate.nodedef = constant_vector2_id;
  coordinate.vector2_inputs["value"] = coordinate.vector2_inputs.at("texcoord");
  coordinate.vector2_inputs.erase("texcoord");
  coordinate.outputs["out"] = Type::Vector2;
  *result = {coordinate.name, "out", Type::Vector2};
  graph->nodes.push_back(std::move(coordinate));
  return true;
}



bool read_image_sdk_empty_filename(const pxr::UsdShadeShader &source,
                                   const string &nodedef,
                                   bool *empty,
                                   string *error_message);

bool read_gltf_texture_texcoord(const pxr::UsdShadeShader &source,
                                const string &nodedef,
                                const string &shader_path,
                                Graph *graph,
                                Link *result,
                                const int depth,
                                string *error_message)
{
  Node texcoord_node;
  std::unordered_set<string> active_vector2_shaders;
  const pxr::UsdShadeInput texcoord_input = source.GetInput(pxr::TfToken("texcoord"));
  if (!texcoord_input || (!texcoord_input.GetAttr().HasAuthoredValueOpinion() &&
                          composed_connection_count(texcoord_input.GetAttr()) == 0))
  {
    /* Batch 11: the NodeDef's defaultgeomprop="UV0" texcoord. */
    Node coordinate;
    coordinate.name = unique_node_name(
        *graph, source.GetPrim().GetName().GetString() + ".uv0", shader_path + ".uv0");
    coordinate.nodedef = geompropvalue_vector2_id;
    coordinate.string_inputs["geomprop"] = texcoord_attribute_name(0);
    coordinate.outputs["out"] = Type::Vector2;
    texcoord_node.links["texcoord"] = {coordinate.name, "out", Type::Vector2};
    graph->nodes.push_back(std::move(coordinate));
  }
  else if (!read_vector2_operand(source,
                                 nodedef,
                                 "texcoord",
                                 graph,
                                 &texcoord_node,
                                 &active_vector2_shaders,
                                 depth + 1,
                                 error_message))
  {
    return false;
  }

  const auto read_vector2 = [&](const char *name, float2 *value) {
    const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken(name));
    pxr::GfVec2f usd_value;
    if (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Float2 ||
        input.HasConnectedSource() || !input.Get(&usd_value) || !std::isfinite(usd_value[0]) ||
        !std::isfinite(usd_value[1]))
    {
      set_error(error_message, nodedef + " requires literal finite vector2 input '" + name + "'");
      return false;
    }
    *value = make_float2(usd_value[0], usd_value[1]);
    return true;
  };

  float2 pivot;
  float2 scale;
  float2 offset = make_float2(0.0f, 0.0f);
  /* Batch 15: a single untimed connected offset (b11x packet i K2). The NG
   * feeds place2d `offset * (-1, 1)`, and NG_place2d_vector2 subtracts that
   * last (operationorder 0, SRT) or first, before the pivot (operationorder
   * 1, TRS). Both equal a zero-offset place2d with d = (offset.x, -offset.y)
   * added to its output (0) or to its texcoord (1). */
  Link offset_link;
  {
    const pxr::UsdShadeInput offset_input = source.GetInput(pxr::TfToken("offset"));
    if (offset_input && offset_input.GetTypeName() == pxr::SdfValueTypeNames->Float2 &&
        offset_input.HasConnectedSource())
    {
      if (offset_input.GetAttr().GetNumTimeSamples() != 0 ||
          composed_connection_count(offset_input.GetAttr()) != 1)
      {
        set_error(error_message,
                  nodedef + " requires a literal or single untimed connected 'offset'");
        return false;
      }
      std::unordered_set<string> active_offset_shaders;
      if (!read_vector2_output(
              offset_input, graph, &offset_link, &active_offset_shaders, depth + 1, error_message))
      {
        return false;
      }
    }
  }
  if (!read_vector2("pivot", &pivot) || !read_vector2("scale", &scale) ||
      (offset_link.source_node.empty() && !read_vector2("offset", &offset)))
  {
    return false;
  }
  if (scale.x == 0.0f || scale.y == 0.0f) {
    set_error(error_message, nodedef + " requires nonzero literal scale");
    return false;
  }

  const pxr::UsdShadeInput rotate = source.GetInput(pxr::TfToken("rotate"));
  float rotate_value = 0.0f;
  if (!rotate || rotate.GetTypeName() != pxr::SdfValueTypeNames->Float ||
      rotate.HasConnectedSource() || !rotate.Get(&rotate_value) || !std::isfinite(rotate_value))
  {
    set_error(error_message, nodedef + " requires literal finite float input 'rotate'");
    return false;
  }

  int operation_value = 0;
  if (const pxr::UsdShadeInput operation = source.GetInput(pxr::TfToken("operationorder"))) {
    if (operation.GetTypeName() != pxr::SdfValueTypeNames->Int || operation.HasConnectedSource() ||
        !operation.Get(&operation_value) || (operation_value != 0 && operation_value != 1))
    {
      set_error(error_message, nodedef + " requires literal operationorder 0 or 1");
      return false;
    }
  }

  /* d = offset * (1, -1) for a connected offset; see above. */
  Link offset_delta;
  const auto add_offset_delta = [&](const Link &base, const char *suffix) {
    if (offset_delta.source_node.empty()) {
      Node sign;
      sign.name = unique_node_name(*graph,
                                   source.GetPrim().GetName().GetString() + ".offset_sign",
                                   shader_path + ".offset_sign");
      sign.nodedef = "ND_multiply_vector2";
      sign.links["in1"] = offset_link;
      sign.vector2_inputs["in2"] = make_float2(1.0f, -1.0f);
      sign.outputs["out"] = Type::Vector2;
      offset_delta = {sign.name, "out", Type::Vector2};
      graph->nodes.push_back(std::move(sign));
    }
    Node add;
    add.name = unique_node_name(
        *graph, source.GetPrim().GetName().GetString() + suffix, shader_path + suffix);
    add.nodedef = "ND_add_vector2";
    add.links["in1"] = base;
    add.links["in2"] = offset_delta;
    add.outputs["out"] = Type::Vector2;
    const Link added = {add.name, "out", Type::Vector2};
    graph->nodes.push_back(std::move(add));
    return added;
  };
  const auto texcoord_link = [&]() {
    if (const auto texcoord = texcoord_node.links.find("texcoord");
        texcoord != texcoord_node.links.end())
    {
      return texcoord->second;
    }
    Node literal;
    literal.name = unique_node_name(
        *graph, source.GetPrim().GetName().GetString() + ".texcoord", shader_path + ".texcoord");
    literal.nodedef = constant_vector2_id;
    literal.vector2_inputs["value"] = texcoord_node.vector2_inputs.at("texcoord");
    literal.outputs["out"] = Type::Vector2;
    const Link link = {literal.name, "out", Type::Vector2};
    graph->nodes.push_back(std::move(literal));
    return link;
  };
  const bool connected_offset = !offset_link.source_node.empty();
  if (connected_offset && operation_value == 1) {
    texcoord_node.links["texcoord"] = add_offset_delta(texcoord_link(), ".offset_texcoord");
    texcoord_node.vector2_inputs.erase("texcoord");
  }

  if (pivot.x == 0.0f && (pivot.y == 0.0f || pivot.y == 1.0f) && scale.x == 1.0f &&
      scale.y == 1.0f && rotate_value == 0.0f && offset.x == 0.0f && offset.y == 0.0f)
  {
    *result = texcoord_link();
    if (connected_offset && operation_value == 0) {
      *result = add_offset_delta(*result, ".offset_place");
    }
    return true;
  }

  Node place;
  place.name = unique_node_name(
      *graph, source.GetPrim().GetName().GetString() + ".place2d", shader_path + ".place2d");
  place.nodedef = place2d_vector2_id;
  if (const auto texcoord = texcoord_node.links.find("texcoord");
      texcoord != texcoord_node.links.end())
  {
    place.links["texcoord"] = texcoord->second;
  }
  else {
    place.vector2_inputs["texcoord"] = texcoord_node.vector2_inputs.at("texcoord");
  }
  place.vector2_inputs["pivot"] = pivot;
  place.vector2_inputs["scale"] = make_float2(1.0f / scale.x, 1.0f / scale.y);
  place.vector2_inputs["offset"] = make_float2(-offset.x, offset.y);
  place.inputs["rotate"] = -rotate_value;
  place.inputs["operationorder"] = float(operation_value);
  place.outputs["out"] = Type::Vector2;
  *result = {place.name, "out", Type::Vector2};
  graph->nodes.push_back(std::move(place));
  if (connected_offset && operation_value == 0) {
    *result = add_offset_delta(*result, ".offset_place");
  }
  return true;
}

/* Batch 11: NG_gltf_image's image address modes map onto Cycles' image
 * extension exactly when u == v: periodic -> REPEAT, clamp -> EXTEND,
 * mirror -> MIRROR. "constant" (border = default) and mixed u/v modes have no
 * native single-sampler equivalent and stay refused. */
bool read_periodic_gltf_texture_options(const pxr::UsdShadeShader &source,
                                        const string &nodedef,
                                        string *filter_value,
                                        string *error_message,
                                        string *address_value = nullptr)
{
  string modes[2];
  int index = 0;
  for (const char *input_name : {"uaddressmode", "vaddressmode"}) {
    const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken(input_name));
    string value;
    if (!input || input.GetTypeName() != pxr::SdfValueTypeNames->String ||
        input.HasConnectedSource() || !input.Get(&value) ||
        (value != "periodic" &&
         (address_value == nullptr || (value != "clamp" && value != "mirror"))))
    {
      set_error(error_message,
                nodedef + (address_value ? " requires literal matching periodic, clamp or mirror "
                                           "address modes" :
                                           " requires literal periodic address modes"));
      return false;
    }
    modes[index++] = value;
  }
  if (modes[0] != modes[1]) {
    set_error(error_message, nodedef + " requires matching u/v address modes");
    return false;
  }
  if (address_value) {
    *address_value = modes[0];
  }
  const pxr::UsdShadeInput filter = source.GetInput(pxr::TfToken("filtertype"));
  if (!filter || filter.GetTypeName() != pxr::SdfValueTypeNames->String ||
      filter.HasConnectedSource() || !filter.Get(filter_value) ||
      (*filter_value != "closest" && *filter_value != "linear" && *filter_value != "cubic"))
  {
    set_error(error_message,
              nodedef + " requires literal filtertype 'closest', 'linear', or 'cubic'");
    return false;
  }
  return true;
}

bool read_gltf_texture_asset(const pxr::UsdShadeShader &source,
                             const string &nodedef,
                             string *file_path,
                             string *error_message)
{
  if (!read_filename_value_input(
          source.GetInput(pxr::TfToken("file")), nodedef, "file", file_path, error_message))
  {
    return false;
  }
  if (file_path->empty() || path_is_relative(*file_path) || !path_is_file(*file_path) ||
      path_file_size(*file_path) == 0)
  {
    set_error(error_message, nodedef + " file asset is unavailable or invalid");
    return false;
  }
  return true;
}



bool compose_gltf_colorimage_color4(const pxr::UsdShadeShader &source,
                                    const string &shader_path,
                                    Graph *graph,
                                    Link *result,
                                    const int depth,
                                    string *error_message)
{
  for (const pxr::UsdShadeInput &input : source.GetInputs()) {
    const string name = input.GetBaseName().GetString();
    if (name != "file" && name != "default" && name != "texcoord" && name != "pivot" &&
        name != "scale" && name != "rotate" && name != "offset" && name != "operationorder" &&
        name != "uaddressmode" && name != "vaddressmode" && name != "filtertype" &&
        name != "color" && name != "geomcolor")
    {
      set_error(error_message,
                string(gltf_colorimage_id) + " has unsupported input '" + name + "'");
      return false;
    }
  }

  string file_path;
  string filter;
  string address;
  bool empty_file = false;
  if (!read_image_sdk_empty_filename(source, gltf_colorimage_id, &empty_file, error_message)) {
    return false;
  }
  if (!empty_file) {
    if (!read_gltf_texture_asset(source, gltf_colorimage_id, &file_path, error_message) ||
        !read_periodic_gltf_texture_options(
            source, gltf_colorimage_id, &filter, error_message, &address))
    {
      return false;
    }
    if (filter != "linear" && filter != "closest") {
      set_error(error_message,
                string(gltf_colorimage_id) + " supports literal linear or closest filtertype");
      return false;
    }
  }

  const pxr::UsdShadeInput default_input = source.GetInput(pxr::TfToken("default"));
  pxr::GfVec4f default_value;
  if (!default_input || default_input.GetTypeName() != pxr::SdfValueTypeNames->Color4f ||
      default_input.HasConnectedSource() || !default_input.Get(&default_value) ||
      !color4_is_finite(default_value))
  {
    set_error(error_message,
              string(gltf_colorimage_id) + " requires literal finite color4 default input");
    return false;
  }

  /* Batch 15: a modulator may also be a single untimed connected color4
   * (b11x packet i K1 color, V1 geomcolor); NG_gltf_colorimage multiplies
   * the sample by `color`, then by `geomcolor`. */
  const auto read_modulator = [&](const char *input_name, float4 *value, Link *link) {
    const pxr::UsdShadeInput modulate = source.GetInput(pxr::TfToken(input_name));
    if (modulate && modulate.GetTypeName() == pxr::SdfValueTypeNames->Color4f &&
        modulate.HasConnectedSource() && modulate.GetAttr().GetNumTimeSamples() == 0 &&
        composed_connection_count(modulate.GetAttr()) == 1)
    {
      std::unordered_set<string> active;
      std::unordered_map<string, string> emitted;
      return read_color4_output(
          modulate, graph, link, &active, &emitted, depth + 1, error_message);
    }
    pxr::GfVec4f modulate_value;
    if (!modulate || modulate.GetTypeName() != pxr::SdfValueTypeNames->Color4f ||
        modulate.HasConnectedSource() || !modulate.Get(&modulate_value) ||
        !color4_is_finite(modulate_value))
    {
      set_error(error_message,
                string(gltf_colorimage_id) + " requires literal finite color4 input '" +
                    input_name + "'");
      return false;
    }
    *value = make_float4(
        modulate_value[0], modulate_value[1], modulate_value[2], modulate_value[3]);
    return true;
  };
  float4 color = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
  float4 geomcolor = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
  Link color_link;
  Link geomcolor_link;
  if (!read_modulator("color", &color, &color_link) ||
      !read_modulator("geomcolor", &geomcolor, &geomcolor_link))
  {
    return false;
  }

  Node image;
  image.name = unique_node_name(
      *graph, source.GetPrim().GetName().GetString() + ".image", shader_path + ".image");
  if (empty_file) {
    /* Batch 15 (b11x packet i D0): the NG image returns its default. */
    image.nodedef = constant_color4_id;
    image.float4_inputs["value"] = make_float4(
        default_value[0], default_value[1], default_value[2], default_value[3]);
  }
  else {
    Link texcoord;
    if (!read_gltf_texture_texcoord(
            source, gltf_colorimage_id, shader_path, graph, &texcoord, depth, error_message))
    {
      return false;
    }
    image.nodedef = image_color4_id;
    image.asset_inputs["file"] = file_path;
    image.float4_inputs["default"] = make_float4(
        default_value[0], default_value[1], default_value[2], default_value[3]);
    image.links["texcoord"] = texcoord;
    if (filter != "linear") {
      image.string_inputs["filtertype"] = filter;
    }
    if (address != "periodic") {
      image.string_inputs["addressmode"] = address;
    }
  }
  image.outputs["out"] = Type::Color4;
  Link chain = {image.name, "out", Type::Color4};
  graph->nodes.push_back(std::move(image));

  for (const auto &[input_name, value, link] :
       {std::tuple{"color", color, color_link},
        std::tuple{"geomcolor", geomcolor, geomcolor_link}})
  {
    if (link.source_node.empty() && value.x == 1.0f && value.y == 1.0f && value.z == 1.0f &&
        value.w == 1.0f)
    {
      continue;
    }
    Node multiply;
    multiply.name = unique_node_name(*graph,
                                     source.GetPrim().GetName().GetString() + "." + input_name,
                                     shader_path + "." + input_name);
    multiply.nodedef = multiply_color4_id;
    multiply.links["in1"] = chain;
    if (!link.source_node.empty()) {
      multiply.links["in2"] = link;
    }
    else {
      multiply.float4_inputs["in2"] = value;
    }
    multiply.outputs["out"] = Type::Color4;
    chain = {multiply.name, "out", Type::Color4};
    graph->nodes.push_back(std::move(multiply));
  }

  *result = chain;
  return true;
}

bool gltf_texture_input_allowed(const string &nodedef, const string &name)
{
  if (name == "file" || name == "default" || name == "texcoord" || name == "pivot" ||
      name == "scale" || name == "rotate" || name == "offset" || name == "uaddressmode" ||
      name == "vaddressmode" || name == "filtertype")
  {
    return true;
  }
  if (name == "operationorder") {
    return true;
  }
  return nodedef != gltf_image_vector3_id && name == "factor";
}

bool read_gltf_texture_common(const pxr::UsdShadeShader &source,
                              const string &nodedef,
                              const pxr::SdfValueTypeName &output_type,
                              const Link &texcoord,
                              Node *image,
                              Link *result,
                              string *error_message)
{
  const pxr::UsdShadeOutput output = source.GetOutput(pxr::TfToken("out"));
  /* Batch 15: a MaterialX vector3 output is transported as either float3 or
   * vector3f (the add-on's native transport authors vector3f). */
  const bool output_type_ok = output && (output.GetTypeName() == output_type ||
                                         (output_type == pxr::SdfValueTypeNames->Float3 &&
                                          is_usd_vector3_type(output.GetTypeName())));
  if (!output_type_ok || source.GetOutputs().size() != 1) {
    set_error(error_message, nodedef + " requires exactly one matching output 'out'");
    return false;
  }
  for (const pxr::UsdShadeInput &input : source.GetInputs()) {
    const string name = input.GetBaseName().GetString();
    if (!gltf_texture_input_allowed(nodedef, name)) {
      set_error(error_message, nodedef + " has unsupported input '" + name + "'");
      return false;
    }
  }
  string file_path;
  string filter;
  string address;
  /* Batch 15 (b11x packet i D0): an unvalued or empty file samples nothing;
   * the NG image returns its literal default, lowered as a constant. */
  bool empty_file = false;
  if (!read_image_sdk_empty_filename(source, nodedef, &empty_file, error_message)) {
    return false;
  }
  if (!empty_file) {
    if (!read_gltf_texture_asset(source, nodedef, &file_path, error_message) ||
        !read_periodic_gltf_texture_options(source, nodedef, &filter, error_message, &address))
    {
      return false;
    }
    if (filter != "linear" && filter != "closest") {
      set_error(error_message, nodedef + " supports literal linear or closest filtertype");
      return false;
    }
    /* Batch 11: non-default sampler controls ride on the image node. */
    if (filter != "linear") {
      image->string_inputs["filtertype"] = filter;
    }
    if (address != "periodic") {
      image->string_inputs["addressmode"] = address;
    }
  }
  const pxr::UsdShadeInput default_input = source.GetInput(pxr::TfToken("default"));
  const bool default_type_ok = default_input &&
                               (default_input.GetTypeName() == output_type ||
                                (output_type == pxr::SdfValueTypeNames->Float3 &&
                                 is_usd_vector3_type(default_input.GetTypeName())));
  if (!default_type_ok || default_input.HasConnectedSource()) {
    set_error(error_message, nodedef + " requires literal matching default input");
    return false;
  }
  if (output_type == pxr::SdfValueTypeNames->Float) {
    float value = 0.0f;
    if (!default_input.Get(&value) || !std::isfinite(value)) {
      set_error(error_message, nodedef + " requires finite float default");
      return false;
    }
    if (empty_file) {
      image->nodedef = constant_float_id;
      image->inputs["value"] = value;
    }
  }
  else if (output_type == pxr::SdfValueTypeNames->Color4f) {
    pxr::GfVec4f value;
    if (!default_input.Get(&value) || !color4_is_finite(value)) {
      set_error(error_message, nodedef + " requires finite color4 default");
      return false;
    }
    if (empty_file) {
      image->nodedef = constant_color4_id;
      image->float4_inputs["value"] = make_float4(value[0], value[1], value[2], value[3]);
    }
    else {
      image->float4_inputs["default"] = make_float4(value[0], value[1], value[2], value[3]);
    }
  }
  else if (output_type == pxr::SdfValueTypeNames->Color3f ||
           output_type == pxr::SdfValueTypeNames->Float3)
  {
    pxr::GfVec3f value;
    if (!default_input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
        !std::isfinite(value[2]))
    {
      set_error(error_message, nodedef + " requires finite vector/color3 default");
      return false;
    }
    if (empty_file && output_type == pxr::SdfValueTypeNames->Color3f) {
      image->nodedef = constant_color3_id;
      image->color3_inputs["value"] = make_float3(value[0], value[1], value[2]);
    }
    else if (empty_file) {
      image->nodedef = constant_vector3_id;
      image->vector3_inputs["value"] = make_float3(value[0], value[1], value[2]);
    }
  }
  if (empty_file) {
    *result = {image->name, "out", image->outputs.at("out")};
    return true;
  }
  image->asset_inputs["file"] = file_path;
  image->links["texcoord"] = texcoord;
  *result = {image->name, "out", image->outputs.at("out")};
  return true;
}

bool read_gltf_normalmap_image(const pxr::UsdShadeShader &source,
                               const Link &texcoord,
                               Node *image,
                               float2 *normalmap_scale,
                               string *error_message)
{
  const pxr::UsdShadeOutput output = source.GetOutput(pxr::TfToken("out"));
  if (!output || !is_usd_vector3_type(output.GetTypeName()) || source.GetOutputs().size() != 1) {
    set_error(error_message,
              string(gltf_normalmap_vector3_id) + " requires exactly one vector3 output 'out'");
    return false;
  }
  for (const pxr::UsdShadeInput &input : source.GetInputs()) {
    const string name = input.GetBaseName().GetString();
    if (!gltf_texture_input_allowed(gltf_normalmap_vector3_id, name)) {
      set_error(error_message,
                string(gltf_normalmap_vector3_id) + " has unsupported input '" + name + "'");
      return false;
    }
  }
  string file_path;
  string filter;
  string address;
  bool empty_file = false;
  if (!read_image_sdk_empty_filename(
          source, gltf_normalmap_vector3_id, &empty_file, error_message))
  {
    return false;
  }
  if (!empty_file) {
    if (!read_gltf_texture_asset(source, gltf_normalmap_vector3_id, &file_path, error_message) ||
        !read_periodic_gltf_texture_options(
            source, gltf_normalmap_vector3_id, &filter, error_message, &address))
    {
      return false;
    }
    if (filter != "linear" && filter != "closest") {
      set_error(error_message,
                string(gltf_normalmap_vector3_id) +
                    " supports literal linear or closest filtertype");
      return false;
    }
    if (filter != "linear") {
      image->string_inputs["filtertype"] = filter;
    }
    if (address != "periodic") {
      image->string_inputs["addressmode"] = address;
    }
  }
  const pxr::UsdShadeInput default_input = source.GetInput(pxr::TfToken("default"));
  pxr::GfVec3f default_value;
  if (!default_input || !is_usd_vector3_type(default_input.GetTypeName()) ||
      default_input.HasConnectedSource() || !default_input.Get(&default_value) ||
      !std::isfinite(default_value[0]) || !std::isfinite(default_value[1]) ||
      !std::isfinite(default_value[2]))
  {
    set_error(error_message,
              string(gltf_normalmap_vector3_id) +
                  " requires literal finite vector3 default input");
    return false;
  }
  const pxr::UsdShadeInput scale_input = source.GetInput(pxr::TfToken("scale"));
  pxr::GfVec2f scale;
  if (!scale_input || scale_input.GetTypeName() != pxr::SdfValueTypeNames->Float2 ||
      scale_input.HasConnectedSource() || !scale_input.Get(&scale) || !std::isfinite(scale[0]) ||
      !std::isfinite(scale[1]))
  {
    set_error(error_message,
              string(gltf_normalmap_vector3_id) + " scale must be a finite literal vector2");
    return false;
  }
  image->outputs["out"] = Type::Vector3;
  *normalmap_scale = make_float2(scale[0], scale[1]);
  if (empty_file) {
    /* Batch 15 (b11x packet i D0): the NG image returns its default. */
    image->nodedef = constant_vector3_id;
    image->vector3_inputs["value"] = make_float3(
        default_value[0], default_value[1], default_value[2]);
    return true;
  }
  image->nodedef = image_vector3_id;
  image->asset_inputs["file"] = file_path;
  image->links["texcoord"] = texcoord;
  return true;
}

/* Batch 15: NG_gltf_image_{color3,color4,float} ends in
 * `multiply(in1 = factor, in2 = image)`. The factor may be an unauthored
 * declaration (NodeDef default 1), a finite literal, or a single connected,
 * untimed source. Identity (absent, unvalued or literal 1) elides the multiply
 * so the image node keeps the shader's name; anything else is lowered as the
 * NodeDef's own multiply after the image sample. */
struct GltfImageFactor {
  bool identity = true;
  Link link;
  float4 literal = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
};

bool read_gltf_image_factor(const pxr::UsdShadeShader &source,
                            const string &nodedef,
                            const pxr::SdfValueTypeName &type,
                            Graph *graph,
                            const int depth,
                            GltfImageFactor *factor_out,
                            string *error_message)
{
  *factor_out = GltfImageFactor();
  const pxr::UsdShadeInput factor = source.GetInput(pxr::TfToken("factor"));
  if (!factor) {
    return true;
  }
  const pxr::UsdAttribute attr = factor.GetAttr();
  const size_t connections = composed_connection_count(attr);
  if (factor.GetTypeName() != type || attr.GetNumTimeSamples() != 0 || connections > 1 ||
      (connections == 1 && !factor.HasConnectedSource()))
  {
    set_error(error_message,
              nodedef +
                  " requires a finite literal or single connected factor of its output type");
    return false;
  }
  if (factor.HasConnectedSource()) {
    std::unordered_set<string> active;
    std::unordered_map<string, string> emitted;
    bool ok = false;
    if (type == pxr::SdfValueTypeNames->Float) {
      ok = read_float_output(
          factor, graph, &factor_out->link, &active, &emitted, depth + 1, error_message);
    }
    else if (type == pxr::SdfValueTypeNames->Color4f) {
      ok = read_color4_output(
          factor, graph, &factor_out->link, &active, &emitted, depth + 1, error_message);
    }
    else {
      ok = read_color_output(factor, graph, &factor_out->link, &active, depth + 1, error_message);
    }
    if (!ok) {
      return false;
    }
    factor_out->identity = false;
    return true;
  }
  if (!attr.HasAuthoredValueOpinion()) {
    return true;
  }
  float4 value = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
  bool read = false;
  if (type == pxr::SdfValueTypeNames->Float) {
    float scalar = 0.0f;
    read = factor.Get(&scalar);
    value = make_float4(scalar, scalar, scalar, 1.0f);
  }
  else if (type == pxr::SdfValueTypeNames->Color4f) {
    pxr::GfVec4f color;
    read = factor.Get(&color);
    value = make_float4(color[0], color[1], color[2], color[3]);
  }
  else {
    pxr::GfVec3f color;
    read = factor.Get(&color);
    value = make_float4(color[0], color[1], color[2], 1.0f);
  }
  if (!read || !std::isfinite(value.x) || !std::isfinite(value.y) || !std::isfinite(value.z) ||
      !std::isfinite(value.w))
  {
    set_error(error_message,
              nodedef +
                  " requires a finite literal or single connected factor of its output type");
    return false;
  }
  factor_out->literal = value;
  factor_out->identity = value.x == 1.0f && value.y == 1.0f && value.z == 1.0f && value.w == 1.0f;
  return true;
}

/* Fills `multiply` as the NG_gltf_image scale_image multiply of `image` by the
 * non-identity factor. The caller names, outputs and pushes the node. */
void make_gltf_image_factor_multiply(const Type type,
                                     const Link &image,
                                     const GltfImageFactor &factor,
                                     Node *multiply)
{
  multiply->nodedef = type == Type::Float  ? multiply_float_id :
                      type == Type::Color4 ? multiply_color4_id :
                                             multiply_color3_id;
  multiply->links["in1"] = image;
  if (!factor.link.source_node.empty()) {
    multiply->links["in2"] = factor.link;
  }
  else if (type == Type::Float) {
    multiply->inputs["in2"] = factor.literal.x;
  }
  else if (type == Type::Color4) {
    multiply->float4_inputs["in2"] = factor.literal;
  }
  else {
    multiply->color3_inputs["in2"] = make_float3(
        factor.literal.x, factor.literal.y, factor.literal.z);
  }
  multiply->outputs["out"] = type;
}

/**
 * Task 4: four-component observation, Vector4 side.
 *
 * Deliberately narrow: only `ND_constant_vector4`, `ND_image_vector4`, the exact
 * Vector3/Float/Boolean/Integer-to-Vector4 broadcast adapters, Vector4
 * combine/separate channel nodes, and named Vector4 primvar/geomprop readers
 * are recognized as native Vector4 lowerers. Vector4 arithmetic/ramp operations
 * still fail closed because Cycles only has native XYZ sockets and no general
 * W-sidecar ABI. ND_image_vector4 is admitted because MaterialX stdlib_defs.mtlx
 * declares it as the non-color-role sibling of ND_image_color4: RGBA samples map
 * directly to XYZW, and Cycles exposes the same sampled alpha socket. The scalar
 * (float/bool/int)-to-Vector4 adapters are supported because MaterialX's
 * stdlib nodegraphs first convert the source to float, then broadcast that
 * value to vector4, giving a verified XYZ+W broadcast through the existing
 * constant Vector4 sidecar convention. Any other Vector4-typed node
 * (arithmetic/ramp/split operations, ...) fails closed with a
 * named boundary error -- this mirrors how Color4 support was itself built up
 * incrementally (constant first, then image, then each operation family),
 * and is an honest, not silent, gap: Color4 already has that fuller
 * operation library from prior work; Vector4 does not yet.
 */
bool read_vector4_output(const pxr::UsdShadeInput &input,
                         Graph *graph,
                         Link *result,
                         std::unordered_set<string> *active_shaders,
                         std::unordered_map<string, string> *emitted_shaders,
                         const int depth,
                         string *error_message,
                         const pxr::UsdShadeOutput *selected)
{
  if (depth > 64) {
    set_error(error_message, "MaterialX Vector4 graph nesting exceeds maximum depth");
    return false;
  }
  if (selected ? selected->GetTypeName() != pxr::SdfValueTypeNames->Float4 :
                 (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Float4))
  {
    set_error(error_message, "MaterialX Vector4 input must use Float4");
    return false;
  }

  pxr::UsdShadeShader source_shader;
  Link dot_literal;
  if (selected ?
          !selected_value_source_eliding_identity_dot(
              *selected, Type::Vector4, graph, &dot_literal, &source_shader, error_message) :
          !read_value_source_eliding_identity_dot(
              input, Type::Vector4, graph, &dot_literal, &source_shader, error_message))
  {
    return false;
  }
  if (!dot_literal.source_node.empty()) {
    *result = dot_literal;
    return true;
  }
  const string shader_path = source_shader.GetPath().GetString();
  if (const auto emitted = emitted_shaders->find(shader_path); emitted != emitted_shaders->end()) {
    *result = {emitted->second, "out", Type::Vector4};
    return true;
  }
  if (!active_shaders->insert(shader_path).second) {
    set_error(error_message, "MaterialX Vector4 graph connection is cyclic");
    return false;
  }
  const auto finish = [&](const bool success) {
    active_shaders->erase(shader_path);
    return success;
  };

  pxr::TfToken source_id;
  source_shader.GetShaderId(&source_id);
  const string nodedef = source_id.GetString();

  if (nodedef == blur_vector4_id) {
    pxr::SdfValueTypeName value_type;
    if (!blur_id_type(nodedef, &value_type) ||
        !validate_degenerate_blur_shader(source_shader, nodedef, value_type, error_message))
    {
      return finish(false);
    }
    // A degenerate blur is a passthrough, so a LITERAL 'in' is as valid as a
    // connected one. read_vector4_output requires a connection, which left
    // ND_blur_vector4 reporting "MaterialX input has no connected source".
    // Same fix as c0b12b1ee49 did for ND_blur_float: relax the guard AND seed
    // the literal -- relaxing without reading is how b30251cf0ceb crashed
    // Blender with 56 passing unit tests.
    const pxr::UsdShadeInput blur_input = source_shader.GetInput(pxr::TfToken("in"));
    const bool blur_connected = blur_input.HasConnectedSource();
    Link input_link;
    if (blur_connected && !read_vector4_output(blur_input,
                                               graph,
                                               &input_link,
                                               active_shaders,
                                               emitted_shaders,
                                               depth + 1,
                                               error_message))
    {
      return finish(false);
    }
    Node blur;
    blur.name = unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    blur.nodedef = nodedef;
    if (blur_connected) {
      blur.links["in"] = input_link;
    }
    else {
      pxr::GfVec4f literal;
      if (!blur_input.Get(&literal) || !std::isfinite(literal[0]) || !std::isfinite(literal[1]) ||
          !std::isfinite(literal[2]) || !std::isfinite(literal[3]))
      {
        set_error(error_message,
                  nodedef + " requires finite literal or connected vector4 input 'in'");
        return finish(false);
      }
      blur.vector4_inputs["in"] = make_float4(literal[0], literal[1], literal[2], literal[3]);
    }
    blur.inputs["size"] = 0.0f;
    blur.string_inputs["filtertype"] = "box";
    blur.outputs["out"] = Type::Vector4;
    *result = {blur.name, "out", Type::Vector4};
    emitted_shaders->emplace(shader_path, blur.name);
    graph->nodes.push_back(std::move(blur));
    return finish(true);
  }



  if (nodedef == mix_vector4_id || nodedef == mix_vector4_vector4_id) {
    const bool vector_factor = nodedef == mix_vector4_vector4_id;
    Node mix;
    mix.name = unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    mix.nodedef = nodedef;
    for (const char *input_name : {"bg", "fg"}) {
      const pxr::UsdShadeInput operand = source_shader.GetInput(pxr::TfToken(input_name));
      if (!operand) {
        mix.vector4_inputs[input_name] = zero_float4();
        continue;
      }
      if (operand.GetTypeName() != pxr::SdfValueTypeNames->Float4) {
        set_error(error_message, nodedef + " requires vector4 input '" + input_name + "'");
        return finish(false);
      }
      if (operand.HasConnectedSource()) {
        Link link;
        if (!read_vector4_output(
                operand, graph, &link, active_shaders, emitted_shaders, depth + 1, error_message))
        {
          return finish(false);
        }
        mix.links[input_name] = link;
      }
      else {
        pxr::GfVec4f value;
        if (!operand.Get(&value) || !color4_is_finite(value)) {
          set_error(error_message,
                    nodedef + " requires literal finite or connected vector4 input '" +
                        input_name + "'");
          return finish(false);
        }
        mix.vector4_inputs[input_name] = make_float4(value[0], value[1], value[2], value[3]);
      }
    }
    const pxr::UsdShadeInput factor = source_shader.GetInput(pxr::TfToken("mix"));
    if (!factor) {
      if (vector_factor) {
        mix.vector4_inputs["mix"] = zero_float4();
      }
      else {
        mix.inputs["mix"] = 0.0f;
      }
    }
    else if (factor.GetTypeName() !=
             (vector_factor ? pxr::SdfValueTypeNames->Float4 : pxr::SdfValueTypeNames->Float))
    {
      set_error(error_message,
                nodedef + " requires " + string(vector_factor ? "vector4" : "float") +
                    " input 'mix'");
      return finish(false);
    }
    else if (factor.HasConnectedSource()) {
      Link link;
      if (vector_factor) {
        if (!read_vector4_output(
                factor, graph, &link, active_shaders, emitted_shaders, depth + 1, error_message))
        {
          return finish(false);
        }
      }
      else {
        std::unordered_set<string> active_float_shaders;
        std::unordered_map<string, string> emitted_float_shaders;
        if (!read_float_output(factor,
                               graph,
                               &link,
                               &active_float_shaders,
                               &emitted_float_shaders,
                               depth + 1,
                               error_message))
        {
          return finish(false);
        }
      }
      mix.links["mix"] = link;
    }
    else if (vector_factor) {
      pxr::GfVec4f value;
      if (!factor.Get(&value) || !color4_is_finite(value)) {
        set_error(error_message,
                  nodedef + " requires literal finite or connected vector4 input 'mix'");
        return finish(false);
      }
      mix.vector4_inputs["mix"] = make_float4(value[0], value[1], value[2], value[3]);
    }
    else if (!factor.Get(&mix.inputs["mix"]) || !std::isfinite(mix.inputs["mix"])) {
      set_error(error_message,
                nodedef + " requires literal finite or connected float input 'mix'");
      return finish(false);
    }
    mix.outputs["out"] = Type::Vector4;
    *result = {mix.name, "out", Type::Vector4};
    emitted_shaders->emplace(shader_path, mix.name);
    graph->nodes.push_back(std::move(mix));
    return finish(true);
  }



  /* Registered NodeDefs read through the registry; unregistered ids fall
   * through to the chain below unchanged. */
  if (const ReaderHandlers *handlers = reader_registry().find(nodedef); handlers && handlers->read)
  {
    const ReadContext ctx{graph, depth, error_message, emitted_shaders, active_shaders, nullptr};
    if (!handlers->read(source_shader, nodedef, shader_path, Type::Vector4, ctx, result)) {
      return finish(false);
    }
    return finish(true);
  }



  set_error(
      error_message,
      "MaterialX Vector4 node '" + nodedef +
          "' is not a supported native Vector4 lowerer (only constants, attributes, "
          "contrast, combine/separate channel nodes, and float/bool/int conversion adapters are "
          "implemented)");
  return finish(false);
}

/**
 * Task 5: boolean exact-domain observation.
 *
 * Scoped to `ND_constant_boolean` only -- any other boolean-typed node
 * fails closed with a named boundary error. The literal value must be
 * exactly USD `bool` (`false`/`true`), authenticated as such by
 * `GetTypeName() == Bool`; there is no float/int coercion path.
 */

/* MaterialX 1.39.4 exact three-ID defaults; normalize reader IR only. */
bool inspect_convert3_sdk_default(const pxr::UsdShadeShader &shader,
                                  const string &nodedef,
                                  bool *is_default,
                                  string *error_message)
{
  const bool boolean_in = nodedef == convert_boolean_integer_id;
  const auto input_type = boolean_in ? pxr::SdfValueTypeNames->Bool : pxr::SdfValueTypeNames->Int;
  const auto output_type = nodedef == convert_integer_float_id ? pxr::SdfValueTypeNames->Float :
                           boolean_in                          ? pxr::SdfValueTypeNames->Int :
                                                                 pxr::SdfValueTypeNames->Bool;
  const auto input = shader.GetInput(pxr::TfToken("in"));
  const auto output = shader.GetOutput(pxr::TfToken("out"));
  *is_default = false;
  if ((input && input.GetTypeName() != input_type) || !output ||
      output.GetTypeName() != output_type || shader.GetOutputs().size() != 1 ||
      shader.GetInputs().size() != size_t(input ? 1 : 0))
  {
    set_error(error_message, nodedef + " requires its exact SDK input/output types and roles");
    return false;
  }
  if (!input) {
    *is_default = true;
    return true;
  }
  const auto attr = input.GetAttr();
  pxr::SdfPathVector connections;
  const bool resolved = attr.GetConnections(&connections);
  if (attr.GetNumTimeSamples() != 0 || (!resolved && attr.HasAuthoredConnections()) ||
      (!connections.empty() && (connections.size() != 1 || !input.HasConnectedSource())))
  {
    set_error(error_message, nodedef + " has time samples or an invalid input connection");
    return false;
  }
  if (attr.HasAuthoredValueOpinion()) {
    pxr::VtValue value;
    if (!attr.Get(&value)) {
      set_error(error_message, nodedef + " has a blocked input value");
      return false;
    }
  }
  *is_default = !attr.HasAuthoredValueOpinion() && connections.empty();
  return true;
}

/* MaterialX 1.39.4 Bool/Int scalar-to-Vector2/Vector3 converters declare a
 * zero default. Normalize only an absent or typed-unvalued operand in reader
 * IR; authored malformed values and invalid connections remain errors. */
bool inspect_convert_vector_sdk_default(const pxr::UsdShadeShader &shader,
                                        const string &nodedef,
                                        bool *is_default,
                                        string *error_message)
{
  const bool vector2 = nodedef == convert_boolean_vector2_id ||
                       nodedef == convert_integer_vector2_id;
  const bool vector3 = nodedef == convert_boolean_vector3_id ||
                       nodedef == convert_integer_vector3_id;
  if (!vector2 && !vector3) {
    set_error(error_message, nodedef + " is not a supported scalar-to-vector converter");
    return false;
  }
  const bool boolean_in = nodedef == convert_boolean_vector2_id ||
                          nodedef == convert_boolean_vector3_id;
  const auto input_type = boolean_in ? pxr::SdfValueTypeNames->Bool : pxr::SdfValueTypeNames->Int;
  const auto input = shader.GetInput(pxr::TfToken("in"));
  const auto output = shader.GetOutput(pxr::TfToken("out"));
  *is_default = false;
  if ((input && input.GetTypeName() != input_type) || !output ||
      (vector2 ? output.GetTypeName() != pxr::SdfValueTypeNames->Float2 :
                 !is_usd_vector3_type(output.GetTypeName())) ||
      shader.GetOutputs().size() != 1 || shader.GetInputs().size() != size_t(input ? 1 : 0))
  {
    set_error(error_message, nodedef + " requires its exact SDK input/output types and roles");
    return false;
  }
  if (!input) {
    *is_default = true;
    return true;
  }
  const auto attr = input.GetAttr();
  pxr::SdfPathVector connections;
  const bool resolved = attr.GetConnections(&connections);
  if (attr.GetNumTimeSamples() != 0 || (!resolved && attr.HasAuthoredConnections()) ||
      (!connections.empty() && (connections.size() != 1 || !input.HasConnectedSource())))
  {
    set_error(error_message, nodedef + " has time samples or an invalid input connection");
    return false;
  }
  if (attr.HasAuthoredValueOpinion() && connections.empty()) {
    pxr::VtValue value;
    if (!attr.Get(&value)) {
      set_error(error_message, nodedef + " has a blocked input value");
      return false;
    }
  }
  *is_default = !attr.HasAuthoredValueOpinion() && connections.empty();
  return true;
}

bool read_boolean_output(const pxr::UsdShadeInput &input,
                         Graph *graph,
                         Link *result,
                         std::unordered_set<string> *active_shaders,
                         std::unordered_map<string, string> *emitted_shaders,
                         const int depth,
                         string *error_message,
                         const pxr::UsdShadeOutput *selected)
{
  if (depth > 64) {
    set_error(error_message, "MaterialX Boolean graph nesting exceeds maximum depth");
    return false;
  }
  if (selected ? selected->GetTypeName() != pxr::SdfValueTypeNames->Bool :
                 (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Bool))
  {
    set_error(error_message, "MaterialX Boolean input must use Bool");
    return false;
  }

  pxr::UsdShadeShader source_shader;
  Link dot_literal;
  if (selected ?
          !selected_value_source_eliding_identity_dot(
              *selected, Type::Boolean, graph, &dot_literal, &source_shader, error_message) :
          !read_value_source_eliding_identity_dot(
              input, Type::Boolean, graph, &dot_literal, &source_shader, error_message))
  {
    return false;
  }
  if (!dot_literal.source_node.empty()) {
    *result = dot_literal;
    return true;
  }
  const string shader_path = source_shader.GetPath().GetString();
  if (const auto emitted = emitted_shaders->find(shader_path); emitted != emitted_shaders->end()) {
    *result = {emitted->second, "out", Type::Boolean};
    return true;
  }
  if (!active_shaders->insert(shader_path).second) {
    set_error(error_message, "MaterialX Boolean graph connection is cyclic");
    return false;
  }
  const auto finish = [&](const bool success) {
    active_shaders->erase(shader_path);
    return success;
  };

  pxr::TfToken source_id;
  source_shader.GetShaderId(&source_id);
  const string nodedef = source_id.GetString();

  if (nodedef == open_pbr_to_standard_surface_id) {
    const string output_name = selected ? selected->GetBaseName().GetString() :
                                          connected_source_output_name(input);
    return finish(read_open_pbr_to_standard_surface_output(source_shader,
                                                           output_name,
                                                           graph,
                                                           result,
                                                           active_shaders,
                                                           nullptr,
                                                           nullptr,
                                                           emitted_shaders,
                                                           depth,
                                                           error_message));
  }

  if (nodedef == standard_surface_to_open_pbr_id) {
    const string output_name = selected ? selected->GetBaseName().GetString() :
                                          connected_source_output_name(input);
    return finish(read_standard_surface_to_open_pbr_output(source_shader,
                                                           output_name,
                                                           graph,
                                                           result,
                                                           active_shaders,
                                                           nullptr,
                                                           nullptr,
                                                           emitted_shaders,
                                                           depth,
                                                           error_message));
  }

  /* Registered NodeDefs read through the registry; unregistered ids fall
   * through to the chain below unchanged. */
  if (const ReaderHandlers *handlers = reader_registry().find(nodedef); handlers && handlers->read)
  {
    const ReadContext ctx{graph, depth, error_message, emitted_shaders, active_shaders, nullptr};
    if (!handlers->read(source_shader, nodedef, shader_path, Type::Boolean, ctx, result)) {
      return finish(false);
    }
    return finish(true);
  }


  set_error(error_message,
            "MaterialX Boolean node '" + nodedef +
                "' is not a supported native Boolean lowerer (ND_constant_boolean and "
                "integer-to-boolean convert are "
                "implemented)");
  return finish(false);
}

/* MaterialX Int32 add: two's-complement wrap of the exact sum (batch 38). */
bool integer_add_wrap(const int a, const int b, int *result)
{
  const uint32_t bits = uint32_t(a) + uint32_t(b);
  *result = int32_t(bits);
  return true;
}

/* Exact Int32 constant fold of a result arm that is a literal or a direct static
 * ND_constant_integer (lineage: native-windows private-host reader c8ee21c3). */
bool read_integer_b_constant_arm(const pxr::UsdShadeInput &input,
                                 const string &nodedef,
                                 const char *name,
                                 int *value,
                                 string *error_message)
{
  if (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Int) {
    set_error(error_message, nodedef + " requires typed integer input '" + name + "'");
    return false;
  }
  if (!input.HasConnectedSource()) {
    if (composed_connection_count(input.GetAttr()) != 0 || !input.Get(value)) {
      set_error(error_message,
                nodedef + " requires literal or constant integer input '" + name + "'");
      return false;
    }
    return true;
  }
  pxr::UsdShadeShader producer;
  if (!connected_shader(input, constant_integer_id, &producer, error_message)) {
    return false;
  }
  const pxr::UsdShadeInput literal = producer.GetInput(pxr::TfToken("value"));
  const pxr::UsdShadeOutput out = producer.GetOutput(pxr::TfToken("out"));
  if (!literal || literal.GetTypeName() != pxr::SdfValueTypeNames->Int ||
      literal.GetAttr().GetNumTimeSamples() != 0 || literal.HasConnectedSource() ||
      composed_connection_count(literal.GetAttr()) != 0 || !literal.Get(value) ||
      producer.GetInputs().size() != 1 || producer.GetOutputs().size() != 1 || !out ||
      out.GetTypeName() != pxr::SdfValueTypeNames->Int)
  {
    set_error(error_message, nodedef + " requires exact ND_constant_integer arm '" + name + "'");
    return false;
  }
  return true;
}

/* Connected color4 range/remap operand (bound or gamma): a Color4 link, or a
 * Float link for the FA scalar-bound variants (batch 38). */

/* ND_hsvadjust_color3/color4 'amount' connected to a vector3 producer: the
 * hue offset / saturation / value multipliers are read at shader evaluation
 * (lineage: certified private host 8191182a norm2-bf4-v2). Leaves the node
 * untouched when 'amount' is not connected. */


/**
 * Task 5: integer exact-domain observation.
 *
 * Scoped to `ND_constant_integer` only. MaterialX's `integer` domain is a
 * full signed 32-bit int -- no value-range restriction is applied beyond
 * authenticating the literal USD `Int` type; every int32 value is valid.
 */
bool read_integer_output(const pxr::UsdShadeInput &input,
                         Graph *graph,
                         Link *result,
                         std::unordered_set<string> *active_shaders,
                         std::unordered_map<string, string> *emitted_shaders,
                         const int depth,
                         string *error_message,
                         const pxr::UsdShadeOutput *selected)
{
  if (depth > 64) {
    set_error(error_message, "MaterialX Integer graph nesting exceeds maximum depth");
    return false;
  }
  if (selected ? selected->GetTypeName() != pxr::SdfValueTypeNames->Int :
                 (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Int))
  {
    set_error(error_message, "MaterialX Integer input must use Int");
    return false;
  }

  pxr::UsdShadeShader source_shader;
  Link dot_literal;
  if (selected ?
          !selected_value_source_eliding_identity_dot(
              *selected, Type::Integer, graph, &dot_literal, &source_shader, error_message) :
          !read_value_source_eliding_identity_dot(
              input, Type::Integer, graph, &dot_literal, &source_shader, error_message))
  {
    return false;
  }
  if (!dot_literal.source_node.empty()) {
    *result = dot_literal;
    return true;
  }
  const string shader_path = source_shader.GetPath().GetString();
  if (const auto emitted = emitted_shaders->find(shader_path); emitted != emitted_shaders->end()) {
    *result = {emitted->second, "out", Type::Integer};
    return true;
  }
  if (!active_shaders->insert(shader_path).second) {
    set_error(error_message, "MaterialX Integer graph connection is cyclic");
    return false;
  }
  const auto finish = [&](const bool success) {
    active_shaders->erase(shader_path);
    return success;
  };

  pxr::TfToken source_id;
  source_shader.GetShaderId(&source_id);
  const string nodedef = source_id.GetString();

  /* Registered NodeDefs read through the registry; unregistered ids fall
   * through to the chain below unchanged. */
  if (const ReaderHandlers *handlers = reader_registry().find(nodedef); handlers && handlers->read)
  {
    const ReadContext ctx{graph, depth, error_message, emitted_shaders, active_shaders, nullptr};
    if (!handlers->read(source_shader, nodedef, shader_path, Type::Integer, ctx, result)) {
      return finish(false);
    }
    return finish(true);
  }


  set_error(error_message,
            "MaterialX Integer node '" + nodedef +
                "' is not a supported native Integer lowerer (ND_constant_integer, literal "
                "integer math, and bool/int converts are "
                "implemented)");
  return finish(false);
}

/**
 * Task 6: matrix boundary, Matrix33 side.
 *
 * Scoped to `ND_constant_matrix33` only. USD's `Matrix3d` is double
 * precision; components are narrowed to float for IR storage, consistent
 * with the rest of this float-based IR/renderer (the same precision
 * policy already implicit for every other numeric type here) -- not a
 * lossy semantic re-encoding.
 */
bool read_matrix33_output(const pxr::UsdShadeInput &input,
                          Graph *graph,
                          Link *result,
                          std::unordered_set<string> *active_shaders,
                          std::unordered_map<string, string> *emitted_shaders,
                          const int depth,
                          string *error_message,
                          const pxr::UsdShadeOutput *selected)
{
  if (depth > 64) {
    set_error(error_message, "MaterialX Matrix33 graph nesting exceeds maximum depth");
    return false;
  }
  if (selected ? selected->GetTypeName() != pxr::SdfValueTypeNames->Matrix3d :
                 (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Matrix3d))
  {
    set_error(error_message, "MaterialX Matrix33 input must use Matrix3d");
    return false;
  }

  pxr::UsdShadeShader source_shader;
  if (selected) {
    source_shader = pxr::UsdShadeShader(selected->GetPrim());
    if (!source_shader) {
      set_error(error_message,
                "Selected output does not belong to a shader: " +
                    selected->GetAttr().GetPath().GetString());
      return false;
    }
  }
  else if (!connected_shader(input, nullptr, &source_shader, error_message)) {
    return false;
  }
  IdentityDotResolution dot_resolution;
  bool literal_dot = false;
  pxr::TfToken dot_source_id;
  if (source_shader.GetShaderId(&dot_source_id) && dot_source_id.GetString() == dot_matrix33_id) {
    if (!resolve_identity_dot(source_shader,
                              dot_matrix33_id,
                              selected ? selected->GetTypeName() : input.GetTypeName(),
                              &dot_resolution,
                              error_message))
    {
      return false;
    }
    literal_dot = dot_resolution.is_literal;
    if (!literal_dot) {
      source_shader = dot_resolution.shader;
    }
  }
  const string shader_path = source_shader.GetPath().GetString();
  if (const auto emitted = emitted_shaders->find(shader_path); emitted != emitted_shaders->end()) {
    *result = {emitted->second, "out", Type::Matrix33};
    return true;
  }
  if (!active_shaders->insert(shader_path).second) {
    set_error(error_message, "MaterialX Matrix33 graph connection is cyclic");
    return false;
  }
  const auto finish = [&](const bool success) {
    active_shaders->erase(shader_path);
    return success;
  };

  pxr::TfToken source_id;
  source_shader.GetShaderId(&source_id);
  const string nodedef = source_id.GetString();

  /* The matrix33 dot/constant READER branch STAYS: it consumes the chain's
   * literal-dot resolution prologue state (literal_dot), which the registry
   * hook cannot pass (separate3_color3 precedent). Its lowering moved to
   * lower_logic.cpp. */
  if (nodedef == constant_matrix33_id || literal_dot) {
    const pxr::UsdShadeInput value_input = source_shader.GetInput(pxr::TfToken("value"));
    const size_t input_count = source_shader.GetInputs().size();
    const size_t output_count = source_shader.GetOutputs().size();
    pxr::GfMatrix3d literal(1.0);
    if (literal_dot && !dot_resolution.is_default &&
        (dot_resolution.literal.GetNumTimeSamples() != 0 || !dot_resolution.literal.Get(&literal)))
    {
      set_error(error_message, string(dot_matrix33_id) + " requires a static literal 'in' input");
      return finish(false);
    }
    if (!literal_dot &&
        ((value_input && (value_input.GetTypeName() != pxr::SdfValueTypeNames->Matrix3d ||
                          value_input.HasConnectedSource() || !value_input.Get(&literal))) ||
         input_count != size_t(value_input ? 1 : 0) || output_count != 1 ||
         !source_shader.GetOutput(pxr::TfToken("out")) ||
         source_shader.GetOutput(pxr::TfToken("out")).GetTypeName() !=
             pxr::SdfValueTypeNames->Matrix3d))
    {
      set_error(error_message, "ND_constant_matrix33 requires a literal 'value' input");
      return finish(false);
    }
    std::array<float, 9> value{};
    for (int row = 0; row < 3; row++) {
      for (int col = 0; col < 3; col++) {
        const double component = literal[row][col];
        if (!std::isfinite(component)) {
          set_error(error_message, "ND_constant_matrix33 requires a finite literal 'value'");
          return finish(false);
        }
        value[size_t(row * 3 + col)] = float(component);
      }
    }
    Node constant;
    constant.name = unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    constant.nodedef = constant_matrix33_id;
    constant.matrix33_inputs["value"] = value;
    constant.outputs["out"] = Type::Matrix33;
    *result = {constant.name, "out", Type::Matrix33};
    emitted_shaders->emplace(shader_path, constant.name);
    graph->nodes.push_back(std::move(constant));
    return finish(true);
  }

  /* Conditionals/switch family branches that STAY: they sit above this
   * chain's registry hook, so their matrix reads keep dispatching here;
   * the rest of the family reads in read_conditionals.cpp. */
  if (is_switch(nodedef) && switch_output_type(nodedef) == Type::Matrix33) {
    Node switch_node;
    switch_node.name = unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    switch_node.nodedef = nodedef;
    if (!read_literal_switch_output(
            source_shader, nodedef, Type::Matrix33, graph, &switch_node, error_message))
    {
      return finish(false);
    }
    *result = {switch_node.name, "out", Type::Matrix33};
    emitted_shaders->emplace(shader_path, switch_node.name);
    graph->nodes.push_back(std::move(switch_node));
    return finish(true);
  }

  if (is_matrix33_conditional(nodedef) ||
      (is_integer_predicate_conditional(nodedef) &&
       integer_predicate_conditional_output_type(nodedef) == Type::Matrix33) ||
      (is_boolean_predicate_conditional(nodedef) &&
       boolean_predicate_conditional_output_type(nodedef) == Type::Matrix33))
  {
    Node conditional;
    conditional.name = unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    conditional.nodedef = nodedef;
    if (is_matrix33_conditional(nodedef)) {
      for (const char *name : {"value1", "value2"}) {
        const pxr::UsdShadeInput operand = source_shader.GetInput(pxr::TfToken(name));
        if (!operand || operand.GetTypeName() != pxr::SdfValueTypeNames->Float ||
            operand.HasConnectedSource() || !operand.Get(&conditional.inputs[name]) ||
            !std::isfinite(conditional.inputs.at(name)))
        {
          set_error(error_message,
                    nodedef + " requires literal finite float input '" + name + "'");
          return finish(false);
        }
      }
    }
    else if (is_integer_predicate_conditional(nodedef)) {
      if (!read_integer_predicate_operands(source_shader, nodedef, &conditional, error_message)) {
        return finish(false);
      }
    }
    else {
      for (const char *name : {"value1", "value2"}) {
        const pxr::UsdShadeInput operand = source_shader.GetInput(pxr::TfToken(name));
        bool value = false;
        if (!operand || operand.GetTypeName() != pxr::SdfValueTypeNames->Bool ||
            operand.HasConnectedSource() || !operand.Get(&value))
        {
          set_error(error_message, nodedef + " requires literal boolean input '" + name + "'");
          return finish(false);
        }
        conditional.int_inputs[name] = value ? 1 : 0;
      }
    }
    for (const char *name : {"in1", "in2"}) {
      if (!read_matrix33_conditional_operand(source_shader,
                                             nodedef,
                                             name,
                                             graph,
                                             &conditional,
                                             active_shaders,
                                             emitted_shaders,
                                             depth,
                                             error_message))
      {
        return finish(false);
      }
    }
    if (!source_shader.GetOutput(pxr::TfToken("out")) ||
        source_shader.GetOutput(pxr::TfToken("out")).GetTypeName() !=
            pxr::SdfValueTypeNames->Matrix3d)
    {
      set_error(error_message, nodedef + " requires Matrix3d 'out' output");
      return finish(false);
    }
    conditional.outputs["out"] = Type::Matrix33;
    *result = {conditional.name, "out", Type::Matrix33};
    emitted_shaders->emplace(shader_path, conditional.name);
    graph->nodes.push_back(std::move(conditional));
    return finish(true);
  }



  /* Registered NodeDefs read through the registry; unregistered ids fall
   * through to the chain tail below unchanged. */
  if (const ReaderHandlers *handlers = reader_registry().find(nodedef); handlers && handlers->read)
  {
    const ReadContext ctx{graph, depth, error_message, emitted_shaders, active_shaders, nullptr};
    if (!handlers->read(source_shader, nodedef, shader_path, Type::Matrix33, ctx, result)) {
      return finish(false);
    }
    return finish(true);
  }

  set_error(error_message,
            "MaterialX Matrix33 node '" + nodedef +
                "' is not a supported native Matrix33 lowerer (only ND_constant_matrix33, literal "
                "matrix conditionals, and literal matrix arithmetic are "
                "implemented)");
  return finish(false);
}

/**
 * Task 6: matrix boundary, Matrix44 side.
 *
 * Scoped to `ND_constant_matrix44` only, and further scoped to genuinely
 * affine matrices: Cycles' native `Transform` device representation
 * (see graph.cpp's `lower()`) is an affine 4x3 -- it has no native slot
 * for a non-{0,0,0,1} last row. Rather than silently drop that row (a
 * lossy truncation the design spec explicitly forbids -- "determinant or
 * color encodings are not equivalent") a non-affine literal is rejected
 * here as an explicit, honest boundary.
 */
bool full16_inverse(const std::array<float, 16> &m, std::array<float, 16> *out);

bool read_matrix44_output(const pxr::UsdShadeInput &input,
                          Graph *graph,
                          Link *result,
                          std::unordered_set<string> *active_shaders,
                          std::unordered_map<string, string> *emitted_shaders,
                          const int depth,
                          string *error_message,
                          const pxr::UsdShadeOutput *selected)
{
  if (depth > 64) {
    set_error(error_message, "MaterialX Matrix44 graph nesting exceeds maximum depth");
    return false;
  }
  if (selected ? selected->GetTypeName() != pxr::SdfValueTypeNames->Matrix4d :
                 (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Matrix4d))
  {
    set_error(error_message, "MaterialX Matrix44 input must use Matrix4d");
    return false;
  }

  pxr::UsdShadeShader source_shader;
  if (selected) {
    source_shader = pxr::UsdShadeShader(selected->GetPrim());
    if (!source_shader) {
      set_error(error_message,
                "Selected output does not belong to a shader: " +
                    selected->GetAttr().GetPath().GetString());
      return false;
    }
  }
  else if (!connected_shader(input, nullptr, &source_shader, error_message)) {
    return false;
  }
  IdentityDotResolution dot_resolution;
  bool literal_dot = false;
  pxr::TfToken dot_source_id;
  if (source_shader.GetShaderId(&dot_source_id) && dot_source_id.GetString() == dot_matrix44_id) {
    if (!resolve_identity_dot(source_shader,
                              dot_matrix44_id,
                              selected ? selected->GetTypeName() : input.GetTypeName(),
                              &dot_resolution,
                              error_message))
    {
      return false;
    }
    literal_dot = dot_resolution.is_literal;
    if (!literal_dot) {
      source_shader = dot_resolution.shader;
    }
  }
  const string shader_path = source_shader.GetPath().GetString();
  if (const auto emitted = emitted_shaders->find(shader_path); emitted != emitted_shaders->end()) {
    *result = {emitted->second, "out", Type::Matrix44};
    return true;
  }
  if (!active_shaders->insert(shader_path).second) {
    set_error(error_message, "MaterialX Matrix44 graph connection is cyclic");
    return false;
  }
  const auto finish = [&](const bool success) {
    active_shaders->erase(shader_path);
    return success;
  };

  pxr::TfToken source_id;
  source_shader.GetShaderId(&source_id);
  const string nodedef = source_id.GetString();

  if (nodedef == constant_matrix44_id && !literal_dot) {
    /* Batch 11 (b9x K0/V0): ND_constant_matrix44 is the identity on its
     * 'value'; a connected value (constant-of-constant, creatematrix, ...)
     * forwards that Matrix44 source unchanged. */
    const pxr::UsdShadeInput value_input = source_shader.GetInput(pxr::TfToken("value"));
    if (value_input && value_input.GetTypeName() == pxr::SdfValueTypeNames->Matrix4d &&
        value_input.HasConnectedSource() && source_shader.GetInputs().size() == 1)
    {
      if (!read_matrix44_output(value_input,
                                graph,
                                result,
                                active_shaders,
                                emitted_shaders,
                                depth + 1,
                                error_message))
      {
        return finish(false);
      }
      emitted_shaders->emplace(shader_path, result->source_node);
      return finish(true);
    }
  }
  /* The matrix44 dot/constant READER branch STAYS: same literal-dot
   * prologue dependency as the matrix33 branch; lowering moved to
   * lower_logic.cpp. */
  if (nodedef == constant_matrix44_id || literal_dot) {
    const pxr::UsdShadeInput value_input = source_shader.GetInput(pxr::TfToken("value"));
    const size_t input_count = source_shader.GetInputs().size();
    const size_t output_count = source_shader.GetOutputs().size();
    pxr::GfMatrix4d literal(1.0);
    if (literal_dot && !dot_resolution.is_default &&
        (dot_resolution.literal.GetNumTimeSamples() != 0 || !dot_resolution.literal.Get(&literal)))
    {
      set_error(error_message, string(dot_matrix44_id) + " requires a static literal 'in' input");
      return finish(false);
    }
    if (!literal_dot &&
        ((value_input && (value_input.GetTypeName() != pxr::SdfValueTypeNames->Matrix4d ||
                          value_input.HasConnectedSource() || !value_input.Get(&literal))) ||
         input_count != size_t(value_input ? 1 : 0) || output_count != 1 ||
         !source_shader.GetOutput(pxr::TfToken("out")) ||
         source_shader.GetOutput(pxr::TfToken("out")).GetTypeName() !=
             pxr::SdfValueTypeNames->Matrix4d))
    {
      set_error(error_message, "ND_constant_matrix44 requires a literal 'value' input");
      return finish(false);
    }
    std::array<float, 16> value{};
    for (int row = 0; row < 4; row++) {
      for (int col = 0; col < 4; col++) {
        const double component = literal[row][col];
        if (!std::isfinite(component)) {
          set_error(error_message, "ND_constant_matrix44 requires a finite literal 'value'");
          return finish(false);
        }
        value[size_t(row * 4 + col)] = float(component);
      }
    }
    /* Last COLUMN, not last row -- see read_matrix44_input(). The boundary is
     * real; it was just being drawn across the translation instead of the
     * projective component. A projective constant feeding
     * ND_transformmatrix_vector4 (directly or through ND_invertmatrix_matrix44
     * and other full16 arithmetic) is folded into that consumer's literal by
     * fold_full16_matrix44_input() before this route is reached. */
    if (value[3] != 0.0f || value[7] != 0.0f || value[11] != 0.0f || value[15] != 1.0f) {
      set_error(
          error_message,
          "ND_constant_matrix44 is not affine (last column is not {0, 0, 0, 1}) -- no native "
          "Cycles device representation exists for a general projective Matrix44; this is "
          "an honest boundary, not a truncation");
      return finish(false);
    }
    Node constant;
    constant.name = unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    constant.nodedef = constant_matrix44_id;
    constant.matrix44_inputs["value"] = value;
    constant.outputs["out"] = Type::Matrix44;
    *result = {constant.name, "out", Type::Matrix44};
    emitted_shaders->emplace(shader_path, constant.name);
    graph->nodes.push_back(std::move(constant));
    return finish(true);
  }

  /* Conditionals/switch family branches that STAY: they sit above this
   * chain's registry hook, so their matrix reads keep dispatching here;
   * the rest of the family reads in read_conditionals.cpp. */
  if (is_switch(nodedef) && switch_output_type(nodedef) == Type::Matrix44) {
    Node switch_node;
    switch_node.name = unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    switch_node.nodedef = nodedef;
    if (!read_literal_switch_output(
            source_shader, nodedef, Type::Matrix44, graph, &switch_node, error_message))
    {
      return finish(false);
    }
    *result = {switch_node.name, "out", Type::Matrix44};
    emitted_shaders->emplace(shader_path, switch_node.name);
    graph->nodes.push_back(std::move(switch_node));
    return finish(true);
  }

  if (is_matrix44_conditional(nodedef) ||
      (is_integer_predicate_conditional(nodedef) &&
       integer_predicate_conditional_output_type(nodedef) == Type::Matrix44) ||
      (is_boolean_predicate_conditional(nodedef) &&
       boolean_predicate_conditional_output_type(nodedef) == Type::Matrix44))
  {
    Node conditional;
    conditional.name = unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    conditional.nodedef = nodedef;
    if (is_matrix44_conditional(nodedef)) {
      for (const char *name : {"value1", "value2"}) {
        const pxr::UsdShadeInput operand = source_shader.GetInput(pxr::TfToken(name));
        if (!operand || operand.GetTypeName() != pxr::SdfValueTypeNames->Float ||
            operand.HasConnectedSource() || !operand.Get(&conditional.inputs[name]) ||
            !std::isfinite(conditional.inputs.at(name)))
        {
          set_error(error_message,
                    nodedef + " requires literal finite float input '" + name + "'");
          return finish(false);
        }
      }
    }
    else if (is_integer_predicate_conditional(nodedef)) {
      if (!read_integer_predicate_operands(source_shader, nodedef, &conditional, error_message)) {
        return finish(false);
      }
    }
    else {
      for (const char *name : {"value1", "value2"}) {
        const pxr::UsdShadeInput operand = source_shader.GetInput(pxr::TfToken(name));
        bool value = false;
        if (!operand || operand.GetTypeName() != pxr::SdfValueTypeNames->Bool ||
            operand.HasConnectedSource() || !operand.Get(&value))
        {
          set_error(error_message, nodedef + " requires literal boolean input '" + name + "'");
          return finish(false);
        }
        conditional.int_inputs[name] = value ? 1 : 0;
      }
    }
    for (const char *name : {"in1", "in2"}) {
      if (!read_matrix44_conditional_operand(source_shader,
                                             nodedef,
                                             name,
                                             graph,
                                             &conditional,
                                             active_shaders,
                                             emitted_shaders,
                                             depth,
                                             error_message))
      {
        return finish(false);
      }
    }
    if (!source_shader.GetOutput(pxr::TfToken("out")) ||
        source_shader.GetOutput(pxr::TfToken("out")).GetTypeName() !=
            pxr::SdfValueTypeNames->Matrix4d)
    {
      set_error(error_message, nodedef + " requires Matrix4d 'out' output");
      return finish(false);
    }
    conditional.outputs["out"] = Type::Matrix44;
    *result = {conditional.name, "out", Type::Matrix44};
    emitted_shaders->emplace(shader_path, conditional.name);
    graph->nodes.push_back(std::move(conditional));
    return finish(true);
  }



  /* Registered NodeDefs read through the registry; unregistered ids fall
   * through to the chain tail below unchanged. */
  if (const ReaderHandlers *handlers = reader_registry().find(nodedef); handlers && handlers->read)
  {
    const ReadContext ctx{graph, depth, error_message, emitted_shaders, active_shaders, nullptr};
    if (!handlers->read(source_shader, nodedef, shader_path, Type::Matrix44, ctx, result)) {
      return finish(false);
    }
    return finish(true);
  }

  set_error(error_message,
            "MaterialX Matrix44 node '" + nodedef +
                "' is not a supported native Matrix44 lowerer (only ND_constant_matrix44, literal "
                "matrix conditionals, and literal matrix arithmetic are "
                "implemented)");
  return finish(false);
}

/* Builds the real ND_UsdUVTexture(_23) -> Cycles graph shared by the color4 ("rgba")
 * and color3 ("rgb") readers below: an ND_image_color4 node (file/st/fallback wired to
 * file/texcoord/default, exactly like the existing ND_image_color4 lowerer) optionally
 * followed by an ND_multiply_color4 (for a non-identity 'scale') and an ND_add_color4
 * (for a non-zero 'bias') -- see the usd_uv_texture_id / usd_uv_texture_23_id comment
 * above for the real nodedef/nodegraph this mirrors. Fails closed for anything this
 * delivery phase does not faithfully reproduce: any input this nodedef does not
 * declare, a non-literal (connected) fallback/scale/bias (all three read as literal
 * uniform-frequency values here, matching this reader's other image_* conventions), or
 * a non-default wrapS/wrapT addressing mode (the existing ND_image_color4 Cycles
 * lowering has no addressing-mode control to wire one to) -- rather than silently
 * substituting a wrong or constant value. In particular 'st' is always read through
 * read_vector2_output(), the same real per-fragment UV path ND_image_color4 already
 * uses, so a wired place2d (or any other) UV source is genuinely honored instead of
 * being dropped in favor of a constant UV -- the failure mode root-caused in
 * docs/findings/materialx/place2d-cycles-ovrtx-disagreement.md. */
bool compose_usd_uv_texture_color4(const pxr::UsdShadeShader &source_shader,
                                   const string &nodedef,
                                   const string &shader_path,
                                   Graph *graph,
                                   Link *result,
                                   const int depth,
                                   string *error_message)
{
  for (const pxr::UsdShadeInput &texture_input : source_shader.GetInputs()) {
    const string name = texture_input.GetBaseName().GetString();
    if (name != "file" && name != "st" && name != "wrapS" && name != "wrapT" &&
        name != "fallback" && name != "scale" && name != "bias")
    {
      set_error(error_message, nodedef + " has no supported Cycles control: " + name);
      return false;
    }
  }

  /* Batch 16: an unvalued or empty file is the NG image's empty filename,
   * which returns its default (the fallback); scale and bias still apply. */
  bool empty_file = false;
  if (!read_image_sdk_empty_filename(source_shader, nodedef, &empty_file, error_message)) {
    return false;
  }
  string file_path;
  if (!empty_file) {
    if (!read_filename_value_input(source_shader.GetInput(pxr::TfToken("file")),
                                   nodedef,
                                   "file",
                                   &file_path,
                                   error_message))
    {
      return false;
    }
    if (file_path.empty() || path_is_relative(file_path) || !path_is_file(file_path) ||
        path_file_size(file_path) == 0)
    {
      set_error(error_message, nodedef + " file asset is unavailable or invalid");
      return false;
    }
  }

  /* Batch 16: the NG passes wrapS/wrapT to the image's u/vaddressmode.
   * periodic, clamp and mirror are Cycles REPEAT, EXTEND and MIRROR; Cycles
   * has one extension per image, so the two must match. "black" (a border
   * colour) stays refused. */
  string wrap_mode = "periodic";
  for (const char *wrap_name : {"wrapS", "wrapT"}) {
    const pxr::UsdShadeInput wrap_input = source_shader.GetInput(pxr::TfToken(wrap_name));
    string wrap_value = "periodic";
    if (wrap_input &&
        (wrap_input.GetTypeName() != pxr::SdfValueTypeNames->String ||
         wrap_input.HasConnectedSource() || wrap_input.GetAttr().GetNumTimeSamples() != 0 ||
         (wrap_input.GetAttr().HasAuthoredValueOpinion() && !wrap_input.Get(&wrap_value)) ||
         (wrap_value != "periodic" && wrap_value != "clamp" && wrap_value != "mirror")))
    {
      set_error(error_message,
                nodedef + " supports only a literal periodic, clamp or mirror " +
                    string(wrap_name) + " addressing mode");
      return false;
    }
    if (string(wrap_name) == "wrapT" && wrap_value != wrap_mode) {
      set_error(error_message, nodedef + " requires matching wrapS/wrapT addressing modes");
      return false;
    }
    wrap_mode = wrap_value;
  }

  float4 fallback = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
  bool has_fallback = false;
  const pxr::UsdShadeInput fallback_input = source_shader.GetInput(pxr::TfToken("fallback"));
  if (fallback_input) {
    pxr::GfVec4f value;
    if (fallback_input.GetTypeName() != pxr::SdfValueTypeNames->Color4f ||
        fallback_input.HasConnectedSource() || !fallback_input.Get(&value) ||
        !color4_is_finite(value))
    {
      set_error(error_message, nodedef + " requires a literal finite color4 'fallback' input");
      return false;
    }
    fallback = make_float4(value[0], value[1], value[2], value[3]);
    has_fallback = true;
  }

  /* Batch 16: scale/bias are uniform in the NodeDef but may be connected to
   * a uniform producer (e.g. ND_constant_color4, b15x packet n K1); the NG
   * multiplies/adds them either way, so a connection feeds in2 directly. */
  const auto read_scale_or_bias = [&](const char *name,
                                      const float4 identity,
                                      float4 *literal,
                                      Link *link,
                                      bool *linked) -> bool {
    *literal = identity;
    *linked = false;
    const pxr::UsdShadeInput input = source_shader.GetInput(pxr::TfToken(name));
    if (!input) {
      return true;
    }
    if (input.GetTypeName() != pxr::SdfValueTypeNames->Color4f) {
      set_error(error_message, nodedef + " requires a color4 '" + string(name) + "' input");
      return false;
    }
    if (input.HasConnectedSource()) {
      std::unordered_set<string> active_color4_shaders;
      std::unordered_map<string, string> emitted_color4_shaders;
      if (!read_color4_output(input,
                              graph,
                              link,
                              &active_color4_shaders,
                              &emitted_color4_shaders,
                              depth + 1,
                              error_message))
      {
        return false;
      }
      *linked = true;
      return true;
    }
    pxr::GfVec4f value;
    if (!input.Get(&value) || !color4_is_finite(value)) {
      set_error(error_message,
                nodedef + " requires a literal finite color4 '" + string(name) + "' input");
      return false;
    }
    *literal = make_float4(value[0], value[1], value[2], value[3]);
    return true;
  };

  float4 scale;
  Link scale_link;
  bool scale_linked = false;
  float4 bias;
  Link bias_link;
  bool bias_linked = false;
  if (!read_scale_or_bias(
          "scale", make_float4(1.0f, 1.0f, 1.0f, 1.0f), &scale, &scale_link, &scale_linked) ||
      !read_scale_or_bias(
          "bias", make_float4(0.0f, 0.0f, 0.0f, 0.0f), &bias, &bias_link, &bias_linked))
  {
    return false;
  }

  Node image;
  image.name = unique_node_name(
      *graph, source_shader.GetPrim().GetName().GetString() + ".image", shader_path + ".image");
  if (empty_file) {
    image.nodedef = constant_color4_id;
    image.float4_inputs["value"] = fallback;
  }
  else {
    image.nodedef = image_color4_id;
    image.asset_inputs["file"] = file_path;
    if (has_fallback) {
      image.float4_inputs["default"] = fallback;
    }
    if (wrap_mode != "periodic") {
      image.string_inputs["addressmode"] = wrap_mode;
    }
  }
  image.outputs["out"] = Type::Color4;
  if (!empty_file) {
    std::unordered_set<string> active_vector2_shaders;
    if (!read_vector2_operand(source_shader,
                              nodedef,
                              "st",
                              graph,
                              &image,
                              &active_vector2_shaders,
                              depth + 1,
                              error_message))
    {
      return false;
    }
    if (const auto st = image.links.find("st"); st != image.links.end()) {
      image.links["texcoord"] = st->second;
      image.links.erase(st);
    }
    if (const auto st = image.vector2_inputs.find("st"); st != image.vector2_inputs.end()) {
      image.vector2_inputs["texcoord"] = st->second;
      image.vector2_inputs.erase(st);
    }
  }
  Link chain = {image.name, "out", Type::Color4};
  graph->nodes.push_back(std::move(image));

  if (scale_linked || scale.x != 1.0f || scale.y != 1.0f || scale.z != 1.0f || scale.w != 1.0f) {
    Node multiply;
    multiply.name = unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString() + ".scale", shader_path + ".scale");
    multiply.nodedef = multiply_color4_id;
    multiply.links["in1"] = chain;
    if (scale_linked) {
      multiply.links["in2"] = scale_link;
    }
    else {
      multiply.float4_inputs["in2"] = scale;
    }
    multiply.outputs["out"] = Type::Color4;
    chain = {multiply.name, "out", Type::Color4};
    graph->nodes.push_back(std::move(multiply));
  }

  if (bias_linked || bias.x != 0.0f || bias.y != 0.0f || bias.z != 0.0f || bias.w != 0.0f) {
    Node add;
    add.name = unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString() + ".bias", shader_path + ".bias");
    add.nodedef = add_color4_id;
    add.links["in1"] = chain;
    if (bias_linked) {
      add.links["in2"] = bias_link;
    }
    else {
      add.float4_inputs["in2"] = bias;
    }
    add.outputs["out"] = Type::Color4;
    chain = {add.name, "out", Type::Color4};
    graph->nodes.push_back(std::move(add));
  }

  *result = chain;
  return true;
}

bool read_color4_output(const pxr::UsdShadeInput &input,
                        Graph *graph,
                        Link *result,
                        std::unordered_set<string> *active_shaders,
                        std::unordered_map<string, string> *emitted_shaders,
                        const int depth,
                        string *error_message,
                        const pxr::UsdShadeOutput *selected)
{
  if (depth > 64) {
    set_error(error_message, "MaterialX Color4 graph nesting exceeds maximum depth");
    return false;
  }
  if (selected ? selected->GetTypeName() != pxr::SdfValueTypeNames->Color4f :
                 (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Color4f))
  {
    set_error(error_message, "MaterialX Color4 input must use Color4f");
    return false;
  }

  pxr::UsdShadeShader source_shader;
  Link dot_literal;
  if (selected ? !selected_value_source_eliding_identity_dot(
                     *selected, Type::Color4, graph, &dot_literal, &source_shader, error_message) :
                 !read_value_source_eliding_identity_dot(
                     input, Type::Color4, graph, &dot_literal, &source_shader, error_message))
  {
    return false;
  }
  if (!dot_literal.source_node.empty()) {
    *result = dot_literal;
    return true;
  }
  const string shader_path = source_shader.GetPath().GetString();
  if (const auto emitted = emitted_shaders->find(shader_path); emitted != emitted_shaders->end()) {
    *result = {emitted->second, "out", Type::Color4};
    return true;
  }
  if (!active_shaders->insert(shader_path).second) {
    set_error(error_message, "MaterialX Color4 graph connection is cyclic");
    return false;
  }
  const auto finish = [&](const bool success) {
    active_shaders->erase(shader_path);
    return success;
  };

  pxr::TfToken source_id;
  source_shader.GetShaderId(&source_id);
  const string nodedef = source_id.GetString();

  if (nodedef == blur_color4_id) {
    pxr::SdfValueTypeName value_type;
    if (!blur_id_type(nodedef, &value_type) ||
        !validate_degenerate_blur_shader(source_shader, nodedef, value_type, error_message))
    {
      return finish(false);
    }
    Node blur;
    blur.name = unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    blur.nodedef = nodedef;
    const pxr::UsdShadeInput blur_input = source_shader.GetInput(pxr::TfToken("in"));
    if (blur_input.HasConnectedSource()) {
      Link input_link;
      if (!read_color4_output(blur_input,
                              graph,
                              &input_link,
                              active_shaders,
                              emitted_shaders,
                              depth + 1,
                              error_message))
      {
        return finish(false);
      }
      blur.links["in"] = input_link;
    }
    else {
      pxr::GfVec4f value;
      if (!blur_input.Get(&value) || !color4_is_finite(value)) {
        set_error(error_message,
                  nodedef + " requires finite literal or connected color4 input 'in'");
        return finish(false);
      }
      blur.float4_inputs["in"] = make_float4(value[0], value[1], value[2], value[3]);
    }
    blur.inputs["size"] = 0.0f;
    blur.string_inputs["filtertype"] = "box";
    blur.outputs["out"] = Type::Color4;
    *result = {blur.name, "out", Type::Color4};
    emitted_shaders->emplace(shader_path, blur.name);
    graph->nodes.push_back(std::move(blur));
    return finish(true);
  }

  if (nodedef == gltf_colorimage_id) {
    const string source_output = selected ? selected->GetBaseName().GetString() :
                                            connected_source_output_name(input);
    if (source_output != "outa") {
      set_error(error_message,
                string(gltf_colorimage_id) + " selected unsupported Color4 output '" +
                    source_output + "'");
      return finish(false);
    }
    Link colorimage;
    if (!compose_gltf_colorimage_color4(
            source_shader, shader_path, graph, &colorimage, depth, error_message))
    {
      return finish(false);
    }
    *result = colorimage;
    emitted_shaders->emplace(shader_path, colorimage.source_node);
    return finish(true);
  }

  if (nodedef == gltf_image_color4_id) {
    GltfImageFactor factor;
    if (!read_gltf_image_factor(source_shader,
                                nodedef,
                                pxr::SdfValueTypeNames->Color4f,
                                graph,
                                depth,
                                &factor,
                                error_message))
    {
      return finish(false);
    }
    Link texcoord;
    if (!read_gltf_texture_texcoord(
            source_shader, nodedef, shader_path, graph, &texcoord, depth, error_message))
    {
      return finish(false);
    }
    Node image;
    image.name = unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    image.nodedef = image_color4_id;
    image.outputs["out"] = Type::Color4;
    if (!read_gltf_texture_common(source_shader,
                                  nodedef,
                                  pxr::SdfValueTypeNames->Color4f,
                                  texcoord,
                                  &image,
                                  result,
                                  error_message))
    {
      return finish(false);
    }
    graph->nodes.push_back(std::move(image));
    if (!factor.identity) {
      Node multiply;
      multiply.name = unique_node_name(*graph,
                                       source_shader.GetPrim().GetName().GetString() + ".factor",
                                       shader_path + ".factor");
      make_gltf_image_factor_multiply(Type::Color4, *result, factor, &multiply);
      *result = {multiply.name, "out", Type::Color4};
      graph->nodes.push_back(std::move(multiply));
    }
    emitted_shaders->emplace(shader_path, result->source_node);
    return finish(true);
  }




  if (nodedef == usd_uv_texture_id) {
    /* ND_UsdUVTexture_23 (the default-version nodedef) does not declare an 'rgba'
     * output at all -- only ND_UsdUVTexture (v2.2) does -- so a v2.3 node reaching
     * here (Color4-typed connection) or any output name other than 'rgba' falls
     * through to the generic error below rather than being silently accepted. */
    const string source_output = selected ? selected->GetBaseName().GetString() :
                                            connected_source_output_name(input);
    if (source_output == "rgba") {
      Link texture;
      if (!compose_usd_uv_texture_color4(
              source_shader, nodedef, shader_path, graph, &texture, depth, error_message))
      {
        return finish(false);
      }
      *result = texture;
      emitted_shaders->emplace(shader_path, texture.source_node);
      return finish(true);
    }
  }


  /* Registered NodeDefs read through the registry; unregistered ids fall
   * through to the chain below unchanged. */
  if (const ReaderHandlers *handlers = reader_registry().find(nodedef); handlers && handlers->read)
  {
    const ReadContext ctx{graph, depth, error_message, emitted_shaders, active_shaders, nullptr};
    if (!handlers->read(source_shader, nodedef, shader_path, Type::Color4, ctx, result)) {
      return finish(false);
    }
    return finish(true);
  }



  set_error(error_message,
            string("MaterialX Color4 input requires ND_image_color4 or a supported color4 "
                   "operation, got ") +
                nodedef);
  return finish(false);
}

/* Exact MaterialX standard_surface_to_open_pbr.mtlx, all36 named outputs.
 * Source target/input opinions remain authored; emit only the selected SDK DAG. */
bool read_standard_surface_to_gltf_output(
    const pxr::UsdShadeShader &source,
    const string &output_name,
    Graph *graph,
    Link *result,
    std::unordered_set<string> *active_shaders,
    std::unordered_map<string, string> *emitted_float_shaders,
    std::unordered_map<string, string> *emitted_color4_shaders,
    std::unordered_map<string, string> *emitted_boolean_shaders,
    const int depth,
    string *error_message)
{
  const string nodedef = standard_surface_to_gltf_pbr_id;
  const string path = source.GetPath().GetString();
  struct InputSpec {
    const char *name;
    Type type;
    float3 fallback;
  };
  const InputSpec input_specs[] = {
      {"base", Type::Float, make_float3(1.0f, 1.0f, 1.0f)},
      {"base_color", Type::Color3, make_float3(0.8f, 0.8f, 0.8f)},
      {"metalness", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"specular_anisotropy", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"specular_rotation", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"specular_roughness", Type::Float, make_float3(0.2f, 0.2f, 0.2f)},
      {"transmission", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"transmission_color", Type::Color3, make_float3(1.0f, 1.0f, 1.0f)},
      {"transmission_depth", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"sheen", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"sheen_color", Type::Color3, make_float3(1.0f, 1.0f, 1.0f)},
      {"sheen_roughness", Type::Float, make_float3(0.3f, 0.3f, 0.3f)},
      {"coat", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"coat_color", Type::Color3, make_float3(0.0f, 0.0f, 0.0f)},
      {"coat_roughness", Type::Float, make_float3(0.1f, 0.1f, 0.1f)},
      {"emission", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"emission_color", Type::Color3, make_float3(1.0f, 1.0f, 1.0f)},
  };
  struct OutputSpec {
    const char *name;
    Type type;
    const char *identity;
  };
  static const OutputSpec output_specs[] = {
      {"base_color_out", Type::Color3, nullptr},
      {"metallic_out", Type::Float, nullptr},
      {"roughness_out", Type::Float, nullptr},
      {"anisotropy_strength_out", Type::Float, nullptr},
      {"anisotropy_rotation_out", Type::Float, nullptr},
      {"transmission_out", Type::Float, nullptr},
      {"thickness_out", Type::Float, nullptr},
      {"attenuation_color_out", Type::Color3, nullptr},
      {"sheen_color_out", Type::Color3, nullptr},
      {"sheen_roughness_out", Type::Float, nullptr},
      {"clearcoat_out", Type::Float, nullptr},
      {"clearcoat_roughness_out", Type::Float, nullptr},
      {"emissive_out", Type::Color3, nullptr},
  };
  const OutputSpec *selected = nullptr;
  for (const auto &spec : output_specs) {
    if (output_name == spec.name) {
      selected = &spec;
      break;
    }
  }
  const pxr::UsdShadeOutput output = source.GetOutput(pxr::TfToken(output_name));
  if (!selected || !output ||
      (selected->type == Type::Float && output.GetTypeName() != pxr::SdfValueTypeNames->Float) ||
      (selected->type == Type::Color3 &&
       (output.GetTypeName() != pxr::SdfValueTypeNames->Color3f ||
        !output.GetAttr().GetColorSpace().IsEmpty())) ||
      (selected->type == Type::Boolean && output.GetTypeName() != pxr::SdfValueTypeNames->Bool))
  {
    set_error(error_message, nodedef + " has invalid typed output '" + output_name + "'");
    return false;
  }
  Node operands;
  std::unordered_map<string, string> local_float, local_color4, local_boolean;
  auto *floats = emitted_float_shaders ? emitted_float_shaders : &local_float;
  auto *colors4 = emitted_color4_shaders ? emitted_color4_shaders : &local_color4;
  auto *booleans = emitted_boolean_shaders ? emitted_boolean_shaders : &local_boolean;
  const auto read_operand = [&](const char *name) {
    const InputSpec *spec = nullptr;
    for (const auto &entry : input_specs) {
      if (string(name) == entry.name) {
        spec = &entry;
        break;
      }
    }
    if (!spec) {
      set_error(error_message, nodedef + " has unknown SDK operand");
      return false;
    }
    const auto value = source.GetInput(pxr::TfToken(name));
    pxr::SdfPathVector connections;
    if (value) {
      value.GetAttr().GetConnections(&connections);
      const bool correct_type = spec->type == Type::Float ?
                                    value.GetTypeName() == pxr::SdfValueTypeNames->Float :
                                spec->type == Type::Color3 ?
                                    value.GetTypeName() == pxr::SdfValueTypeNames->Color3f :
                                    value.GetTypeName() == pxr::SdfValueTypeNames->Bool;
      if (!correct_type || value.GetAttr().GetNumTimeSamples() != 0 ||
          (spec->type == Type::Color3 && !value.GetAttr().GetColorSpace().IsEmpty()) ||
          connections.size() > 1 || (!connections.empty() && !value.HasConnectedSource()))
      {
        set_error(error_message, nodedef + " has invalid typed input '" + name + "'");
        return false;
      }
    }
    if (!value || (!value.GetAttr().HasAuthoredValueOpinion() && connections.empty())) {
      if (spec->type == Type::Float)
        operands.inputs[name] = spec->fallback.x;
      else if (spec->type == Type::Color3)
        operands.color3_inputs[name] = spec->fallback;
      else
        operands.int_inputs[name] = spec->fallback.x != 0.0f ? 1 : 0;
      return true;
    }
    if (spec->type == Type::Float) {
      return read_float_operand(source,
                                nodedef,
                                name,
                                graph,
                                &operands,
                                active_shaders,
                                floats,
                                colors4,
                                depth + 1,
                                error_message);
    }
    if (spec->type == Type::Color3) {
      return read_color3_operand(source,
                                 nodedef,
                                 name,
                                 graph,
                                 &operands,
                                 active_shaders,
                                 colors4,
                                 depth + 1,
                                 error_message);
    }
    if (value.HasConnectedSource()) {
      Link link;
      if (!read_boolean_output(
              value, graph, &link, active_shaders, booleans, depth + 1, error_message))
        return false;
      operands.links[name] = link;
      return true;
    }
    bool literal;
    if (!value.Get(&literal)) {
      set_error(error_message,
                nodedef + " requires literal or connected boolean input '" + name + "'");
      return false;
    }
    operands.int_inputs[name] = literal ? 1 : 0;
    return true;
  };
  const auto copy = [&](Node &node, const char *port, const char *name, const Type type) {
    const auto link = operands.links.find(name);
    if (link != operands.links.end())
      node.links[port] = link->second;
    else if (type == Type::Float)
      node.inputs[port] = operands.inputs.at(name);
    else if (type == Type::Color3)
      node.color3_inputs[port] = operands.color3_inputs.at(name);
    else
      node.int_inputs[port] = operands.int_inputs.at(name);
  };
  const auto emit = [&](Node &node, const char *id, const char *suffix, const Type type) {
    const string stem = source.GetPrim().GetName().GetString() + "." + output_name + "." + suffix;
    node.name = unique_node_name(*graph, stem, path + "." + output_name + "." + suffix);
    node.nodedef = id;
    node.outputs["out"] = type;
    const Link link{node.name, "out", type};
    graph->nodes.push_back(std::move(node));
    return link;
  };
  if (output_name == "base_color_out") {
    if (!read_operand("transmission") || !read_operand("transmission_depth") ||
        !read_operand("transmission_color") || !read_operand("coat_color") ||
        !read_operand("base_color") || !read_operand("base") || !read_operand("coat"))
      return false;
    Node node_transmissionBaseColor;
    copy(node_transmissionBaseColor, "value1", "transmission_depth", Type::Float);
    node_transmissionBaseColor.inputs["value2"] = 0.0f;
    node_transmissionBaseColor.color3_inputs["in1"] = make_float3(1.0f, 1.0f, 1.0f);
    copy(node_transmissionBaseColor, "in2", "transmission_color", Type::Color3);
    const Link link_transmissionBaseColor = emit(
        node_transmissionBaseColor, "ND_ifgreater_color3", "transmissionBaseColor", Type::Color3);
    Node node_coatColorVector;
    copy(node_coatColorVector, "in", "coat_color", Type::Color3);
    const Link link_coatColorVector = emit(
        node_coatColorVector, "ND_convert_color3_vector3", "coatColorVector", Type::Vector3);
    Node node_hasCoatColor;
    node_hasCoatColor.links["in1"] = link_coatColorVector;
    node_hasCoatColor.vector3_inputs["in2"] = make_float3(1.0f, 1.0f, 1.0f);
    const Link link_hasCoatColor = emit(
        node_hasCoatColor, "ND_dotproduct_vector3", "hasCoatColor", Type::Float);
    Node node_scaledBaseColor;
    copy(node_scaledBaseColor, "in1", "base_color", Type::Color3);
    copy(node_scaledBaseColor, "in2", "base", Type::Float);
    const Link link_scaledBaseColor = emit(
        node_scaledBaseColor, "ND_multiply_color3FA", "scaledBaseColor", Type::Color3);
    Node node_coatAttenuation;
    copy(node_coatAttenuation, "fg", "coat_color", Type::Color3);
    node_coatAttenuation.color3_inputs["bg"] = make_float3(1.0f, 1.0f, 1.0f);
    copy(node_coatAttenuation, "mix", "coat", Type::Float);
    const Link link_coatAttenuation = emit(
        node_coatAttenuation, "ND_mix_color3", "coatAttenuation", Type::Color3);
    Node node_mixedBaseColor;
    node_mixedBaseColor.links["in1"] = link_scaledBaseColor;
    node_mixedBaseColor.links["in2"] = link_coatAttenuation;
    const Link link_mixedBaseColor = emit(
        node_mixedBaseColor, "ND_multiply_color3", "mixedBaseColor", Type::Color3);
    Node node_baseColor;
    node_baseColor.links["value1"] = link_hasCoatColor;
    node_baseColor.inputs["value2"] = 0.0f;
    node_baseColor.links["in1"] = link_scaledBaseColor;
    node_baseColor.links["in2"] = link_mixedBaseColor;
    const Link link_baseColor = emit(
        node_baseColor, "ND_ifequal_color3", "baseColor", Type::Color3);
    Node node_base_color;
    copy(node_base_color, "value1", "transmission", Type::Float);
    node_base_color.inputs["value2"] = 0.0f;
    node_base_color.links["in1"] = link_transmissionBaseColor;
    node_base_color.links["in2"] = link_baseColor;
    const Link link_base_color = emit(
        node_base_color, "ND_ifgreater_color3", "base_color", Type::Color3);
    *result = link_base_color;
    return true;
  }
  if (output_name == "metallic_out") {
    if (!read_operand("metalness"))
      return false;
    Node node_metallic;
    copy(node_metallic, "in", "metalness", Type::Float);
    const Link link_metallic = emit(node_metallic, "ND_dot_float", "metallic", Type::Float);
    *result = link_metallic;
    return true;
  }
  if (output_name == "roughness_out") {
    if (!read_operand("specular_roughness") || !read_operand("specular_anisotropy"))
      return false;
    Node node_roughness_anisotropy;
    copy(node_roughness_anisotropy, "roughness", "specular_roughness", Type::Float);
    copy(node_roughness_anisotropy, "anisotropy", "specular_anisotropy", Type::Float);
    const Link link_roughness_anisotropy = emit(node_roughness_anisotropy,
                                                "ND_roughness_anisotropy",
                                                "roughness_anisotropy",
                                                Type::Vector2);
    Node node_separate_roughness;
    node_separate_roughness.links["in"] = link_roughness_anisotropy;
    node_separate_roughness.name = unique_node_name(
        *graph,
        source.GetPrim().GetName().GetString() + "." + output_name + ".separate_roughness",
        path + "." + output_name + ".separate_roughness");
    node_separate_roughness.nodedef = "ND_separate2_vector2";
    node_separate_roughness.outputs["outx"] = Type::Float;
    node_separate_roughness.outputs["outy"] = Type::Float;
    const string name_separate_roughness = node_separate_roughness.name;
    graph->nodes.push_back(std::move(node_separate_roughness));
    Node node_roughness;
    node_roughness.links["in"] = Link{name_separate_roughness, "outy", Type::Float};
    const Link link_roughness = emit(node_roughness, "ND_sqrt_float", "roughness", Type::Float);
    *result = link_roughness;
    return true;
  }
  if (output_name == "anisotropy_strength_out") {
    if (!read_operand("specular_roughness") || !read_operand("specular_anisotropy"))
      return false;
    Node node_roughness_anisotropy;
    copy(node_roughness_anisotropy, "roughness", "specular_roughness", Type::Float);
    copy(node_roughness_anisotropy, "anisotropy", "specular_anisotropy", Type::Float);
    const Link link_roughness_anisotropy = emit(node_roughness_anisotropy,
                                                "ND_roughness_anisotropy",
                                                "roughness_anisotropy",
                                                Type::Vector2);
    Node node_separate_roughness;
    node_separate_roughness.links["in"] = link_roughness_anisotropy;
    node_separate_roughness.name = unique_node_name(
        *graph,
        source.GetPrim().GetName().GetString() + "." + output_name + ".separate_roughness",
        path + "." + output_name + ".separate_roughness");
    node_separate_roughness.nodedef = "ND_separate2_vector2";
    node_separate_roughness.outputs["outx"] = Type::Float;
    node_separate_roughness.outputs["outy"] = Type::Float;
    const string name_separate_roughness = node_separate_roughness.name;
    graph->nodes.push_back(std::move(node_separate_roughness));
    Node node_denumerator;
    node_denumerator.inputs["in1"] = 1.0f;
    node_denumerator.links["in2"] = Link{name_separate_roughness, "outy", Type::Float};
    const Link link_denumerator = emit(
        node_denumerator, "ND_subtract_float", "denumerator", Type::Float);
    Node node_numerator;
    node_numerator.links["in1"] = Link{name_separate_roughness, "outx", Type::Float};
    node_numerator.links["in2"] = Link{name_separate_roughness, "outy", Type::Float};
    const Link link_numerator = emit(
        node_numerator, "ND_subtract_float", "numerator", Type::Float);
    Node node_anisotropy_sq;
    node_anisotropy_sq.links["in1"] = link_numerator;
    node_anisotropy_sq.links["in2"] = link_denumerator;
    const Link link_anisotropy_sq = emit(
        node_anisotropy_sq, "ND_divide_float", "anisotropy_sq", Type::Float);
    Node node_anisotropy;
    node_anisotropy.links["in"] = link_anisotropy_sq;
    const Link link_anisotropy = emit(node_anisotropy, "ND_sqrt_float", "anisotropy", Type::Float);
    Node node_anisotropy_strength;
    node_anisotropy_strength.inputs["value1"] = 0.0f;
    node_anisotropy_strength.links["value2"] = link_denumerator;
    node_anisotropy_strength.inputs["in1"] = 0.0f;
    node_anisotropy_strength.links["in2"] = link_anisotropy;
    const Link link_anisotropy_strength = emit(
        node_anisotropy_strength, "ND_ifgreatereq_float", "anisotropy_strength", Type::Float);
    *result = link_anisotropy_strength;
    return true;
  }
  if (output_name == "anisotropy_rotation_out") {
    if (!read_operand("specular_rotation"))
      return false;
    Node node_negativeTwoPI;
    node_negativeTwoPI.inputs["value"] = -6.283f;
    const Link link_negativeTwoPI = emit(
        node_negativeTwoPI, "ND_constant_float", "negativeTwoPI", Type::Float);
    Node node_anisotropy_rotation;
    copy(node_anisotropy_rotation, "in1", "specular_rotation", Type::Float);
    node_anisotropy_rotation.links["in2"] = link_negativeTwoPI;
    const Link link_anisotropy_rotation = emit(
        node_anisotropy_rotation, "ND_multiply_float", "anisotropy_rotation", Type::Float);
    *result = link_anisotropy_rotation;
    return true;
  }
  if (output_name == "transmission_out") {
    if (!read_operand("transmission"))
      return false;
    Node node_transmission;
    copy(node_transmission, "in", "transmission", Type::Float);
    const Link link_transmission = emit(
        node_transmission, "ND_dot_float", "transmission", Type::Float);
    *result = link_transmission;
    return true;
  }
  if (output_name == "thickness_out") {
    if (!read_operand("transmission_depth"))
      return false;
    Node node_thickness;
    copy(node_thickness, "in", "transmission_depth", Type::Float);
    const Link link_thickness = emit(node_thickness, "ND_dot_float", "thickness", Type::Float);
    *result = link_thickness;
    return true;
  }
  if (output_name == "attenuation_color_out") {
    if (!read_operand("transmission") || !read_operand("transmission_depth") ||
        !read_operand("transmission_color"))
      return false;
    Node node_transmissionAttenuationColor;
    copy(node_transmissionAttenuationColor, "value1", "transmission_depth", Type::Float);
    node_transmissionAttenuationColor.inputs["value2"] = 0.0f;
    copy(node_transmissionAttenuationColor, "in1", "transmission_color", Type::Color3);
    node_transmissionAttenuationColor.color3_inputs["in2"] = make_float3(1.0f, 1.0f, 1.0f);
    const Link link_transmissionAttenuationColor = emit(node_transmissionAttenuationColor,
                                                        "ND_ifgreater_color3",
                                                        "transmissionAttenuationColor",
                                                        Type::Color3);
    Node node_attenuation_color;
    copy(node_attenuation_color, "value1", "transmission", Type::Float);
    node_attenuation_color.inputs["value2"] = 0.0f;
    node_attenuation_color.links["in1"] = link_transmissionAttenuationColor;
    node_attenuation_color.color3_inputs["in2"] = make_float3(1.0f, 1.0f, 1.0f);
    const Link link_attenuation_color = emit(
        node_attenuation_color, "ND_ifgreater_color3", "attenuation_color", Type::Color3);
    *result = link_attenuation_color;
    return true;
  }
  if (output_name == "sheen_color_out") {
    if (!read_operand("sheen_color") || !read_operand("sheen"))
      return false;
    Node node_sheen_color;
    copy(node_sheen_color, "in1", "sheen_color", Type::Color3);
    copy(node_sheen_color, "in2", "sheen", Type::Float);
    const Link link_sheen_color = emit(
        node_sheen_color, "ND_multiply_color3FA", "sheen_color", Type::Color3);
    *result = link_sheen_color;
    return true;
  }
  if (output_name == "sheen_roughness_out") {
    if (!read_operand("sheen") || !read_operand("sheen_roughness"))
      return false;
    Node node_sheen_roughness;
    copy(node_sheen_roughness, "value1", "sheen", Type::Float);
    node_sheen_roughness.inputs["value2"] = 0.0f;
    copy(node_sheen_roughness, "in1", "sheen_roughness", Type::Float);
    node_sheen_roughness.inputs["in2"] = 0.0f;
    const Link link_sheen_roughness = emit(
        node_sheen_roughness, "ND_ifgreater_float", "sheen_roughness", Type::Float);
    *result = link_sheen_roughness;
    return true;
  }
  if (output_name == "clearcoat_out") {
    if (!read_operand("coat_color") || !read_operand("coat"))
      return false;
    Node node_coatColorVector;
    copy(node_coatColorVector, "in", "coat_color", Type::Color3);
    const Link link_coatColorVector = emit(
        node_coatColorVector, "ND_convert_color3_vector3", "coatColorVector", Type::Vector3);
    Node node_hasCoatColor;
    node_hasCoatColor.links["in1"] = link_coatColorVector;
    node_hasCoatColor.vector3_inputs["in2"] = make_float3(1.0f, 1.0f, 1.0f);
    const Link link_hasCoatColor = emit(
        node_hasCoatColor, "ND_dotproduct_vector3", "hasCoatColor", Type::Float);
    Node node_coatColorScaled;
    copy(node_coatColorScaled, "in1", "coat_color", Type::Color3);
    copy(node_coatColorScaled, "in2", "coat", Type::Float);
    const Link link_coatColorScaled = emit(
        node_coatColorScaled, "ND_multiply_color3FA", "coatColorScaled", Type::Color3);
    Node node_coatColorScaledVector;
    node_coatColorScaledVector.links["in"] = link_coatColorScaled;
    const Link link_coatColorScaledVector = emit(node_coatColorScaledVector,
                                                 "ND_convert_color3_vector3",
                                                 "coatColorScaledVector",
                                                 Type::Vector3);
    Node node_constantOneThird;
    node_constantOneThird.inputs["in1"] = 1.0f;
    node_constantOneThird.inputs["in2"] = 3.0f;
    const Link link_constantOneThird = emit(
        node_constantOneThird, "ND_divide_float", "constantOneThird", Type::Float);
    Node node_constantOneThirdVector;
    node_constantOneThirdVector.links["in"] = link_constantOneThird;
    const Link link_constantOneThirdVector = emit(node_constantOneThirdVector,
                                                  "ND_convert_float_vector3",
                                                  "constantOneThirdVector",
                                                  Type::Vector3);
    Node node_weightedCoat;
    node_weightedCoat.links["in1"] = link_coatColorScaledVector;
    node_weightedCoat.links["in2"] = link_constantOneThirdVector;
    const Link link_weightedCoat = emit(
        node_weightedCoat, "ND_dotproduct_vector3", "weightedCoat", Type::Float);
    Node node_clearcoat;
    node_clearcoat.links["value1"] = link_hasCoatColor;
    node_clearcoat.inputs["value2"] = 0.0f;
    copy(node_clearcoat, "in1", "coat", Type::Float);
    node_clearcoat.links["in2"] = link_weightedCoat;
    const Link link_clearcoat = emit(node_clearcoat, "ND_ifequal_float", "clearcoat", Type::Float);
    *result = link_clearcoat;
    return true;
  }
  if (output_name == "clearcoat_roughness_out") {
    if (!read_operand("coat_roughness"))
      return false;
    Node node_clearcoat_roughness;
    copy(node_clearcoat_roughness, "in", "coat_roughness", Type::Float);
    const Link link_clearcoat_roughness = emit(
        node_clearcoat_roughness, "ND_dot_float", "clearcoat_roughness", Type::Float);
    *result = link_clearcoat_roughness;
    return true;
  }
  if (output_name == "emissive_out") {
    if (!read_operand("emission_color") || !read_operand("emission"))
      return false;
    Node node_emissive;
    copy(node_emissive, "in1", "emission_color", Type::Color3);
    copy(node_emissive, "in2", "emission", Type::Float);
    const Link link_emissive = emit(
        node_emissive, "ND_multiply_color3FA", "emissive", Type::Color3);
    *result = link_emissive;
    return true;
  }
  set_error(error_message, nodedef + " has unimplemented SDK output '" + output_name + "'");
  return false;
}

bool read_open_pbr_to_standard_surface_output(
    const pxr::UsdShadeShader &source,
    const string &output_name,
    Graph *graph,
    Link *result,
    std::unordered_set<string> *active_shaders,
    std::unordered_map<string, string> *emitted_float_shaders,
    std::unordered_map<string, string> *emitted_color4_shaders,
    std::unordered_map<string, string> *emitted_boolean_shaders,
    const int depth,
    string *error_message)
{
  const string nodedef = open_pbr_to_standard_surface_id;
  const string path = source.GetPath().GetString();
  struct InputSpec {
    const char *name;
    Type type;
    float3 fallback;
  };
  const InputSpec input_specs[] = {
      {"base_weight", Type::Float, make_float3(1.0f, 1.0f, 1.0f)},
      {"base_color", Type::Color3, make_float3(0.8f, 0.8f, 0.8f)},
      {"base_diffuse_roughness", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"base_metalness", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"specular_weight", Type::Float, make_float3(1.0f, 1.0f, 1.0f)},
      {"specular_color", Type::Color3, make_float3(1.0f, 1.0f, 1.0f)},
      {"specular_roughness", Type::Float, make_float3(0.3f, 0.3f, 0.3f)},
      {"specular_ior", Type::Float, make_float3(1.5f, 1.5f, 1.5f)},
      {"specular_roughness_anisotropy", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"transmission_weight", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"transmission_color", Type::Color3, make_float3(1.0f, 1.0f, 1.0f)},
      {"transmission_depth", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"transmission_scatter", Type::Color3, make_float3(0.0f, 0.0f, 0.0f)},
      {"transmission_scatter_anisotropy", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"transmission_dispersion_scale", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"subsurface_weight", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"subsurface_color", Type::Color3, make_float3(0.8f, 0.8f, 0.8f)},
      {"subsurface_radius", Type::Float, make_float3(1.0f, 1.0f, 1.0f)},
      {"subsurface_radius_scale", Type::Color3, make_float3(1.0f, 0.5f, 0.25f)},
      {"subsurface_scatter_anisotropy", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"fuzz_weight", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"fuzz_color", Type::Color3, make_float3(1.0f, 1.0f, 1.0f)},
      {"fuzz_roughness", Type::Float, make_float3(0.5f, 0.5f, 0.5f)},
      {"coat_weight", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"coat_color", Type::Color3, make_float3(1.0f, 1.0f, 1.0f)},
      {"coat_roughness", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"coat_roughness_anisotropy", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"coat_ior", Type::Float, make_float3(1.6f, 1.6f, 1.6f)},
      {"coat_darkening", Type::Float, make_float3(1.0f, 1.0f, 1.0f)},
      {"thin_film_weight", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"thin_film_thickness", Type::Float, make_float3(0.5f, 0.5f, 0.5f)},
      {"thin_film_ior", Type::Float, make_float3(1.4f, 1.4f, 1.4f)},
      {"emission_luminance", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"emission_color", Type::Color3, make_float3(1.0f, 1.0f, 1.0f)},
      {"geometry_opacity", Type::Float, make_float3(1.0f, 1.0f, 1.0f)},
      {"geometry_thin_walled", Type::Boolean, make_float3(0.0f, 0.0f, 0.0f)},
  };
  struct OutputSpec {
    const char *name;
    Type type;
    const char *identity;
  };
  static const OutputSpec output_specs[] = {
      {"base_out", Type::Float, nullptr},
      {"base_color_out", Type::Color3, nullptr},
      {"diffuse_roughness_out", Type::Float, nullptr},
      {"metalness_out", Type::Float, nullptr},
      {"specular_out", Type::Float, nullptr},
      {"specular_color_out", Type::Color3, nullptr},
      {"specular_roughness_out", Type::Float, nullptr},
      {"specular_IOR_out", Type::Float, nullptr},
      {"specular_anisotropy_out", Type::Float, nullptr},
      {"transmission_out", Type::Float, nullptr},
      {"transmission_color_out", Type::Color3, nullptr},
      {"transmission_depth_out", Type::Float, nullptr},
      {"transmission_scatter_out", Type::Color3, nullptr},
      {"transmission_scatter_anisotropy_out", Type::Float, nullptr},
      {"transmission_dispersion_out", Type::Float, nullptr},
      {"subsurface_out", Type::Float, nullptr},
      {"subsurface_color_out", Type::Color3, nullptr},
      {"subsurface_radius_out", Type::Color3, nullptr},
      {"subsurface_scale_out", Type::Float, nullptr},
      {"subsurface_anisotropy_out", Type::Float, nullptr},
      {"sheen_out", Type::Float, nullptr},
      {"sheen_color_out", Type::Color3, nullptr},
      {"sheen_roughness_out", Type::Float, nullptr},
      {"coat_out", Type::Float, nullptr},
      {"coat_color_out", Type::Color3, nullptr},
      {"coat_roughness_out", Type::Float, nullptr},
      {"coat_anisotropy_out", Type::Float, nullptr},
      {"coat_IOR_out", Type::Float, nullptr},
      {"coat_affect_roughness_out", Type::Float, nullptr},
      {"thin_film_thickness_out", Type::Float, nullptr},
      {"thin_film_IOR_out", Type::Float, nullptr},
      {"emission_out", Type::Float, nullptr},
      {"emission_color_out", Type::Color3, nullptr},
      {"opacity_out", Type::Color3, nullptr},
      {"thin_walled_out", Type::Boolean, nullptr},
  };
  const OutputSpec *selected = nullptr;
  for (const auto &spec : output_specs) {
    if (output_name == spec.name) {
      selected = &spec;
      break;
    }
  }
  const pxr::UsdShadeOutput output = source.GetOutput(pxr::TfToken(output_name));
  if (!selected || !output ||
      (selected->type == Type::Float && output.GetTypeName() != pxr::SdfValueTypeNames->Float) ||
      (selected->type == Type::Color3 &&
       (output.GetTypeName() != pxr::SdfValueTypeNames->Color3f ||
        !output.GetAttr().GetColorSpace().IsEmpty())) ||
      (selected->type == Type::Boolean && output.GetTypeName() != pxr::SdfValueTypeNames->Bool))
  {
    set_error(error_message, nodedef + " has invalid typed output '" + output_name + "'");
    return false;
  }
  Node operands;
  std::unordered_map<string, string> local_float, local_color4, local_boolean;
  auto *floats = emitted_float_shaders ? emitted_float_shaders : &local_float;
  auto *colors4 = emitted_color4_shaders ? emitted_color4_shaders : &local_color4;
  auto *booleans = emitted_boolean_shaders ? emitted_boolean_shaders : &local_boolean;
  const auto read_operand = [&](const char *name) {
    const InputSpec *spec = nullptr;
    for (const auto &entry : input_specs) {
      if (string(name) == entry.name) {
        spec = &entry;
        break;
      }
    }
    if (!spec) {
      set_error(error_message, nodedef + " has unknown SDK operand");
      return false;
    }
    const auto value = source.GetInput(pxr::TfToken(name));
    pxr::SdfPathVector connections;
    if (value) {
      value.GetAttr().GetConnections(&connections);
      const bool correct_type = spec->type == Type::Float ?
                                    value.GetTypeName() == pxr::SdfValueTypeNames->Float :
                                spec->type == Type::Color3 ?
                                    value.GetTypeName() == pxr::SdfValueTypeNames->Color3f :
                                    value.GetTypeName() == pxr::SdfValueTypeNames->Bool;
      if (!correct_type || value.GetAttr().GetNumTimeSamples() != 0 ||
          (spec->type == Type::Color3 && !value.GetAttr().GetColorSpace().IsEmpty()) ||
          connections.size() > 1 || (!connections.empty() && !value.HasConnectedSource()))
      {
        set_error(error_message, nodedef + " has invalid typed input '" + name + "'");
        return false;
      }
    }
    if (!value || (!value.GetAttr().HasAuthoredValueOpinion() && connections.empty())) {
      if (spec->type == Type::Float)
        operands.inputs[name] = spec->fallback.x;
      else if (spec->type == Type::Color3)
        operands.color3_inputs[name] = spec->fallback;
      else
        operands.int_inputs[name] = spec->fallback.x != 0.0f ? 1 : 0;
      return true;
    }
    if (spec->type == Type::Float) {
      return read_float_operand(source,
                                nodedef,
                                name,
                                graph,
                                &operands,
                                active_shaders,
                                floats,
                                colors4,
                                depth + 1,
                                error_message);
    }
    if (spec->type == Type::Color3) {
      return read_color3_operand(source,
                                 nodedef,
                                 name,
                                 graph,
                                 &operands,
                                 active_shaders,
                                 colors4,
                                 depth + 1,
                                 error_message);
    }
    if (value.HasConnectedSource()) {
      Link link;
      if (!read_boolean_output(
              value, graph, &link, active_shaders, booleans, depth + 1, error_message))
        return false;
      operands.links[name] = link;
      return true;
    }
    bool literal;
    if (!value.Get(&literal)) {
      set_error(error_message,
                nodedef + " requires literal or connected boolean input '" + name + "'");
      return false;
    }
    operands.int_inputs[name] = literal ? 1 : 0;
    return true;
  };
  const auto copy = [&](Node &node, const char *port, const char *name, const Type type) {
    const auto link = operands.links.find(name);
    if (link != operands.links.end())
      node.links[port] = link->second;
    else if (type == Type::Float)
      node.inputs[port] = operands.inputs.at(name);
    else if (type == Type::Color3)
      node.color3_inputs[port] = operands.color3_inputs.at(name);
    else
      node.int_inputs[port] = operands.int_inputs.at(name);
  };
  const auto emit = [&](Node &node, const char *id, const char *suffix, const Type type) {
    const string stem = source.GetPrim().GetName().GetString() + "." + output_name + "." + suffix;
    node.name = unique_node_name(*graph, stem, path + "." + output_name + "." + suffix);
    node.nodedef = id;
    node.outputs["out"] = type;
    const Link link{node.name, "out", type};
    graph->nodes.push_back(std::move(node));
    return link;
  };
  if (output_name == "base_out") {
    if (!read_operand("base_weight"))
      return false;
    Node node_base;
    copy(node_base, "in", "base_weight", Type::Float);
    const Link link_base = emit(node_base, "ND_dot_float", "base", Type::Float);
    *result = link_base;
    return true;
  }
  if (output_name == "base_color_out") {
    if (!read_operand("base_color") || !read_operand("coat_ior") ||
        !read_operand("specular_weight") || !read_operand("subsurface_color") ||
        !read_operand("subsurface_weight") || !read_operand("base_metalness") ||
        !read_operand("coat_weight") || !read_operand("coat_darkening"))
      return false;
    Node node_coat_ior_minus_one;
    copy(node_coat_ior_minus_one, "in1", "coat_ior", Type::Float);
    node_coat_ior_minus_one.inputs["in2"] = 1.0f;
    const Link link_coat_ior_minus_one = emit(
        node_coat_ior_minus_one, "ND_subtract_float", "coat_ior_minus_one", Type::Float);
    Node node_coat_ior_plus_one;
    node_coat_ior_plus_one.inputs["in1"] = 1.0f;
    copy(node_coat_ior_plus_one, "in2", "coat_ior", Type::Float);
    const Link link_coat_ior_plus_one = emit(
        node_coat_ior_plus_one, "ND_add_float", "coat_ior_plus_one", Type::Float);
    Node node_coat_ior_to_F0_sqrt;
    node_coat_ior_to_F0_sqrt.links["in1"] = link_coat_ior_minus_one;
    node_coat_ior_to_F0_sqrt.links["in2"] = link_coat_ior_plus_one;
    const Link link_coat_ior_to_F0_sqrt = emit(
        node_coat_ior_to_F0_sqrt, "ND_divide_float", "coat_ior_to_F0_sqrt", Type::Float);
    Node node_coat_ior_to_F0;
    node_coat_ior_to_F0.links["in1"] = link_coat_ior_to_F0_sqrt;
    node_coat_ior_to_F0.links["in2"] = link_coat_ior_to_F0_sqrt;
    const Link link_coat_ior_to_F0 = emit(
        node_coat_ior_to_F0, "ND_multiply_float", "coat_ior_to_F0", Type::Float);
    Node node_one_minus_coat_F0;
    node_one_minus_coat_F0.inputs["in1"] = 1.0f;
    node_one_minus_coat_F0.links["in2"] = link_coat_ior_to_F0;
    const Link link_one_minus_coat_F0 = emit(
        node_one_minus_coat_F0, "ND_subtract_float", "one_minus_coat_F0", Type::Float);
    Node node_coat_ior_sqr;
    copy(node_coat_ior_sqr, "in1", "coat_ior", Type::Float);
    copy(node_coat_ior_sqr, "in2", "coat_ior", Type::Float);
    const Link link_coat_ior_sqr = emit(
        node_coat_ior_sqr, "ND_multiply_float", "coat_ior_sqr", Type::Float);
    Node node_one_minus_coat_F0_over_eta2;
    node_one_minus_coat_F0_over_eta2.links["in1"] = link_one_minus_coat_F0;
    node_one_minus_coat_F0_over_eta2.links["in2"] = link_coat_ior_sqr;
    const Link link_one_minus_coat_F0_over_eta2 = emit(node_one_minus_coat_F0_over_eta2,
                                                       "ND_divide_float",
                                                       "one_minus_coat_F0_over_eta2",
                                                       Type::Float);
    Node node_Kcoat;
    node_Kcoat.inputs["in1"] = 1.0f;
    node_Kcoat.links["in2"] = link_one_minus_coat_F0_over_eta2;
    const Link link_Kcoat = emit(node_Kcoat, "ND_subtract_float", "Kcoat", Type::Float);
    Node node_one_minus_Kcoat;
    node_one_minus_Kcoat.inputs["in1"] = 1.0f;
    node_one_minus_Kcoat.links["in2"] = link_Kcoat;
    const Link link_one_minus_Kcoat = emit(
        node_one_minus_Kcoat, "ND_subtract_float", "one_minus_Kcoat", Type::Float);
    Node node_one_minus_Kcoat_color;
    node_one_minus_Kcoat_color.links["in"] = link_one_minus_Kcoat;
    const Link link_one_minus_Kcoat_color = emit(node_one_minus_Kcoat_color,
                                                 "ND_convert_float_color3",
                                                 "one_minus_Kcoat_color",
                                                 Type::Color3);
    Node node_Emetal;
    copy(node_Emetal, "in1", "base_color", Type::Color3);
    copy(node_Emetal, "in2", "specular_weight", Type::Float);
    const Link link_Emetal = emit(node_Emetal, "ND_multiply_color3FA", "Emetal", Type::Color3);
    Node node_Edielectric;
    copy(node_Edielectric, "fg", "subsurface_color", Type::Color3);
    copy(node_Edielectric, "bg", "base_color", Type::Color3);
    copy(node_Edielectric, "mix", "subsurface_weight", Type::Float);
    const Link link_Edielectric = emit(
        node_Edielectric, "ND_mix_color3", "Edielectric", Type::Color3);
    Node node_Ebase;
    node_Ebase.links["fg"] = link_Emetal;
    node_Ebase.links["bg"] = link_Edielectric;
    copy(node_Ebase, "mix", "base_metalness", Type::Float);
    const Link link_Ebase = emit(node_Ebase, "ND_mix_color3", "Ebase", Type::Color3);
    Node node_Ebase_Kcoat;
    node_Ebase_Kcoat.links["in1"] = link_Ebase;
    node_Ebase_Kcoat.links["in2"] = link_Kcoat;
    const Link link_Ebase_Kcoat = emit(
        node_Ebase_Kcoat, "ND_multiply_color3FA", "Ebase_Kcoat", Type::Color3);
    Node node_one_minus_Ebase_Kcoat;
    node_one_minus_Ebase_Kcoat.color3_inputs["in1"] = make_float3(1.0f, 1.0f, 1.0f);
    node_one_minus_Ebase_Kcoat.links["in2"] = link_Ebase_Kcoat;
    const Link link_one_minus_Ebase_Kcoat = emit(
        node_one_minus_Ebase_Kcoat, "ND_subtract_color3", "one_minus_Ebase_Kcoat", Type::Color3);
    Node node_base_darkening;
    node_base_darkening.links["in1"] = link_one_minus_Kcoat_color;
    node_base_darkening.links["in2"] = link_one_minus_Ebase_Kcoat;
    const Link link_base_darkening = emit(
        node_base_darkening, "ND_divide_color3", "base_darkening", Type::Color3);
    Node node_coat_weight_times_coat_darkening;
    copy(node_coat_weight_times_coat_darkening, "in1", "coat_weight", Type::Float);
    copy(node_coat_weight_times_coat_darkening, "in2", "coat_darkening", Type::Float);
    const Link link_coat_weight_times_coat_darkening = emit(node_coat_weight_times_coat_darkening,
                                                            "ND_multiply_float",
                                                            "coat_weight_times_coat_darkening",
                                                            Type::Float);
    Node node_modulated_base_darkening;
    node_modulated_base_darkening.links["fg"] = link_base_darkening;
    node_modulated_base_darkening.color3_inputs["bg"] = make_float3(1.0f, 1.0f, 1.0f);
    node_modulated_base_darkening.links["mix"] = link_coat_weight_times_coat_darkening;
    const Link link_modulated_base_darkening = emit(
        node_modulated_base_darkening, "ND_mix_color3", "modulated_base_darkening", Type::Color3);
    Node node_baseColor;
    copy(node_baseColor, "in1", "base_color", Type::Color3);
    node_baseColor.links["in2"] = link_modulated_base_darkening;
    const Link link_baseColor = emit(
        node_baseColor, "ND_multiply_color3", "baseColor", Type::Color3);
    *result = link_baseColor;
    return true;
  }
  if (output_name == "diffuse_roughness_out") {
    if (!read_operand("base_diffuse_roughness"))
      return false;
    Node node_diffuseRoughness;
    copy(node_diffuseRoughness, "in", "base_diffuse_roughness", Type::Float);
    const Link link_diffuseRoughness = emit(
        node_diffuseRoughness, "ND_dot_float", "diffuseRoughness", Type::Float);
    *result = link_diffuseRoughness;
    return true;
  }
  if (output_name == "metalness_out") {
    if (!read_operand("base_metalness"))
      return false;
    Node node_metalness;
    copy(node_metalness, "in", "base_metalness", Type::Float);
    const Link link_metalness = emit(node_metalness, "ND_dot_float", "metalness", Type::Float);
    *result = link_metalness;
    return true;
  }
  if (output_name == "specular_out") {
    if (!read_operand("specular_weight"))
      return false;
    Node node_spec;
    copy(node_spec, "in", "specular_weight", Type::Float);
    const Link link_spec = emit(node_spec, "ND_dot_float", "spec", Type::Float);
    *result = link_spec;
    return true;
  }
  if (output_name == "specular_color_out") {
    if (!read_operand("specular_color"))
      return false;
    Node node_specColor;
    copy(node_specColor, "in", "specular_color", Type::Color3);
    const Link link_specColor = emit(node_specColor, "ND_dot_color3", "specColor", Type::Color3);
    *result = link_specColor;
    return true;
  }
  if (output_name == "specular_roughness_out") {
    if (!read_operand("coat_roughness") || !read_operand("specular_roughness") ||
        !read_operand("coat_weight"))
      return false;
    Node node_specRoughness;
    copy(node_specRoughness, "fg", "coat_roughness", Type::Float);
    copy(node_specRoughness, "bg", "specular_roughness", Type::Float);
    copy(node_specRoughness, "mix", "coat_weight", Type::Float);
    const Link link_specRoughness = emit(
        node_specRoughness, "ND_mix_float", "specRoughness", Type::Float);
    *result = link_specRoughness;
    return true;
  }
  if (output_name == "specular_IOR_out") {
    if (!read_operand("specular_ior"))
      return false;
    Node node_specIOR;
    copy(node_specIOR, "in", "specular_ior", Type::Float);
    const Link link_specIOR = emit(node_specIOR, "ND_dot_float", "specIOR", Type::Float);
    *result = link_specIOR;
    return true;
  }
  if (output_name == "specular_anisotropy_out") {
    if (!read_operand("specular_roughness_anisotropy"))
      return false;
    Node node_specAnisotropy;
    copy(node_specAnisotropy, "in", "specular_roughness_anisotropy", Type::Float);
    const Link link_specAnisotropy = emit(
        node_specAnisotropy, "ND_dot_float", "specAnisotropy", Type::Float);
    *result = link_specAnisotropy;
    return true;
  }
  if (output_name == "transmission_out") {
    if (!read_operand("transmission_weight"))
      return false;
    Node node_transmission;
    copy(node_transmission, "in", "transmission_weight", Type::Float);
    const Link link_transmission = emit(
        node_transmission, "ND_dot_float", "transmission", Type::Float);
    *result = link_transmission;
    return true;
  }
  if (output_name == "transmission_color_out") {
    if (!read_operand("transmission_color"))
      return false;
    Node node_transmissionColor;
    copy(node_transmissionColor, "in", "transmission_color", Type::Color3);
    const Link link_transmissionColor = emit(
        node_transmissionColor, "ND_dot_color3", "transmissionColor", Type::Color3);
    *result = link_transmissionColor;
    return true;
  }
  if (output_name == "transmission_depth_out") {
    if (!read_operand("transmission_depth"))
      return false;
    Node node_transmissionDepth;
    copy(node_transmissionDepth, "in", "transmission_depth", Type::Float);
    const Link link_transmissionDepth = emit(
        node_transmissionDepth, "ND_dot_float", "transmissionDepth", Type::Float);
    *result = link_transmissionDepth;
    return true;
  }
  if (output_name == "transmission_scatter_out") {
    if (!read_operand("transmission_scatter"))
      return false;
    Node node_transmissionScatter;
    copy(node_transmissionScatter, "in", "transmission_scatter", Type::Color3);
    const Link link_transmissionScatter = emit(
        node_transmissionScatter, "ND_dot_color3", "transmissionScatter", Type::Color3);
    *result = link_transmissionScatter;
    return true;
  }
  if (output_name == "transmission_scatter_anisotropy_out") {
    if (!read_operand("transmission_scatter_anisotropy"))
      return false;
    Node node_transmissionScatterAnisotropy;
    copy(node_transmissionScatterAnisotropy, "in", "transmission_scatter_anisotropy", Type::Float);
    const Link link_transmissionScatterAnisotropy = emit(node_transmissionScatterAnisotropy,
                                                         "ND_dot_float",
                                                         "transmissionScatterAnisotropy",
                                                         Type::Float);
    *result = link_transmissionScatterAnisotropy;
    return true;
  }
  if (output_name == "transmission_dispersion_out") {
    if (!read_operand("transmission_dispersion_scale"))
      return false;
    Node node_transmissionDispersion;
    copy(node_transmissionDispersion, "in", "transmission_dispersion_scale", Type::Float);
    const Link link_transmissionDispersion = emit(
        node_transmissionDispersion, "ND_dot_float", "transmissionDispersion", Type::Float);
    *result = link_transmissionDispersion;
    return true;
  }
  if (output_name == "subsurface_out") {
    if (!read_operand("subsurface_weight"))
      return false;
    Node node_subsurface;
    copy(node_subsurface, "in", "subsurface_weight", Type::Float);
    const Link link_subsurface = emit(node_subsurface, "ND_dot_float", "subsurface", Type::Float);
    *result = link_subsurface;
    return true;
  }
  if (output_name == "subsurface_color_out") {
    if (!read_operand("subsurface_color") || !read_operand("coat_ior") ||
        !read_operand("base_color") || !read_operand("specular_weight") ||
        !read_operand("subsurface_weight") || !read_operand("base_metalness") ||
        !read_operand("coat_weight") || !read_operand("coat_darkening"))
      return false;
    Node node_coat_ior_minus_one;
    copy(node_coat_ior_minus_one, "in1", "coat_ior", Type::Float);
    node_coat_ior_minus_one.inputs["in2"] = 1.0f;
    const Link link_coat_ior_minus_one = emit(
        node_coat_ior_minus_one, "ND_subtract_float", "coat_ior_minus_one", Type::Float);
    Node node_coat_ior_plus_one;
    node_coat_ior_plus_one.inputs["in1"] = 1.0f;
    copy(node_coat_ior_plus_one, "in2", "coat_ior", Type::Float);
    const Link link_coat_ior_plus_one = emit(
        node_coat_ior_plus_one, "ND_add_float", "coat_ior_plus_one", Type::Float);
    Node node_coat_ior_to_F0_sqrt;
    node_coat_ior_to_F0_sqrt.links["in1"] = link_coat_ior_minus_one;
    node_coat_ior_to_F0_sqrt.links["in2"] = link_coat_ior_plus_one;
    const Link link_coat_ior_to_F0_sqrt = emit(
        node_coat_ior_to_F0_sqrt, "ND_divide_float", "coat_ior_to_F0_sqrt", Type::Float);
    Node node_coat_ior_to_F0;
    node_coat_ior_to_F0.links["in1"] = link_coat_ior_to_F0_sqrt;
    node_coat_ior_to_F0.links["in2"] = link_coat_ior_to_F0_sqrt;
    const Link link_coat_ior_to_F0 = emit(
        node_coat_ior_to_F0, "ND_multiply_float", "coat_ior_to_F0", Type::Float);
    Node node_one_minus_coat_F0;
    node_one_minus_coat_F0.inputs["in1"] = 1.0f;
    node_one_minus_coat_F0.links["in2"] = link_coat_ior_to_F0;
    const Link link_one_minus_coat_F0 = emit(
        node_one_minus_coat_F0, "ND_subtract_float", "one_minus_coat_F0", Type::Float);
    Node node_coat_ior_sqr;
    copy(node_coat_ior_sqr, "in1", "coat_ior", Type::Float);
    copy(node_coat_ior_sqr, "in2", "coat_ior", Type::Float);
    const Link link_coat_ior_sqr = emit(
        node_coat_ior_sqr, "ND_multiply_float", "coat_ior_sqr", Type::Float);
    Node node_one_minus_coat_F0_over_eta2;
    node_one_minus_coat_F0_over_eta2.links["in1"] = link_one_minus_coat_F0;
    node_one_minus_coat_F0_over_eta2.links["in2"] = link_coat_ior_sqr;
    const Link link_one_minus_coat_F0_over_eta2 = emit(node_one_minus_coat_F0_over_eta2,
                                                       "ND_divide_float",
                                                       "one_minus_coat_F0_over_eta2",
                                                       Type::Float);
    Node node_Kcoat;
    node_Kcoat.inputs["in1"] = 1.0f;
    node_Kcoat.links["in2"] = link_one_minus_coat_F0_over_eta2;
    const Link link_Kcoat = emit(node_Kcoat, "ND_subtract_float", "Kcoat", Type::Float);
    Node node_one_minus_Kcoat;
    node_one_minus_Kcoat.inputs["in1"] = 1.0f;
    node_one_minus_Kcoat.links["in2"] = link_Kcoat;
    const Link link_one_minus_Kcoat = emit(
        node_one_minus_Kcoat, "ND_subtract_float", "one_minus_Kcoat", Type::Float);
    Node node_one_minus_Kcoat_color;
    node_one_minus_Kcoat_color.links["in"] = link_one_minus_Kcoat;
    const Link link_one_minus_Kcoat_color = emit(node_one_minus_Kcoat_color,
                                                 "ND_convert_float_color3",
                                                 "one_minus_Kcoat_color",
                                                 Type::Color3);
    Node node_Emetal;
    copy(node_Emetal, "in1", "base_color", Type::Color3);
    copy(node_Emetal, "in2", "specular_weight", Type::Float);
    const Link link_Emetal = emit(node_Emetal, "ND_multiply_color3FA", "Emetal", Type::Color3);
    Node node_Edielectric;
    copy(node_Edielectric, "fg", "subsurface_color", Type::Color3);
    copy(node_Edielectric, "bg", "base_color", Type::Color3);
    copy(node_Edielectric, "mix", "subsurface_weight", Type::Float);
    const Link link_Edielectric = emit(
        node_Edielectric, "ND_mix_color3", "Edielectric", Type::Color3);
    Node node_Ebase;
    node_Ebase.links["fg"] = link_Emetal;
    node_Ebase.links["bg"] = link_Edielectric;
    copy(node_Ebase, "mix", "base_metalness", Type::Float);
    const Link link_Ebase = emit(node_Ebase, "ND_mix_color3", "Ebase", Type::Color3);
    Node node_Ebase_Kcoat;
    node_Ebase_Kcoat.links["in1"] = link_Ebase;
    node_Ebase_Kcoat.links["in2"] = link_Kcoat;
    const Link link_Ebase_Kcoat = emit(
        node_Ebase_Kcoat, "ND_multiply_color3FA", "Ebase_Kcoat", Type::Color3);
    Node node_one_minus_Ebase_Kcoat;
    node_one_minus_Ebase_Kcoat.color3_inputs["in1"] = make_float3(1.0f, 1.0f, 1.0f);
    node_one_minus_Ebase_Kcoat.links["in2"] = link_Ebase_Kcoat;
    const Link link_one_minus_Ebase_Kcoat = emit(
        node_one_minus_Ebase_Kcoat, "ND_subtract_color3", "one_minus_Ebase_Kcoat", Type::Color3);
    Node node_base_darkening;
    node_base_darkening.links["in1"] = link_one_minus_Kcoat_color;
    node_base_darkening.links["in2"] = link_one_minus_Ebase_Kcoat;
    const Link link_base_darkening = emit(
        node_base_darkening, "ND_divide_color3", "base_darkening", Type::Color3);
    Node node_coat_weight_times_coat_darkening;
    copy(node_coat_weight_times_coat_darkening, "in1", "coat_weight", Type::Float);
    copy(node_coat_weight_times_coat_darkening, "in2", "coat_darkening", Type::Float);
    const Link link_coat_weight_times_coat_darkening = emit(node_coat_weight_times_coat_darkening,
                                                            "ND_multiply_float",
                                                            "coat_weight_times_coat_darkening",
                                                            Type::Float);
    Node node_modulated_base_darkening;
    node_modulated_base_darkening.links["fg"] = link_base_darkening;
    node_modulated_base_darkening.color3_inputs["bg"] = make_float3(1.0f, 1.0f, 1.0f);
    node_modulated_base_darkening.links["mix"] = link_coat_weight_times_coat_darkening;
    const Link link_modulated_base_darkening = emit(
        node_modulated_base_darkening, "ND_mix_color3", "modulated_base_darkening", Type::Color3);
    Node node_subsurfaceColor;
    copy(node_subsurfaceColor, "in1", "subsurface_color", Type::Color3);
    node_subsurfaceColor.links["in2"] = link_modulated_base_darkening;
    const Link link_subsurfaceColor = emit(
        node_subsurfaceColor, "ND_multiply_color3", "subsurfaceColor", Type::Color3);
    *result = link_subsurfaceColor;
    return true;
  }
  if (output_name == "subsurface_radius_out") {
    if (!read_operand("subsurface_radius_scale"))
      return false;
    Node node_subsurfaceRadius;
    copy(node_subsurfaceRadius, "in", "subsurface_radius_scale", Type::Color3);
    const Link link_subsurfaceRadius = emit(
        node_subsurfaceRadius, "ND_dot_color3", "subsurfaceRadius", Type::Color3);
    *result = link_subsurfaceRadius;
    return true;
  }
  if (output_name == "subsurface_scale_out") {
    if (!read_operand("subsurface_radius"))
      return false;
    Node node_subsurfaceScale;
    copy(node_subsurfaceScale, "in", "subsurface_radius", Type::Float);
    const Link link_subsurfaceScale = emit(
        node_subsurfaceScale, "ND_dot_float", "subsurfaceScale", Type::Float);
    *result = link_subsurfaceScale;
    return true;
  }
  if (output_name == "subsurface_anisotropy_out") {
    if (!read_operand("subsurface_scatter_anisotropy"))
      return false;
    Node node_subsurfaceAnisotropy;
    copy(node_subsurfaceAnisotropy, "in", "subsurface_scatter_anisotropy", Type::Float);
    const Link link_subsurfaceAnisotropy = emit(
        node_subsurfaceAnisotropy, "ND_dot_float", "subsurfaceAnisotropy", Type::Float);
    *result = link_subsurfaceAnisotropy;
    return true;
  }
  if (output_name == "sheen_out") {
    if (!read_operand("fuzz_weight"))
      return false;
    Node node_sheen;
    copy(node_sheen, "in", "fuzz_weight", Type::Float);
    const Link link_sheen = emit(node_sheen, "ND_dot_float", "sheen", Type::Float);
    *result = link_sheen;
    return true;
  }
  if (output_name == "sheen_color_out") {
    if (!read_operand("fuzz_color"))
      return false;
    Node node_sheenColor;
    copy(node_sheenColor, "in", "fuzz_color", Type::Color3);
    const Link link_sheenColor = emit(
        node_sheenColor, "ND_dot_color3", "sheenColor", Type::Color3);
    *result = link_sheenColor;
    return true;
  }
  if (output_name == "sheen_roughness_out") {
    if (!read_operand("fuzz_roughness"))
      return false;
    Node node_sheenRoughness;
    copy(node_sheenRoughness, "in1", "fuzz_roughness", Type::Float);
    node_sheenRoughness.inputs["in2"] = 2.5f;
    const Link link_sheenRoughness = emit(
        node_sheenRoughness, "ND_power_float", "sheenRoughness", Type::Float);
    *result = link_sheenRoughness;
    return true;
  }
  if (output_name == "coat_out") {
    if (!read_operand("coat_weight"))
      return false;
    Node node_coat;
    copy(node_coat, "in", "coat_weight", Type::Float);
    const Link link_coat = emit(node_coat, "ND_dot_float", "coat", Type::Float);
    *result = link_coat;
    return true;
  }
  if (output_name == "coat_color_out") {
    if (!read_operand("coat_color"))
      return false;
    Node node_coatColor;
    copy(node_coatColor, "in", "coat_color", Type::Color3);
    const Link link_coatColor = emit(node_coatColor, "ND_dot_color3", "coatColor", Type::Color3);
    *result = link_coatColor;
    return true;
  }
  if (output_name == "coat_roughness_out") {
    if (!read_operand("coat_roughness"))
      return false;
    Node node_coatRoughness;
    copy(node_coatRoughness, "in", "coat_roughness", Type::Float);
    const Link link_coatRoughness = emit(
        node_coatRoughness, "ND_dot_float", "coatRoughness", Type::Float);
    *result = link_coatRoughness;
    return true;
  }
  if (output_name == "coat_anisotropy_out") {
    if (!read_operand("coat_roughness_anisotropy"))
      return false;
    Node node_coatAnisotropy;
    copy(node_coatAnisotropy, "in", "coat_roughness_anisotropy", Type::Float);
    const Link link_coatAnisotropy = emit(
        node_coatAnisotropy, "ND_dot_float", "coatAnisotropy", Type::Float);
    *result = link_coatAnisotropy;
    return true;
  }
  if (output_name == "coat_IOR_out") {
    if (!read_operand("coat_ior"))
      return false;
    Node node_coatIOR;
    copy(node_coatIOR, "in", "coat_ior", Type::Float);
    const Link link_coatIOR = emit(node_coatIOR, "ND_dot_float", "coatIOR", Type::Float);
    *result = link_coatIOR;
    return true;
  }
  if (output_name == "coat_affect_roughness_out") {
    Node node_coatAffectRoughness;
    node_coatAffectRoughness.inputs["value"] = 1.0f;
    const Link link_coatAffectRoughness = emit(
        node_coatAffectRoughness, "ND_constant_float", "coatAffectRoughness", Type::Float);
    *result = link_coatAffectRoughness;
    return true;
  }
  if (output_name == "thin_film_thickness_out") {
    if (!read_operand("thin_film_weight") || !read_operand("thin_film_thickness"))
      return false;
    Node node_thinFilmThicknessConversion;
    copy(node_thinFilmThicknessConversion, "in1", "thin_film_thickness", Type::Float);
    node_thinFilmThicknessConversion.inputs["in2"] = 1000.0f;
    const Link link_thinFilmThicknessConversion = emit(node_thinFilmThicknessConversion,
                                                       "ND_multiply_float",
                                                       "thinFilmThicknessConversion",
                                                       Type::Float);
    Node node_thinFilmThickness;
    copy(node_thinFilmThickness, "value1", "thin_film_weight", Type::Float);
    node_thinFilmThickness.inputs["value2"] = 0.0f;
    node_thinFilmThickness.links["in1"] = link_thinFilmThicknessConversion;
    node_thinFilmThickness.inputs["in2"] = 0.0f;
    const Link link_thinFilmThickness = emit(
        node_thinFilmThickness, "ND_ifgreater_float", "thinFilmThickness", Type::Float);
    *result = link_thinFilmThickness;
    return true;
  }
  if (output_name == "thin_film_IOR_out") {
    if (!read_operand("thin_film_ior"))
      return false;
    Node node_thinFilmIOR;
    copy(node_thinFilmIOR, "in", "thin_film_ior", Type::Float);
    const Link link_thinFilmIOR = emit(
        node_thinFilmIOR, "ND_dot_float", "thinFilmIOR", Type::Float);
    *result = link_thinFilmIOR;
    return true;
  }
  if (output_name == "emission_out") {
    if (!read_operand("emission_luminance"))
      return false;
    Node node_emission;
    copy(node_emission, "in", "emission_luminance", Type::Float);
    const Link link_emission = emit(node_emission, "ND_dot_float", "emission", Type::Float);
    *result = link_emission;
    return true;
  }
  if (output_name == "emission_color_out") {
    if (!read_operand("emission_color"))
      return false;
    Node node_emissionColor;
    copy(node_emissionColor, "in", "emission_color", Type::Color3);
    const Link link_emissionColor = emit(
        node_emissionColor, "ND_dot_color3", "emissionColor", Type::Color3);
    *result = link_emissionColor;
    return true;
  }
  if (output_name == "opacity_out") {
    if (!read_operand("geometry_opacity"))
      return false;
    Node node_geometryOpacity;
    copy(node_geometryOpacity, "in", "geometry_opacity", Type::Float);
    const Link link_geometryOpacity = emit(
        node_geometryOpacity, "ND_convert_float_color3", "geometryOpacity", Type::Color3);
    *result = link_geometryOpacity;
    return true;
  }
  if (output_name == "thin_walled_out") {
    if (!read_operand("geometry_thin_walled"))
      return false;
    Node node_geometryThinWalled;
    copy(node_geometryThinWalled, "in", "geometry_thin_walled", Type::Boolean);
    const Link link_geometryThinWalled = emit(
        node_geometryThinWalled, "ND_dot_boolean", "geometryThinWalled", Type::Boolean);
    *result = link_geometryThinWalled;
    return true;
  }
  set_error(error_message, nodedef + " has unimplemented SDK output '" + output_name + "'");
  return false;
}

bool read_standard_surface_to_open_pbr_output(
    const pxr::UsdShadeShader &source,
    const string &output_name,
    Graph *graph,
    Link *result,
    std::unordered_set<string> *active_shaders,
    std::unordered_map<string, string> *emitted_float_shaders,
    std::unordered_map<string, string> *emitted_color4_shaders,
    std::unordered_map<string, string> *emitted_boolean_shaders,
    const int depth,
    string *error_message)
{
  const string nodedef = standard_surface_to_open_pbr_id;
  const string path = source.GetPath().GetString();
  struct InputSpec {
    const char *name;
    Type type;
    float3 fallback;
  };
  const InputSpec input_specs[] = {
      {"base", Type::Float, make_float3(0.8f, 0.8f, 0.8f)},
      {"base_color", Type::Color3, make_float3(1.0f, 1.0f, 1.0f)},
      {"diffuse_roughness", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"metalness", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"specular", Type::Float, make_float3(1.0f, 1.0f, 1.0f)},
      {"specular_color", Type::Color3, make_float3(1.0f, 1.0f, 1.0f)},
      {"specular_roughness", Type::Float, make_float3(0.2f, 0.2f, 0.2f)},
      {"specular_IOR", Type::Float, make_float3(1.5f, 1.5f, 1.5f)},
      {"specular_anisotropy", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"transmission", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"transmission_color", Type::Color3, make_float3(1.0f, 1.0f, 1.0f)},
      {"transmission_depth", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"transmission_scatter", Type::Color3, make_float3(0.0f, 0.0f, 0.0f)},
      {"transmission_scatter_anisotropy", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"transmission_dispersion", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"subsurface", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"subsurface_color", Type::Color3, make_float3(1.0f, 1.0f, 1.0f)},
      {"subsurface_radius", Type::Color3, make_float3(1.0f, 1.0f, 1.0f)},
      {"subsurface_scale", Type::Float, make_float3(1.0f, 1.0f, 1.0f)},
      {"subsurface_anisotropy", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"sheen", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"sheen_color", Type::Color3, make_float3(1.0f, 1.0f, 1.0f)},
      {"sheen_roughness", Type::Float, make_float3(0.3f, 0.3f, 0.3f)},
      {"coat", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"coat_color", Type::Color3, make_float3(1.0f, 1.0f, 1.0f)},
      {"coat_roughness", Type::Float, make_float3(0.1f, 0.1f, 0.1f)},
      {"coat_anisotropy", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"coat_IOR", Type::Float, make_float3(1.5f, 1.5f, 1.5f)},
      {"coat_affect_roughness", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"thin_film_thickness", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"thin_film_IOR", Type::Float, make_float3(1.5f, 1.5f, 1.5f)},
      {"emission", Type::Float, make_float3(0.0f, 0.0f, 0.0f)},
      {"emission_color", Type::Color3, make_float3(1.0f, 1.0f, 1.0f)},
      {"opacity", Type::Color3, make_float3(1.0f, 1.0f, 1.0f)},
      {"thin_walled", Type::Boolean, make_float3(0.0f, 0.0f, 0.0f)},
  };
  struct OutputSpec {
    const char *name;
    Type type;
    const char *identity;
  };
  static const OutputSpec output_specs[] = {
      {"base_weight_out", Type::Float, "base"},
      {"base_color_out", Type::Color3, nullptr},
      {"base_diffuse_roughness_out", Type::Float, "diffuse_roughness"},
      {"base_metalness_out", Type::Float, "metalness"},
      {"specular_weight_out", Type::Float, nullptr},
      {"specular_color_out", Type::Color3, nullptr},
      {"specular_roughness_out", Type::Float, "specular_roughness"},
      {"specular_ior_out", Type::Float, "specular_IOR"},
      {"specular_roughness_anisotropy_out", Type::Float, "specular_anisotropy"},
      {"transmission_weight_out", Type::Float, "transmission"},
      {"transmission_color_out", Type::Color3, "transmission_color"},
      {"transmission_depth_out", Type::Float, "transmission_depth"},
      {"transmission_scatter_out", Type::Color3, "transmission_scatter"},
      {"transmission_scatter_anisotropy_out", Type::Float, "transmission_scatter_anisotropy"},
      {"transmission_dispersion_scale_out", Type::Float, "transmission_dispersion"},
      {"subsurface_weight_out", Type::Float, "subsurface"},
      {"subsurface_color_out", Type::Color3, "subsurface_color"},
      {"subsurface_radius_out", Type::Float, "subsurface_scale"},
      {"subsurface_radius_scale_out", Type::Color3, "subsurface_radius"},
      {"subsurface_scatter_anisotropy_out", Type::Float, "subsurface_anisotropy"},
      {"fuzz_weight_out", Type::Float, "sheen"},
      {"fuzz_color_out", Type::Color3, "sheen_color"},
      {"fuzz_roughness_out", Type::Float, nullptr},
      {"coat_weight_out", Type::Float, nullptr},
      {"coat_color_out", Type::Color3, "coat_color"},
      {"coat_roughness_out", Type::Float, "coat_roughness"},
      {"coat_roughness_anisotropy_out", Type::Float, "coat_anisotropy"},
      {"coat_ior_out", Type::Float, "coat_IOR"},
      {"coat_darkening_out", Type::Float, "coat_affect_roughness"},
      {"thin_film_weight_out", Type::Float, nullptr},
      {"thin_film_thickness_out", Type::Float, nullptr},
      {"thin_film_ior_out", Type::Float, "thin_film_IOR"},
      {"emission_luminance_out", Type::Float, "emission"},
      {"emission_color_out", Type::Color3, "emission_color"},
      {"geometry_opacity_out", Type::Float, nullptr},
      {"geometry_thin_walled_out", Type::Boolean, "thin_walled"},
  };
  const OutputSpec *selected = nullptr;
  for (const auto &spec : output_specs) {
    if (output_name == spec.name) {
      selected = &spec;
      break;
    }
  }
  const pxr::UsdShadeOutput output = source.GetOutput(pxr::TfToken(output_name));
  if (!selected || !output ||
      (selected->type == Type::Float && output.GetTypeName() != pxr::SdfValueTypeNames->Float) ||
      (selected->type == Type::Color3 &&
       (output.GetTypeName() != pxr::SdfValueTypeNames->Color3f ||
        !output.GetAttr().GetColorSpace().IsEmpty())) ||
      (selected->type == Type::Boolean && output.GetTypeName() != pxr::SdfValueTypeNames->Bool))
  {
    set_error(error_message, nodedef + " has invalid typed output '" + output_name + "'");
    return false;
  }
  Node operands;
  std::unordered_map<string, string> local_float, local_color4, local_boolean;
  auto *floats = emitted_float_shaders ? emitted_float_shaders : &local_float;
  auto *colors4 = emitted_color4_shaders ? emitted_color4_shaders : &local_color4;
  auto *booleans = emitted_boolean_shaders ? emitted_boolean_shaders : &local_boolean;
  const auto read_operand = [&](const char *name) {
    const InputSpec *spec = nullptr;
    for (const auto &entry : input_specs) {
      if (string(name) == entry.name) {
        spec = &entry;
        break;
      }
    }
    if (!spec) {
      set_error(error_message, nodedef + " has unknown SDK operand");
      return false;
    }
    const auto value = source.GetInput(pxr::TfToken(name));
    pxr::SdfPathVector connections;
    if (value) {
      value.GetAttr().GetConnections(&connections);
      const bool correct_type = spec->type == Type::Float ?
                                    value.GetTypeName() == pxr::SdfValueTypeNames->Float :
                                spec->type == Type::Color3 ?
                                    value.GetTypeName() == pxr::SdfValueTypeNames->Color3f :
                                    value.GetTypeName() == pxr::SdfValueTypeNames->Bool;
      if (!correct_type || value.GetAttr().GetNumTimeSamples() != 0 ||
          (spec->type == Type::Color3 && !value.GetAttr().GetColorSpace().IsEmpty()) ||
          connections.size() > 1 || (!connections.empty() && !value.HasConnectedSource()))
      {
        set_error(error_message, nodedef + " has invalid typed input '" + name + "'");
        return false;
      }
    }
    if (!value || (!value.GetAttr().HasAuthoredValueOpinion() && connections.empty())) {
      if (spec->type == Type::Float)
        operands.inputs[name] = spec->fallback.x;
      else if (spec->type == Type::Color3)
        operands.color3_inputs[name] = spec->fallback;
      else
        operands.int_inputs[name] = spec->fallback.x != 0.0f ? 1 : 0;
      return true;
    }
    if (spec->type == Type::Float) {
      return read_float_operand(source,
                                nodedef,
                                name,
                                graph,
                                &operands,
                                active_shaders,
                                floats,
                                colors4,
                                depth + 1,
                                error_message);
    }
    if (spec->type == Type::Color3) {
      return read_color3_operand(source,
                                 nodedef,
                                 name,
                                 graph,
                                 &operands,
                                 active_shaders,
                                 colors4,
                                 depth + 1,
                                 error_message);
    }
    if (value.HasConnectedSource()) {
      Link link;
      if (!read_boolean_output(
              value, graph, &link, active_shaders, booleans, depth + 1, error_message))
        return false;
      operands.links[name] = link;
      return true;
    }
    bool literal;
    if (!value.Get(&literal)) {
      set_error(error_message,
                nodedef + " requires literal or connected boolean input '" + name + "'");
      return false;
    }
    operands.int_inputs[name] = literal ? 1 : 0;
    return true;
  };
  const auto copy = [&](Node &node, const char *port, const char *name, const Type type) {
    const auto link = operands.links.find(name);
    if (link != operands.links.end())
      node.links[port] = link->second;
    else if (type == Type::Float)
      node.inputs[port] = operands.inputs.at(name);
    else if (type == Type::Color3)
      node.color3_inputs[port] = operands.color3_inputs.at(name);
    else
      node.int_inputs[port] = operands.int_inputs.at(name);
  };
  const auto emit = [&](Node &node, const char *id, const char *suffix, const Type type) {
    const string stem = source.GetPrim().GetName().GetString() + "." + output_name + "." + suffix;
    node.name = unique_node_name(*graph, stem, path + "." + output_name + "." + suffix);
    node.nodedef = id;
    node.outputs["out"] = type;
    const Link link{node.name, "out", type};
    graph->nodes.push_back(std::move(node));
    return link;
  };
  if (selected->identity) {
    if (!read_operand(selected->identity))
      return false;
    Node identity;
    copy(identity, "in", selected->identity, selected->type);
    const char *id = selected->type == Type::Float  ? dot_float_id :
                     selected->type == Type::Color3 ? dot_color3_id :
                                                      dot_boolean_id;
    *result = emit(identity, id, "identity", selected->type);
    return true;
  }
  if (output_name == "base_color_out") {
    if (!read_operand("base_color") || !read_operand("coat_color") || !read_operand("coat"))
      return false;
    Node coat;
    copy(coat, "fg", "coat_color", Type::Color3);
    coat.color3_inputs["bg"] = make_float3(1.0f, 1.0f, 1.0f);
    copy(coat, "mix", "coat", Type::Float);
    const Link attenuation = emit(coat, mix_color3_id, "coatAttenuation", Type::Color3);
    Node base;
    copy(base, "in1", "base_color", Type::Color3);
    base.links["in2"] = attenuation;
    *result = emit(base, multiply_color3_id, "baseColor", Type::Color3);
    return true;
  }
  if (output_name == "specular_color_out") {
    if (!read_operand("specular_color"))
      return false;
    Node vector;
    copy(vector, "in", "specular_color", Type::Color3);
    const Link vector_link = emit(vector, convert_color3_vector3_id, "specVector", Type::Vector3);
    Node sum;
    sum.links["in1"] = vector_link;
    sum.vector3_inputs["in2"] = make_float3(1.0f, 1.0f, 1.0f);
    const Link total = emit(sum, dotproduct_vector3_id, "dotProd", Type::Float);
    Node select;
    select.inputs["value1"] = 0.0f;
    select.links["value2"] = total;
    select.color3_inputs["in1"] = make_float3(1.0f, 1.0f, 1.0f);
    copy(select, "in2", "specular_color", Type::Color3);
    *result = emit(select, ifequal_color3_id, "specColor", Type::Color3);
    return true;
  }
  if (output_name == "fuzz_roughness_out") {
    if (!read_operand("sheen_roughness"))
      return false;
    Node power;
    copy(power, "in1", "sheen_roughness", Type::Float);
    power.inputs["in2"] = 0.4f;
    *result = emit(power, power_float_id, "fuzzRoughness", Type::Float);
    return true;
  }
  if (output_name == "geometry_opacity_out") {
    if (!read_operand("opacity"))
      return false;
    Node extract;
    copy(extract, "in", "opacity", Type::Color3);
    extract.int_inputs["index"] = 0;
    *result = emit(extract, extract_color3_id, "geometryOpacity", Type::Float);
    return true;
  }
  if (output_name == "specular_weight_out") {
    if (!read_operand("metalness") || !read_operand("specular"))
      return false;
    Node select;
    copy(select, "value1", "metalness", Type::Float);
    select.inputs["value2"] = 0.0f;
    select.inputs["in1"] = 1.0f;
    copy(select, "in2", "specular", Type::Float);
    *result = emit(select, ifgreater_float_id, "specWeight", Type::Float);
    return true;
  }
  if (output_name == "coat_weight_out") {
    if (!read_operand("coat") || !read_operand("metalness"))
      return false;
    Node product;
    copy(product, "in1", "coat", Type::Float);
    copy(product, "in2", "metalness", Type::Float);
    const Link metallic = emit(product, multiply_float_id, "coatMetallic", Type::Float);
    Node select;
    select.links["value1"] = metallic;
    select.inputs["value2"] = 0.0f;
    select.inputs["in1"] = 0.0f;
    copy(select, "in2", "coat", Type::Float);
    *result = emit(select, ifgreater_float_id, "coatWeight", Type::Float);
    return true;
  }
  if (output_name == "thin_film_weight_out" || output_name == "thin_film_thickness_out") {
    if (!read_operand("thin_film_thickness"))
      return false;
    Node scale;
    copy(scale, "in1", "thin_film_thickness", Type::Float);
    scale.inputs["in2"] = 0.001f;
    const Link thickness = emit(
        scale, multiply_float_id, "thinFilmThicknessConversion", Type::Float);
    Node select;
    if (output_name == "thin_film_thickness_out") {
      select.links["in"] = thickness;
      *result = emit(select, dot_float_id, "thinFilmThickness", Type::Float);
    }
    else {
      select.links["value1"] = thickness;
      select.inputs["value2"] = 0.0f;
      select.inputs["in1"] = 1.0f;
      select.inputs["in2"] = 0.0f;
      *result = emit(select, ifgreater_float_id, "thinFilmWeight", Type::Float);
    }
    return true;
  }
  set_error(error_message, nodedef + " has unimplemented SDK output '" + output_name + "'");
  return false;
}

/* Exact MaterialX 1.39 standard_surface_to_usd.mtlx named-output expansion.
 * Called inside the typed reader's active-shader/depth guard. Only operands
 * used by the selected output are read; authored graphs remain unchanged. */
bool read_standard_surface_to_usd_output(
    const pxr::UsdShadeShader &source,
    const string &output_name,
    Graph *graph,
    Link *result,
    std::unordered_set<string> *active_shaders,
    std::unordered_map<string, string> *emitted_float_shaders,
    std::unordered_map<string, string> *emitted_color4_shaders,
    const int depth,
    string *error_message)
{
  const string nodedef = standard_surface_to_usd_id;
  const string path = source.GetPath().GetString();
  const bool color = output_name == "diffuseColor_out" || output_name == "emissiveColor_out";
  const bool vector = output_name == "normal_out";
  const char *identity_input = output_name == "metallic_out"           ? "metalness" :
                               output_name == "roughness_out"          ? "specular_roughness" :
                               output_name == "clearcoatRoughness_out" ? "coat_roughness" :
                               output_name == "ior_out"                ? "specular_IOR" :
                                                                         nullptr;
  if (!color && !vector && !identity_input && output_name != "clearcoat_out" &&
      output_name != "opacity_out")
  {
    set_error(error_message, nodedef + " has unsupported output '" + output_name + "'");
    return false;
  }
  const pxr::UsdShadeOutput output = source.GetOutput(pxr::TfToken(output_name));
  if (!output || (color && output.GetTypeName() != pxr::SdfValueTypeNames->Color3f) ||
      (vector && !is_usd_vector3_type(output.GetTypeName())) ||
      (!color && !vector && output.GetTypeName() != pxr::SdfValueTypeNames->Float) ||
      (color && !output.GetAttr().GetColorSpace().IsEmpty()))
  {
    set_error(error_message, nodedef + " has invalid typed output '" + output_name + "'");
    return false;
  }
  Node operands;
  std::unordered_map<string, string> local_float_shaders;
  std::unordered_map<string, string> local_color4_shaders;
  auto *float_shaders = emitted_float_shaders ? emitted_float_shaders : &local_float_shaders;
  auto *color4_shaders = emitted_color4_shaders ? emitted_color4_shaders : &local_color4_shaders;
  const auto read_operand = [&](const char *name, const Type type, const float3 fallback) {
    const pxr::UsdShadeInput value = source.GetInput(pxr::TfToken(name));
    pxr::SdfPathVector connections;
    if (value) {
      value.GetAttr().GetConnections(&connections);
      const bool correct_type = type == Type::Float ?
                                    value.GetTypeName() == pxr::SdfValueTypeNames->Float :
                                type == Type::Color3 ?
                                    value.GetTypeName() == pxr::SdfValueTypeNames->Color3f :
                                    is_usd_vector3_type(value.GetTypeName());
      if (!correct_type || value.GetAttr().GetNumTimeSamples() != 0 ||
          (type == Type::Color3 && !value.GetAttr().GetColorSpace().IsEmpty()) ||
          connections.size() > 1 || (!connections.empty() && !value.HasConnectedSource()))
      {
        set_error(error_message, nodedef + " has invalid typed input '" + name + "'");
        return false;
      }
    }
    /* Missing/typed-unvalued ports use SDK defaults; explicit blocks do not. */
    if (!value || (!value.GetAttr().HasAuthoredValueOpinion() && connections.empty())) {
      if (type == Type::Float) {
        operands.inputs[name] = fallback.x;
      }
      else if (type == Type::Color3) {
        operands.color3_inputs[name] = fallback;
      }
      else {
        operands.vector3_inputs[name] = fallback;
      }
      return true;
    }
    if (type == Type::Float) {
      return read_float_operand(source,
                                nodedef,
                                name,
                                graph,
                                &operands,
                                active_shaders,
                                float_shaders,
                                color4_shaders,
                                depth + 1,
                                error_message);
    }
    if (type == Type::Color3) {
      return read_color3_operand(source,
                                 nodedef,
                                 name,
                                 graph,
                                 &operands,
                                 active_shaders,
                                 color4_shaders,
                                 depth + 1,
                                 error_message);
    }
    return read_vector3_operand(
        source, nodedef, name, graph, &operands, active_shaders, depth + 1, error_message);
  };
  const auto scalar = [&](const char *name, const float fallback) {
    return read_operand(name, Type::Float, make_float3(fallback, fallback, fallback));
  };
  const auto color_input = [&](const char *name, const float fallback) {
    return read_operand(name, Type::Color3, make_float3(fallback, fallback, fallback));
  };
  const auto copy_operand = [&](Node &node, const char *port, const char *name, const Type type) {
    const auto link = operands.links.find(name);
    if (link != operands.links.end()) {
      node.links[port] = link->second;
    }
    else if (type == Type::Float) {
      node.inputs[port] = operands.inputs.at(name);
    }
    else if (type == Type::Color3) {
      node.color3_inputs[port] = operands.color3_inputs.at(name);
    }
    else {
      node.vector3_inputs[port] = operands.vector3_inputs.at(name);
    }
  };
  const auto emit = [&](Node &node, const char *id, const char *suffix, const Type type) {
    const string stem = source.GetPrim().GetName().GetString() + "." + output_name + "." + suffix;
    node.name = unique_node_name(*graph, stem, path + "." + output_name + "." + suffix);
    node.nodedef = id;
    node.outputs["out"] = type;
    const Link link{node.name, "out", type};
    graph->nodes.push_back(std::move(node));
    return link;
  };
  if (identity_input) {
    const float fallback = output_name == "roughness_out"          ? 0.2f :
                           output_name == "clearcoatRoughness_out" ? 0.1f :
                           output_name == "ior_out"                ? 1.5f :
                                                                     0.0f;
    if (!scalar(identity_input, fallback)) {
      return false;
    }
    /* The existing graph TranslationPassthroughSpec covers these four exact
     * identities and validates/lowerers their named output unchanged. */
    Node identity;
    identity.name = unique_node_name(*graph, source.GetPrim().GetName().GetString(), path);
    identity.nodedef = nodedef;
    copy_operand(identity, identity_input, identity_input, Type::Float);
    identity.outputs[output_name] = Type::Float;
    *result = {identity.name, output_name, Type::Float};
    graph->nodes.push_back(std::move(identity));
    return true;
  }
  if (color) {
    if (!scalar("coat", 0.0f) || !color_input("coat_color", 1.0f)) {
      return false;
    }
    const bool diffuse = output_name == "diffuseColor_out";
    if (diffuse ? (!scalar("base", 1.0f) || !color_input("base_color", 0.8f) ||
                   !scalar("subsurface", 0.0f) || !color_input("subsurface_color", 1.0f)) :
                  (!scalar("emission", 0.0f) || !color_input("emission_color", 1.0f)))
    {
      return false;
    }
    Node scaled;
    copy_operand(scaled, "in1", diffuse ? "base_color" : "emission_color", Type::Color3);
    copy_operand(scaled, "in2", diffuse ? "base" : "emission", Type::Float);
    Link surface = emit(scaled,
                        multiply_color3_fa_id,
                        diffuse ? "scaledBaseColor" : "scaledEmissionColor",
                        Type::Color3);
    if (diffuse) {
      Node base_subsurface;
      copy_operand(base_subsurface, "fg", "subsurface_color", Type::Color3);
      base_subsurface.links["bg"] = surface;
      copy_operand(base_subsurface, "mix", "subsurface", Type::Float);
      surface = emit(base_subsurface, mix_color3_id, "baseSubsurfaceColor", Type::Color3);
    }
    Node coat;
    copy_operand(coat, "fg", "coat_color", Type::Color3);
    coat.color3_inputs["bg"] = make_float3(1.0f, 1.0f, 1.0f);
    copy_operand(coat, "mix", "coat", Type::Float);
    const Link attenuation = emit(coat, mix_color3_id, "coatAttenuation", Type::Color3);
    Node final_color;
    final_color.links["in1"] = surface;
    final_color.links["in2"] = attenuation;
    *result = emit(
        final_color, multiply_color3_id, diffuse ? "diffuseColor" : "emissiveColor", Type::Color3);
    return true;
  }
  if (vector) {
    if (!read_operand("normal", Type::Vector3, make_float3(0.5f, 0.5f, 1.0f))) {
      return false;
    }
    Node bias;
    copy_operand(bias, "in1", "normal", Type::Vector3);
    bias.inputs["in2"] = 0.5f;
    const Link bias_link = emit(bias, subtract_vector3_fa_id, "biasNormal", Type::Vector3);
    Node normal;
    normal.links["in1"] = bias_link;
    normal.inputs["in2"] = 2.0f;
    *result = emit(normal, multiply_vector3_fa_id, "normal", Type::Vector3);
    return true;
  }
  const bool clearcoat = output_name == "clearcoat_out";
  if (clearcoat ? (!scalar("coat", 0.0f) || !color_input("coat_color", 1.0f)) :
                  !color_input("opacity", 1.0f))
  {
    return false;
  }
  /* Preserve the SDK 1 / 3 -> Float-to-Vector3 route and operation order;
   * these are component means, not luminance or clamped physical weights. */
  Node third;
  third.inputs["in1"] = 1.0f;
  third.inputs["in2"] = 3.0f;
  const Link third_link = emit(third, divide_float_id, "constantOneThird", Type::Float);
  Node third_vector;
  third_vector.links["in"] = third_link;
  const Link third_vector_link = emit(
      third_vector, convert_float_vector3_id, "constantOneThirdVector", Type::Vector3);
  Node color_vector;
  if (clearcoat) {
    Node scaled_coat;
    copy_operand(scaled_coat, "in1", "coat_color", Type::Color3);
    copy_operand(scaled_coat, "in2", "coat", Type::Float);
    color_vector.links["in"] = emit(
        scaled_coat, multiply_color3_fa_id, "scaledCoatColor", Type::Color3);
  }
  else {
    copy_operand(color_vector, "in", "opacity", Type::Color3);
  }
  const Link color_vector_link = emit(color_vector,
                                      convert_color3_vector3_id,
                                      clearcoat ? "coatColorVector" : "opacityVector",
                                      Type::Vector3);
  Node average;
  average.links["in1"] = color_vector_link;
  average.links["in2"] = third_vector_link;
  *result = emit(average, dotproduct_vector3_id, clearcoat ? "clearcoat" : "opacity", Type::Float);
  return true;
}

/* Empty SDK filename is a typed default expression, not a missing real asset.
 * (lineage: native-windows private-host reader c8ee21c3 / native-image-four-sdkdefault-v1.) */
bool read_image_sdk_empty_filename(const pxr::UsdShadeShader &source,
                                   const string &nodedef,
                                   bool *empty,
                                   string *error_message)
{
  const pxr::UsdShadeInput file = source.GetInput(pxr::TfToken("file"));
  *empty = !file;
  if (!file) {
    return true;
  }
  if (file.GetTypeName() != pxr::SdfValueTypeNames->Asset ||
      file.GetAttr().GetNumTimeSamples() != 0 || composed_connection_count(file.GetAttr()) > 1 ||
      (file.GetAttr().HasAuthoredConnections() && !file.HasConnectedSource()) ||
      (file.HasConnectedSource() && file.GetAttr().HasAuthoredValueOpinion()))
  {
    set_error(error_message, nodedef + " has malformed filename input");
    return false;
  }
  if (!file.HasConnectedSource() && !file.GetAttr().HasAuthoredValueOpinion()) {
    *empty = true;
    return true;
  }
  string path;
  if (!read_filename_value_input(file, nodedef, "file", &path, error_message, true)) {
    return false;
  }
  *empty = path.empty();
  return true;
}


bool read_color_output(const pxr::UsdShadeInput &input,
                       Graph *graph,
                       Link *result,
                       std::unordered_set<string> *active_shaders,
                       std::unordered_map<string, string> *emitted_color4_shaders,
                       const int depth,
                       string *error_message,
                       std::unordered_map<string, string> *emitted_float_shaders,
                       const pxr::UsdShadeOutput *selected)
{
  if (depth > 64) {
    set_error(error_message, "MaterialX color graph nesting exceeds maximum depth");
    return false;
  }
  /* Both memo maps are optional (nullptr) for some callers, but several
   * branches forward them into read_float_output, which dereferences them:
   * randomcolor V0 (primvar-driven 'in') crashed with an access violation.
   * Give every branch a valid map. */
  std::unordered_map<string, string> fallback_emitted_float_shaders;
  std::unordered_map<string, string> fallback_emitted_color4_shaders;
  if (emitted_float_shaders == nullptr) {
    emitted_float_shaders = &fallback_emitted_float_shaders;
  }
  if (emitted_color4_shaders == nullptr) {
    emitted_color4_shaders = &fallback_emitted_color4_shaders;
  }

  pxr::UsdShadeShader source_shader;
  Link dot_literal;
  if (selected ? !selected_value_source_eliding_identity_dot(
                     *selected, Type::Color3, graph, &dot_literal, &source_shader, error_message) :
                 !read_value_source_eliding_identity_dot(
                     input, Type::Color3, graph, &dot_literal, &source_shader, error_message))
  {
    return false;
  }
  if (!dot_literal.source_node.empty()) {
    *result = dot_literal;
    return true;
  }
  const string shader_path = source_shader.GetPath().GetString();
  if (!active_shaders->insert(shader_path).second) {
    set_error(error_message, "MaterialX color graph connection is cyclic");
    return false;
  }
  const auto finish = [&](const bool success) {
    if (!success && error_message && error_message->empty()) {
      set_error(error_message,
                "MaterialX color node " + shader_path + " was rejected without a diagnostic");
    }
    active_shaders->erase(shader_path);
    return success;
  };

  pxr::TfToken source_id;
  source_shader.GetShaderId(&source_id);
  const string nodedef = source_id.GetString();
  const string source_output = selected ? selected->GetBaseName().GetString() :
                                          connected_source_output_name(input);

  if (nodedef == standard_surface_to_gltf_pbr_id) {
    return finish(read_standard_surface_to_gltf_output(source_shader,
                                                       source_output,
                                                       graph,
                                                       result,
                                                       active_shaders,
                                                       emitted_float_shaders,
                                                       emitted_color4_shaders,
                                                       nullptr,
                                                       depth,
                                                       error_message));
  }

  if (nodedef == open_pbr_to_standard_surface_id) {
    return finish(read_open_pbr_to_standard_surface_output(source_shader,
                                                           source_output,
                                                           graph,
                                                           result,
                                                           active_shaders,
                                                           emitted_float_shaders,
                                                           emitted_color4_shaders,
                                                           nullptr,
                                                           depth,
                                                           error_message));
  }

  if (nodedef == standard_surface_to_open_pbr_id) {
    return finish(read_standard_surface_to_open_pbr_output(source_shader,
                                                           source_output,
                                                           graph,
                                                           result,
                                                           active_shaders,
                                                           emitted_float_shaders,
                                                           emitted_color4_shaders,
                                                           nullptr,
                                                           depth,
                                                           error_message));
  }

  if (nodedef == standard_surface_to_usd_id &&
      (source_output == "diffuseColor_out" || source_output == "emissiveColor_out"))
  {
    return finish(read_standard_surface_to_usd_output(source_shader,
                                                      source_output,
                                                      graph,
                                                      result,
                                                      active_shaders,
                                                      emitted_float_shaders,
                                                      emitted_color4_shaders,
                                                      depth,
                                                      error_message));
  }

  if (is_translation_nodedef(nodedef)) {
    set_error(error_message,
              nodedef + " output '" + source_output +
                  "' is not an exact supported translation passthrough");
    return finish(false);
  }

  if (nodedef == blur_color3_id) {
    pxr::SdfValueTypeName value_type;
    if (!blur_id_type(nodedef, &value_type) ||
        !validate_degenerate_blur_shader(source_shader, nodedef, value_type, error_message))
    {
      return finish(false);
    }
    // Literal 'in' is valid for a degenerate blur; read_color_output requires a
    // connection. See the vector4 site above for the reasoning.
    const pxr::UsdShadeInput blur_input = source_shader.GetInput(pxr::TfToken("in"));
    const bool blur_connected = blur_input.HasConnectedSource();
    Link input_link;
    if (blur_connected && !read_color_output(blur_input,
                                             graph,
                                             &input_link,
                                             active_shaders,
                                             emitted_color4_shaders,
                                             depth + 1,
                                             error_message,
                                             emitted_float_shaders))
    {
      return finish(false);
    }
    Node blur;
    blur.name = unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    blur.nodedef = nodedef;
    if (blur_connected) {
      blur.links["in"] = input_link;
    }
    else {
      pxr::GfVec3f literal;
      if (!blur_input.Get(&literal) || !std::isfinite(literal[0]) || !std::isfinite(literal[1]) ||
          !std::isfinite(literal[2]))
      {
        set_error(error_message,
                  nodedef + " requires finite literal or connected color3 input 'in'");
        return finish(false);
      }
      blur.color3_inputs["in"] = make_float3(literal[0], literal[1], literal[2]);
    }
    blur.inputs["size"] = 0.0f;
    blur.string_inputs["filtertype"] = "box";
    blur.outputs["out"] = Type::Color3;
    *result = {blur.name, "out", Type::Color3};
    graph->nodes.push_back(std::move(blur));
    return finish(true);
  }

  /* separate3_color3 registers in read_vector_adapters.cpp, but this branch
   * STAYS: it sits above the color3 chain's registry hook and reads the
   * chain's requested-output and float-memo locals, which the registry hook
   * cannot pass. The family's Float-chain branch moved onto the hook. */
  if (nodedef == separate3_color3_id) {
    if (source_output != "outr" && source_output != "outg" && source_output != "outb") {
      set_error(error_message, "ND_separate3_color3 requires outr, outg, or outb output");
      return finish(false);
    }
    for (const char *output_name : {"outr", "outg", "outb"}) {
      const pxr::UsdShadeOutput output = source_shader.GetOutput(pxr::TfToken(output_name));
      if (!output || output.GetTypeName() != pxr::SdfValueTypeNames->Float) {
        set_error(error_message, "ND_separate3_color3 requires float outputs outr/outg/outb");
        return finish(false);
      }
    }
    Link color;
    std::unordered_set<string> active_color_shaders;
    if (!read_color_output(source_shader.GetInput(pxr::TfToken("in")),
                           graph,
                           &color,
                           &active_color_shaders,
                           emitted_color4_shaders,
                           depth + 1,
                           error_message,
                           emitted_float_shaders))
    {
      return finish(false);
    }
    Node separate;
    separate.name = unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    separate.nodedef = separate3_color3_id;
    separate.links["in"] = color;
    separate.outputs = {{"outr", Type::Float}, {"outg", Type::Float}, {"outb", Type::Float}};
    *result = {separate.name, source_output, Type::Float};
    graph->nodes.push_back(std::move(separate));
    return finish(true);
  }


  if (nodedef == gltf_colorimage_id) {
    if (source_output != "outcolor") {
      set_error(error_message,
                string(gltf_colorimage_id) + " selected unsupported color3 output '" +
                    source_output + "'");
      return finish(false);
    }
    Link colorimage;
    if (!compose_gltf_colorimage_color4(
            source_shader, shader_path, graph, &colorimage, depth, error_message))
    {
      return finish(false);
    }
    Node convert;
    convert.name = unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    convert.nodedef = convert_color4_color3_id;
    convert.links["in"] = colorimage;
    convert.outputs["out"] = Type::Color3;
    *result = {convert.name, "out", Type::Color3};
    graph->nodes.push_back(std::move(convert));
    return finish(true);
  }



  if (nodedef == artistic_ior_id) {
    if (source_output != "ior" && source_output != "extinction") {
      set_error(error_message, "ND_artistic_ior requires output 'ior' or 'extinction'");
      return finish(false);
    }
    for (const char *output_name : {"ior", "extinction"}) {
      const pxr::UsdShadeOutput output = source_shader.GetOutput(pxr::TfToken(output_name));
      if (!output || output.GetTypeName() != pxr::SdfValueTypeNames->Color3f) {
        set_error(error_message, "ND_artistic_ior requires color3 outputs 'ior' and 'extinction'");
        return finish(false);
      }
    }
    Node artistic;
    artistic.name = unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    artistic.nodedef = artistic_ior_id;
    for (const char *input_name : {"reflectivity", "edge_color"}) {
      const pxr::UsdShadeInput color_input = source_shader.GetInput(pxr::TfToken(input_name));
      if (!color_input || color_input.GetTypeName() != pxr::SdfValueTypeNames->Color3f) {
        set_error(error_message,
                  "ND_artistic_ior requires color3 input '" + string(input_name) + "'");
        return finish(false);
      }
      if (color_input.HasConnectedSource()) {
        Link link;
        std::unordered_set<string> active_color_shaders;
        if (!read_color_output(color_input,
                               graph,
                               &link,
                               &active_color_shaders,
                               emitted_color4_shaders,
                               depth + 1,
                               error_message,
                               emitted_float_shaders))
        {
          return finish(false);
        }
        artistic.links[input_name] = link;
      }
      else {
        pxr::GfVec3f value;
        if (!color_input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
            !std::isfinite(value[2]))
        {
          set_error(error_message,
                    "ND_artistic_ior requires literal finite color3 input '" + string(input_name) +
                        "'");
          return finish(false);
        }
        artistic.color3_inputs[input_name] = make_float3(value[0], value[1], value[2]);
      }
    }
    artistic.outputs["ior"] = Type::Color3;
    artistic.outputs["extinction"] = Type::Color3;
    *result = {artistic.name, source_output, Type::Color3};
    graph->nodes.push_back(std::move(artistic));
    return finish(true);
  }

  if (nodedef == blackbody_id) {
    /* See blackbody_id's declaration comment above for the real nodedef and
     * native Cycles node citation. */
    Node blackbody;
    blackbody.name = unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    blackbody.nodedef = blackbody_id;
    std::unordered_map<string, string> local_emitted_float_shaders;
    if (!read_float_operand(source_shader,
                            nodedef,
                            "temperature",
                            graph,
                            &blackbody,
                            active_shaders,
                            emitted_float_shaders ? emitted_float_shaders :
                                                    &local_emitted_float_shaders,
                            emitted_color4_shaders,
                            depth + 1,
                            error_message))
    {
      return finish(false);
    }
    blackbody.outputs["out"] = Type::Color3;
    *result = {blackbody.name, "out", Type::Color3};
    graph->nodes.push_back(std::move(blackbody));
    return finish(true);
  }



  /* Registered NodeDefs read through the registry; unregistered ids fall
   * through to the chain below unchanged. */
  if (const ReaderHandlers *handlers = reader_registry().find(nodedef); handlers && handlers->read)
  {
    const ReadContext ctx{
        graph, depth, error_message, nullptr, active_shaders, emitted_color4_shaders};
    if (!handlers->read(source_shader, nodedef, shader_path, Type::Color3, ctx, result)) {
      return finish(false);
    }
    return finish(true);
  }



  if (nodedef == gltf_image_color3_id) {
    GltfImageFactor factor;
    if (!read_gltf_image_factor(source_shader,
                                nodedef,
                                pxr::SdfValueTypeNames->Color3f,
                                graph,
                                depth,
                                &factor,
                                error_message))
    {
      return finish(false);
    }
    Link texcoord;
    if (!read_gltf_texture_texcoord(
            source_shader, nodedef, shader_path, graph, &texcoord, depth, error_message))
    {
      return finish(false);
    }
    Node image;
    image.name = unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    image.nodedef = image_color3_id;
    image.outputs["out"] = Type::Color3;
    if (!read_gltf_texture_common(source_shader,
                                  nodedef,
                                  pxr::SdfValueTypeNames->Color3f,
                                  texcoord,
                                  &image,
                                  result,
                                  error_message))
    {
      return finish(false);
    }
    graph->nodes.push_back(std::move(image));
    if (!factor.identity) {
      Node multiply;
      multiply.name = unique_node_name(*graph,
                                       source_shader.GetPrim().GetName().GetString() + ".factor",
                                       shader_path + ".factor");
      make_gltf_image_factor_multiply(Type::Color3, *result, factor, &multiply);
      *result = {multiply.name, "out", Type::Color3};
      graph->nodes.push_back(std::move(multiply));
    }
    return finish(true);
  }


  if (nodedef == latlongimage_id) {
    if (!shader_has_exact_signature(
            source_shader, {"file", "default", "viewdir", "rotation"}, {"out"}, error_message) ||
        source_shader.GetOutput(pxr::TfToken("out")).GetTypeName() !=
            pxr::SdfValueTypeNames->Color3f)
    {
      return finish(false);
    }
    string file_path;
    if (!read_filename_value_input(source_shader.GetInput(pxr::TfToken("file")),
                                   latlongimage_id,
                                   "file",
                                   &file_path,
                                   error_message))
    {
      return finish(false);
    }
    if (file_path.empty() || path_is_relative(file_path) || !path_is_file(file_path) ||
        path_file_size(file_path) == 0)
    {
      set_error(error_message, string(latlongimage_id) + " file asset is unavailable or invalid");
      return finish(false);
    }
    /* Batch 17 (b15x packet i D0): the file input's authored colorSpace is
     * the image interpretation, exactly as for ND_image_color3. Unauthored is
     * carried as absent; graph.cpp then applies no transform (MaterialX). */
    if (!source_shader.GetOutput(pxr::TfToken("out")).GetAttr().GetColorSpace().IsEmpty()) {
      set_error(error_message,
                string(latlongimage_id) + " output colorspace transforms are unsupported");
      return finish(false);
    }
    const pxr::TfToken latlong_colorspace =
        source_shader.GetInput(pxr::TfToken("file")).GetAttr().GetColorSpace();
    if (!latlong_colorspace.IsEmpty() && latlong_colorspace != "raw" &&
        latlong_colorspace != "srgb_texture" && latlong_colorspace != "lin_rec709")
    {
      set_error(error_message,
                string(latlongimage_id) + " has unsupported authored colorspace '" +
                    latlong_colorspace.GetString() + "'");
      return finish(false);
    }
    Node image;
    image.name = unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    image.nodedef = latlongimage_id;
    image.asset_inputs["file"] = file_path;
    if (!latlong_colorspace.IsEmpty()) {
      image.string_inputs["colorspace"] = latlong_colorspace.GetString();
    }
    const pxr::UsdShadeInput default_input = source_shader.GetInput(pxr::TfToken("default"));
    pxr::GfVec3f default_value;
    if (!default_input || default_input.GetTypeName() != pxr::SdfValueTypeNames->Color3f ||
        default_input.HasConnectedSource() || !default_input.Get(&default_value) ||
        !std::isfinite(default_value[0]) || !std::isfinite(default_value[1]) ||
        !std::isfinite(default_value[2]))
    {
      set_error(error_message,
                string(latlongimage_id) + " requires literal finite color3 input 'default'");
      return finish(false);
    }
    image.color3_inputs["default"] = make_float3(
        default_value[0], default_value[1], default_value[2]);
    std::unordered_set<string> active_vector3_shaders;
    if (!read_vector3_operand(source_shader,
                              latlongimage_id,
                              "viewdir",
                              graph,
                              &image,
                              &active_vector3_shaders,
                              depth + 1,
                              error_message))
    {
      return finish(false);
    }
    const pxr::UsdShadeInput rotation = source_shader.GetInput(pxr::TfToken("rotation"));
    if (rotation && rotation.GetTypeName() == pxr::SdfValueTypeNames->Float &&
        rotation.HasConnectedSource() && rotation.GetAttr().GetNumTimeSamples() == 0 &&
        composed_connection_count(rotation.GetAttr()) == 1)
    {
      /* Batch 15 (b11x packet i K1): a single untimed connected rotation
       * (degrees), wired into the longitude offset in lower(). */
      std::unordered_set<string> active_float_shaders;
      std::unordered_map<string, string> emitted_float_shaders;
      Link link;
      if (!read_float_output(rotation,
                             graph,
                             &link,
                             &active_float_shaders,
                             &emitted_float_shaders,
                             depth + 1,
                             error_message))
      {
        return finish(false);
      }
      image.links["rotation"] = link;
    }
    else if (!rotation || rotation.GetTypeName() != pxr::SdfValueTypeNames->Float ||
             rotation.HasConnectedSource() || !rotation.Get(&image.inputs["rotation"]) ||
             !std::isfinite(image.inputs["rotation"]))
    {
      set_error(error_message,
                string(latlongimage_id) +
                    " requires literal finite or single connected float input 'rotation'");
      return finish(false);
    }
    image.outputs["out"] = Type::Color3;
    *result = {image.name, "out", Type::Color3};
    graph->nodes.push_back(std::move(image));
    return finish(true);
  }

  if (is_color_blend(nodedef) || nodedef == mix_color3_id || nodedef == mix_color3_color3_id) {
    const bool color_factor = nodedef == mix_color3_color3_id;
    Node mix;
    mix.name = unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    mix.nodedef = nodedef;
    for (const char *name : {"bg", "fg"}) {
      const pxr::UsdShadeInput operand = source_shader.GetInput(pxr::TfToken(name));
      if (!operand || operand.GetTypeName() != pxr::SdfValueTypeNames->Color3f) {
        set_error(error_message, nodedef + " requires color3 input '" + name + "'");
        return finish(false);
      }
      if (operand.HasConnectedSource()) {
        Link link;
        if (!read_color_output(operand,
                               graph,
                               &link,
                               active_shaders,
                               emitted_color4_shaders,
                               depth + 1,
                               error_message,
                               emitted_float_shaders))
          return finish(false);
        mix.links[name] = link;
      }
      else {
        pxr::GfVec3f value;
        if (!operand.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
            !std::isfinite(value[2]))
        {
          set_error(error_message,
                    nodedef + " requires literal or connected color3 input '" + name + "'");
          return finish(false);
        }
        mix.color3_inputs[name] = make_float3(value[0], value[1], value[2]);
      }
    }
    const pxr::UsdShadeInput factor = source_shader.GetInput(pxr::TfToken("mix"));
    if (!factor || factor.GetTypeName() != (color_factor ? pxr::SdfValueTypeNames->Color3f :
                                                           pxr::SdfValueTypeNames->Float))
    {
      set_error(error_message,
                nodedef + " requires " + string(color_factor ? "color3" : "float") +
                    " input 'mix'");
      return finish(false);
    }
    if (factor.HasConnectedSource()) {
      Link link;
      if (color_factor) {
        if (!read_color_output(factor,
                               graph,
                               &link,
                               active_shaders,
                               emitted_color4_shaders,
                               depth + 1,
                               error_message,
                               emitted_float_shaders))
        {
          return finish(false);
        }
      }
      else {
        std::unordered_map<string, string> local_emitted_float_shaders;
        if (!read_float_output(factor,
                               graph,
                               &link,
                               active_shaders,
                               emitted_float_shaders ? emitted_float_shaders :
                                                       &local_emitted_float_shaders,
                               emitted_color4_shaders,
                               depth + 1,
                               error_message))
        {
          return finish(false);
        }
      }
      mix.links["mix"] = link;
    }
    else if (color_factor) {
      pxr::GfVec3f value;
      if (!factor.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
          !std::isfinite(value[2]))
      {
        set_error(error_message, nodedef + " requires literal or connected color3 input 'mix'");
        return finish(false);
      }
      mix.color3_inputs["mix"] = make_float3(value[0], value[1], value[2]);
    }
    else {
      float value;
      if (!factor.Get(&value) || !std::isfinite(value)) {
        set_error(error_message, nodedef + " requires literal or connected float input 'mix'");
        return finish(false);
      }
      mix.inputs["mix"] = value;
    }
    mix.outputs["out"] = Type::Color3;
    *result = {mix.name, "out", Type::Color3};
    graph->nodes.push_back(std::move(mix));
    return finish(true);
  }

  if (is_inside_outside_color3(nodedef)) {
    Node mask_node;
    mask_node.name = unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    mask_node.nodedef = nodedef;
    const pxr::UsdShadeInput value_input = source_shader.GetInput(pxr::TfToken("in"));
    if (!value_input || value_input.GetTypeName() != pxr::SdfValueTypeNames->Color3f) {
      set_error(error_message, nodedef + " requires color3 input 'in'");
      return finish(false);
    }
    if (value_input.HasConnectedSource()) {
      if (!read_color_output(value_input,
                             graph,
                             &mask_node.links["in"],
                             active_shaders,
                             emitted_color4_shaders,
                             depth + 1,
                             error_message,
                             emitted_float_shaders))
      {
        return finish(false);
      }
    }
    else {
      pxr::GfVec3f value;
      if (!value_input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
          !std::isfinite(value[2]))
      {
        set_error(error_message,
                  nodedef + " requires literal finite or connected color3 input 'in'");
        return finish(false);
      }
      mask_node.color3_inputs["in"] = make_float3(value[0], value[1], value[2]);
    }
    std::unordered_map<string, string> local_emitted_float_shaders;
    if (!read_float_operand(source_shader,
                            nodedef,
                            "mask",
                            graph,
                            &mask_node,
                            active_shaders,
                            emitted_float_shaders ? emitted_float_shaders :
                                                    &local_emitted_float_shaders,
                            emitted_color4_shaders,
                            depth + 1,
                            error_message))
    {
      return finish(false);
    }
    mask_node.outputs["out"] = Type::Color3;
    *result = {mask_node.name, "out", Type::Color3};
    graph->nodes.push_back(std::move(mask_node));
    return finish(true);
  }






  if (nodedef == randomcolor_float_id || nodedef == randomcolor_integer_id) {
    const bool integer_input = nodedef == randomcolor_integer_id;
    if (!shader_inputs_within_signature(source_shader,
                                        nodedef,
                                        {"in",
                                         "huelow",
                                         "huehigh",
                                         "saturationlow",
                                         "saturationhigh",
                                         "brightnesslow",
                                         "brightnesshigh",
                                         "seed"},
                                        {"out"},
                                        error_message))
    {
      return finish(false);
    }
    const pxr::UsdShadeOutput output = source_shader.GetOutput(pxr::TfToken("out"));
    if (!output || output.GetTypeName() != pxr::SdfValueTypeNames->Color3f) {
      set_error(error_message, nodedef + " requires Color3f output 'out'");
      return finish(false);
    }
    Node random;
    random.name = unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    random.nodedef = nodedef;
    /* Ranges: literal, link (MapRange To Min/To Max) or stdlib default;
     * seed: literal, constant-driven or omitted. */
    for (const auto &[input_name, default_value] : {std::pair{"huelow", 0.0f},
                                                    std::pair{"huehigh", 1.0f},
                                                    std::pair{"saturationlow", 0.825f},
                                                    std::pair{"saturationhigh", 1.0f},
                                                    std::pair{"brightnesslow", 1.0f},
                                                    std::pair{"brightnesshigh", 1.0f}})
    {
      if (!read_procedural_float_control(source_shader,
                                         nodedef,
                                         input_name,
                                         default_value,
                                         false,
                                         graph,
                                         &random,
                                         depth + 1,
                                         error_message))
      {
        return finish(false);
      }
    }
    if (!read_uniform_procedural_control(source_shader,
                                         nodedef,
                                         "seed",
                                         pxr::SdfValueTypeNames->Int,
                                         0,
                                         &random.int_inputs["seed"],
                                         error_message))
    {
      return finish(false);
    }
    const pxr::UsdShadeInput integer_in = source_shader.GetInput(pxr::TfToken("in"));
    if (integer_input && procedural_control_state(integer_in) == ProceduralControl::Default &&
        (!integer_in || integer_in.GetTypeName() == pxr::SdfValueTypeNames->Int))
    {
      random.inputs["in"] = 0.0f;
    }
    else if (integer_input) {
      const pxr::UsdShadeInput input = source_shader.GetInput(pxr::TfToken("in"));
      if (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Int) {
        set_error(error_message, nodedef + " requires integer input 'in'");
        return finish(false);
      }
      if (input.HasConnectedSource()) {
        Link link;
        std::unordered_set<string> active_integer_shaders;
        std::unordered_map<string, string> emitted_integer_shaders;
        if (!read_integer_output(input,
                                 graph,
                                 &link,
                                 &active_integer_shaders,
                                 &emitted_integer_shaders,
                                 depth + 1,
                                 error_message))
        {
          return finish(false);
        }
        random.links["in"] = link;
      }
      else {
        int value;
        if (!input.Get(&value)) {
          set_error(error_message, nodedef + " requires literal or connected integer input 'in'");
          return finish(false);
        }
        random.inputs["in"] = float(value);
      }
    }
    else if (procedural_control_state(integer_in) == ProceduralControl::Default &&
             (!integer_in || integer_in.GetTypeName() == pxr::SdfValueTypeNames->Float))
    {
      random.inputs["in"] = 0.0f;
    }
    else {
      /* read_color_output's emitted_float_shaders (and possibly the color4
       * map) is an optional nullptr parameter; read_float_output dereferences
       * both, so a connected float 'in' (randomcolor V0, primvar-driven) took
       * an access violation here. Fall back to local maps. */
      std::unordered_map<string, string> local_emitted_float_shaders;
      std::unordered_map<string, string> local_emitted_color4_shaders;
      if (!read_float_operand(
              source_shader,
              nodedef,
              "in",
              graph,
              &random,
              active_shaders,
              emitted_float_shaders ? emitted_float_shaders : &local_emitted_float_shaders,
              emitted_color4_shaders ? emitted_color4_shaders : &local_emitted_color4_shaders,
              depth + 1,
              error_message))
      {
        return finish(false);
      }
    }
    random.outputs["out"] = Type::Color3;
    *result = {random.name, "out", Type::Color3};
    graph->nodes.push_back(std::move(random));
    return finish(true);
  }


  if (is_color_unary_math(nodedef)) {
    Node math;
    /* Literal-or-connected: absval/floor/ceil/fract/round/sign_color3 all
     * rejected a literal operand before this. Name is assigned AFTER the read,
     * which can push nodes that unique_node_name must see. */
    if (!read_color3_operand(source_shader,
                             nodedef,
                             "in",
                             graph,
                             &math,
                             active_shaders,
                             emitted_color4_shaders,
                             depth + 1,
                             error_message))
    {
      return finish(false);
    }
    math.name = unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    math.nodedef = nodedef;
    math.outputs["out"] = Type::Color3;
    *result = {math.name, "out", Type::Color3};
    graph->nodes.push_back(std::move(math));
    return finish(true);
  }

  if (is_color_scalar_component_math(nodedef)) {
    std::unordered_set<string> active_float_shaders;
    std::unordered_map<string, string> emitted_float_shaders;
    Node math;
    if (!read_color3_operand(source_shader,
                             nodedef,
                             "in1",
                             graph,
                             &math,
                             active_shaders,
                             emitted_color4_shaders,
                             depth + 1,
                             error_message))
    {
      return finish(false);
    }
    if (!read_float_operand(source_shader,
                            nodedef,
                            "in2",
                            graph,
                            &math,
                            &active_float_shaders,
                            &emitted_float_shaders,
                            emitted_color4_shaders,
                            depth + 1,
                            error_message))
    {
      return finish(false);
    }
    math.name = unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    math.nodedef = nodedef;
    math.outputs["out"] = Type::Color3;
    *result = {math.name, "out", Type::Color3};
    graph->nodes.push_back(std::move(math));
    return finish(true);
  }

  if (is_color_scalar_math(nodedef)) {
    std::unordered_set<string> active_float_shaders;
    std::unordered_map<string, string> emitted_float_shaders;
    Node math;
    if (!read_color3_operand(source_shader,
                             nodedef,
                             "in1",
                             graph,
                             &math,
                             active_shaders,
                             emitted_color4_shaders,
                             depth + 1,
                             error_message) ||
        !read_float_operand(source_shader,
                            nodedef,
                            "in2",
                            graph,
                            &math,
                            &active_float_shaders,
                            &emitted_float_shaders,
                            emitted_color4_shaders,
                            depth + 1,
                            error_message))
    {
      return finish(false);
    }
    math.name = unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    math.nodedef = nodedef;
    math.outputs["out"] = Type::Color3;
    *result = {math.name, "out", Type::Color3};
    graph->nodes.push_back(std::move(math));
    return finish(true);
  }

  if (nodedef == usd_uv_texture_id || nodedef == usd_uv_texture_23_id) {
    const string source_output = selected ? selected->GetBaseName().GetString() :
                                            connected_source_output_name(input);
    if (source_output == "rgb") {
      Link texture;
      if (!compose_usd_uv_texture_color4(
              source_shader, nodedef, shader_path, graph, &texture, depth, error_message))
      {
        return finish(false);
      }
      Node convert;
      convert.name = unique_node_name(
          *graph, source_shader.GetPrim().GetName().GetString() + ".rgb", shader_path + ".rgb");
      convert.nodedef = convert_color4_color3_id;
      convert.links["in"] = texture;
      convert.outputs["out"] = Type::Color3;
      *result = {convert.name, "out", Type::Color3};
      graph->nodes.push_back(std::move(convert));
      return finish(true);
    }
    /* Every other output ('r'/'g'/'b'/'a'/'rgba') is not a color3 output of this
     * nodedef at all (r/g/b/a are float, rgba is color4) -- fall through to the
     * generic error below rather than silently accepting a mismatched connection. */
  }

  if (nodedef == gooch_shade_id) {
    for (const pxr::UsdShadeInput &shader_input : source_shader.GetInputs()) {
      const string name = shader_input.GetBaseName().GetString();
      if (name != "warm_color" && name != "cool_color" && name != "specular_intensity" &&
          name != "shininess" && name != "light_direction")
      {
        set_error(error_message, nodedef + " has no supported Cycles control: " + name);
        return finish(false);
      }
    }
    const pxr::UsdShadeOutput output = source_shader.GetOutput(pxr::TfToken("out"));
    if (!output || output.GetTypeName() != pxr::SdfValueTypeNames->Color3f) {
      set_error(error_message, nodedef + " requires Color3f output 'out'");
      return finish(false);
    }

    Node gooch;
    gooch.name = unique_node_name(
        *graph, source_shader.GetPrim().GetName().GetString(), shader_path);
    gooch.nodedef = gooch_shade_id;
    gooch.color3_inputs["warm_color"] = make_float3(0.8f, 0.8f, 0.7f);
    gooch.color3_inputs["cool_color"] = make_float3(0.3f, 0.3f, 0.8f);
    gooch.inputs["specular_intensity"] = 1.0f;
    gooch.inputs["shininess"] = 64.0f;
    gooch.vector3_inputs["light_direction"] = make_float3(1.0f, -0.5f, -0.5f);

    std::unordered_map<string, string> local_float_shaders;
    auto *float_shaders = emitted_float_shaders ? emitted_float_shaders : &local_float_shaders;
    for (const char *name :
         {"warm_color", "cool_color", "specular_intensity", "shininess", "light_direction"})
    {
      const auto input = source_shader.GetInput(pxr::TfToken(name));
      if (!input)
        continue;  // Exact existing SDK defaults remain in the literal maps.
      const string port(name);
      const bool color = port == "warm_color" || port == "cool_color";
      const bool vector = port == "light_direction";
      const auto expected = color  ? pxr::SdfValueTypeNames->Color3f :
                            vector ? pxr::SdfValueTypeNames->Float3 :
                                     pxr::SdfValueTypeNames->Float;
      const size_t count = composed_connection_count(input.GetAttr());
      if ((vector ? !is_usd_vector3_type(input.GetTypeName()) : input.GetTypeName() != expected) ||
          count > 1 ||
          (count != 0 &&
           (!input.HasConnectedSource() || input.GetAttr().GetNumTimeSamples() != 0)))
      {
        set_error(error_message,
                  nodedef + " requires one resolved correctly typed input '" + name + "'");
        return finish(false);
      }
      if (count != 0) {
        // USD resolves container interfaces and genuine named shader outputs.
        // Do not impose an invented output named "out" over the typed resolvers.
        const auto values = input.GetValueProducingAttributes();
        if (values.size() != 1 || values[0].GetNumTimeSamples() != 0) {
          set_error(error_message, nodedef + " requires one static typed producer endpoint");
          return finish(false);
        }
        const pxr::UsdShadeShader producer(values[0].GetPrim());
        if (producer) {
          if (producer.GetIdAttr().GetNumTimeSamples() != 0) {
            set_error(error_message, nodedef + " requires a static producer ID");
            return finish(false);
          }
          for (const auto &parameter : producer.GetInputs())
            if (parameter.GetAttr().GetNumTimeSamples() != 0) {
              set_error(error_message,
                        nodedef + " producer parameters do not support time samples");
              return finish(false);
            }
        }
        Link link;
        const bool ok = color ?
                            read_color_output(input,
                                              graph,
                                              &link,
                                              active_shaders,
                                              emitted_color4_shaders,
                                              depth + 1,
                                              error_message,
                                              float_shaders) :
                        vector ?
                            read_vector3_output(
                                input, graph, &link, active_shaders, depth + 1, error_message) :
                            read_float_output(input,
                                              graph,
                                              &link,
                                              active_shaders,
                                              float_shaders,
                                              emitted_color4_shaders,
                                              depth + 1,
                                              error_message);
        if (!ok)
          return finish(false);
        gooch.links[name] = link;
        if (color)
          gooch.color3_inputs.erase(name);
        else if (vector)
          gooch.vector3_inputs.erase(name);
        else
          gooch.inputs.erase(name);
      }
      else if (color || vector) {
        pxr::GfVec3f value;
        if (!input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
            !std::isfinite(value[2]))
        {
          set_error(error_message, nodedef + " requires finite literal input '" + name + "'");
          return finish(false);
        }
        if (color)
          gooch.color3_inputs[name] = make_float3(value[0], value[1], value[2]);
        else
          gooch.vector3_inputs[name] = make_float3(value[0], value[1], value[2]);
      }
      else {
        float value;
        if (!input.Get(&value) || !std::isfinite(value)) {
          set_error(error_message, nodedef + " requires finite literal input '" + name + "'");
          return finish(false);
        }
        gooch.inputs[name] = value;
      }
    }
    gooch.outputs["out"] = Type::Color3;
    *result = {gooch.name, "out", Type::Color3};
    graph->nodes.push_back(std::move(gooch));
    return finish(true);
  }

  set_error(error_message,
            string("MaterialX color input requires a supported color3 node, got ") + nodedef);
  return finish(false);
}

bool read_color_output(const pxr::UsdShadeInput &input,
                       Graph *graph,
                       Link *result,
                       std::unordered_set<string> *active_shaders,
                       const int depth,
                       string *error_message)
{
  std::unordered_map<string, string> emitted_color4_shaders;
  return read_color_output(input,
                           graph,
                           result,
                           active_shaders,
                           &emitted_color4_shaders,
                           depth,
                           error_message,
                           nullptr);
}

bool read_color_graph(const pxr::UsdShadeInput &input,
                      const char *input_name,
                      Graph *graph,
                      Node *open_pbr,
                      std::unordered_map<string, string> *emitted_float_shaders,
                      std::unordered_map<string, string> *emitted_color4_shaders,
                      string *error_message)
{
  Link source;
  std::unordered_set<string> active_shaders;
  if (!read_color_output(input,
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
  open_pbr->links[input_name] = source;
  return true;
}

bool read_float_output(const pxr::UsdShadeInput &input,
                       Graph *graph,
                       Link *result,
                       std::unordered_set<string> *active_shaders,
                       std::unordered_map<string, string> *emitted_shaders,
                       int depth,
                       string *error_message);

bool read_vector3_output(const pxr::UsdShadeInput &input,
                         Graph *graph,
                         Link *result,
                         std::unordered_set<string> *active_shaders,
                         int depth,
                         string *error_message,
                         const pxr::UsdShadeOutput *selected);

/* Defaults verified against MaterialX stdlib_defs.mtlx. A typed USD input with
 * no value opinion still uses its NodeDef default; UsdAttribute::Get() alone
 * cannot distinguish that case from an authored value block. */
bool scalar_math_nodedef_default(const string &nodedef, const char *input_name, float *value)
{
  if (nodedef == modulo_color3fa_id && string(input_name) == "in2") {
    *value = 1.0f;
    return true;
  }
  if (nodedef == modulo_float_id || nodedef == multiply_float_id) {
    if (string(input_name) == "in1") {
      *value = 0.0f;
      return true;
    }
    if (string(input_name) == "in2") {
      *value = 1.0f;
      return true;
    }
  }
  else if (nodedef == trianglewave_float_id && string(input_name) == "in") {
    *value = 0.0f;
    return true;
  }
  /* NOT family-owned despite the family id: scalar_math_nodedef_default is a
   * shared stdlib-defaults service (modulo/trianglewave/smoothstep arms beside
   * this one) reachable from the moved contrast_float reader through
   * core_read_float_operand; the arm stays with the service. */
  else if (nodedef == contrast_float_id) {
    if (string(input_name) == "in") {
      *value = 0.0f;
      return true;
    }
    if (string(input_name) == "amount") {
      *value = 1.0f;
      return true;
    }
    if (string(input_name) == "pivot") {
      *value = 0.5f;
      return true;
    }
  }
  else if (nodedef == smoothstep_float_id) {
    if (string(input_name) == "in" || string(input_name) == "low") {
      *value = 0.0f;
      return true;
    }
    if (string(input_name) == "high") {
      *value = 1.0f;
      return true;
    }
  }
  else if (nodedef == clamp_color3fa_id) {
    if (string(input_name) == "low" || string(input_name) == "high") {
      *value = string(input_name) == "high" ? 1.0f : 0.0f;
      return true;
    }
  }
  return false;
}

bool read_float_operand(const pxr::UsdShadeShader &shader,
                        const string &nodedef,
                        const char *input_name,
                        Graph *graph,
                        Node *node,
                        std::unordered_set<string> *active_shaders,
                        std::unordered_map<string, string> *emitted_shaders,
                        std::unordered_map<string, string> *emitted_color4_shaders,
                        const int depth,
                        string *error_message)
{
  const pxr::UsdShadeInput input = shader.GetInput(pxr::TfToken(input_name));
  if (!input && (nodedef == modulo_float_id || nodedef == modulo_color3fa_id ||
                 nodedef == trianglewave_float_id || nodedef == multiply_float_id))
  {
    float declared_default;
    if (scalar_math_nodedef_default(nodedef, input_name, &declared_default)) {
      node->inputs[input_name] = declared_default;
      return true;
    }
  }
  if (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Float) {
    set_error(error_message, nodedef + " requires float input '" + input_name + "'");
    return false;
  }

  float declared_default;
  const bool has_declared_default = scalar_math_nodedef_default(
      nodedef, input_name, &declared_default);
  const pxr::UsdAttribute attr = input.GetAttr();
  if (has_declared_default) {
    pxr::SdfPathVector connections;
    const bool connections_resolved = attr.GetConnections(&connections);
    if ((!connections_resolved && attr.HasAuthoredConnections()) ||
        (!connections.empty() && (connections.size() != 1 || !input.HasConnectedSource())))
    {
      set_error(error_message,
                nodedef + " has an invalid float input connection '" + input_name + "'");
      return false;
    }
    if (attr.HasAuthoredValueOpinion()) {
      pxr::VtValue authored_value;
      if (!attr.Get(&authored_value)) {
        set_error(error_message,
                  nodedef + " has a blocked float input value '" + input_name + "'");
        return false;
      }
    }
  }

  if (!input.HasConnectedSource()) {
    float value;
    if (has_declared_default && attr.GetNumTimeSamples() != 0) {
      set_error(error_message,
                nodedef + " requires finite literal or connected float input '" + input_name +
                    "'");
      return false;
    }
    if (!input.Get(&value)) {
      if (attr.HasAuthoredValueOpinion() || attr.GetNumTimeSamples() != 0 || !has_declared_default)
      {
        set_error(error_message,
                  nodedef + " requires finite literal or connected float input '" + input_name +
                      "'");
        return false;
      }
      value = declared_default;
    }
    if (!std::isfinite(value)) {
      set_error(error_message,
                nodedef + " requires finite literal or connected float input '" + input_name +
                    "'");
      return false;
    }
    node->inputs[input_name] = value;
    return true;
  }

  pxr::UsdShadeShader source;
  pxr::UsdAttribute interface_literal;
  if (!connected_shader(input, nullptr, &source, error_message, "out", &interface_literal)) {
    return false;
  }
  if (interface_literal) {
    if (interface_literal.GetNumTimeSamples() != 0) {
      set_error(error_message,
                "MaterialX NodeGraph interface float does not support time samples");
      return false;
    }
    float value;
    if (!interface_literal.Get(&value) || !std::isfinite(value)) {
      set_error(error_message, "MaterialX NodeGraph interface requires a finite literal float");
      return false;
    }
    node->inputs[input_name] = value;
    return true;
  }
  pxr::TfToken source_id;
  source.GetShaderId(&source_id);
  if (source_id.GetString() == constant_float_id) {
    const pxr::UsdShadeInput value_input = source.GetInput(pxr::TfToken("value"));
    if (value_input && value_input.GetAttr().GetNumTimeSamples() != 0) {
      set_error(error_message, "MaterialX constant value does not support time samples");
      return false;
    }
    if (value_input && value_input.GetTypeName() != pxr::SdfValueTypeNames->Float) {
      set_error(error_message, "ND_constant_float requires a finite literal float 'value' input");
      return false;
    }
    if (value_input && composed_connection_count(value_input.GetAttr()) != 0 &&
        !value_input.HasConnectedSource())
    {
      set_error(error_message, "ND_constant_float has an unresolved value connection");
      return false;
    }
    if (value_input && value_input.HasConnectedSource()) {
      if (value_input.GetAttr().HasAuthoredValueOpinion()) {
        set_error(error_message, "ND_constant_float has ambiguous value and connection");
        return false;
      }
      /* Keep a linked value live through the ordinary constant reader below. */
    }
    else {
      /* MaterialX declares value=0.0. An absent or typed, unvalued port uses
       * that default; only an authored value needs a finite literal. */
      float value = 0.0f;
      if (value_input && value_input.GetAttr().HasAuthoredValueOpinion() &&
          (!value_input.Get(&value) || !std::isfinite(value)))
      {
        set_error(error_message,
                  "ND_constant_float requires a finite literal float 'value' input");
        return false;
      }
      node->inputs[input_name] = value;
      return true;
    }
  }

  Link source_link;
  if (!read_float_output(input,
                         graph,
                         &source_link,
                         active_shaders,
                         emitted_shaders,
                         emitted_color4_shaders,
                         depth,
                         error_message))
  {
    return false;
  }
  node->links[input_name] = source_link;
  return true;
}

bool read_vector3_operand(const pxr::UsdShadeShader &shader,
                          const string &nodedef,
                          const char *input_name,
                          Graph *graph,
                          Node *node,
                          std::unordered_set<string> *active_shaders,
                          const int depth,
                          string *error_message)
{
  const pxr::UsdShadeInput input = shader.GetInput(pxr::TfToken(input_name));
  /* MaterialX 1.39.4 declares zero for ND_acos_vector3.in and ND_asin_vector3.in. Keep the USD
   * document unchanged: only an absent or typed, unvalued operand uses that
   * NodeDef default. Authored values and connections still take the normal
   * strict reader path below. */
  if (nodedef == acos_vector3_id || nodedef == asin_vector3_id) {
    const auto output = shader.GetOutput(pxr::TfToken("out"));
    if (!output || !is_usd_vector3_type(output.GetTypeName()) || shader.GetOutputs().size() != 1) {
      set_error(error_message, nodedef + " requires one correctly typed vector3 output 'out'");
      return false;
    }
    for (const auto &operand : shader.GetInputs()) {
      if (operand.GetBaseName() != pxr::TfToken("in")) {
        set_error(error_message, nodedef + " has an unsupported input role");
        return false;
      }
    }
    if (!input) {
      node->vector3_inputs[input_name] = zero_float3();
      return true;
    }
    if (!is_usd_vector3_type(input.GetTypeName())) {
      set_error(error_message, nodedef + " requires vector3 input 'in'");
      return false;
    }
    const auto attr = input.GetAttr();
    pxr::SdfPathVector connections;
    const bool resolved = attr.GetConnections(&connections);
    if (attr.GetNumTimeSamples() != 0 || (!resolved && attr.HasAuthoredConnections()) ||
        (!connections.empty() && (connections.size() != 1 || !input.HasConnectedSource())))
    {
      set_error(error_message, nodedef + " has time samples or an invalid input connection");
      return false;
    }
    if (attr.HasAuthoredValueOpinion()) {
      pxr::VtValue authored;
      if (!attr.Get(&authored)) {
        set_error(error_message, nodedef + " has a blocked input value");
        return false;
      }
    }
    if (!attr.HasAuthoredValueOpinion() && connections.empty()) {
      node->vector3_inputs[input_name] = zero_float3();
      return true;
    }
  }
  /* Exact pinned SDK defaults for the two admitted Vector3 operations only.
   * Keep authored USD unchanged and preserve the normal connected reader. */
  if (nodedef == "ND_atan2_vector3" || nodedef == crossproduct_vector3_id) {
    const bool atan2 = nodedef == "ND_atan2_vector3";
    const auto output = shader.GetOutput(pxr::TfToken("out"));
    if (!output || !is_usd_vector3_type(output.GetTypeName()) || shader.GetOutputs().size() != 1) {
      set_error(error_message, nodedef + " requires one correctly typed Vector3 output");
      return false;
    }
    for (const auto &operand : shader.GetInputs()) {
      const string name = operand.GetBaseName().GetString();
      if (name != (atan2 ? "iny" : "in1") && name != (atan2 ? "inx" : "in2")) {
        set_error(error_message, nodedef + " has an unsupported input role '" + name + "'");
        return false;
      }
    }
    if (input && !is_usd_vector3_type(input.GetTypeName())) {
      set_error(error_message, nodedef + " requires Vector3 input '" + input_name + "'");
      return false;
    }
    bool declared_default = !input;
    if (input) {
      const auto attr = input.GetAttr();
      pxr::SdfPathVector connections;
      const bool resolved = attr.GetConnections(&connections);
      if (attr.GetNumTimeSamples() != 0 || (!resolved && attr.HasAuthoredConnections()) ||
          (!connections.empty() && (connections.size() != 1 || !input.HasConnectedSource())))
      {
        set_error(error_message, nodedef + " has time samples or an invalid Vector3 connection");
        return false;
      }
      if (attr.HasAuthoredValueOpinion()) {
        pxr::VtValue authored;
        if (!attr.Get(&authored)) {
          set_error(error_message, nodedef + " has a blocked Vector3 input value");
          return false;
        }
      }
      declared_default = !attr.HasAuthoredValueOpinion() && connections.empty();
    }
    if (declared_default) {
      const float value = atan2 && string(input_name) == "iny" ? 1.0f : 0.0f;
      node->vector3_inputs[input_name] = make_float3(value, value, value);
      return true;
    }
  }

  if (!input || !is_usd_vector3_type(input.GetTypeName())) {
    set_error(error_message, nodedef + " requires vector3 input '" + input_name + "'");
    return false;
  }
  if (composed_connection_count(input.GetAttr()) != 0) {
    Link link;
    if (!read_vector3_output(input, graph, &link, active_shaders, depth, error_message)) {
      return false;
    }
    node->links[input_name] = link;
    return true;
  }
  pxr::GfVec3f value;
  if (!input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
      !std::isfinite(value[2]))
  {
    set_error(error_message,
              nodedef + " requires finite literal or connected vector3 input '" + input_name +
                  "'");
    return false;
  }
  node->vector3_inputs[input_name] = make_float3(value[0], value[1], value[2]);
  return true;
}

/* Batch 12: ND_grid_color3, ND_crosshatch_color3 and ND_ramp also declare
 * texcoord defaultgeomprop="UV0" (MaterialX 1.39 stdlib_defs.mtlx), so an
 * omitted or typed-but-unvalued texcoord is the UV0 coordinate. */
bool texcoord_uv0_default_procedural(const string &nodedef)
{
  return nodedef == grid_color3_id || nodedef == crosshatch_color3_id || nodedef == ramp_id;
}

bool read_vector2_operand(const pxr::UsdShadeShader &shader,
                          const string &nodedef,
                          const char *input_name,
                          Graph *graph,
                          Node *node,
                          std::unordered_set<string> *active_shaders,
                          const int depth,
                          string *error_message)
{
  const pxr::UsdShadeInput input = shader.GetInput(pxr::TfToken(input_name));
  if (nodedef == "ND_acos_vector2" || nodedef == "ND_asin_vector2" ||
      nodedef == "ND_normalize_vector2" || nodedef == "ND_ln_vector2" ||
      nodedef == "ND_atan2_vector2")
  {
    bool use_default;
    float value;
    if (!inspect_vector2_math_combine_sdk_default(
            shader, nodedef, input_name, &use_default, &value, error_message))
      return false;
    if (use_default) {
      node->vector2_inputs[input_name] = make_float2(value, value);
      return true;
    }
  }
  /* Exact split12 SDK default only; never replace an authored operand/link. */
  /* Batch 11: ND_checkerboard_color3 and the procedural2d shapes
   * (circle/cloverleaf/hexagon/line) also declare texcoord
   * defaultgeomprop="UV0" (stdlib_defs.mtlx), so an omitted/unvalued
   * texcoord is the UV0 coordinate, not a refusal. */
  const bool split_texcoord = string(input_name) == "texcoord" &&
                              (is_scalar_split(nodedef) || is_color3_split(nodedef) ||
                               is_color4_split(nodedef) || is_vector2_split(nodedef) ||
                               is_vector3_split(nodedef) || is_vector4_split(nodedef) ||
                               nodedef == checkerboard_color3_id ||
                               is_procedural2d_scalar_shape(nodedef) ||
                               texcoord_uv0_default_procedural(nodedef));
  /* ND_UsdUVTexture_23 (usd_preview_surface.mtlx, inherited by ND_UsdUVTexture)
   * declares <input name="st" type="vector2" defaultgeomprop="UV0"/>, and its
   * IMP nodegraphs forward st to <image> texcoord. An omitted or typed-but-unvalued
   * st therefore resolves to UV0 exactly like a split's texcoord. (The USD
   * UsdPreviewSurface spec lists st's fallback as (0,0) for the USD-native
   * 'UsdUVTexture' id; this reader only admits the MaterialX ND_ ids.) */
  const bool usd_uv_texture_st = string(input_name) == "st" &&
                                 (nodedef == usd_uv_texture_id || nodedef == usd_uv_texture_23_id);
  const bool canonical_uv0_default = input &&
                                     input.GetTypeName() == pxr::SdfValueTypeNames->Float2 &&
                                     input.GetAttr().GetNumTimeSamples() == 0 &&
                                     !input.GetAttr().HasAuthoredValueOpinion() &&
                                     !input.GetAttr().HasAuthoredConnections() &&
                                     composed_connection_count(input.GetAttr()) == 0 &&
                                     input.GetSdrMetadataByKey(pxr::TfToken("defaultgeomprop")) ==
                                         "UV0";
  const bool texcoord_shape_unvalued = input &&
                                       (nodedef == checkerboard_color3_id ||
                                        is_procedural2d_scalar_shape(nodedef) ||
                                        texcoord_uv0_default_procedural(nodedef)) &&
                                       string(input_name) == "texcoord" &&
                                       input.GetTypeName() == pxr::SdfValueTypeNames->Float2 &&
                                       input.GetAttr().GetNumTimeSamples() == 0 &&
                                       !input.GetAttr().HasAuthoredValueOpinion() &&
                                       !input.GetAttr().HasAuthoredConnections() &&
                                       composed_connection_count(input.GetAttr()) == 0;
  if ((split_texcoord || usd_uv_texture_st) &&
      (!input || canonical_uv0_default || texcoord_shape_unvalued))
  {
    Node coordinate;
    coordinate.name = unique_node_name(*graph,
                                       shader.GetPrim().GetName().GetString() + "." + input_name,
                                       shader.GetPrim().GetPath().GetString() + "." + input_name);
    coordinate.nodedef = geompropvalue_vector2_id;
    coordinate.string_inputs["geomprop"] = texcoord_attribute_name(0);
    coordinate.outputs["out"] = Type::Vector2;
    node->links[input_name] = {coordinate.name, "out", Type::Vector2};
    graph->nodes.push_back(std::move(coordinate));
    return true;
  }
  if (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Float2) {
    set_error(error_message, nodedef + " requires vector2 input '" + input_name + "'");
    return false;
  }
  if (composed_connection_count(input.GetAttr()) != 0) {
    Link link;
    if (!read_vector2_output(input, graph, &link, active_shaders, depth, error_message)) {
      return false;
    }
    node->links[input_name] = link;
    return true;
  }
  pxr::GfVec2f value;
  if (!input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1])) {
    set_error(error_message,
              nodedef + " requires finite literal or connected vector2 input '" + input_name +
                  "'");
    return false;
  }
  node->vector2_inputs[input_name] = make_float2(value[0], value[1]);
  return true;
}

bool read_color3_operand(const pxr::UsdShadeShader &shader,
                         const string &nodedef,
                         const char *input_name,
                         Graph *graph,
                         Node *node,
                         std::unordered_set<string> *active_shaders,
                         std::unordered_map<string, string> *emitted_color4_shaders,
                         const int depth,
                         string *error_message)
{
  const pxr::UsdShadeInput input = shader.GetInput(pxr::TfToken(input_name));
  if (!input && nodedef == modulo_color3fa_id && string(input_name) == "in1") {
    node->color3_inputs[input_name] = make_float3(0.0f, 0.0f, 0.0f);
    return true;
  }
  if (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Color3f) {
    set_error(error_message, nodedef + " requires color3 input '" + input_name + "'");
    return false;
  }
  if (nodedef == modulo_color3fa_id && string(input_name) == "in1") {
    const pxr::UsdAttribute attr = input.GetAttr();
    pxr::SdfPathVector connections;
    const bool resolved = attr.GetConnections(&connections);
    if (attr.GetNumTimeSamples() != 0 || (!resolved && attr.HasAuthoredConnections()) ||
        (!connections.empty() && (connections.size() != 1 || !input.HasConnectedSource())))
    {
      set_error(error_message,
                nodedef + " has time samples or an invalid color3 input connection");
      return false;
    }
    if (!attr.HasAuthoredValueOpinion() && connections.empty()) {
      node->color3_inputs[input_name] = make_float3(0.0f, 0.0f, 0.0f);
      return true;
    }
  }
  if (input.HasConnectedSource()) {
    Link link;
    if (!read_color_output(
            input, graph, &link, active_shaders, emitted_color4_shaders, depth, error_message))
    {
      return false;
    }
    node->links[input_name] = link;
    return true;
  }
  const pxr::UsdAttribute attr = input.GetAttr();
  if ((nodedef == clamp_color3_id || nodedef == clamp_color3fa_id) &&
      !attr.HasAuthoredValueOpinion() && !attr.HasAuthoredConnections() &&
      attr.GetNumTimeSamples() == 0)
  {
    const float value = string(input_name) == "high" ? 1.0f : 0.0f;
    if (string(input_name) == "in" || string(input_name) == "low" || string(input_name) == "high")
    {
      node->color3_inputs[input_name] = make_float3(value, value, value);
      return true;
    }
  }
  pxr::GfVec3f value;
  if (!input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
      !std::isfinite(value[2]))
  {
    set_error(error_message,
              nodedef + " requires finite literal or connected color3 input '" + input_name + "'");
    return false;
  }
  node->color3_inputs[input_name] = make_float3(value[0], value[1], value[2]);
  return true;
}

bool read_vector4_operand(const pxr::UsdShadeShader &shader,
                          const string &nodedef,
                          const char *input_name,
                          Graph *graph,
                          Node *node,
                          std::unordered_set<string> *active_shaders,
                          const int depth,
                          string *error_message)
{
  const pxr::UsdShadeInput input = shader.GetInput(pxr::TfToken(input_name));
  if (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Float4) {
    set_error(error_message, nodedef + " requires vector4 input '" + input_name + "'");
    return false;
  }
  if (input.HasConnectedSource()) {
    std::unordered_map<string, string> emitted_vector4_shaders;
    Link link;
    if (!read_vector4_output(
            input, graph, &link, active_shaders, &emitted_vector4_shaders, depth, error_message))
    {
      return false;
    }
    node->links[input_name] = link;
    return true;
  }
  pxr::GfVec4f value;
  if (!input.Get(&value) || !color4_is_finite(value)) {
    set_error(error_message,
              nodedef + " requires finite literal or connected vector4 input '" + input_name +
                  "'");
    return false;
  }
  node->vector4_inputs[input_name] = make_float4(value[0], value[1], value[2], value[3]);
  return true;
}

/* value1/value2 of an integer-predicate conditional whose result mixes its
 * arms by the condition (float/color/vector outputs): each is a literal XOR a
 * connected Integer source, compared at shader evaluation (t2v2-20261114:
 * ND_ifequal_floatI bounding ND_constant_integer against
 * ND_geompropvalue_integer). An authored default beside a connection is the
 * USD fallback and is ignored, as for other connected operands. */
bool read_integer_predicate_operands(const pxr::UsdShadeShader &shader,
                                     const string &nodedef,
                                     Graph *graph,
                                     Node *node,
                                     const int depth,
                                     string *error_message)
{
  /* Batch 13: the add-on's private Int32 projection (native_cycles_i21_projection)
   * replaces an attested ND_geompropvalue_integer operand with an exact word
   * attribute "__mx_private_i32_words_*" (high, low 16-bit words, each exact in
   * Float32) declared by "mx_private_words_<operand>" plus provenance. Without
   * it the operand reaches Cycles as one Float32 and e.g. 2147483646 compares
   * equal to 2147483647 (b11x ND_constant_integer C1 mask (1,1,1)). */
  bool has_private_words = false;
  const auto read_descriptor = [&](const string &name, string *value) {
    const pxr::UsdShadeInput input = shader.GetInput(pxr::TfToken(name));
    return input && input.GetTypeName() == pxr::SdfValueTypeNames->String &&
           input.GetAttr().GetNumTimeSamples() == 0 && !input.HasConnectedSource() &&
           input.Get(value) && !value->empty();
  };
  for (const char *name : {"value1", "value2"}) {
    const pxr::UsdShadeInput input = shader.GetInput(pxr::TfToken(name));
    if (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Int) {
      set_error(error_message, nodedef + " requires integer input '" + name + "'");
      return false;
    }
    const string alias_key = string("mx_private_words_") + name;
    const string original_key = string("mx_public_geomprop_") + name;
    if (shader.GetInput(pxr::TfToken(alias_key)) || shader.GetInput(pxr::TfToken(original_key))) {
      const auto sources = input.GetConnectedSources();
      pxr::UsdShadeShader producer;
      pxr::TfToken producer_id;
      string alias, declared_original, original;
      if (sources.size() == 1) {
        producer = pxr::UsdShadeShader(sources[0].source.GetPrim());
        producer.GetShaderId(&producer_id);
      }
      /* Batch 30: the projection (native_cycles_i21_projection
       * _integer_reader_ports / _integer_uniform_geomprop_name) also attests
       * ND_UsdPrimvarReader_integer ("varname") and a name connected to an
       * exact literal ND_constant_string "value". */
      const bool primvar_reader = producer_id.GetString() == "ND_UsdPrimvarReader_integer";
      const pxr::UsdShadeInput geomprop = producer ?
                                              producer.GetInput(pxr::TfToken(
                                                  primvar_reader ? "varname" : "geomprop")) :
                                              pxr::UsdShadeInput();
      pxr::UsdShadeInput name_value = geomprop;
      if (geomprop && geomprop.HasConnectedSource()) {
        const auto name_sources = geomprop.GetConnectedSources();
        pxr::UsdShadeShader name_producer;
        pxr::TfToken name_producer_id;
        if (name_sources.size() == 1 && name_sources[0].sourceName == pxr::TfToken("out")) {
          name_producer = pxr::UsdShadeShader(name_sources[0].source.GetPrim());
          name_producer.GetShaderId(&name_producer_id);
        }
        name_value = name_producer_id.GetString() == "ND_constant_string" ?
                         name_producer.GetInput(pxr::TfToken("value")) :
                         pxr::UsdShadeInput();
        if (name_value && name_value.HasConnectedSource()) {
          name_value = pxr::UsdShadeInput();
        }
      }
      if (sources.size() != 1 ||
          (producer_id.GetString() != "ND_geompropvalue_integer" && !primvar_reader) ||
          !geomprop || geomprop.GetTypeName() != pxr::SdfValueTypeNames->String ||
          geomprop.GetAttr().GetNumTimeSamples() != 0 || !name_value ||
          name_value.GetTypeName() != pxr::SdfValueTypeNames->String ||
          name_value.GetAttr().GetNumTimeSamples() != 0 || !name_value.Get(&original) ||
          original.empty() || !read_descriptor(alias_key, &alias) ||
          !read_descriptor(original_key, &declared_original) || declared_original != original ||
          alias.rfind("__mx_private_i32_words_", 0) != 0)
      {
        set_error(error_message,
                  nodedef + " has invalid private Int32 word descriptor for '" + name + "'");
        return false;
      }
      node->string_inputs[alias_key] = alias;
      node->string_inputs[original_key] = original;
      /* Batch 31 (b31x absent_* integer fallbacks rendered 0): where the
       * attribute is absent the projection creates no word attribute, so the
       * producer's 'default'/'fallback' must be carried with the operand: a
       * literal or literal ND_constant_integer as its exact Int32 value, or a
       * nested Integer reader by the private word alias the projection
       * attested on it ("mx_private_words_out"). Zero needs no carrier. */
      const pxr::UsdShadeInput fallback = producer.GetInput(
          pxr::TfToken(primvar_reader ? "fallback" : "default"));
      if (fallback && fallback.HasConnectedSource()) {
        const auto fallback_sources = fallback.GetConnectedSources();
        pxr::UsdShadeShader leaf;
        pxr::TfToken leaf_id;
        if (fallback_sources.size() == 1 && fallback_sources[0].sourceName == pxr::TfToken("out"))
        {
          leaf = pxr::UsdShadeShader(fallback_sources[0].source.GetPrim());
          leaf.GetShaderId(&leaf_id);
        }
        const pxr::UsdShadeInput leaf_value = leaf_id.GetString() == "ND_constant_integer" ?
                                                  leaf.GetInput(pxr::TfToken("value")) :
                                                  pxr::UsdShadeInput();
        const bool leaf_primvar = leaf_id.GetString() == "ND_UsdPrimvarReader_integer";
        int literal = 0;
        string leaf_alias, leaf_original, leaf_name;
        if (leaf_value && leaf_value.GetTypeName() == pxr::SdfValueTypeNames->Int &&
            !leaf_value.HasConnectedSource() && leaf_value.GetAttr().GetNumTimeSamples() == 0 &&
            leaf_value.Get(&literal))
        {
          if (literal != 0) {
            node->string_inputs[string("mx_private_fallback_value_") + name] = std::to_string(
                literal);
          }
        }
        else if ((leaf_id.GetString() == "ND_geompropvalue_integer" || leaf_primvar)) {
          const pxr::UsdShadeInput leaf_prop = leaf.GetInput(
              pxr::TfToken(leaf_primvar ? "varname" : "geomprop"));
          const pxr::UsdShadeInput leaf_default = leaf.GetInput(
              pxr::TfToken(leaf_primvar ? "fallback" : "default"));
          int leaf_default_value = 0;
          const auto read_leaf_descriptor = [&](const char *key, string *value) {
            const pxr::UsdShadeInput input = leaf.GetInput(pxr::TfToken(key));
            return input && input.GetTypeName() == pxr::SdfValueTypeNames->String &&
                   input.GetAttr().GetNumTimeSamples() == 0 && !input.HasConnectedSource() &&
                   input.Get(value) && !value->empty();
          };
          if (!leaf_prop || leaf_prop.GetTypeName() != pxr::SdfValueTypeNames->String ||
              leaf_prop.HasConnectedSource() || leaf_prop.GetAttr().GetNumTimeSamples() != 0 ||
              !leaf_prop.Get(&leaf_name) || leaf_name.empty() ||
              (leaf_default &&
               (leaf_default.HasConnectedSource() || !leaf_default.Get(&leaf_default_value) ||
                leaf_default_value != 0)) ||
              !read_leaf_descriptor("mx_private_words_out", &leaf_alias) ||
              !read_leaf_descriptor("mx_public_geomprop_out", &leaf_original) ||
              leaf_original != leaf_name || leaf_alias.rfind("__mx_private_i32_words_", 0) != 0)
          {
            set_error(error_message,
                      nodedef + " has an unattested nested Integer fallback for '" + name + "'");
            return false;
          }
          node->string_inputs[string("mx_private_fallback_words_") + name] = leaf_alias;
        }
        else {
          set_error(error_message,
                    nodedef + " has an unsupported linked Integer fallback for '" + name + "'");
          return false;
        }
      }
      else if (fallback) {
        int literal = 0;
        if (fallback.GetTypeName() != pxr::SdfValueTypeNames->Int ||
            fallback.GetAttr().GetNumTimeSamples() != 0)
        {
          set_error(error_message,
                    nodedef + " has an untyped Integer fallback for '" + name + "'");
          return false;
        }
        if (fallback.Get(&literal) && literal != 0) {
          node->string_inputs[string("mx_private_fallback_value_") + name] = std::to_string(
              literal);
        }
      }
      has_private_words = true;
      continue;
    }
    if (input.HasConnectedSource()) {
      std::unordered_set<string> active_integer_shaders;
      std::unordered_map<string, string> emitted_integer_shaders;
      Link link;
      if (!read_integer_output(input,
                               graph,
                               &link,
                               &active_integer_shaders,
                               &emitted_integer_shaders,
                               depth + 1,
                               error_message))
      {
        return false;
      }
      node->links[name] = link;
      continue;
    }
    int value = 0;
    if (!input.Get(&value)) {
      set_error(error_message,
                nodedef + " requires literal or connected integer input '" + name + "'");
      return false;
    }
    node->int_inputs[name] = value;
  }
  if (has_private_words) {
    string graph_sha, descriptor_sha;
    if (!read_descriptor("mx_public_graph_sha256", &graph_sha) || graph_sha.size() != 64 ||
        !read_descriptor("mx_projection_descriptor_sha256", &descriptor_sha) ||
        descriptor_sha.size() != 64)
    {
      set_error(error_message, nodedef + " requires complete private Int32 projection provenance");
      return false;
    }
    node->string_inputs["mx_public_graph_sha256"] = graph_sha;
    node->string_inputs["mx_projection_descriptor_sha256"] = descriptor_sha;
  }
  return true;
}

bool read_integer_predicate_operands(const pxr::UsdShadeShader &shader,
                                     const string &nodedef,
                                     Node *node,
                                     string *error_message)
{
  for (const char *name : {"value1", "value2"}) {
    const pxr::UsdShadeInput input = shader.GetInput(pxr::TfToken(name));
    if (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Int ||
        input.HasConnectedSource() || !input.Get(&node->int_inputs[name]))
    {
      set_error(error_message, nodedef + " requires literal integer input '" + name + "'");
      return false;
    }
  }
  return true;
}

bool read_matrix33_conditional_operand(const pxr::UsdShadeShader &shader,
                                       const string &nodedef,
                                       const char *input_name,
                                       Graph *graph,
                                       Node *node,
                                       std::unordered_set<string> *active_shaders,
                                       std::unordered_map<string, string> *emitted_shaders,
                                       const int depth,
                                       string *error_message,
                                       const char *usd_input_name)
{
  const pxr::UsdShadeInput input = shader.GetInput(
      pxr::TfToken(usd_input_name != nullptr ? usd_input_name : input_name));
  if (input && input.GetTypeName() == pxr::SdfValueTypeNames->Matrix3d &&
      input.HasConnectedSource())
  {
    if (graph == nullptr) {
      set_error(error_message, nodedef + " requires literal matrix33 input '" + input_name + "'");
      return false;
    }
    std::unordered_set<string> local_active_shaders;
    std::unordered_map<string, string> local_emitted_shaders;
    Link link;
    if (!read_matrix33_output(input,
                              graph,
                              &link,
                              active_shaders ? active_shaders : &local_active_shaders,
                              emitted_shaders ? emitted_shaders : &local_emitted_shaders,
                              depth + 1,
                              error_message))
    {
      return false;
    }
    node->links[input_name] = link;
    return true;
  }
  pxr::GfMatrix3d value(1.0);
  if (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Matrix3d ||
      input.HasConnectedSource() || !input.Get(&value))
  {
    set_error(error_message, nodedef + " requires literal matrix33 input '" + input_name + "'");
    return false;
  }
  std::array<float, 9> matrix{};
  for (int row = 0; row < 3; row++) {
    for (int col = 0; col < 3; col++) {
      const double component = value[row][col];
      if (!std::isfinite(component)) {
        set_error(error_message, nodedef + " requires finite matrix33 input '" + input_name + "'");
        return false;
      }
      matrix[size_t(row * 3 + col)] = float(component);
    }
  }
  node->matrix33_inputs[input_name] = matrix;
  return true;
}

bool read_matrix33_conditional_operand(const pxr::UsdShadeShader &shader,
                                       const string &nodedef,
                                       const char *input_name,
                                       Node *node,
                                       string *error_message,
                                       const char *usd_input_name)
{
  std::unordered_set<string> active_shaders;
  std::unordered_map<string, string> emitted_shaders;
  return read_matrix33_conditional_operand(shader,
                                           nodedef,
                                           input_name,
                                           nullptr,
                                           node,
                                           &active_shaders,
                                           &emitted_shaders,
                                           0,
                                           error_message);
}

// Only feeds existing literal ND_transformmatrix_vector4; never creates Matrix44 IR.
enum class Full16FoldStatus { Unsupported, Folded, Error };
struct Full16FoldedValue {
  std::array<float, 16> matrix;
  bool has_arithmetic;
};

bool full16_arithmetic_id(const string &id)
{
  return id == add_matrix44_id || id == add_matrix44fa_id || id == subtract_matrix44_id ||
         id == subtract_matrix44fa_id || id == multiply_matrix44_id || id == divide_matrix44_id;
}

bool full16_finite(const std::array<float, 16> &m)
{
  for (const float x : m) {
    if (!std::isfinite(x)) {
      return false;
    }
  }
  return true;
}

float full16_minor(const std::array<float, 16> &m, const int row, const int col)
{
  std::array<float, 9> a{};
  int k = 0;
  for (int r = 0; r < 4; r++) {
    for (int c = 0; c < 4; c++) {
      if (r != row && c != col) {
        a[k++] = m[r * 4 + c];
      }
    }
  }
  const float minor = a[0] * (a[4] * a[8] - a[5] * a[7]) - a[1] * (a[3] * a[8] - a[5] * a[6]) +
                      a[2] * (a[3] * a[7] - a[4] * a[6]);
  return ((row + col) % 2) ? -minor : minor;
}

bool full16_inverse(const std::array<float, 16> &m, std::array<float, 16> *out)
{
  std::array<float, 16> cofactors{};
  for (int row = 0; row < 4; row++) {
    for (int col = 0; col < 4; col++) {
      cofactors[row * 4 + col] = full16_minor(m, row, col);
    }
  }
  float det = 0.0f;
  for (int col = 0; col < 4; col++) {
    det += m[col] * cofactors[col];
  }
  // No arbitrary epsilon/singular tolerance. Nonfinite results remain refused.
  if (!std::isfinite(det) || det == 0.0f) {
    return false;
  }
  for (int row = 0; row < 4; row++) {
    for (int col = 0; col < 4; col++) {
      (*out)[row * 4 + col] = cofactors[col * 4 + row] / det;
    }
  }
  return full16_finite(*out);
}

Full16FoldStatus fold_full16_matrix44_input(const pxr::UsdShadeInput &input,
                                            std::array<float, 16> *value,
                                            std::unordered_set<string> &active,
                                            std::unordered_map<string, Full16FoldedValue> &cache,
                                            const int depth,
                                            bool *has_arithmetic,
                                            string *error_message)
{
  const auto error = [&](const string &message) {
    set_error(error_message, message);
    return Full16FoldStatus::Error;
  };
  if (depth > 64) {
    return error("MaterialX full16 literal matrix expression exceeds maximum depth");
  }
  if (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Matrix4d ||
      input.GetAttr().GetNumTimeSamples() != 0)
  {
    return error("MaterialX full16 literal matrix expression requires static Matrix4d input");
  }
  if (!input.HasConnectedSource()) {
    // SDK defaults are handled only by the existing reader, never invented here.
    if (!input.GetAttr().HasAuthoredValueOpinion()) {
      return Full16FoldStatus::Unsupported;
    }
    pxr::GfMatrix4d matrix;
    if (!input.Get(&matrix)) {
      return error("MaterialX full16 literal matrix input could not be read");
    }
    for (int row = 0; row < 4; row++) {
      for (int col = 0; col < 4; col++) {
        const double component = matrix[row][col];
        (*value)[row * 4 + col] = float(component);
        if (!std::isfinite(component) || !std::isfinite((*value)[row * 4 + col])) {
          return error("MaterialX full16 literal matrix requires finite float32 components");
        }
      }
    }
    return Full16FoldStatus::Folded;
  }
  pxr::UsdShadeShader shader;
  if (!connected_shader(input, nullptr, &shader, error_message)) {
    return Full16FoldStatus::Error;
  }
  pxr::TfToken token;
  if (!shader.GetShaderId(&token) || shader.GetIdAttr().GetNumTimeSamples() != 0) {
    return error("MaterialX full16 literal expression requires a static exact NodeDef ID");
  }
  const string id = token.GetString();
  const bool arithmetic = full16_arithmetic_id(id);
  const bool integer_conditional = id == ifgreater_matrix44_i_id ||
                                   id == ifgreatereq_matrix44_i_id || id == ifequal_matrix44_i_id;
  const bool boolean_conditional = id == ifequal_matrix44_b_id;
  const bool conditional = is_matrix44_conditional(id) || integer_conditional ||
                           boolean_conditional;
  const bool matrix_switch = id == switch_matrix44_id || id == switch_matrix44_i_id;
  /* ND_invertmatrix_matrix44: exact general (projective) 4x4 inverse of a
   * folded static input, the same full16_inverse() ND_divide_matrix44 uses. */
  const bool inverse = id == invertmatrix_matrix44_id;
  /* ND_transpose_matrix44: exact row/column swap of a folded static input. A
   * static affine input transposes to a projective matrix, which only this
   * full16 literal route (no Transform carrier) can carry. */
  const bool transpose = id == transpose_matrix44_id;
  if (!arithmetic && !conditional && !matrix_switch && !inverse && !transpose &&
      id != constant_matrix44_id && id != dot_matrix44_id)
  {
    return Full16FoldStatus::Unsupported;
  }
  const string path = shader.GetPath().GetString();
  const auto cached = cache.find(path);
  if (cached != cache.end()) {
    *value = cached->second.matrix;
    *has_arithmetic = *has_arithmetic || cached->second.has_arithmetic;
    return Full16FoldStatus::Folded;
  }
  if (!active.insert(path).second) {
    return error("MaterialX full16 literal matrix expression contains a cycle");
  }
  // This legacy cache flag also marks exact static conditional and switch operations.
  bool local_has_arithmetic = arithmetic || conditional || matrix_switch || inverse || transpose;
  const auto finish = [&](const Full16FoldStatus status) {
    if (status == Full16FoldStatus::Folded) {
      cache.emplace(path, Full16FoldedValue{*value, local_has_arithmetic});
      *has_arithmetic = *has_arithmetic || local_has_arithmetic;
    }
    active.erase(path);
    return status;
  };
  if (!shader.GetOutput(pxr::TfToken("out")) ||
      shader.GetOutput(pxr::TfToken("out")).GetTypeName() != pxr::SdfValueTypeNames->Matrix4d)
  {
    return finish(error("MaterialX full16 literal expression requires exact Matrix4d output"));
  }
  if (matrix_switch) {
    // Only these exact SDK switches admit absent/unvalued inputs as typed zeros.
    // Fold all ten complete arms before selecting, including out-of-range selection.
    const std::unordered_set<string> allowed_inputs = {
        "which", "in1", "in2", "in3", "in4", "in5", "in6", "in7", "in8", "in9", "in10"};
    for (const auto &port : shader.GetInputs()) {
      if (allowed_inputs.count(port.GetBaseName().GetString()) == 0) {
        return finish(
            error(id + " has unsupported input '" + port.GetBaseName().GetString() + "'"));
      }
    }
    const auto output = shader.GetOutput(pxr::TfToken("out"));
    if (shader.GetOutputs().size() != 1 || output.GetAttr().GetNumTimeSamples() != 0 ||
        composed_connection_count(output.GetAttr()) != 0)
    {
      return finish(error(id + " requires one static Matrix4d output 'out'"));
    }
    const bool integer_selector = id == switch_matrix44_i_id;
    const auto selector = shader.GetInput(pxr::TfToken("which"));
    int integer_value = 0;
    float float_value = 0.0f;
    if (selector) {
      if (selector.GetTypeName() !=
              (integer_selector ? pxr::SdfValueTypeNames->Int : pxr::SdfValueTypeNames->Float) ||
          selector.GetAttr().GetNumTimeSamples() != 0 ||
          composed_connection_count(selector.GetAttr()) != 0 || selector.HasConnectedSource())
      {
        return finish(
            error(id + " input 'which' requires a static typed literal or SDK zero default"));
      }
      if (selector.GetAttr().HasAuthoredValueOpinion()) {
        const bool valid = integer_selector ?
                               selector.Get(&integer_value) :
                               selector.Get(&float_value) && std::isfinite(float_value);
        if (!valid) {
          return finish(error(id + " input 'which' requires a valid finite typed literal"));
        }
      }
    }
    std::array<std::array<float, 16>, 10> arms{};
    for (int index = 1; index <= 10; index++) {
      const string name = switch_input_name(index);
      const auto arm = shader.GetInput(pxr::TfToken(name));
      if (!arm) {
        continue;
      }
      if (arm.GetTypeName() != pxr::SdfValueTypeNames->Matrix4d ||
          arm.GetAttr().GetNumTimeSamples() != 0)
      {
        return finish(error(id + " input '" + name + "' requires static Matrix4d"));
      }
      const size_t connection_count = composed_connection_count(arm.GetAttr());
      if ((connection_count != 0 &&
           (connection_count != 1 || arm.GetConnectedSources().size() != 1 ||
            !arm.HasConnectedSource())) ||
          (connection_count == 0 && arm.HasConnectedSource()))
      {
        return finish(error(id + " input '" + name +
                            "' requires exactly one valid source or no connections"));
      }
      if (connection_count == 0 && !arm.GetAttr().HasAuthoredValueOpinion()) {
        continue;
      }
      string arm_error;
      const auto status = fold_full16_matrix44_input(
          arm, &arms[index - 1], active, cache, depth + 1, &local_has_arithmetic, &arm_error);
      if (status != Full16FoldStatus::Folded) {
        return finish(
            error(id + " input '" + name + "' " +
                  (arm_error.empty() ? "requires a supported static full16 matrix closure" :
                                       arm_error)));
      }
    }
    const int selected = integer_selector ?
                             selected_switch_input_index_from_integer(integer_value) :
                             selected_switch_input_index_from_float(float_value);
    *value = selected == 0 ? std::array<float, 16>{} : arms[selected - 1];
    return finish(Full16FoldStatus::Folded);
  }
  if (conditional) {
    // Exact typed-predicate selection into an existing Vector4 literal consumer.
    // Validate both complete arms, including the unselected one, before selecting.
    // No projective Matrix44 IR or native Transform carrier is created here.
    if (!shader_has_exact_signature(
            shader, {"value1", "value2", "in1", "in2"}, {"out"}, error_message))
    {
      return finish(Full16FoldStatus::Error);
    }
    std::array<float, 2> predicates{};
    std::array<int, 2> integer_predicates{};
    std::array<bool, 2> boolean_predicates{};
    const auto predicate_type = integer_conditional ? pxr::SdfValueTypeNames->Int :
                                boolean_conditional ? pxr::SdfValueTypeNames->Bool :
                                                      pxr::SdfValueTypeNames->Float;
    const char *names[] = {"value1", "value2"};
    for (int i = 0; i < 2; i++) {
      const auto operand = shader.GetInput(pxr::TfToken(names[i]));
      if (!operand || operand.GetTypeName() != predicate_type ||
          composed_connection_count(operand.GetAttr()) != 0 || operand.HasConnectedSource() ||
          operand.GetAttr().GetNumTimeSamples() != 0 ||
          !operand.GetAttr().HasAuthoredValueOpinion())
      {
        return finish(error("MaterialX full16 conditional input " + string(names[i]) +
                            " requires static authored typed predicates without connections"));
      }
      const bool valid = integer_conditional ? operand.Get(&integer_predicates[i]) :
                         boolean_conditional ? operand.Get(&boolean_predicates[i]) :
                                               operand.Get(&predicates[i]) &&
                                                   std::isfinite(predicates[i]);
      if (!valid) {
        return finish(error("MaterialX full16 conditional input " + string(names[i]) +
                            " requires valid typed finite predicate values"));
      }
    }
    std::array<float, 16> in1{}, in2{};
    auto status = fold_full16_matrix44_input(shader.GetInput(pxr::TfToken("in1")),
                                             &in1,
                                             active,
                                             cache,
                                             depth + 1,
                                             &local_has_arithmetic,
                                             error_message);
    if (status != Full16FoldStatus::Folded) {
      return finish(status);
    }
    status = fold_full16_matrix44_input(shader.GetInput(pxr::TfToken("in2")),
                                        &in2,
                                        active,
                                        cache,
                                        depth + 1,
                                        &local_has_arithmetic,
                                        error_message);
    if (status != Full16FoldStatus::Folded) {
      return finish(status);
    }
    const bool first_arm = boolean_conditional ?
                               boolean_predicates[0] == boolean_predicates[1] :
                           integer_conditional ?
                               (id == ifgreater_matrix44_i_id ?
                                    integer_predicates[0] > integer_predicates[1] :
                                id == ifgreatereq_matrix44_i_id ?
                                    integer_predicates[0] >= integer_predicates[1] :
                                    integer_predicates[0] == integer_predicates[1]) :
                           id == ifgreater_matrix44_id   ? predicates[0] > predicates[1] :
                           id == ifgreatereq_matrix44_id ? predicates[0] >= predicates[1] :
                                                           predicates[0] == predicates[1];
    *value = first_arm ? in1 : in2;
    return finish(Full16FoldStatus::Folded);
  }
  if (transpose) {
    if (!shader_has_exact_signature(shader, {"in"}, {"out"}, error_message)) {
      return finish(Full16FoldStatus::Error);
    }
    std::array<float, 16> operand{};
    const auto status = fold_full16_matrix44_input(shader.GetInput(pxr::TfToken("in")),
                                                   &operand,
                                                   active,
                                                   cache,
                                                   depth + 1,
                                                   &local_has_arithmetic,
                                                   error_message);
    if (status != Full16FoldStatus::Folded) {
      return finish(status);
    }
    for (int row = 0; row < 4; row++) {
      for (int col = 0; col < 4; col++) {
        (*value)[row * 4 + col] = operand[col * 4 + row];
      }
    }
    return finish(Full16FoldStatus::Folded);
  }
  if (inverse) {
    if (!shader_has_exact_signature(shader, {"in"}, {"out"}, error_message)) {
      return finish(Full16FoldStatus::Error);
    }
    std::array<float, 16> operand{};
    const auto status = fold_full16_matrix44_input(shader.GetInput(pxr::TfToken("in")),
                                                   &operand,
                                                   active,
                                                   cache,
                                                   depth + 1,
                                                   &local_has_arithmetic,
                                                   error_message);
    if (status != Full16FoldStatus::Folded) {
      return finish(status);
    }
    if (!full16_inverse(operand, value) || !full16_finite(*value)) {
      return finish(
          error("MaterialX full16 invertmatrix requires a nonsingular finite float32 inverse"));
    }
    return finish(Full16FoldStatus::Folded);
  }
  if (!arithmetic) {
    if (id == dot_matrix44_id) {
      // Reuse exact SDK note/default/interface validation; do not impose {in}-only.
      IdentityDotResolution resolution;
      if (!resolve_identity_dot(shader,
                                dot_matrix44_id,
                                pxr::SdfValueTypeNames->Matrix4d,
                                &resolution,
                                error_message,
                                depth))
      {
        return finish(Full16FoldStatus::Error);
      }
      const auto leaf = shader.GetInput(pxr::TfToken("in"));
      // Keep existing default/interface-literal admission on the original route.
      if (resolution.is_default || (resolution.is_literal && leaf.HasConnectedSource())) {
        return finish(Full16FoldStatus::Unsupported);
      }
      return finish(fold_full16_matrix44_input(
          leaf, value, active, cache, depth + 1, &local_has_arithmetic, error_message));
    }
    // Existing constant Matrix44 admission supplies its pinned identity default.
    // A fold probe must not reject that previously supported non-arithmetic route.
    if (shader.GetInputs().empty()) {
      return finish(Full16FoldStatus::Unsupported);
    }
    if (!shader_has_exact_signature(shader, {"value"}, {"out"}, error_message)) {
      return finish(Full16FoldStatus::Error);
    }
    /* ND_constant_matrix44 is the identity on 'value', so a connected value
     * (constant-of-constant, b11x K0) folds exactly when its source folds. A
     * source outside the static fold set reports Unsupported and keeps the
     * original reader route. */
    const auto leaf = shader.GetInput(pxr::TfToken("value"));
    return finish(fold_full16_matrix44_input(
        leaf, value, active, cache, depth + 1, &local_has_arithmetic, error_message));
  }
  if (!shader_has_exact_signature(shader, {"in1", "in2"}, {"out"}, error_message)) {
    return finish(Full16FoldStatus::Error);
  }
  std::array<float, 16> in1{}, in2{};
  auto status = fold_full16_matrix44_input(shader.GetInput(pxr::TfToken("in1")),
                                           &in1,
                                           active,
                                           cache,
                                           depth + 1,
                                           &local_has_arithmetic,
                                           error_message);
  if (status != Full16FoldStatus::Folded) {
    return finish(status);
  }
  if (id == add_matrix44fa_id || id == subtract_matrix44fa_id) {
    const auto scalar_input = shader.GetInput(pxr::TfToken("in2"));
    if (!scalar_input || scalar_input.GetTypeName() != pxr::SdfValueTypeNames->Float ||
        scalar_input.GetAttr().GetNumTimeSamples() != 0)
    {
      return finish(error("MaterialX full16 scalar arithmetic requires static Float in2"));
    }
    if (scalar_input.HasConnectedSource() || !scalar_input.GetAttr().HasAuthoredValueOpinion()) {
      return finish(Full16FoldStatus::Unsupported);
    }
    float scalar;
    if (!scalar_input.Get(&scalar) || !std::isfinite(scalar)) {
      return finish(error("MaterialX full16 scalar arithmetic requires finite float32 in2"));
    }
    in2.fill(scalar);
  }
  else {
    status = fold_full16_matrix44_input(shader.GetInput(pxr::TfToken("in2")),
                                        &in2,
                                        active,
                                        cache,
                                        depth + 1,
                                        &local_has_arithmetic,
                                        error_message);
    if (status != Full16FoldStatus::Folded) {
      return finish(status);
    }
  }
  if (id == divide_matrix44_id) {
    std::array<float, 16> inverse{};
    if (!full16_inverse(in2, &inverse)) {
      return finish(error("MaterialX full16 divide requires nonsingular finite float32 inverse"));
    }
    in2 = inverse;
  }
  if (id == multiply_matrix44_id || id == divide_matrix44_id) {
    value->fill(0.0f);
    for (int row = 0; row < 4; row++) {
      for (int col = 0; col < 4; col++) {
        for (int k = 0; k < 4; k++) {
          (*value)[row * 4 + col] += in1[row * 4 + k] * in2[k * 4 + col];
        }
      }
    }
  }
  else {
    const bool subtract = id == subtract_matrix44_id || id == subtract_matrix44fa_id;
    for (int i = 0; i < 16; i++) {
      (*value)[i] = subtract ? in1[i] - in2[i] : in1[i] + in2[i];
    }
  }
  if (!full16_finite(*value)) {
    return finish(error("MaterialX full16 literal arithmetic produced nonfinite float32 result"));
  }
  local_has_arithmetic = true;
  return finish(Full16FoldStatus::Folded);
}

int fold_static_affine_divisor44(const pxr::UsdShadeShader &shader,
                                 Node *node,
                                 const int depth,
                                 string *error_message)
{
  const pxr::UsdShadeInput input = shader.GetInput(pxr::TfToken("in2"));
  if (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Matrix4d ||
      !input.HasConnectedSource())
  {
    return 0;
  }
  std::array<float, 16> folded{};
  std::unordered_set<string> active;
  std::unordered_map<string, Full16FoldedValue> cache;
  bool has_arithmetic = false;
  const Full16FoldStatus status = fold_full16_matrix44_input(
      input, &folded, active, cache, depth, &has_arithmetic, error_message);
  if (status == Full16FoldStatus::Error) {
    return -1;
  }
  /* Same affine boundary as a literal in2 on this carrier route. */
  if (status != Full16FoldStatus::Folded || folded[3] != 0.0f || folded[7] != 0.0f ||
      folded[11] != 0.0f || folded[15] != 1.0f)
  {
    return 0;
  }
  node->matrix44_inputs["in2"] = folded;
  return 1;
}

bool read_matrix44_conditional_operand(const pxr::UsdShadeShader &shader,
                                       const string &nodedef,
                                       const char *input_name,
                                       Graph *graph,
                                       Node *node,
                                       std::unordered_set<string> *active_shaders,
                                       std::unordered_map<string, string> *emitted_shaders,
                                       const int depth,
                                       string *error_message,
                                       const bool allow_affine_delta,
                                       const bool allow_projective,
                                       const char *usd_input_name)
{
  const pxr::UsdShadeInput input = shader.GetInput(
      pxr::TfToken(usd_input_name != nullptr ? usd_input_name : input_name));
  // Only exact arithmetic, static typed-conditionals or SDK switches enter full16 folding.
  // Every other root retains its original reader route and affine carrier boundary.
  bool full16_arithmetic_root = false;
  /* ND_determinant_matrix44 folds all sixteen cells of its static input too,
   * so a projective static product/quotient (next-divide44 coverage graph:
   * divide of two diagonal projective matrices) folds into its literal. */
  const bool full16_consumer = nodedef == transformmatrix_vector4_id ||
                               nodedef == determinant_matrix44_id;
  if (graph != nullptr && allow_projective && full16_consumer && input &&
      input.HasConnectedSource())
  {
    pxr::UsdShadeShader root;
    string probe_error;
    pxr::TfToken root_id;
    if (connected_shader(input, nullptr, &root, &probe_error) && root.GetShaderId(&root_id)) {
      full16_arithmetic_root = full16_arithmetic_id(root_id.GetString()) ||
                               root_id.GetString() == invertmatrix_matrix44_id ||
                               root_id.GetString() == transpose_matrix44_id ||
                               root_id.GetString() == constant_matrix44_id ||
                               is_matrix44_conditional(root_id.GetString()) ||
                               root_id.GetString() == ifgreater_matrix44_i_id ||
                               root_id.GetString() == ifgreatereq_matrix44_i_id ||
                               root_id.GetString() == ifequal_matrix44_i_id ||
                               root_id.GetString() == ifequal_matrix44_b_id ||
                               root_id.GetString() == switch_matrix44_id ||
                               root_id.GetString() == switch_matrix44_i_id;
    }
  }
  if (full16_arithmetic_root) {
    std::array<float, 16> folded{};
    std::unordered_set<string> fold_active;
    std::unordered_map<string, Full16FoldedValue> fold_cache;
    bool has_arithmetic = false;
    const auto status = fold_full16_matrix44_input(
        input, &folded, fold_active, fold_cache, depth, &has_arithmetic, error_message);
    if (status == Full16FoldStatus::Error) {
      return false;
    }
    /* A folded projective constant (no arithmetic) also lands here: the
     * literal consumer multiplies it exactly, with no Transform carrier. An
     * affine constant keeps its original constant_matrix44 route. */
    const bool folded_projective = folded[3] != 0.0f || folded[7] != 0.0f || folded[11] != 0.0f ||
                                   folded[15] != 1.0f;
    if (status == Full16FoldStatus::Folded &&
        (has_arithmetic || folded_projective || nodedef == determinant_matrix44_id))
    {
      node->matrix44_inputs[input_name] = folded;
      return true;
    }
    // Unsupported closures retain the original fail-closed affine route.
  }
  pxr::GfMatrix4d value(1.0);
  bool literal_dot = false;
  if (input && input.GetTypeName() == pxr::SdfValueTypeNames->Matrix4d &&
      input.HasConnectedSource())
  {
    if (graph == nullptr) {
      set_error(error_message, nodedef + " requires literal matrix44 input '" + input_name + "'");
      return false;
    }
    /* Full16 literal Dot44 can fold only in this existing Vector4 consumer.
     * Standalone/projective matrix carrier admission remains unchanged. */
    if (allow_projective && nodedef == transformmatrix_vector4_id) {
      pxr::UsdShadeShader dot;
      if (!connected_shader(input, nullptr, &dot, error_message)) {
        return false;
      }
      pxr::TfToken dot_id;
      if (dot.GetShaderId(&dot_id) && dot_id.GetString() == dot_matrix44_id) {
        IdentityDotResolution resolution;
        if (!resolve_identity_dot(
                dot, dot_matrix44_id, input.GetTypeName(), &resolution, error_message))
        {
          return false;
        }
        if (resolution.is_literal) {
          if (!resolution.is_default &&
              (resolution.literal.GetNumTimeSamples() != 0 || !resolution.literal.Get(&value)))
          {
            set_error(error_message, string(dot_matrix44_id) + " requires a static literal 'in'");
            return false;
          }
          literal_dot = true;
        }
      }
    }
    if (!literal_dot) {
      std::unordered_set<string> local_active_shaders;
      std::unordered_map<string, string> local_emitted_shaders;
      Link link;
      if (!read_matrix44_output(input,
                                graph,
                                &link,
                                active_shaders ? active_shaders : &local_active_shaders,
                                emitted_shaders ? emitted_shaders : &local_emitted_shaders,
                                depth + 1,
                                error_message))
      {
        return false;
      }
      node->links[input_name] = link;
      return true;
    }
  }
  if (!literal_dot && (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Matrix4d ||
                       input.HasConnectedSource() || !input.Get(&value)))
  {
    set_error(error_message, nodedef + " requires literal matrix44 input '" + input_name + "'");
    return false;
  }
  std::array<float, 16> matrix{};
  for (int row = 0; row < 4; row++) {
    for (int col = 0; col < 4; col++) {
      const double component = value[row][col];
      if (!std::isfinite(component)) {
        set_error(error_message, nodedef + " requires finite matrix44 input '" + input_name + "'");
        return false;
      }
      matrix[size_t(row * 4 + col)] = float(component);
    }
  }
  /* MaterialX is v*M row-major, so the translation is the last ROW (12..14)
   * and the projective part is the last COLUMN (3, 7, 11, 15). Testing 12..15
   * is the transposed reading: it rejected every matrix that merely HAS a
   * translation. Matches graph.cpp's matrix44_is_affine(). */
  const bool affine = matrix[3] == 0.0f && matrix[7] == 0.0f && matrix[11] == 0.0f &&
                      matrix[15] == 1.0f;
  const bool affine_delta = matrix[3] == 0.0f && matrix[7] == 0.0f && matrix[11] == 0.0f &&
                            matrix[15] == 0.0f;
  /* The affine restriction exists to protect the Transform CARRIER -- Cycles'
   * native Transform is 4x3 and cannot hold a projective matrix. A caller that
   * constant-folds the matrix into a vector never builds that carrier, so the
   * restriction does not apply to it, and MaterialX's own reference simply
   * multiplies and truncates. */
  if (!allow_projective && !affine && !(allow_affine_delta && affine_delta)) {
    set_error(error_message,
              nodedef + " requires affine matrix44 input '" + input_name +
                  (allow_affine_delta ? "' (or affine-delta in2)" : "'"));
    return false;
  }
  node->matrix44_inputs[input_name] = matrix;
  return true;
}

bool read_matrix44_conditional_operand(const pxr::UsdShadeShader &shader,
                                       const string &nodedef,
                                       const char *input_name,
                                       Node *node,
                                       string *error_message,
                                       const bool allow_affine_delta,
                                       const bool allow_projective,
                                       const char *usd_input_name)
{
  std::unordered_set<string> active_shaders;
  std::unordered_map<string, string> emitted_shaders;
  return read_matrix44_conditional_operand(shader,
                                           nodedef,
                                           input_name,
                                           nullptr,
                                           node,
                                           &active_shaders,
                                           &emitted_shaders,
                                           0,
                                           error_message,
                                           allow_affine_delta,
                                           allow_projective);
}

bool read_float_predicate_operands(const pxr::UsdShadeShader &shader,
                                   const string &nodedef,
                                   Graph *graph,
                                   Node *node,
                                   std::unordered_set<string> *active_float_shaders,
                                   std::unordered_map<string, string> *emitted_float_shaders,
                                   std::unordered_map<string, string> *emitted_color4_shaders,
                                   const int depth,
                                   string *error_message)
{
  for (const char *name : {"value1", "value2"}) {
    if (!read_float_operand(shader,
                            nodedef,
                            name,
                            graph,
                            node,
                            active_float_shaders,
                            emitted_float_shaders,
                            emitted_color4_shaders,
                            depth + 1,
                            error_message))
    {
      return false;
    }
  }
  return true;
}

bool read_boolean_predicate_operands(const pxr::UsdShadeShader &shader,
                                     const string &nodedef,
                                     Graph *graph,
                                     Node *node,
                                     std::unordered_set<string> *active_boolean_shaders,
                                     std::unordered_map<string, string> *emitted_boolean_shaders,
                                     const int depth,
                                     string *error_message)
{
  for (const char *name : {"value1", "value2"}) {
    const pxr::UsdShadeInput input = shader.GetInput(pxr::TfToken(name));
    if (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Bool) {
      set_error(error_message, nodedef + " requires boolean input '" + name + "'");
      return false;
    }
    if (input.HasConnectedSource()) {
      Link link;
      if (!read_boolean_output(input,
                               graph,
                               &link,
                               active_boolean_shaders,
                               emitted_boolean_shaders,
                               depth + 1,
                               error_message))
      {
        return false;
      }
      node->links[name] = link;
    }
    else {
      bool value = false;
      if (!input.Get(&value)) {
        set_error(error_message,
                  nodedef + " requires literal or connected boolean input '" + name + "'");
        return false;
      }
      node->int_inputs[name] = value ? 1 : 0;
    }
  }
  return true;
}

/* Matrix conditionals and switches whose CONDITION is connected or varying.
 *
 * A static condition is folded by the existing readers (full16 fold for
 * Matrix44, literal selection for Matrix33). Cycles has no matrix sockets, so a
 * matrix chosen per shading point cannot be carried as a value. Every matrix
 * consumer here is a ND_transformmatrix_* node, and selection commutes with
 * the product: v * (c ? A : B) == c ? v * A : v * B. So the consumer is
 * distributed over the arms -- one consumer clone per arm, each with that
 * arm's matrix read through the exact existing operand route -- and the
 * vector results are selected at runtime by the matching vector-typed
 * conditional, which already lowers connected predicates:
 *
 *   ND_if*_matrixNN (float value1/value2)   -> ND_if*_vectorN
 *   ND_if*_matrixNNI (integer value1/value2) -> ND_if*_vectorN over
 *                                               ND_convert_integer_float
 *   ND_ifequal_matrixNNB (boolean)           -> ND_ifequal_vectorNB
 *   ND_switch_matrixNN[I] (which)            -> chain of ND_ifgreater_vectorN
 *        out = 1 > which ? v*in1 : (2 > which ? v*in2 : ... (10 > which ? v*in10 : 0))
 *     which is exactly MaterialX's "first i in 1..10 with i > which, else
 *     zero" selection (selected_switch_input_index_from_float/integer).
 *
 * Unauthored arms take their stdlib_defs.mtlx zero default; unauthored
 * predicates take their declared defaults. Returns NotApplicable when the
 * consumer's 'mat' is not such a node, so every other route is unchanged. */
RuntimeMatrixSelect read_runtime_matrix_select_consumer(const pxr::UsdShadeShader &consumer,
                                                        const string &nodedef,
                                                        const Type vector_type,
                                                        Graph *graph,
                                                        std::unordered_set<string> *active_shaders,
                                                        const int depth,
                                                        Link *result,
                                                        string *error_message)
{
  if (graph == nullptr) {
    return RuntimeMatrixSelect::NotApplicable;
  }
  const bool matrix44 = vector_type == Type::Vector4;
  if (matrix44                     ? nodedef != transformmatrix_vector4_id :
      vector_type == Type::Vector3 ? nodedef != transformmatrix_vector3_id :
                                     nodedef != transformmatrix_vector2m3_id)
  {
    return RuntimeMatrixSelect::NotApplicable;
  }
  const pxr::UsdShadeInput mat = consumer.GetInput(pxr::TfToken("mat"));
  if (!mat || !mat.HasConnectedSource() ||
      mat.GetTypeName() !=
          (matrix44 ? pxr::SdfValueTypeNames->Matrix4d : pxr::SdfValueTypeNames->Matrix3d))
  {
    return RuntimeMatrixSelect::NotApplicable;
  }
  pxr::UsdShadeShader selector;
  string probe_error;
  pxr::TfToken selector_token;
  if (!connected_shader(mat, nullptr, &selector, &probe_error) ||
      !selector.GetShaderId(&selector_token))
  {
    return RuntimeMatrixSelect::NotApplicable;
  }
  const string selector_id = selector_token.GetString();
  const Type matrix_type = matrix44 ? Type::Matrix44 : Type::Matrix33;
  const bool float_conditional = matrix44 ? is_matrix44_conditional(selector_id) :
                                            is_matrix33_conditional(selector_id);
  const bool integer_conditional = is_integer_predicate_conditional(selector_id) &&
                                   integer_predicate_conditional_output_type(selector_id) ==
                                       matrix_type;
  const bool boolean_conditional = is_boolean_predicate_conditional(selector_id) &&
                                   boolean_predicate_conditional_output_type(selector_id) ==
                                       matrix_type;
  const bool matrix_switch = is_switch(selector_id) &&
                             switch_output_type(selector_id) == matrix_type;
  if (!float_conditional && !integer_conditional && !boolean_conditional && !matrix_switch) {
    return RuntimeMatrixSelect::NotApplicable;
  }
  const auto connected = [&](const char *name) {
    const pxr::UsdShadeInput input = selector.GetInput(pxr::TfToken(name));
    return input && input.HasConnectedSource();
  };
  if (matrix_switch ? !connected("which") : (!connected("value1") && !connected("value2"))) {
    /* Static condition: the existing fold/literal route selects one arm. */
    return RuntimeMatrixSelect::NotApplicable;
  }

  const auto fail = [&](const string &message) {
    set_error(error_message, message);
    return RuntimeMatrixSelect::Error;
  };
  const std::unordered_set<string> allowed =
      matrix_switch ?
          std::unordered_set<string>{
              "which", "in1", "in2", "in3", "in4", "in5", "in6", "in7", "in8", "in9", "in10"} :
          std::unordered_set<string>{"value1", "value2", "in1", "in2"};
  for (const pxr::UsdShadeInput &input : selector.GetInputs()) {
    if (allowed.count(input.GetBaseName().GetString()) == 0) {
      return fail(selector_id + " has unsupported input '" + input.GetBaseName().GetString() +
                  "'");
    }
  }
  const pxr::UsdShadeOutput selector_output = selector.GetOutput(pxr::TfToken("out"));
  if (!selector_output || selector.GetOutputs().size() != 1 ||
      selector_output.GetTypeName() !=
          (matrix44 ? pxr::SdfValueTypeNames->Matrix4d : pxr::SdfValueTypeNames->Matrix3d))
  {
    return fail(selector_id + " requires one correctly typed matrix output 'out'");
  }
  const pxr::SdfValueTypeName vector_usd_type = vector_type == Type::Vector4 ?
                                                    pxr::SdfValueTypeNames->Float4 :
                                                vector_type == Type::Vector3 ?
                                                    pxr::SdfValueTypeNames->Float3 :
                                                    pxr::SdfValueTypeNames->Float2;
  const pxr::UsdShadeOutput consumer_output = consumer.GetOutput(pxr::TfToken("out"));
  if (!shader_has_exact_signature(consumer, {"in", "mat"}, {"out"}, error_message) ||
      !consumer_output ||
      (vector_type == Type::Vector3 ? !is_usd_vector3_type(consumer_output.GetTypeName()) :
                                      consumer_output.GetTypeName() != vector_usd_type))
  {
    return RuntimeMatrixSelect::Error;
  }

  /* The consumer's own 'in', read once through its existing operand route. */
  Node vector_in;
  if (vector_type == Type::Vector4 ?
          !read_vector4_operand(consumer,
                                nodedef,
                                "in",
                                graph,
                                &vector_in,
                                active_shaders,
                                depth + 1,
                                error_message) :
      vector_type == Type::Vector3 ?
          !read_literal_vector3_input(consumer, nodedef, "in", &vector_in, error_message) :
          !read_literal_vector2_input(consumer, nodedef, "in", &vector_in, error_message))
  {
    return RuntimeMatrixSelect::Error;
  }

  const string consumer_name = consumer.GetPrim().GetName().GetString();
  const string consumer_path = consumer.GetPath().GetString();
  const auto arm_link = [&](const string &arm_name, Link *arm_result) {
    Node arm;
    arm.name = unique_node_name(
        *graph, consumer_name + "." + arm_name, consumer_path + "." + arm_name);
    arm.nodedef = nodedef;
    arm.links = vector_in.links;
    arm.vector2_inputs = vector_in.vector2_inputs;
    arm.vector3_inputs = vector_in.vector3_inputs;
    arm.vector4_inputs = vector_in.vector4_inputs;
    const pxr::UsdShadeInput arm_input = selector.GetInput(pxr::TfToken(arm_name));
    if (!arm_input ||
        (!arm_input.HasConnectedSource() && !arm_input.GetAttr().HasAuthoredValueOpinion()))
    {
      /* stdlib_defs.mtlx: every matrix conditional/switch arm defaults to zero. */
      if (matrix44) {
        arm.matrix44_inputs["mat"] = std::array<float, 16>{};
      }
      else {
        arm.matrix33_inputs["mat"] = std::array<float, 9>{};
      }
    }
    else if (matrix44 ? !read_matrix44_conditional_operand(selector,
                                                           nodedef,
                                                           "mat",
                                                           graph,
                                                           &arm,
                                                           active_shaders,
                                                           nullptr,
                                                           depth + 1,
                                                           error_message,
                                                           false,
                                                           true,
                                                           arm_name.c_str()) :
                        !read_matrix33_conditional_operand(selector,
                                                           nodedef,
                                                           "mat",
                                                           graph,
                                                           &arm,
                                                           active_shaders,
                                                           nullptr,
                                                           depth + 1,
                                                           error_message,
                                                           arm_name.c_str()))
    {
      return false;
    }
    arm.outputs["out"] = vector_type;
    *arm_result = {arm.name, "out", vector_type};
    graph->nodes.push_back(std::move(arm));
    return true;
  };

  /* A float predicate operand: literal, declared default, linked float, or
   * (integer families) a linked integer through ND_convert_integer_float. */
  std::unordered_set<string> active_float_shaders;
  std::unordered_map<string, string> emitted_float_shaders;
  std::unordered_map<string, string> emitted_color4_shaders;
  const auto float_operand = [&](const char *usd_name,
                                 const bool integer,
                                 const float declared_default,
                                 const char *ir_name,
                                 Node *target) {
    const pxr::UsdShadeInput input = selector.GetInput(pxr::TfToken(usd_name));
    if (!input || (!input.HasConnectedSource() && !input.GetAttr().HasAuthoredValueOpinion())) {
      target->inputs[ir_name] = declared_default;
      return true;
    }
    if (input.GetTypeName() !=
            (integer ? pxr::SdfValueTypeNames->Int : pxr::SdfValueTypeNames->Float) ||
        input.GetAttr().GetNumTimeSamples() != 0)
    {
      set_error(error_message,
                selector_id + " requires " + (integer ? "integer" : "float") + " input '" +
                    usd_name + "'");
      return false;
    }
    if (!input.HasConnectedSource()) {
      if (integer) {
        int value = 0;
        if (!input.Get(&value)) {
          set_error(error_message, selector_id + " input '" + usd_name + "' could not be read");
          return false;
        }
        /* The runtime compare is float: refuse a literal it cannot hold
         * exactly rather than compare a rounded value. */
        if (value > 16777216 || value < -16777216) {
          set_error(error_message,
                    selector_id + " integer input '" + usd_name +
                        "' is not exactly representable for a runtime compare");
          return false;
        }
        target->inputs[ir_name] = float(value);
        return true;
      }
      float value = 0.0f;
      if (!input.Get(&value) || !std::isfinite(value)) {
        set_error(error_message, selector_id + " requires finite float input '" + usd_name + "'");
        return false;
      }
      target->inputs[ir_name] = value;
      return true;
    }
    Link link;
    if (integer) {
      std::unordered_set<string> active_integer_shaders;
      std::unordered_map<string, string> emitted_integer_shaders;
      if (!read_integer_output(input,
                               graph,
                               &link,
                               &active_integer_shaders,
                               &emitted_integer_shaders,
                               depth + 1,
                               error_message))
      {
        return false;
      }
      Node convert;
      const string base = selector.GetPrim().GetName().GetString() + "." + usd_name + "_float";
      convert.name = unique_node_name(
          *graph, base, selector.GetPath().GetString() + "." + usd_name + "_float");
      convert.nodedef = convert_integer_float_id;
      convert.links["in"] = link;
      convert.outputs["out"] = Type::Float;
      link = {convert.name, "out", Type::Float};
      graph->nodes.push_back(std::move(convert));
    }
    else if (!read_float_output(input,
                                graph,
                                &link,
                                &active_float_shaders,
                                &emitted_float_shaders,
                                &emitted_color4_shaders,
                                depth + 1,
                                error_message))
    {
      return false;
    }
    target->links[ir_name] = link;
    return true;
  };

  const auto vector_suffix = [&](const string &family) {
    return family + (vector_type == Type::Vector4 ? "_vector4" :
                     vector_type == Type::Vector3 ? "_vector3" :
                                                    "_vector2");
  };
  const auto select_node = [&](const string &select_nodedef, const string &suffix) {
    Node node;
    node.name = unique_node_name(
        *graph, consumer_name + "." + suffix, consumer_path + "." + suffix);
    node.nodedef = select_nodedef;
    node.outputs["out"] = vector_type;
    return node;
  };

  if (!matrix_switch) {
    Link in1, in2;
    if (!arm_link("in1", &in1) || !arm_link("in2", &in2)) {
      return RuntimeMatrixSelect::Error;
    }
    const string family = selector_id.find("ifgreatereq") != string::npos ? "ND_ifgreatereq" :
                          selector_id.find("ifgreater") != string::npos   ? "ND_ifgreater" :
                                                                            "ND_ifequal";
    Node select = select_node(
        boolean_conditional ? vector_suffix(family) + "B" : vector_suffix(family), "select");
    if (boolean_conditional) {
      std::unordered_set<string> active_boolean_shaders;
      std::unordered_map<string, string> emitted_boolean_shaders;
      for (const char *name : {"value1", "value2"}) {
        const pxr::UsdShadeInput input = selector.GetInput(pxr::TfToken(name));
        if (!input || (!input.HasConnectedSource() && !input.GetAttr().HasAuthoredValueOpinion()))
        {
          return fail(selector_id + " requires authored or connected boolean input '" + name +
                      "'");
        }
      }
      if (!read_boolean_predicate_operands(selector,
                                           selector_id,
                                           graph,
                                           &select,
                                           &active_boolean_shaders,
                                           &emitted_boolean_shaders,
                                           depth,
                                           error_message))
      {
        return RuntimeMatrixSelect::Error;
      }
    }
    else {
      const bool equal = family == "ND_ifequal";
      if (!float_operand("value1", integer_conditional, equal ? 0.0f : 1.0f, "value1", &select) ||
          !float_operand("value2", integer_conditional, 0.0f, "value2", &select))
      {
        return RuntimeMatrixSelect::Error;
      }
    }
    select.links["in1"] = in1;
    select.links["in2"] = in2;
    *result = {select.name, "out", vector_type};
    graph->nodes.push_back(std::move(select));
    return RuntimeMatrixSelect::Done;
  }

  const bool integer_selector = switch_uses_integer_selector(selector_id);
  std::array<Link, 10> arms;
  for (int index = 1; index <= 10; index++) {
    if (!arm_link(switch_input_name(index), &arms[size_t(index - 1)])) {
      return RuntimeMatrixSelect::Error;
    }
  }
  /* Read 'which' once; every chain link compares against the same source. */
  Node which;
  if (!float_operand("which", integer_selector, 0.0f, "which", &which)) {
    return RuntimeMatrixSelect::Error;
  }
  Link chain;
  bool have_chain = false;
  for (int index = 10; index >= 1; index--) {
    Node select = select_node(vector_suffix("ND_ifgreater"), "select" + std::to_string(index));
    select.inputs["value1"] = float(index);
    if (const auto link = which.links.find("which"); link != which.links.end()) {
      select.links["value2"] = link->second;
    }
    else {
      select.inputs["value2"] = which.inputs.at("which");
    }
    select.links["in1"] = arms[size_t(index - 1)];
    if (have_chain) {
      select.links["in2"] = chain;
    }
    else if (vector_type == Type::Vector4) {
      select.vector4_inputs["in2"] = zero_float4();
    }
    else if (vector_type == Type::Vector3) {
      select.vector3_inputs["in2"] = zero_float3();
    }
    else {
      select.vector2_inputs["in2"] = make_float2(0.0f, 0.0f);
    }
    chain = {select.name, "out", vector_type};
    have_chain = true;
    graph->nodes.push_back(std::move(select));
  }
  *result = chain;
  return RuntimeMatrixSelect::Done;
}

bool read_conditional_value_operand(const pxr::UsdShadeShader &shader,
                                    const string &nodedef,
                                    const char *input_name,
                                    const Type type,
                                    Graph *graph,
                                    Node *node,
                                    std::unordered_set<string> *active_shaders,
                                    std::unordered_map<string, string> *emitted_color4_shaders,
                                    std::unordered_map<string, string> *emitted_vector4_shaders,
                                    const int depth,
                                    string *error_message)
{
  const pxr::UsdShadeInput input = shader.GetInput(pxr::TfToken(input_name));
  const pxr::SdfValueTypeName expected_type = type == Type::Float ?
                                                  pxr::SdfValueTypeNames->Float :
                                              type == Type::Color3 ?
                                                  pxr::SdfValueTypeNames->Color3f :
                                              type == Type::Color4 ?
                                                  pxr::SdfValueTypeNames->Color4f :
                                              type == Type::Vector2 ?
                                                  pxr::SdfValueTypeNames->Float2 :
                                              type == Type::Vector3 ?
                                                  pxr::SdfValueTypeNames->Float3 :
                                                  pxr::SdfValueTypeNames->Float4;
  if (!input || !usd_value_types_match(input.GetTypeName(), expected_type)) {
    set_error(error_message, nodedef + " requires typed input '" + input_name + "'");
    return false;
  }
  if (input.HasConnectedSource()) {
    Link link;
    if (type == Type::Float) {
      std::unordered_set<string> active_float_shaders;
      std::unordered_map<string, string> emitted_float_shaders;
      if (!read_float_output(input,
                             graph,
                             &link,
                             &active_float_shaders,
                             &emitted_float_shaders,
                             emitted_color4_shaders,
                             depth + 1,
                             error_message))
      {
        return false;
      }
    }
    else if (type == Type::Color3) {
      std::unordered_set<string> active_color_shaders;
      if (!read_color_output(input,
                             graph,
                             &link,
                             &active_color_shaders,
                             emitted_color4_shaders,
                             depth + 1,
                             error_message))
      {
        return false;
      }
    }
    else if (type == Type::Color4) {
      if (!read_color4_output(input,
                              graph,
                              &link,
                              active_shaders,
                              emitted_color4_shaders,
                              depth + 1,
                              error_message))
      {
        return false;
      }
    }
    else if (type == Type::Vector2) {
      if (!read_vector2_output(input, graph, &link, active_shaders, depth + 1, error_message)) {
        return false;
      }
    }
    else if (type == Type::Vector3) {
      if (!read_vector3_output(input, graph, &link, active_shaders, depth + 1, error_message)) {
        return false;
      }
    }
    else if (!read_vector4_output(input,
                                  graph,
                                  &link,
                                  active_shaders,
                                  emitted_vector4_shaders,
                                  depth + 1,
                                  error_message))
    {
      return false;
    }
    node->links[input_name] = link;
    return true;
  }

  if (type == Type::Float) {
    float value;
    if (!input.Get(&value) || !std::isfinite(value)) {
      set_error(error_message, nodedef + " requires finite literal input '" + input_name + "'");
      return false;
    }
    node->inputs[input_name] = value;
    return true;
  }
  if (type == Type::Color3 || type == Type::Vector3) {
    pxr::GfVec3f value;
    if (!input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
        !std::isfinite(value[2]))
    {
      set_error(error_message, nodedef + " requires finite literal input '" + input_name + "'");
      return false;
    }
    if (type == Type::Color3) {
      node->color3_inputs[input_name] = make_float3(value[0], value[1], value[2]);
    }
    else {
      node->vector3_inputs[input_name] = make_float3(value[0], value[1], value[2]);
    }
    return true;
  }
  if (type == Type::Vector2) {
    pxr::GfVec2f value;
    if (!input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1])) {
      set_error(error_message, nodedef + " requires finite literal input '" + input_name + "'");
      return false;
    }
    node->vector2_inputs[input_name] = make_float2(value[0], value[1]);
    return true;
  }
  pxr::GfVec4f value;
  if (!input.Get(&value) || !color4_is_finite(value)) {
    set_error(error_message, nodedef + " requires finite literal input '" + input_name + "'");
    return false;
  }
  const float4 result = make_float4(value[0], value[1], value[2], value[3]);
  if (type == Type::Color4) {
    node->float4_inputs[input_name] = result;
  }
  else {
    node->vector4_inputs[input_name] = result;
  }
  return true;
}

/* A connected 'which' (ND_switch_*, ND_switch_*I; not matrix) selects at shader
 * evaluation. MaterialX switch returns in<k> for the smallest k in 1..10 with
 * k > which, and the zero default when which >= 10 (stdlib_defs.mtlx; the same
 * rule as selected_switch_input_index_from_*). Expand it in place into the
 * equivalent chain of float-predicate ND_ifgreater_<type> nodes,
 *   s10 = ifgreater(10, which, in10, 0), sk = ifgreater(k, which, ink, s(k+1)),
 * with the switch node itself becoming s1. An integer 'which' reaches the float
 * compare through ND_convert_integer_float, which is exact around every
 * threshold. Unauthored arms take their typed zero default. */
bool read_linked_switch_output(const pxr::UsdShadeShader &shader,
                               const string &nodedef,
                               const Type type,
                               Graph *graph,
                               Node *node,
                               string *error_message,
                               std::unordered_set<string> *active_vector4_shaders,
                               std::unordered_map<string, string> *emitted_vector4_shaders,
                               const int depth)
{
  const bool integer_selector = switch_uses_integer_selector(nodedef);
  const pxr::UsdShadeInput selector = shader.GetInput(pxr::TfToken("which"));
  if (graph == nullptr || depth > 64 ||
      selector.GetTypeName() !=
          (integer_selector ? pxr::SdfValueTypeNames->Int : pxr::SdfValueTypeNames->Float) ||
      selector.GetAttr().GetNumTimeSamples() != 0)
  {
    set_error(error_message, nodedef + " requires a correctly typed connected input 'which'");
    return false;
  }
  for (const pxr::UsdShadeInput &input : shader.GetInputs()) {
    const string name = input.GetBaseName().GetString();
    bool known = name == "which";
    for (int index = 1; index <= 10 && !known; index++) {
      known = name == switch_input_name(index);
    }
    if (!known) {
      set_error(error_message, nodedef + " has unsupported input '" + name + "'");
      return false;
    }
  }
  const pxr::SdfValueTypeName expected_type = type == Type::Float ?
                                                  pxr::SdfValueTypeNames->Float :
                                              type == Type::Color3 ?
                                                  pxr::SdfValueTypeNames->Color3f :
                                              type == Type::Color4 ?
                                                  pxr::SdfValueTypeNames->Color4f :
                                              type == Type::Vector2 ?
                                                  pxr::SdfValueTypeNames->Float2 :
                                              type == Type::Vector3 ?
                                                  pxr::SdfValueTypeNames->Float3 :
                                                  pxr::SdfValueTypeNames->Float4;
  const pxr::UsdShadeOutput output = shader.GetOutput(pxr::TfToken("out"));
  if (!output || !usd_value_types_match(output.GetTypeName(), expected_type)) {
    set_error(error_message, nodedef + " requires correctly typed output 'out'");
    return false;
  }

  std::unordered_set<string> active;
  std::unordered_map<string, string> emitted, emitted_color4;
  Link which;
  if (integer_selector) {
    Link integer_which;
    if (!read_integer_output(
            selector, graph, &integer_which, &active, &emitted, depth + 1, error_message))
    {
      return false;
    }
    Node convert;
    const string path = shader.GetPath().GetString() + ".which_float";
    convert.name = unique_node_name(*graph, node->name + ".which_float", path);
    convert.nodedef = convert_integer_float_id;
    convert.links["in"] = integer_which;
    convert.outputs["out"] = Type::Float;
    which = {convert.name, "out", Type::Float};
    graph->nodes.push_back(std::move(convert));
  }
  else {
    std::unordered_set<string> active_float;
    std::unordered_map<string, string> emitted_float, emitted_float_color4;
    if (!read_float_output(selector,
                           graph,
                           &which,
                           &active_float,
                           &emitted_float,
                           &emitted_float_color4,
                           depth + 1,
                           error_message))
    {
      return false;
    }
  }

  /* Read every arm once (literal, link or typed zero default). */
  Node arms;
  for (int index = 1; index <= 10; index++) {
    const string name = switch_input_name(index);
    const pxr::UsdShadeInput input = shader.GetInput(pxr::TfToken(name));
    if (!input || (!input.HasConnectedSource() && !input.GetAttr().HasAuthoredValueOpinion())) {
      if (input && !usd_value_types_match(input.GetTypeName(), expected_type)) {
        set_error(error_message, nodedef + " requires typed input '" + name + "'");
        return false;
      }
      if (type == Type::Float)
        arms.inputs[name] = 0.0f;
      else if (type == Type::Color3)
        arms.color3_inputs[name] = zero_float3();
      else if (type == Type::Color4)
        arms.float4_inputs[name] = zero_float4();
      else if (type == Type::Vector2)
        arms.vector2_inputs[name] = make_float2(0.0f, 0.0f);
      else if (type == Type::Vector3)
        arms.vector3_inputs[name] = zero_float3();
      else
        arms.vector4_inputs[name] = zero_float4();
    }
    else if (!read_conditional_value_operand(
                 shader,
                 nodedef,
                 name.c_str(),
                 type,
                 graph,
                 &arms,
                 active_vector4_shaders ? active_vector4_shaders : &active,
                 &emitted_color4,
                 emitted_vector4_shaders ? emitted_vector4_shaders : &emitted,
                 depth + 1,
                 error_message))
    {
      return false;
    }
  }

  const char *select_id = type == Type::Float   ? ifgreater_float_id :
                          type == Type::Color3  ? ifgreater_color3_id :
                          type == Type::Color4  ? ifgreater_color4_id :
                          type == Type::Vector2 ? ifgreater_vector2_id :
                          type == Type::Vector3 ? ifgreater_vector3_id :
                                                  ifgreater_vector4_id;
  const auto set_arm = [&](Node *select, const char *port, const string &arm) {
    if (const auto link = arms.links.find(arm); link != arms.links.end()) {
      select->links[port] = link->second;
    }
    else if (type == Type::Float)
      select->inputs[port] = arms.inputs.at(arm);
    else if (type == Type::Color3)
      select->color3_inputs[port] = arms.color3_inputs.at(arm);
    else if (type == Type::Color4)
      select->float4_inputs[port] = arms.float4_inputs.at(arm);
    else if (type == Type::Vector2)
      select->vector2_inputs[port] = arms.vector2_inputs.at(arm);
    else if (type == Type::Vector3)
      select->vector3_inputs[port] = arms.vector3_inputs.at(arm);
    else
      select->vector4_inputs[port] = arms.vector4_inputs.at(arm);
  };
  const auto set_zero = [&](Node *select, const char *port) {
    if (type == Type::Float)
      select->inputs[port] = 0.0f;
    else if (type == Type::Color3)
      select->color3_inputs[port] = zero_float3();
    else if (type == Type::Color4)
      select->float4_inputs[port] = zero_float4();
    else if (type == Type::Vector2)
      select->vector2_inputs[port] = make_float2(0.0f, 0.0f);
    else if (type == Type::Vector3)
      select->vector3_inputs[port] = zero_float3();
    else
      select->vector4_inputs[port] = zero_float4();
  };

  Link chain;
  for (int index = 10; index >= 2; index--) {
    Node select;
    const string suffix = ".switch_" + switch_input_name(index);
    select.name = unique_node_name(
        *graph, node->name + suffix, shader.GetPath().GetString() + suffix);
    select.nodedef = select_id;
    select.inputs["value1"] = float(index);
    select.links["value2"] = which;
    set_arm(&select, "in1", switch_input_name(index));
    if (index == 10) {
      set_zero(&select, "in2");
    }
    else {
      select.links["in2"] = chain;
    }
    select.outputs["out"] = type;
    chain = {select.name, "out", type};
    graph->nodes.push_back(std::move(select));
  }
  /* The switch node itself becomes s1. */
  node->nodedef = select_id;
  node->inputs.erase("which");
  node->int_inputs.erase("which");
  node->inputs["value1"] = 1.0f;
  node->links["value2"] = which;
  set_arm(node, "in1", switch_input_name(1));
  node->links["in2"] = chain;
  node->outputs["out"] = type;
  return true;
}

bool read_literal_switch_output(const pxr::UsdShadeShader &shader,
                                const string &nodedef,
                                const Type type,
                                Graph *graph,
                                Node *node,
                                string *error_message,
                                std::unordered_set<string> *active_vector4_shaders,
                                std::unordered_map<string, string> *emitted_vector4_shaders,
                                const int depth)
{
  const bool integer_selector = switch_uses_integer_selector(nodedef);
  const pxr::UsdShadeInput selector = shader.GetInput(pxr::TfToken("which"));
  if (selector && selector.HasConnectedSource() && type != Type::Matrix33 &&
      type != Type::Matrix44)
  {
    return read_linked_switch_output(shader,
                                     nodedef,
                                     type,
                                     graph,
                                     node,
                                     error_message,
                                     active_vector4_shaders,
                                     emitted_vector4_shaders,
                                     depth);
  }
  if (selector && (selector.HasConnectedSource() ||
                   selector.GetTypeName() != (integer_selector ? pxr::SdfValueTypeNames->Int :
                                                                 pxr::SdfValueTypeNames->Float)))
  {
    set_error(error_message,
              nodedef + " requires literal " + string(integer_selector ? "integer" : "float") +
                  " input 'which'");
    return false;
  }
  int selected = 0;
  if (integer_selector) {
    int value = 0;
    if (selector && !selector.Get(&value)) {
      set_error(error_message, nodedef + " requires literal integer input 'which'");
      return false;
    }
    node->int_inputs["which"] = value;
    selected = selected_switch_input_index_from_integer(value);
  }
  else {
    float value = 0.0f;
    if (selector && (!selector.Get(&value) || !std::isfinite(value))) {
      set_error(error_message, nodedef + " requires literal finite float input 'which'");
      return false;
    }
    node->inputs["which"] = value;
    selected = selected_switch_input_index_from_float(value);
  }

  const pxr::UsdShadeOutput output = shader.GetOutput(pxr::TfToken("out"));
  const pxr::SdfValueTypeName expected_type =
      type == Type::Float    ? pxr::SdfValueTypeNames->Float :
      type == Type::Color3   ? pxr::SdfValueTypeNames->Color3f :
      type == Type::Color4   ? pxr::SdfValueTypeNames->Color4f :
      type == Type::Vector2  ? pxr::SdfValueTypeNames->Float2 :
      type == Type::Vector3  ? pxr::SdfValueTypeNames->Float3 :
      type == Type::Matrix33 ? pxr::SdfValueTypeNames->Matrix3d :
      type == Type::Matrix44 ? pxr::SdfValueTypeNames->Matrix4d :
                               pxr::SdfValueTypeNames->Float4;
  if (!output || !usd_value_types_match(output.GetTypeName(), expected_type)) {
    set_error(error_message, nodedef + " requires correctly typed output 'out'");
    return false;
  }

  if (selected == 0) {
    node->outputs["out"] = type;
    return true;
  }

  const string selected_name = switch_input_name(selected);
  const pxr::UsdShadeInput selected_input = shader.GetInput(pxr::TfToken(selected_name));
  if (!selected_input) {
    /* Switch inputs have typed zero defaults in stdlib_defs.mtlx. Canonical USD
     * may omit whichever arm the literal selector picks; fold that default
     * instead of rejecting the otherwise valid graph. Matrix defaults are not
     * represented for Matrix44 because all-zero Matrix44 is non-affine and
     * cannot be carried by Cycles' Transform-based lowering. Matrix33's all-zero
     * default is representable by the same Transform carrier used for literal
     * Matrix33 constants, so keep that switch family literal-complete. */
    if (type == Type::Float) {
      node->inputs[selected_name] = 0.0f;
    }
    else if (type == Type::Color3) {
      node->color3_inputs[selected_name] = zero_float3();
    }
    else if (type == Type::Color4) {
      node->float4_inputs[selected_name] = zero_float4();
    }
    else if (type == Type::Vector2) {
      node->vector2_inputs[selected_name] = make_float2(0.0f, 0.0f);
    }
    else if (type == Type::Vector3) {
      node->vector3_inputs[selected_name] = zero_float3();
    }
    else if (type == Type::Vector4) {
      node->vector4_inputs[selected_name] = zero_float4();
    }
    else if (type == Type::Matrix33) {
      node->matrix33_inputs[selected_name] = {
          0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    else {
      set_error(error_message, nodedef + " requires selected typed input '" + selected_name + "'");
      return false;
    }
    node->outputs["out"] = type;
    return true;
  }
  if (!usd_value_types_match(selected_input.GetTypeName(), expected_type)) {
    set_error(error_message, nodedef + " requires selected typed input '" + selected_name + "'");
    return false;
  }
  if (selected_input.HasConnectedSource()) {
    std::unordered_set<string> active_shaders;
    std::unordered_map<string, string> emitted_color4_shaders;
    std::unordered_map<string, string> emitted_vector4_shaders_local;
    if (type == Type::Matrix33) {
      std::unordered_map<string, string> emitted_matrix_shaders;
      if (!read_matrix33_output(selected_input,
                                graph,
                                &node->links[selected_name],
                                &active_shaders,
                                &emitted_matrix_shaders,
                                depth + 1,
                                error_message))
      {
        return false;
      }
      node->outputs["out"] = type;
      return true;
    }
    if (type == Type::Matrix44) {
      std::unordered_map<string, string> emitted_matrix_shaders;
      if (!read_matrix44_output(selected_input,
                                graph,
                                &node->links[selected_name],
                                &active_shaders,
                                &emitted_matrix_shaders,
                                depth + 1,
                                error_message))
      {
        return false;
      }
      node->outputs["out"] = type;
      return true;
    }
    if (!read_conditional_value_operand(
            shader,
            nodedef,
            selected_name.c_str(),
            type,
            graph,
            node,
            active_vector4_shaders ? active_vector4_shaders : &active_shaders,
            &emitted_color4_shaders,
            emitted_vector4_shaders ? emitted_vector4_shaders : &emitted_vector4_shaders_local,
            depth + 1,
            error_message))
    {
      return false;
    }
    node->outputs["out"] = type;
    return true;
  }
  if (type == Type::Matrix33) {
    if (!read_matrix33_conditional_operand(
            shader, nodedef, selected_name.c_str(), node, error_message))
    {
      return false;
    }
  }
  else if (type == Type::Matrix44) {
    if (!read_matrix44_conditional_operand(
            shader, nodedef, selected_name.c_str(), node, error_message))
    {
      return false;
    }
  }
  else {
    if (!read_conditional_value_operand(shader,
                                        nodedef,
                                        selected_name.c_str(),
                                        type,
                                        graph,
                                        node,
                                        nullptr,
                                        nullptr,
                                        nullptr,
                                        0,
                                        error_message))
    {
      return false;
    }
  }
  node->outputs["out"] = type;
  return true;
}

bool read_vector2_output(const pxr::UsdShadeInput &input,
                         Graph *graph,
                         Link *result,
                         std::unordered_set<string> *active_shaders,
                         const int depth,
                         string *error_message,
                         const pxr::UsdShadeOutput *selected)
{
  if (depth > 64) {
    set_error(error_message, "MaterialX vector2 graph nesting exceeds maximum depth");
    return false;
  }
  pxr::UsdShadeShader source;
  Link dot_literal;
  if (selected ? !selected_value_source_eliding_identity_dot(
                     *selected, Type::Vector2, graph, &dot_literal, &source, error_message) :
                 !read_value_source_eliding_identity_dot(
                     input, Type::Vector2, graph, &dot_literal, &source, error_message))
  {
    return false;
  }
  if (!dot_literal.source_node.empty()) {
    *result = dot_literal;
    return true;
  }
  const string path = source.GetPath().GetString();
  if (!active_shaders->insert(path).second) {
    set_error(error_message, "MaterialX vector2 graph connection is cyclic");
    return false;
  }
  const auto finish = [&](const bool success) {
    active_shaders->erase(path);
    return success;
  };
  pxr::TfToken id;
  source.GetShaderId(&id);
  const string nodedef = id.GetString();
  Node node;
  node.name = unique_node_name(*graph, source.GetPrim().GetName().GetString(), path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector2;
  /* Registered NodeDefs read through the registry; unregistered ids fall
   * through to the chain below unchanged. */
  if (const ReaderHandlers *handlers = reader_registry().find(nodedef); handlers && handlers->read)
  {
    const ReadContext ctx{graph, depth, error_message, nullptr, active_shaders, nullptr};
    if (!handlers->read(source, nodedef, path, Type::Vector2, ctx, result)) {
      return finish(false);
    }
    return finish(true);
  }

  if (nodedef == blur_vector2_id) {
    pxr::SdfValueTypeName value_type;
    if (!blur_id_type(nodedef, &value_type) ||
        !validate_degenerate_blur_shader(source, nodedef, value_type, error_message))
    {
      return finish(false);
    }
    // Literal 'in' is valid for a degenerate blur; read_vector2_output requires
    // a connection. See the vector4 site for the reasoning.
    const pxr::UsdShadeInput blur_input = source.GetInput(pxr::TfToken("in"));
    const bool blur_connected = blur_input.HasConnectedSource();
    Link input_link;
    if (blur_connected &&
        !read_vector2_output(
            blur_input, graph, &input_link, active_shaders, depth + 1, error_message))
    {
      return finish(false);
    }
    if (blur_connected) {
      node.links["in"] = input_link;
    }
    else {
      pxr::GfVec2f literal;
      if (!blur_input.Get(&literal) || !std::isfinite(literal[0]) || !std::isfinite(literal[1])) {
        set_error(error_message,
                  nodedef + " requires finite literal or connected vector2 input 'in'");
        return finish(false);
      }
      node.vector2_inputs["in"] = make_float2(literal[0], literal[1]);
    }
    node.inputs["size"] = 0.0f;
    node.string_inputs["filtertype"] = "box";
  }
  else if (nodedef == mix_vector2_id || nodedef == mix_vector2_vector2_id) {
    const bool vector_factor = nodedef == mix_vector2_vector2_id;
    for (const char *name : {"bg", "fg"}) {
      const pxr::UsdShadeInput operand = source.GetInput(pxr::TfToken(name));
      if (!operand || operand.GetTypeName() != pxr::SdfValueTypeNames->Float2) {
        set_error(error_message, nodedef + " requires vector2 input '" + name + "'");
        return finish(false);
      }
      if (operand.HasConnectedSource()) {
        Link link;
        if (!read_vector2_output(operand, graph, &link, active_shaders, depth + 1, error_message))
        {
          return finish(false);
        }
        node.links[name] = link;
      }
      else {
        pxr::GfVec2f value;
        if (!operand.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1])) {
          set_error(error_message,
                    nodedef + " requires literal finite or connected vector2 input '" + name +
                        "'");
          return finish(false);
        }
        node.vector2_inputs[name] = make_float2(value[0], value[1]);
      }
    }
    const pxr::UsdShadeInput factor = source.GetInput(pxr::TfToken("mix"));
    if (!factor || factor.GetTypeName() != (vector_factor ? pxr::SdfValueTypeNames->Float2 :
                                                            pxr::SdfValueTypeNames->Float))
    {
      set_error(error_message,
                nodedef + " requires " + string(vector_factor ? "vector2" : "float") +
                    " input 'mix'");
      return finish(false);
    }
    if (factor.HasConnectedSource()) {
      Link link;
      if (vector_factor) {
        if (!read_vector2_output(factor, graph, &link, active_shaders, depth + 1, error_message)) {
          return finish(false);
        }
      }
      else {
        std::unordered_set<string> active_float_shaders;
        std::unordered_map<string, string> emitted_float_shaders;
        if (!read_float_output(factor,
                               graph,
                               &link,
                               &active_float_shaders,
                               &emitted_float_shaders,
                               depth + 1,
                               error_message))
        {
          return finish(false);
        }
      }
      node.links["mix"] = link;
    }
    else if (vector_factor) {
      pxr::GfVec2f value;
      if (!factor.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1])) {
        set_error(error_message,
                  nodedef + " requires literal finite or connected vector2 input 'mix'");
        return finish(false);
      }
      node.vector2_inputs["mix"] = make_float2(value[0], value[1]);
    }
    else if (!factor.Get(&node.inputs["mix"]) || !std::isfinite(node.inputs["mix"])) {
      set_error(error_message,
                nodedef + " requires literal finite or connected float input 'mix'");
      return finish(false);
    }
  }
  else if (nodedef == chiang_hair_roughness_id) {
    const string source_output = selected ? selected->GetBaseName().GetString() :
                                            connected_source_output_name(input);
    if (source_output != "roughness_R" && source_output != "roughness_TT" &&
        source_output != "roughness_TRT")
    {
      set_error(error_message,
                string(chiang_hair_roughness_id) +
                    " requires roughness_R, roughness_TT, or roughness_TRT output");
      return finish(false);
    }
    if (!shader_has_exact_signature(source,
                                    {"longitudinal", "azimuthal", "scale_TT", "scale_TRT"},
                                    {"roughness_R", "roughness_TT", "roughness_TRT"},
                                    error_message))
    {
      return finish(false);
    }
    for (const char *name : {"longitudinal", "azimuthal", "scale_TT", "scale_TRT"}) {
      const pxr::UsdShadeInput scalar = source.GetInput(pxr::TfToken(name));
      if (!scalar || scalar.GetTypeName() != pxr::SdfValueTypeNames->Float) {
        set_error(error_message,
                  string(chiang_hair_roughness_id) + " requires float input '" + name + "'");
        return finish(false);
      }
      if (scalar.HasConnectedSource()) {
        std::unordered_set<string> active_float_shaders;
        std::unordered_map<string, string> emitted_float_shaders;
        Link link;
        if (!read_float_output(scalar,
                               graph,
                               &link,
                               &active_float_shaders,
                               &emitted_float_shaders,
                               depth + 1,
                               error_message))
        {
          return finish(false);
        }
        node.links[name] = link;
      }
      else if (!scalar.Get(&node.inputs[name]) || !std::isfinite(node.inputs[name])) {
        set_error(error_message,
                  string(chiang_hair_roughness_id) +
                      " requires literal finite or connected float input '" + name + "'");
        return finish(false);
      }
    }
    node.outputs.clear();
    node.outputs["roughness_R"] = Type::Vector2;
    node.outputs["roughness_TT"] = Type::Vector2;
    node.outputs["roughness_TRT"] = Type::Vector2;
    *result = {node.name, source_output, Type::Vector2};
    graph->nodes.push_back(std::move(node));
    return finish(true);
  }
  else if (nodedef == roughness_anisotropy_id || nodedef == glossiness_anisotropy_id) {
    /* See roughness_anisotropy_id's declaration comment above for the real
     * nodedef/reference-implementation citation. */
    const char *first_name = nodedef == glossiness_anisotropy_id ? "glossiness" : "roughness";
    for (const char *name : {first_name, "anisotropy"}) {
      const pxr::UsdShadeInput value_input = source.GetInput(pxr::TfToken(name));
      if (!value_input || value_input.GetTypeName() != pxr::SdfValueTypeNames->Float) {
        set_error(error_message, nodedef + " requires float input '" + string(name) + "'");
        return finish(false);
      }
      if (value_input.HasConnectedSource()) {
        Link link;
        std::unordered_set<string> active_float_shaders;
        std::unordered_map<string, string> emitted_float_shaders;
        if (!read_float_output(value_input,
                               graph,
                               &link,
                               &active_float_shaders,
                               &emitted_float_shaders,
                               depth + 1,
                               error_message))
        {
          return finish(false);
        }
        node.links[name] = link;
      }
      else {
        float value;
        if (!value_input.Get(&value) || !std::isfinite(value)) {
          set_error(error_message,
                    nodedef + " requires literal finite or connected float input '" +
                        string(name) + "'");
          return finish(false);
        }
        node.inputs[name] = value;
      }
    }
  }
  else if (nodedef == open_pbr_anisotropy_id) {
    const pxr::UsdShadeOutput output = source.GetOutput(pxr::TfToken("out"));
    if (!output || output.GetTypeName() != pxr::SdfValueTypeNames->Float2) {
      set_error(error_message, "ND_open_pbr_anisotropy requires vector2 output 'out'");
      return finish(false);
    }
    for (const char *name : {"roughness", "anisotropy"}) {
      const pxr::UsdShadeInput value_input = source.GetInput(pxr::TfToken(name));
      if (!value_input || value_input.GetTypeName() != pxr::SdfValueTypeNames->Float) {
        set_error(error_message,
                  "ND_open_pbr_anisotropy requires float input '" + string(name) + "'");
        return finish(false);
      }
      if (value_input.HasConnectedSource()) {
        Link link;
        std::unordered_set<string> active_float_shaders;
        std::unordered_map<string, string> emitted_float_shaders;
        if (!read_float_output(value_input,
                               graph,
                               &link,
                               &active_float_shaders,
                               &emitted_float_shaders,
                               depth + 1,
                               error_message))
        {
          return finish(false);
        }
        node.links[name] = link;
      }
      else {
        float value;
        if (!value_input.Get(&value) || !std::isfinite(value)) {
          set_error(error_message,
                    "ND_open_pbr_anisotropy requires literal finite or connected float input '" +
                        string(name) + "'");
          return finish(false);
        }
        node.inputs[name] = value;
      }
    }
  }
  else if (nodedef == roughness_dual_id) {
    /* See roughness_dual_id's declaration comment above for the real
     * nodedef/reference-implementation citation. */
    const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken("roughness"));
    if (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Float2) {
      set_error(error_message, "ND_roughness_dual requires vector2 input 'roughness'");
      return finish(false);
    }
    if (input.HasConnectedSource()) {
      Link link;
      if (!read_vector2_output(input, graph, &link, active_shaders, depth + 1, error_message)) {
        return finish(false);
      }
      node.links["roughness"] = link;
    }
    else {
      pxr::GfVec2f value;
      if (!input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1])) {
        set_error(
            error_message,
            "ND_roughness_dual requires literal finite or connected vector2 input 'roughness'");
        return finish(false);
      }
      node.vector2_inputs["roughness"] = make_float2(value[0], value[1]);
    }
  }
  else {
    set_error(error_message,
              string("MaterialX texcoord requires a supported vector2 node, got ") + nodedef);
    return finish(false);
  }
  *result = {node.name, "out", Type::Vector2};
  graph->nodes.push_back(std::move(node));
  return finish(true);
}

bool read_float_output(const pxr::UsdShadeInput &input,
                       Graph *graph,
                       Link *result,
                       std::unordered_set<string> *active_shaders,
                       std::unordered_map<string, string> *emitted_shaders,
                       std::unordered_map<string, string> *emitted_color4_shaders,
                       const int depth,
                       string *error_message,
                       const pxr::UsdShadeOutput *selected)
{
  if (depth > 64) {
    set_error(error_message, "MaterialX float graph nesting exceeds maximum depth");
    return false;
  }

  pxr::UsdShadeShader source;
  Link dot_literal;
  if (selected ? !selected_value_source_eliding_identity_dot(
                     *selected, Type::Float, graph, &dot_literal, &source, error_message) :
                 !read_value_source_eliding_identity_dot(
                     input, Type::Float, graph, &dot_literal, &source, error_message))
  {
    return false;
  }
  if (!dot_literal.source_node.empty()) {
    *result = dot_literal;
    return true;
  }
  const string shader_path = source.GetPath().GetString();
  const string source_output = selected ? selected->GetBaseName().GetString() :
                                          connected_source_output_name(input);
  const string emitted_key = shader_path + "." + source_output;
  const auto emitted = emitted_shaders->find(emitted_key);
  if (emitted != emitted_shaders->end()) {
    /* Batch 15: a multi-output shader may be emitted as a single-output
     * adapter (e.g. ND_gltf_colorimage 'outa' -> extract_color4 'out'); a
     * second consumer must link that adapter's actual output. */
    string emitted_output = source_output;
    for (const Node &candidate : graph->nodes) {
      if (candidate.name == emitted->second) {
        if (!candidate.outputs.contains(source_output) && candidate.outputs.contains("out")) {
          emitted_output = "out";
        }
        break;
      }
    }
    *result = {emitted->second, emitted_output, Type::Float};
    return true;
  }
  if (!active_shaders->insert(shader_path).second) {
    set_error(error_message, "MaterialX float graph connection is cyclic");
    return false;
  }
  const auto finish = [&](const bool success) {
    if (!success && error_message && error_message->empty()) {
      set_error(error_message,
                "MaterialX float node " + shader_path + " was rejected without a diagnostic");
    }
    active_shaders->erase(shader_path);
    return success;
  };

  pxr::TfToken source_id;
  source.GetShaderId(&source_id);
  const string nodedef = source_id.GetString();
  Node node;
  node.name = unique_node_name(*graph, source.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;

  /* Registered NodeDefs read through the registry; unregistered ids fall
   * through to the chain below unchanged. */
  if (const ReaderHandlers *handlers = reader_registry().find(nodedef); handlers && handlers->read)
  {
    /* emitted_shaders stays nullptr here on purpose: the float chain carries
     * the map but did not record at this dispatch position (phase3a handback
     * delta 3), and the hook mirrors the chain it replaced. The chain's
     * recorded else-if section instead memoizes under emitted_key at its
     * shared tail, so the float_* members carry that map and key for
     * handlers replacing branches of that section. */
    ReadContext ctx{
        graph, depth, error_message, nullptr, active_shaders, emitted_color4_shaders};
    ctx.float_emitted_shaders = emitted_shaders;
    ctx.float_emitted_key = &emitted_key;
    if (!handlers->read(source, nodedef, shader_path, Type::Float, ctx, result)) {
      return finish(false);
    }
    return finish(true);
  }


  if (nodedef == standard_surface_to_gltf_pbr_id) {
    return finish(read_standard_surface_to_gltf_output(source,
                                                       source_output,
                                                       graph,
                                                       result,
                                                       active_shaders,
                                                       emitted_shaders,
                                                       emitted_color4_shaders,
                                                       nullptr,
                                                       depth,
                                                       error_message));
  }

  if (nodedef == open_pbr_to_standard_surface_id) {
    return finish(read_open_pbr_to_standard_surface_output(source,
                                                           source_output,
                                                           graph,
                                                           result,
                                                           active_shaders,
                                                           emitted_shaders,
                                                           emitted_color4_shaders,
                                                           nullptr,
                                                           depth,
                                                           error_message));
  }

  if (nodedef == standard_surface_to_open_pbr_id) {
    return finish(read_standard_surface_to_open_pbr_output(source,
                                                           source_output,
                                                           graph,
                                                           result,
                                                           active_shaders,
                                                           emitted_shaders,
                                                           emitted_color4_shaders,
                                                           nullptr,
                                                           depth,
                                                           error_message));
  }

  if (nodedef == standard_surface_to_usd_id) {
    /* Expanded computed outputs use "out" rather than the USD named port.
     * Do not cache them in emitted_shaders: its lookup reconstructs the USD
     * output name. Existing upstream typed caches remain available. */
    return finish(read_standard_surface_to_usd_output(source,
                                                      source_output,
                                                      graph,
                                                      result,
                                                      active_shaders,
                                                      emitted_shaders,
                                                      emitted_color4_shaders,
                                                      depth,
                                                      error_message));
  }

  if (const char *input_name = translation_float_passthrough_input(nodedef, source_output)) {
    const pxr::UsdShadeOutput output = source.GetOutput(pxr::TfToken(source_output));
    const pxr::UsdShadeInput input_value = source.GetInput(pxr::TfToken(input_name));
    if (!output || output.GetTypeName() != pxr::SdfValueTypeNames->Float || !input_value ||
        input_value.GetTypeName() != pxr::SdfValueTypeNames->Float)
    {
      set_error(error_message,
                nodedef + " requires float input '" + input_name + "' and float output '" +
                    source_output + "'");
      return finish(false);
    }
    if (input_value.HasConnectedSource()) {
      Link source_link;
      if (!read_float_output(input_value,
                             graph,
                             &source_link,
                             active_shaders,
                             emitted_shaders,
                             emitted_color4_shaders,
                             depth + 1,
                             error_message))
      {
        return finish(false);
      }
      node.links[input_name] = source_link;
    }
    else if (!input_value.Get(&node.inputs[input_name]) || !std::isfinite(node.inputs[input_name]))
    {
      set_error(error_message,
                nodedef + " requires finite literal or connected float input '" + input_name +
                    "'");
      return finish(false);
    }
    node.outputs[source_output] = Type::Float;
    *result = {node.name, source_output, Type::Float};
    emitted_shaders->emplace(emitted_key, node.name);
    graph->nodes.push_back(std::move(node));
    return finish(true);
  }

  if (is_translation_nodedef(nodedef)) {
    set_error(error_message,
              nodedef + " output '" + source_output +
                  "' is not an exact supported translation passthrough");
    return finish(false);
  }

  if (nodedef == gltf_colorimage_id) {
    if (source_output != "outa") {
      set_error(error_message,
                string(gltf_colorimage_id) + " selected unsupported float output '" +
                    source_output + "'");
      return finish(false);
    }
    Link colorimage;
    if (!compose_gltf_colorimage_color4(
            source, shader_path, graph, &colorimage, depth, error_message))
    {
      return finish(false);
    }
    Node alpha;
    alpha.name = unique_node_name(
        *graph, source.GetPrim().GetName().GetString() + ".alpha", shader_path + ".alpha");
    alpha.nodedef = extract_color4_id;
    alpha.links["in"] = colorimage;
    alpha.int_inputs["index"] = 3;
    alpha.outputs["out"] = Type::Float;
    *result = {alpha.name, "out", Type::Float};
    emitted_shaders->emplace(emitted_key, alpha.name);
    graph->nodes.push_back(std::move(alpha));
    return finish(true);
  }

  if (nodedef == usd_uv_texture_id || nodedef == usd_uv_texture_23_id) {
    if (source_output != "r" && source_output != "g" && source_output != "b" &&
        source_output != "a")
    {
      set_error(error_message,
                nodedef + " selected unsupported float output '" + source_output + "'");
      return finish(false);
    }
    const pxr::UsdShadeOutput output = source.GetOutput(pxr::TfToken(source_output));
    if (!output || output.GetTypeName() != pxr::SdfValueTypeNames->Float) {
      set_error(error_message,
                nodedef + " requires selected float output '" + source_output + "'");
      return finish(false);
    }
    Link texture;
    if (!compose_usd_uv_texture_color4(
            source, nodedef, shader_path, graph, &texture, depth, error_message))
    {
      return finish(false);
    }
    Node extract;
    extract.name = unique_node_name(*graph,
                                    source.GetPrim().GetName().GetString() + "." + source_output,
                                    shader_path + "." + source_output);
    extract.nodedef = extract_color4_id;
    extract.links["in"] = texture;
    extract.int_inputs["index"] = source_output == "r" ? 0 :
                                  source_output == "g" ? 1 :
                                  source_output == "b" ? 2 :
                                                         3;
    extract.outputs["out"] = Type::Float;
    *result = {extract.name, "out", Type::Float};
    emitted_shaders->emplace(emitted_key, extract.name);
    graph->nodes.push_back(std::move(extract));
    return finish(true);
  }

  if (nodedef == gltf_iridescence_thickness_float_id || nodedef == gltf_anisotropy_image_id) {
    const string path = shader_path;
    const bool is_iridescence = nodedef == gltf_iridescence_thickness_float_id;
    const bool valid_output_name = is_iridescence ? source_output == "out" :
                                                    (source_output == "anisotropy_strength_out" ||
                                                     source_output == "anisotropy_rotation_out");
    if (!valid_output_name) {
      set_error(error_message,
                nodedef + " selected unsupported float output '" + source_output + "'");
      return finish(false);
    }
    const pxr::UsdShadeOutput output = source.GetOutput(pxr::TfToken(source_output));
    if (!output || output.GetTypeName() != pxr::SdfValueTypeNames->Float) {
      set_error(error_message,
                nodedef + " requires selected float output '" + source_output + "'");
      return finish(false);
    }
    for (const pxr::UsdShadeInput &shader_input : source.GetInputs()) {
      const string name = shader_input.GetBaseName().GetString();
      const bool allowed = gltf_texture_input_allowed(gltf_image_vector3_id, name) ||
                           (is_iridescence &&
                            (name == "thicknessMin" || name == "thicknessMax")) ||
                           (!is_iridescence &&
                            (name == "anisotropy_strength" || name == "anisotropy_rotation"));
      if (!allowed) {
        set_error(error_message, nodedef + " has unsupported input '" + name + "'");
        return finish(false);
      }
    }

    Link texcoord;
    if (!read_gltf_texture_texcoord(source, nodedef, path, graph, &texcoord, depth, error_message))
    {
      return finish(false);
    }

    string file_path;
    string filter;
    string address;
    /* Batch 11: an empty/unauthored file is MaterialX's missing-texture
     * case: the inner image returns its literal 'default' everywhere. */
    bool empty_file = false;
    {
      string ignored;
      const pxr::UsdShadeInput file_input = source.GetInput(pxr::TfToken("file"));
      empty_file = !file_input ||
                   (!file_input.HasConnectedSource() &&
                    read_filename_value_input(file_input, nodedef, "file", &file_path, &ignored) &&
                    file_path.empty());
    }
    if ((!empty_file && !read_gltf_texture_asset(source, nodedef, &file_path, error_message)) ||
        !read_periodic_gltf_texture_options(source, nodedef, &filter, error_message, &address))
    {
      return finish(false);
    }
    if (filter != "linear" && filter != "closest") {
      set_error(error_message, nodedef + " supports literal linear or closest filtertype");
      return finish(false);
    }

    const pxr::UsdShadeInput default_input = source.GetInput(pxr::TfToken("default"));
    pxr::GfVec3f default_value;
    /* Batch 11: the NodeDef's vector3 default may be authored as any USD
     * vector3 role (float3/vector3f/...), as OVRTX exports do. */
    if (!default_input || !is_usd_vector3_type(default_input.GetTypeName()) ||
        default_input.HasConnectedSource() || !default_input.Get(&default_value) ||
        !std::isfinite(default_value[0]) || !std::isfinite(default_value[1]) ||
        !std::isfinite(default_value[2]))
    {
      set_error(error_message, nodedef + " requires literal finite vector3 default input");
      return finish(false);
    }

    Node image;
    image.name = unique_node_name(
        *graph, source.GetPrim().GetName().GetString() + ".image", shader_path + ".image");
    if (empty_file) {
      image.nodedef = "ND_constant_vector3";
      image.vector3_inputs["value"] = make_float3(
          default_value[0], default_value[1], default_value[2]);
    }
    else {
      image.nodedef = image_vector3_id;
      image.asset_inputs["file"] = file_path;
      image.links["texcoord"] = texcoord;
      if (filter != "linear") {
        image.string_inputs["filtertype"] = filter;
      }
      if (address != "periodic") {
        image.string_inputs["addressmode"] = address;
      }
    }
    image.outputs["out"] = Type::Vector3;
    const Link image_link = {image.name, "out", Type::Vector3};
    graph->nodes.push_back(std::move(image));

    Node separate;
    separate.name = unique_node_name(
        *graph, source.GetPrim().GetName().GetString() + ".separate3", shader_path + ".separate3");
    separate.nodedef = separate3_vector3_id;
    separate.links["in"] = image_link;
    separate.outputs = {{"outx", Type::Float}, {"outy", Type::Float}, {"outz", Type::Float}};
    const Link x_link = {separate.name, "outx", Type::Float};
    const Link y_link = {separate.name, "outy", Type::Float};
    const Link z_link = {separate.name, "outz", Type::Float};
    graph->nodes.push_back(std::move(separate));

    const auto read_float_to =
        [&](const char *source_input, Node *target, const char *target_input) {
          const pxr::UsdShadeInput value_input = source.GetInput(pxr::TfToken(source_input));
          if (!value_input || value_input.GetTypeName() != pxr::SdfValueTypeNames->Float) {
            set_error(error_message, nodedef + " requires float input '" + source_input + "'");
            return false;
          }
          if (value_input.HasConnectedSource()) {
            Link link;
            if (!read_float_output(value_input,
                                   graph,
                                   &link,
                                   active_shaders,
                                   emitted_shaders,
                                   emitted_color4_shaders,
                                   depth + 1,
                                   error_message))
            {
              return false;
            }
            target->links[target_input] = link;
            return true;
          }
          float value = 0.0f;
          if (!value_input.Get(&value) || !std::isfinite(value)) {
            set_error(error_message,
                      nodedef + " requires finite literal float input '" + source_input + "'");
            return false;
          }
          target->inputs[target_input] = value;
          return true;
        };

    if (is_iridescence) {
      Node mix;
      mix.name = node.name;
      mix.nodedef = mix_float_id;
      if (!read_float_to("thicknessMax", &mix, "bg") || !read_float_to("thicknessMin", &mix, "fg"))
      {
        return finish(false);
      }
      mix.links["mix"] = y_link;
      mix.outputs["out"] = Type::Float;
      *result = {mix.name, "out", Type::Float};
      emitted_shaders->emplace(emitted_key, mix.name);
      graph->nodes.push_back(std::move(mix));
      return finish(true);
    }

    if (source_output == "anisotropy_strength_out") {
      Node strength;
      strength.name = node.name;
      strength.nodedef = multiply_float_id;
      if (!read_float_to("anisotropy_strength", &strength, "in1")) {
        return finish(false);
      }
      strength.links["in2"] = z_link;
      strength.outputs["out"] = Type::Float;
      *result = {strength.name, "out", Type::Float};
      emitted_shaders->emplace(emitted_key, strength.name);
      graph->nodes.push_back(std::move(strength));
      return finish(true);
    }

    const auto add_scalar_math = [&](const char *suffix,
                                     const char *math_nodedef,
                                     const Link &input_link,
                                     const float literal,
                                     const bool literal_is_second) {
      Node math;
      math.name = unique_node_name(
          *graph, source.GetPrim().GetName().GetString() + suffix, shader_path + suffix);
      math.nodedef = math_nodedef;
      if (literal_is_second) {
        math.links["in1"] = input_link;
        math.inputs["in2"] = literal;
      }
      else {
        math.inputs["in1"] = literal;
        math.links["in2"] = input_link;
      }
      math.outputs["out"] = Type::Float;
      const Link link = {math.name, "out", Type::Float};
      graph->nodes.push_back(std::move(math));
      return link;
    };
    const Link multiply_x = add_scalar_math(".multiply_x", multiply_float_id, x_link, 2.0f, true);
    const Link subtract_x = add_scalar_math(
        ".subtract_x", subtract_float_id, multiply_x, 1.0f, true);
    const Link multiply_y = add_scalar_math(".multiply_y", multiply_float_id, y_link, 2.0f, true);
    const Link subtract_y = add_scalar_math(
        ".subtract_y", subtract_float_id, multiply_y, 1.0f, true);

    Node atan2_node;
    atan2_node.name = unique_node_name(
        *graph, source.GetPrim().GetName().GetString() + ".atan2", shader_path + ".atan2");
    atan2_node.nodedef = atan2_float_id;
    atan2_node.links["iny"] = subtract_y;
    atan2_node.links["inx"] = subtract_x;
    atan2_node.outputs["out"] = Type::Float;
    const Link atan2_link = {atan2_node.name, "out", Type::Float};
    graph->nodes.push_back(std::move(atan2_node));

    Node rotation;
    rotation.name = node.name;
    rotation.nodedef = add_float_id;
    if (!read_float_to("anisotropy_rotation", &rotation, "in1")) {
      return finish(false);
    }
    rotation.links["in2"] = atan2_link;
    rotation.outputs["out"] = Type::Float;
    *result = {rotation.name, "out", Type::Float};
    emitted_shaders->emplace(emitted_key, rotation.name);
    graph->nodes.push_back(std::move(rotation));
    return finish(true);
  }

  if (nodedef == blur_float_id) {
    pxr::SdfValueTypeName value_type;
    if (!blur_id_type(nodedef, &value_type) ||
        !validate_degenerate_blur_shader(source, nodedef, value_type, error_message))
    {
      return finish(false);
    }
    const pxr::UsdShadeInput blur_input = source.GetInput(pxr::TfToken("in"));
    if (blur_input.HasConnectedSource()) {
      Link input_link;
      if (!read_float_output(blur_input,
                             graph,
                             &input_link,
                             active_shaders,
                             emitted_shaders,
                             emitted_color4_shaders,
                             depth + 1,
                             error_message))
      {
        return finish(false);
      }
      node.links["in"] = input_link;
    }
    else if (!blur_input.Get(&node.inputs["in"]) || !std::isfinite(node.inputs.at("in"))) {
      set_error(error_message, nodedef + " requires finite literal or connected float input 'in'");
      return finish(false);
    }
    node.inputs["size"] = 0.0f;
    node.string_inputs["filtertype"] = "box";
    node.outputs["out"] = Type::Float;
    *result = {node.name, "out", Type::Float};
    emitted_shaders->emplace(emitted_key, node.name);
    graph->nodes.push_back(std::move(node));
    return finish(true);
  }

  if (nodedef == heighttonormal_vector3_id) {
    set_error(error_message,
              "ND_heighttonormal_vector3 requires derivative/Sobel texture sampling not available "
              "in this MaterialX-to-Cycles lowering path");
    return finish(false);
  }



  if (nodedef == gltf_image_float_id) {
    const string path = shader_path;
    GltfImageFactor factor;
    if (!read_gltf_image_factor(
            source, nodedef, pxr::SdfValueTypeNames->Float, graph, depth, &factor, error_message))
    {
      return finish(false);
    }
    Link texcoord;
    if (!read_gltf_texture_texcoord(source, nodedef, path, graph, &texcoord, depth, error_message))
    {
      return finish(false);
    }
    if (factor.identity) {
      node.nodedef = image_float_id;
      node.outputs["out"] = Type::Float;
      if (!read_gltf_texture_common(source,
                                    nodedef,
                                    pxr::SdfValueTypeNames->Float,
                                    texcoord,
                                    &node,
                                    result,
                                    error_message))
      {
        return finish(false);
      }
    }
    else {
      /* The shader's node becomes the NG scale_image multiply; the sample is
       * its own image node. */
      Node image;
      image.name = unique_node_name(
          *graph, source.GetPrim().GetName().GetString() + ".image", path + ".image");
      image.nodedef = image_float_id;
      image.outputs["out"] = Type::Float;
      Link image_link;
      if (!read_gltf_texture_common(source,
                                    nodedef,
                                    pxr::SdfValueTypeNames->Float,
                                    texcoord,
                                    &image,
                                    &image_link,
                                    error_message))
      {
        return finish(false);
      }
      graph->nodes.push_back(std::move(image));
      make_gltf_image_factor_multiply(Type::Float, image_link, factor, &node);
    }
  }

  else if (nodedef == mix_float_id || nodedef == plus_float_id || nodedef == minus_float_id ||
           nodedef == difference_float_id || nodedef == burn_float_id ||
           nodedef == dodge_float_id || nodedef == screen_float_id || nodedef == overlay_float_id)
  {
    if (!read_float_operand(source,
                            nodedef,
                            "bg",
                            graph,
                            &node,
                            active_shaders,
                            emitted_shaders,
                            emitted_color4_shaders,
                            depth + 1,
                            error_message) ||
        !read_float_operand(source,
                            nodedef,
                            "fg",
                            graph,
                            &node,
                            active_shaders,
                            emitted_shaders,
                            emitted_color4_shaders,
                            depth + 1,
                            error_message) ||
        !read_float_operand(source,
                            nodedef,
                            "mix",
                            graph,
                            &node,
                            active_shaders,
                            emitted_shaders,
                            emitted_color4_shaders,
                            depth + 1,
                            error_message))
    {
      return finish(false);
    }
  }
  else if (is_inside_outside_float(nodedef)) {
    for (const char *input_name : {"in", "mask"}) {
      if (!read_float_operand(source,
                              nodedef,
                              input_name,
                              graph,
                              &node,
                              active_shaders,
                              emitted_shaders,
                              emitted_color4_shaders,
                              depth + 1,
                              error_message))
      {
        return finish(false);
      }
    }
  }
  else if (is_randomfloat(nodedef)) {
    /* in/min/max: literal, link or omitted; seed: literal, constant-driven
     * or omitted (it is folded into the cell coordinate). */
    if (!shader_inputs_within_signature(
            source, nodedef, {"in", "min", "max", "seed"}, {"out"}, error_message) ||
        source.GetOutput(pxr::TfToken("out")).GetTypeName() != pxr::SdfValueTypeNames->Float)
    {
      set_error(error_message, nodedef + " does not match its exact MaterialX signature");
      return finish(false);
    }
    if (nodedef == randomfloat_float_id) {
      const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken("in"));
      if (procedural_control_state(input) == ProceduralControl::Default &&
          (!input || input.GetTypeName() == pxr::SdfValueTypeNames->Float))
      {
        node.inputs["in"] = 0.0f;
      }
      else if (!read_float_operand(source,
                                   nodedef,
                                   "in",
                                   graph,
                                   &node,
                                   active_shaders,
                                   emitted_shaders,
                                   emitted_color4_shaders,
                                   depth + 1,
                                   error_message))
      {
        return finish(false);
      }
    }
    else if (procedural_control_state(source.GetInput(pxr::TfToken("in"))) ==
                 ProceduralControl::Default &&
             (!source.GetInput(pxr::TfToken("in")) ||
              source.GetInput(pxr::TfToken("in")).GetTypeName() == pxr::SdfValueTypeNames->Int))
    {
      node.inputs["in"] = 0.0f;
    }
    else {
      const pxr::UsdShadeInput input = source.GetInput(pxr::TfToken("in"));
      if (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Int) {
        set_error(error_message, nodedef + " requires integer input 'in'");
        return finish(false);
      }
      if (input.HasConnectedSource()) {
        Link input_link;
        std::unordered_set<string> active_integer_shaders;
        std::unordered_map<string, string> emitted_integer_shaders;
        if (!read_integer_output(input,
                                 graph,
                                 &input_link,
                                 &active_integer_shaders,
                                 &emitted_integer_shaders,
                                 depth + 1,
                                 error_message))
        {
          return finish(false);
        }
        node.links["in"] = input_link;
      }
      else {
        int value;
        if (!input.Get(&value)) {
          set_error(error_message, nodedef + " requires literal or connected integer input 'in'");
          return finish(false);
        }
        node.inputs["in"] = float(value);
      }
    }
    for (const auto &[name, default_value] : {std::pair{"min", 0.0f}, std::pair{"max", 1.0f}}) {
      if (!read_procedural_float_control(
              source,
              nodedef,
              name,
              default_value,
              false,
              graph,
              &node,
              depth + 1,
              error_message,
              {active_shaders, emitted_shaders, emitted_color4_shaders}))
      {
        return finish(false);
      }
    }
    if (node.inputs.contains("min") && node.inputs.contains("max") &&
        node.inputs.at("min") > node.inputs.at("max"))
    {
      set_error(error_message, nodedef + " requires min <= max");
      return finish(false);
    }
    if (!read_uniform_procedural_control(source,
                                         nodedef,
                                         "seed",
                                         pxr::SdfValueTypeNames->Int,
                                         0,
                                         &node.int_inputs["seed"],
                                         error_message))
    {
      return finish(false);
    }
  }
  else if (nodedef == facingratio_float_id) {
    const pxr::UsdShadeOutput output = source.GetOutput(pxr::TfToken("out"));
    if (!output || output.GetTypeName() != pxr::SdfValueTypeNames->Float ||
        source.GetOutputs().size() != 1)
    {
      set_error(error_message, "ND_facingratio_float requires exactly one float output 'out'");
      return finish(false);
    }
    for (const pxr::UsdShadeInput &facing_input : source.GetInputs()) {
      const string name = facing_input.GetBaseName().GetString();
      if (name != "viewdirection" && name != "normal" && name != "faceforward" && name != "invert")
      {
        set_error(error_message, nodedef + " has unsupported input '" + name + "'");
        return finish(false);
      }
    }
    for (const char *input_name : {"viewdirection", "normal"}) {
      const pxr::UsdShadeInput vector_input = source.GetInput(pxr::TfToken(input_name));
      if (vector_input && !is_usd_vector3_type(vector_input.GetTypeName())) {
        set_error(error_message, nodedef + " requires vector3 input '" + input_name + "'");
        return finish(false);
      }
      if (!vector_input || (!vector_input.HasConnectedSource() &&
                            composed_connection_count(vector_input.GetAttr()) == 0 &&
                            !vector_input.GetAttr().HasAuthoredValueOpinion()))
      {
        /* nprlib_defs.mtlx: defaultgeomprop Vworld / Nworld (batch 10). */
        const bool view = string(input_name) == "viewdirection";
        Node geometric;
        geometric.name = unique_node_name(*graph,
                                          node.name + (view ? "__Vworld" : "__Nworld"),
                                          shader_path + (view ? "/Vworld" : "/Nworld"));
        geometric.nodedef = view ? viewdirection_vector3_id : normal_vector3_id;
        geometric.string_inputs["space"] = "world";
        geometric.outputs["out"] = Type::Vector3;
        node.links[input_name] = {geometric.name, "out", Type::Vector3};
        graph->nodes.push_back(std::move(geometric));
        continue;
      }
      if (vector_input.HasConnectedSource()) {
        Link vector_link;
        std::unordered_set<string> active_vector3_shaders;
        if (!read_vector3_output(vector_input,
                                 graph,
                                 &vector_link,
                                 &active_vector3_shaders,
                                 depth + 1,
                                 error_message))
        {
          return finish(false);
        }
        node.links[input_name] = vector_link;
      }
      else {
        pxr::GfVec3f value;
        if (!vector_input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
            !std::isfinite(value[2]))
        {
          set_error(error_message,
                    nodedef + " requires literal finite vector3 input '" + input_name + "'");
          return finish(false);
        }
        node.vector3_inputs[input_name] = make_float3(value[0], value[1], value[2]);
      }
    }
    for (const char *input_name : {"faceforward", "invert"}) {
      const pxr::UsdShadeInput bool_input = source.GetInput(pxr::TfToken(input_name));
      bool value = string(input_name) == "faceforward";
      if (bool_input && bool_input.GetTypeName() == pxr::SdfValueTypeNames->Bool &&
          bool_input.HasConnectedSource())
      {
        /* Connected boolean (batch 10): exact 0/1 select in lower(). */
        std::unordered_set<string> active_boolean_shaders;
        std::unordered_map<string, string> emitted_boolean_shaders;
        Link link;
        if (!read_boolean_output(bool_input,
                                 graph,
                                 &link,
                                 &active_boolean_shaders,
                                 &emitted_boolean_shaders,
                                 depth + 1,
                                 error_message))
        {
          return finish(false);
        }
        node.links[input_name] = link;
        continue;
      }
      if (bool_input && !(bool_input.GetTypeName() == pxr::SdfValueTypeNames->Bool &&
                          !bool_input.GetAttr().HasAuthoredValueOpinion() &&
                          composed_connection_count(bool_input.GetAttr()) == 0))
      {
        if (bool_input.GetTypeName() != pxr::SdfValueTypeNames->Bool ||
            bool_input.HasConnectedSource() || !bool_input.Get(&value))
        {
          set_error(error_message,
                    nodedef + " requires literal boolean input '" + input_name + "'");
          return finish(false);
        }
      }
      node.int_inputs[input_name] = value ? 1 : 0;
    }
  }
  else {
    set_error(error_message,
              string("MaterialX float input requires a supported float node, got ") + nodedef);
    return finish(false);
  }
  node.outputs["out"] = Type::Float;

  *result = {node.name, "out", Type::Float};
  emitted_shaders->emplace(emitted_key, node.name);
  graph->nodes.push_back(std::move(node));
  return finish(true);
}

bool read_float_output(const pxr::UsdShadeInput &input,
                       Graph *graph,
                       Link *result,
                       std::unordered_set<string> *active_shaders,
                       std::unordered_map<string, string> *emitted_shaders,
                       const int depth,
                       string *error_message)
{
  std::unordered_map<string, string> emitted_color4_shaders;
  return read_float_output(input,
                           graph,
                           result,
                           active_shaders,
                           emitted_shaders,
                           &emitted_color4_shaders,
                           depth,
                           error_message);
}

bool read_scalar_graph(const pxr::UsdShadeInput &input,
                       const char *input_name,
                       Graph *graph,
                       Node *open_pbr,
                       std::unordered_map<string, string> *emitted_shaders,
                       std::unordered_map<string, string> *emitted_color4_shaders,
                       string *error_message)
{
  Link source;
  std::unordered_set<string> active_shaders;
  if (!read_float_output(input,
                         graph,
                         &source,
                         &active_shaders,
                         emitted_shaders,
                         emitted_color4_shaders,
                         0,
                         error_message))
  {
    return false;
  }
  open_pbr->links[input_name] = source;
  return true;
}

/* MaterialX 1.39.4 standard_surface 1.0.0/1.0.1 NodeDef defaults.
 * This table resolves only supported Standard Surface defaults, not other models. */
bool standard_surface_default_value(const pxr::UsdShadeShader &surface,
                                    const char *input_name,
                                    pxr::VtValue *value)
{
  pxr::TfToken id;
  surface.GetShaderId(&id);
  const bool legacy = id.GetString() == "ND_standard_surface_surfaceshader_100";
  if (!legacy && id.GetString() != standard_surface_id)
    return false;
  const string name(input_name);
  if (name == "base") {
    *value = pxr::VtValue(legacy ? 0.8f : 1.0f);
    return true;
  }
  if (name == "base_color") {
    *value = pxr::VtValue(legacy ? pxr::GfVec3f(1.0f) : pxr::GfVec3f(0.8f));
    return true;
  }
  if (name == "diffuse_roughness") {
    *value = pxr::VtValue(0.0f);
    return true;
  }
  if (name == "metalness") {
    *value = pxr::VtValue(0.0f);
    return true;
  }
  if (name == "specular") {
    *value = pxr::VtValue(1.0f);
    return true;
  }
  if (name == "specular_color") {
    *value = pxr::VtValue(pxr::GfVec3f(1.0f, 1.0f, 1.0f));
    return true;
  }
  if (name == "specular_roughness") {
    *value = pxr::VtValue(0.2f);
    return true;
  }
  if (name == "specular_IOR") {
    *value = pxr::VtValue(1.5f);
    return true;
  }
  if (name == "specular_anisotropy") {
    *value = pxr::VtValue(0.0f);
    return true;
  }
  if (name == "specular_rotation") {
    *value = pxr::VtValue(0.0f);
    return true;
  }
  if (name == "transmission") {
    *value = pxr::VtValue(0.0f);
    return true;
  }
  if (name == "transmission_color") {
    *value = pxr::VtValue(pxr::GfVec3f(1.0f, 1.0f, 1.0f));
    return true;
  }
  if (name == "transmission_depth") {
    *value = pxr::VtValue(0.0f);
    return true;
  }
  if (name == "transmission_scatter") {
    *value = pxr::VtValue(pxr::GfVec3f(0.0f, 0.0f, 0.0f));
    return true;
  }
  if (name == "transmission_scatter_anisotropy") {
    *value = pxr::VtValue(0.0f);
    return true;
  }
  if (name == "transmission_dispersion") {
    *value = pxr::VtValue(0.0f);
    return true;
  }
  if (name == "transmission_extra_roughness") {
    *value = pxr::VtValue(0.0f);
    return true;
  }
  if (name == "subsurface") {
    *value = pxr::VtValue(0.0f);
    return true;
  }
  if (name == "subsurface_color") {
    *value = pxr::VtValue(pxr::GfVec3f(1.0f, 1.0f, 1.0f));
    return true;
  }
  if (name == "subsurface_radius") {
    *value = pxr::VtValue(pxr::GfVec3f(1.0f, 1.0f, 1.0f));
    return true;
  }
  if (name == "subsurface_scale") {
    *value = pxr::VtValue(1.0f);
    return true;
  }
  if (name == "subsurface_anisotropy") {
    *value = pxr::VtValue(0.0f);
    return true;
  }
  if (name == "sheen") {
    *value = pxr::VtValue(0.0f);
    return true;
  }
  if (name == "sheen_color") {
    *value = pxr::VtValue(pxr::GfVec3f(1.0f, 1.0f, 1.0f));
    return true;
  }
  if (name == "sheen_roughness") {
    *value = pxr::VtValue(0.3f);
    return true;
  }
  if (name == "coat") {
    *value = pxr::VtValue(0.0f);
    return true;
  }
  if (name == "coat_color") {
    *value = pxr::VtValue(pxr::GfVec3f(1.0f, 1.0f, 1.0f));
    return true;
  }
  if (name == "coat_roughness") {
    *value = pxr::VtValue(0.1f);
    return true;
  }
  if (name == "coat_anisotropy") {
    *value = pxr::VtValue(0.0f);
    return true;
  }
  if (name == "coat_rotation") {
    *value = pxr::VtValue(0.0f);
    return true;
  }
  if (name == "coat_IOR") {
    *value = pxr::VtValue(1.5f);
    return true;
  }
  if (name == "coat_affect_color") {
    *value = pxr::VtValue(0.0f);
    return true;
  }
  if (name == "coat_affect_roughness") {
    *value = pxr::VtValue(0.0f);
    return true;
  }
  if (name == "thin_film_thickness") {
    *value = pxr::VtValue(0.0f);
    return true;
  }
  if (name == "thin_film_IOR") {
    *value = pxr::VtValue(1.5f);
    return true;
  }
  if (name == "emission") {
    *value = pxr::VtValue(0.0f);
    return true;
  }
  if (name == "emission_color") {
    *value = pxr::VtValue(pxr::GfVec3f(1.0f, 1.0f, 1.0f));
    return true;
  }
  if (name == "opacity") {
    *value = pxr::VtValue(pxr::GfVec3f(1.0f, 1.0f, 1.0f));
    return true;
  }
  if (name == "thin_walled") {
    *value = pxr::VtValue(false);
    return true;
  }
  return false;
}

/* A block is not omission. Resolve the composed list rather than authored-list
 * presence: explicit disconnects legitimately restore NodeDef defaults. */
bool inspect_standard_surface_default_input(const pxr::UsdShadeInput &input,
                                            const pxr::SdfValueTypeName &type,
                                            const char *name,
                                            bool *use_default,
                                            string *error_message)
{
  *use_default = !input;
  if (!input)
    return true;
  const pxr::UsdAttribute attr = input.GetAttr();
  pxr::SdfPathVector connections;
  const bool connections_resolved = attr.GetConnections(&connections);
  if (input.GetTypeName() != type || (!connections_resolved && attr.HasAuthoredConnections()) ||
      (!connections.empty() && (connections.size() != 1 || !input.HasConnectedSource())))
  {
    set_error(error_message,
              string("standard_surface ") + name +
                  " requires its declared type, static value, and at most one valid source");
    return false;
  }
  // A valid connected source takes precedence over local fallback opinions.
  // Keep default-only/boolean source restrictions in their existing callers.
  if (!connections.empty())
    return true;
  if (attr.GetNumTimeSamples() != 0) {
    set_error(error_message,
              string("standard_surface ") + name + " does not support time samples");
    return false;
  }
  if (attr.HasAuthoredValueOpinion()) {
    pxr::VtValue value;
    if (!attr.Get(&value)) {
      set_error(error_message, string("standard_surface ") + name + " has a blocked value");
      return false;
    }
  }
  *use_default = !attr.HasAuthoredValueOpinion() && connections.empty();
  return true;
}

bool read_float_terminal_input(const pxr::UsdShadeShader &surface,
                               const char *input_name,
                               Graph *graph,
                               Node *open_pbr,
                               bool *has_supported_input,
                               std::unordered_map<string, string> *emitted_shaders,
                               std::unordered_map<string, string> *emitted_color4_shaders,
                               string *error_message)
{
  const pxr::UsdShadeInput input = surface.GetInput(pxr::TfToken(input_name));
  pxr::VtValue fallback;
  if (standard_surface_default_value(surface, input_name, &fallback)) {
    bool use_default;
    if (!inspect_standard_surface_default_input(
            input, pxr::SdfValueTypeNames->Float, input_name, &use_default, error_message))
      return false;
    if (use_default) {
      open_pbr->inputs[input_name] = fallback.Get<float>();
      *has_supported_input = true;
      return true;
    }
  }
  if (!input) {
    return true;
  }
  if (input.GetTypeName() != pxr::SdfValueTypeNames->Float) {
    set_error(error_message, string("OpenPBR ") + input_name + " must have float type");
    return false;
  }
  if (input.HasConnectedSource()) {
    if (!read_scalar_graph(input,
                           input_name,
                           graph,
                           open_pbr,
                           emitted_shaders,
                           emitted_color4_shaders,
                           error_message))
    {
      return false;
    }
  }
  else {
    float value;
    if (!input.Get(&value)) {
      set_error(error_message, string("OpenPBR ") + input_name + " has no float value");
      return false;
    }
    open_pbr->inputs[input_name] = value;
  }
  *has_supported_input = true;
  return true;
}

bool read_color_terminal_input(const pxr::UsdShadeShader &surface,
                               const char *input_name,
                               Graph *graph,
                               Node *open_pbr,
                               bool *has_supported_input,
                               std::unordered_map<string, string> *emitted_float_shaders,
                               std::unordered_map<string, string> *emitted_color4_shaders,
                               string *error_message)
{
  const pxr::UsdShadeInput input = surface.GetInput(pxr::TfToken(input_name));
  pxr::VtValue fallback;
  if (standard_surface_default_value(surface, input_name, &fallback)) {
    bool use_default;
    if (!inspect_standard_surface_default_input(
            input, pxr::SdfValueTypeNames->Color3f, input_name, &use_default, error_message))
      return false;
    if (use_default) {
      const auto c = fallback.Get<pxr::GfVec3f>();
      open_pbr->color3_inputs[input_name] = make_float3(c[0], c[1], c[2]);
      *has_supported_input = true;
      return true;
    }
  }
  if (!input) {
    return true;
  }
  if (input.GetTypeName() != pxr::SdfValueTypeNames->Color3f) {
    set_error(error_message, string("OpenPBR ") + input_name + " must have color3f type");
    return false;
  }
  if (input.HasConnectedSource()) {
    if (!read_color_graph(input,
                          input_name,
                          graph,
                          open_pbr,
                          emitted_float_shaders,
                          emitted_color4_shaders,
                          error_message))
    {
      return false;
    }
  }
  else {
    pxr::GfVec3f value;
    if (!input.Get(&value)) {
      set_error(error_message, string("OpenPBR ") + input_name + " has no color3f value");
      return false;
    }
    open_pbr->color3_inputs[input_name] = make_float3(value[0], value[1], value[2]);
  }
  *has_supported_input = true;
  return true;
}

bool read_vector3_output(const pxr::UsdShadeInput &input,
                         Graph *graph,
                         Link *result,
                         std::unordered_set<string> *active_shaders,
                         const int depth,
                         string *error_message,
                         const pxr::UsdShadeOutput *selected)
{
  if (depth > 64) {
    set_error(error_message, "MaterialX vector graph nesting exceeds maximum depth");
    return false;
  }
  pxr::UsdShadeShader source;
  Link dot_literal;
  if (selected ? !selected_value_source_eliding_identity_dot(
                     *selected, Type::Vector3, graph, &dot_literal, &source, error_message) :
                 !read_value_source_eliding_identity_dot(
                     input, Type::Vector3, graph, &dot_literal, &source, error_message))
  {
    return false;
  }
  if (!dot_literal.source_node.empty()) {
    *result = dot_literal;
    return true;
  }
  const string path = source.GetPath().GetString();
  if (!active_shaders->insert(path).second) {
    set_error(error_message, "MaterialX vector graph connection is cyclic");
    return false;
  }
  const auto finish = [&](const bool success) {
    if (!success && error_message && error_message->empty()) {
      set_error(error_message,
                "MaterialX vector node " + path + " was rejected without a diagnostic");
    }
    active_shaders->erase(path);
    return success;
  };
  pxr::TfToken id;
  source.GetShaderId(&id);
  const string nodedef = id.GetString();
  if (nodedef == standard_surface_to_usd_id) {
    const string source_output = selected ? selected->GetBaseName().GetString() :
                                            connected_source_output_name(input);
    if (source_output != "normal_out") {
      set_error(error_message, nodedef + " requires vector3 output 'normal_out'");
      return finish(false);
    }
    return finish(read_standard_surface_to_usd_output(source,
                                                      source_output,
                                                      graph,
                                                      result,
                                                      active_shaders,
                                                      nullptr,
                                                      nullptr,
                                                      depth,
                                                      error_message));
  }
  Node node;
  node.name = unique_node_name(*graph, source.GetPrim().GetName().GetString(), path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::Vector3;
  /* Registered NodeDefs read through the registry; unregistered ids fall
   * through to the chain below unchanged. */
  if (const ReaderHandlers *handlers = reader_registry().find(nodedef); handlers && handlers->read)
  {
    const ReadContext ctx{graph, depth, error_message, nullptr, active_shaders, nullptr};
    if (!handlers->read(source, nodedef, path, Type::Vector3, ctx, result)) {
      return finish(false);
    }
    return finish(true);
  }

  if (nodedef == blur_vector3_id) {
    pxr::SdfValueTypeName value_type;
    if (!blur_id_type(nodedef, &value_type) ||
        !validate_degenerate_blur_shader(source, nodedef, value_type, error_message))
    {
      return finish(false);
    }
    const pxr::UsdShadeInput blur_input = source.GetInput(pxr::TfToken("in"));
    if (blur_input.HasConnectedSource()) {
      Link input_link;
      if (!read_vector3_output(
              blur_input, graph, &input_link, active_shaders, depth + 1, error_message))
      {
        return finish(false);
      }
      node.links["in"] = input_link;
    }
    else {
      pxr::GfVec3f value;
      if (!blur_input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
          !std::isfinite(value[2]))
      {
        set_error(error_message,
                  nodedef + " requires finite literal or connected vector3 input 'in'");
        return finish(false);
      }
      node.vector3_inputs["in"] = make_float3(value[0], value[1], value[2]);
    }
    node.inputs["size"] = 0.0f;
    node.string_inputs["filtertype"] = "box";
  }
  else if (nodedef == heighttonormal_vector3_id) {
    std::unordered_set<string> input_names;
    for (const pxr::UsdShadeInput &input : source.GetInputs()) {
      input_names.insert(input.GetBaseName().GetString());
    }
    const std::unordered_set<string> allowed_inputs = {"in", "scale", "texcoord"};
    std::unordered_set<string> output_names;
    for (const pxr::UsdShadeOutput &output : source.GetOutputs()) {
      output_names.insert(output.GetBaseName().GetString());
    }
    const pxr::UsdShadeInput height = source.GetInput(pxr::TfToken("in"));
    const pxr::UsdShadeInput scale = source.GetInput(pxr::TfToken("scale"));
    const pxr::UsdShadeInput texcoord = source.GetInput(pxr::TfToken("texcoord"));
    const auto has_only_defaultable_inputs = [&]() {
      return std::all_of(input_names.begin(), input_names.end(), [&](const string &name) {
        return allowed_inputs.contains(name);
      });
    };
    if (!has_only_defaultable_inputs() || output_names != std::unordered_set<string>{"out"} ||
        (height && height.GetTypeName() != pxr::SdfValueTypeNames->Float) ||
        (scale && scale.GetTypeName() != pxr::SdfValueTypeNames->Float) ||
        (texcoord && texcoord.GetTypeName() != pxr::SdfValueTypeNames->Float2) ||
        !is_usd_vector3_type(source.GetOutput(pxr::TfToken("out")).GetTypeName()))
    {
      set_error(error_message, nodedef + " does not match its supported MaterialX signature");
      return finish(false);
    }
    if (height && height.GetAttr().GetNumTimeSamples() != 0) {
      set_error(error_message, nodedef + " input 'in' does not support time samples");
      return finish(false);
    }
    if (!height) {
      /* stdlib_defs.mtlx declares the omitted height default as 0.0. */
      node.inputs["in"] = 0.0f;
    }
    else if (height.HasConnectedSource()) {
      Link height_link;
      std::unordered_set<string> active_float_shaders;
      std::unordered_map<string, string> emitted_float_shaders;
      std::unordered_map<string, string> emitted_color4_shaders;
      if (!read_float_output(height,
                             graph,
                             &height_link,
                             &active_float_shaders,
                             &emitted_float_shaders,
                             &emitted_color4_shaders,
                             depth + 1,
                             error_message))
      {
        return finish(false);
      }
      if (height_link.type != Type::Float) {
        set_error(error_message, nodedef + " input 'in' must connect to a float output");
        return finish(false);
      }
      const auto height_source = std::find_if(
          graph->nodes.begin(), graph->nodes.end(), [&](const Node &candidate) {
            return candidate.name == height_link.source_node;
          });
      if (height_source != graph->nodes.end() && height_source->nodedef == constant_float_id &&
          (!height_source->links.empty() || height_source->inputs.size() != 1 ||
           !height_source->inputs.contains("value") ||
           !std::isfinite(height_source->inputs.at("value"))))
      {
        /* Batch 13: only a finite literal-valued constant height (zero
         * derivatives -> exact flat normal) is admitted. */
        set_error(error_message,
                  nodedef + " requires a finite literal-valued ND_constant_float height source");
        return finish(false);
      }
      node.links["in"] = height_link;
    }
    else {
      if (height.GetAttr().HasAuthoredConnections()) {
        set_error(error_message, nodedef + " input 'in' has an unsupported connection");
        return finish(false);
      }
      if (!height.GetAttr().HasAuthoredValueOpinion()) {
        /* stdlib_defs.mtlx declares the omitted height default as 0.0. */
        node.inputs["in"] = 0.0f;
      }
      else if (!height.Get(&node.inputs["in"]) || !std::isfinite(node.inputs.at("in"))) {
        set_error(error_message,
                  nodedef + " requires finite literal or connected float input 'in'");
        return finish(false);
      }
    }
    if (scale && scale.GetAttr().GetNumTimeSamples() != 0) {
      set_error(error_message, nodedef + " scale does not support time samples");
      return finish(false);
    }
    if (scale && scale.HasConnectedSource()) {
      /* Connected scale (batch 10): mx_heighttonormal multiplies the height
       * derivatives by scale and never differentiates it, and the native
       * kernel loads Scale as a plain float socket. */
      std::unordered_set<string> active_scale_shaders;
      std::unordered_map<string, string> emitted_scale_shaders;
      std::unordered_map<string, string> emitted_scale_color4_shaders;
      Link scale_link;
      if (!read_float_output(scale,
                             graph,
                             &scale_link,
                             &active_scale_shaders,
                             &emitted_scale_shaders,
                             &emitted_scale_color4_shaders,
                             depth + 1,
                             error_message))
      {
        return finish(false);
      }
      if (scale_link.type != Type::Float) {
        set_error(error_message, nodedef + " input 'scale' must connect to a float output");
        return finish(false);
      }
      node.links["scale"] = scale_link;
    }
    else if (scale && scale.GetAttr().HasAuthoredConnections()) {
      set_error(error_message, nodedef + " requires literal finite scale without connections");
      return finish(false);
    }
    else if (!scale || !scale.GetAttr().HasAuthoredValueOpinion()) {
      /* stdlib_defs.mtlx declares the omitted scale default as 1.0. */
      node.inputs["scale"] = 1.0f;
    }
    else if (!scale.Get(&node.inputs["scale"]) || !std::isfinite(node.inputs.at("scale"))) {
      set_error(error_message, nodedef + " requires literal finite scale without connections");
      return finish(false);
    }

    if (texcoord && texcoord.GetAttr().GetNumTimeSamples() != 0) {
      set_error(error_message, nodedef + " texcoord does not support time samples");
      return finish(false);
    }
    Link texcoord_link;
    if (texcoord && texcoord.GetAttr().HasAuthoredConnections()) {
      if (!texcoord.HasConnectedSource()) {
        set_error(error_message, nodedef + " texcoord has an unsupported or dangling connection");
        return finish(false);
      }
      std::unordered_set<string> active_vector2_shaders;
      if (!read_vector2_output(
              texcoord, graph, &texcoord_link, &active_vector2_shaders, depth + 1, error_message))
      {
        return finish(false);
      }
    }
    else {
      Node coordinate;
      coordinate.name = unique_node_name(
          *graph, source.GetPrim().GetName().GetString() + ".texcoord", path + ".texcoord");
      coordinate.outputs["out"] = Type::Vector2;
      if (!texcoord || !texcoord.GetAttr().HasAuthoredValueOpinion()) {
        /* MaterialX's defaultgeomprop UV0 resolves to the renderer's default `st` UV set. */
        coordinate.nodedef = geompropvalue_vector2_id;
        coordinate.string_inputs["geomprop"] = texcoord_attribute_name(0);
      }
      else {
        pxr::GfVec2f value;
        if (!texcoord.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1])) {
          set_error(error_message, nodedef + " texcoord must be a finite literal vector2");
          return finish(false);
        }
        coordinate.nodedef = constant_vector2_id;
        coordinate.vector2_inputs["value"] = make_float2(value[0], value[1]);
      }
      texcoord_link = {coordinate.name, "out", Type::Vector2};
      graph->nodes.push_back(std::move(coordinate));
    }
    node.links["texcoord"] = texcoord_link;
  }
  else if (nodedef == gltf_image_vector3_id || nodedef == gltf_normalmap_vector3_id) {
    Link texcoord;
    if (!read_gltf_texture_texcoord(source, nodedef, path, graph, &texcoord, depth, error_message))
    {
      return finish(false);
    }
    if (nodedef == gltf_image_vector3_id) {
      node.nodedef = image_vector3_id;
      node.outputs["out"] = Type::Vector3;
      if (!read_gltf_texture_common(source,
                                    nodedef,
                                    pxr::SdfValueTypeNames->Float3,
                                    texcoord,
                                    &node,
                                    result,
                                    error_message))
      {
        return finish(false);
      }
    }
    else {
      if (selected ? selected->GetBaseName() != pxr::TfToken("out") :
                     (input.GetConnectedSources().size() != 1 ||
                      input.GetConnectedSources()[0].sourceName != pxr::TfToken("out")))
      {
        set_error(error_message, string(gltf_normalmap_vector3_id) + " requires output 'out'");
        return finish(false);
      }
      Node image;
      image.name = unique_node_name(
          *graph, source.GetPrim().GetName().GetString() + ".image", path + ".image");
      float2 normalmap_scale;
      if (!read_gltf_normalmap_image(source, texcoord, &image, &normalmap_scale, error_message)) {
        return finish(false);
      }
      const string image_name = image.name;
      node.nodedef = normalmap_vector2_id;
      node.links["in"] = {image_name, "out", Type::Vector3};
      /* Batch 16: NG_gltf_normalmap_vector3_1_0's 'scale' is the place2d
       * texture scale (scale = 1 / scale, already applied by
       * read_gltf_texture_texcoord); its <normalmap> has the NodeDef's unit
       * scale. Passing it on as the normal-map scale applied it twice
       * (b15x packet i L2, scale (2, 2)). */
      (void)normalmap_scale;
      graph->nodes.push_back(std::move(image));
    }
  }
  else if (nodedef == chiang_hair_absorption_from_color_id) {
    node.outputs.clear();
    node.outputs["absorption"] = Type::Vector3;
    const pxr::UsdShadeOutput output = source.GetOutput(pxr::TfToken("absorption"));
    /* Batch 15: float3 or vector3f, as for ND_deon_hair_absorption_from_melanin. */
    if (!output || !is_usd_vector3_type(output.GetTypeName())) {
      set_error(error_message,
                "ND_chiang_hair_absorption_from_color requires vector3 output 'absorption'");
      return finish(false);
    }
    const pxr::UsdShadeInput color = source.GetInput(pxr::TfToken("color"));
    if (!color || color.GetTypeName() != pxr::SdfValueTypeNames->Color3f) {
      set_error(error_message,
                "ND_chiang_hair_absorption_from_color requires color3 input 'color'");
      return finish(false);
    }
    if (color.HasConnectedSource()) {
      Link link;
      std::unordered_set<string> active_color_shaders;
      if (!read_color_output(color, graph, &link, &active_color_shaders, depth + 1, error_message))
      {
        return finish(false);
      }
      node.links["color"] = link;
    }
    else {
      pxr::GfVec3f value;
      if (!color.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
          !std::isfinite(value[2]))
      {
        set_error(
            error_message,
            "ND_chiang_hair_absorption_from_color requires literal finite color3 input 'color'");
        return finish(false);
      }
      node.color3_inputs["color"] = make_float3(value[0], value[1], value[2]);
    }
    const pxr::UsdShadeInput roughness = source.GetInput(pxr::TfToken("azimuthal_roughness"));
    if (!roughness || roughness.GetTypeName() != pxr::SdfValueTypeNames->Float) {
      set_error(error_message,
                "ND_chiang_hair_absorption_from_color requires float input 'azimuthal_roughness'");
      return finish(false);
    }
    if (roughness.HasConnectedSource()) {
      Link link;
      std::unordered_set<string> active_float_shaders;
      std::unordered_map<string, string> emitted_float_shaders;
      if (!read_float_output(roughness,
                             graph,
                             &link,
                             &active_float_shaders,
                             &emitted_float_shaders,
                             depth + 1,
                             error_message))
      {
        return finish(false);
      }
      node.links["azimuthal_roughness"] = link;
    }
    else if (!roughness.Get(&node.inputs["azimuthal_roughness"]) ||
             !std::isfinite(node.inputs["azimuthal_roughness"]))
    {
      set_error(error_message,
                "ND_chiang_hair_absorption_from_color requires literal finite float input "
                "'azimuthal_roughness'");
      return finish(false);
    }
  }
  else if (nodedef == deon_hair_absorption_from_melanin_id) {
    node.outputs.clear();
    node.outputs["absorption"] = Type::Vector3;
    const pxr::UsdShadeOutput output = source.GetOutput(pxr::TfToken("absorption"));
    if (!output || (output.GetTypeName() != pxr::SdfValueTypeNames->Float3 &&
                    output.GetTypeName() != pxr::SdfValueTypeNames->Vector3f))
    {
      set_error(error_message,
                "ND_deon_hair_absorption_from_melanin requires vector3 output 'absorption'");
      return finish(false);
    }
    for (const char *input_name : {"melanin_concentration", "melanin_redness"}) {
      const pxr::UsdShadeInput float_input = source.GetInput(pxr::TfToken(input_name));
      if (!float_input || float_input.GetTypeName() != pxr::SdfValueTypeNames->Float) {
        set_error(error_message,
                  "ND_deon_hair_absorption_from_melanin requires float input '" +
                      string(input_name) + "'");
        return finish(false);
      }
      if (float_input.HasConnectedSource()) {
        Link link;
        std::unordered_set<string> active_float_shaders;
        std::unordered_map<string, string> emitted_float_shaders;
        if (!read_float_output(float_input,
                               graph,
                               &link,
                               &active_float_shaders,
                               &emitted_float_shaders,
                               depth + 1,
                               error_message))
        {
          return finish(false);
        }
        node.links[input_name] = link;
      }
      else if (!float_input.Get(&node.inputs[input_name]) ||
               !std::isfinite(node.inputs[input_name]))
      {
        set_error(error_message,
                  "ND_deon_hair_absorption_from_melanin requires literal finite float input '" +
                      string(input_name) + "'");
        return finish(false);
      }
    }
    for (const char *input_name : {"eumelanin_color", "pheomelanin_color"}) {
      const pxr::UsdShadeInput color_input = source.GetInput(pxr::TfToken(input_name));
      if (!color_input || color_input.GetTypeName() != pxr::SdfValueTypeNames->Color3f) {
        set_error(error_message,
                  "ND_deon_hair_absorption_from_melanin requires color3 input '" +
                      string(input_name) + "'");
        return finish(false);
      }
      if (color_input.HasConnectedSource()) {
        Link link;
        std::unordered_set<string> active_color_shaders;
        if (!read_color_output(
                color_input, graph, &link, &active_color_shaders, depth + 1, error_message))
        {
          return finish(false);
        }
        node.links[input_name] = link;
      }
      else {
        pxr::GfVec3f value;
        if (!color_input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
            !std::isfinite(value[2]))
        {
          set_error(error_message,
                    "ND_deon_hair_absorption_from_melanin requires literal finite color3 input '" +
                        string(input_name) + "'");
          return finish(false);
        }
        node.color3_inputs[input_name] = make_float3(value[0], value[1], value[2]);
      }
    }
  }
  else if (nodedef == mix_vector3_id || nodedef == mix_vector3_vector3_id) {
    const bool vector_factor = nodedef == mix_vector3_vector3_id;
    for (const char *input_name : {"bg", "fg"}) {
      if (!read_vector3_operand(
              source, nodedef, input_name, graph, &node, active_shaders, depth + 1, error_message))
      {
        return finish(false);
      }
    }
    if (vector_factor) {
      if (!read_vector3_operand(
              source, nodedef, "mix", graph, &node, active_shaders, depth + 1, error_message))
      {
        return finish(false);
      }
    }
    else {
      const pxr::UsdShadeInput factor = source.GetInput(pxr::TfToken("mix"));
      if (!factor || factor.GetTypeName() != pxr::SdfValueTypeNames->Float) {
        set_error(error_message, nodedef + " requires float input 'mix'");
        return finish(false);
      }
      if (composed_connection_count(factor.GetAttr()) != 0) {
        std::unordered_set<string> active_float_shaders;
        std::unordered_map<string, string> emitted_float_shaders;
        Link source_link;
        if (!read_float_output(factor,
                               graph,
                               &source_link,
                               &active_float_shaders,
                               &emitted_float_shaders,
                               depth + 1,
                               error_message))
        {
          return finish(false);
        }
        node.links["mix"] = source_link;
      }
      else if (!factor.Get(&node.inputs["mix"]) || !std::isfinite(node.inputs["mix"])) {
        set_error(error_message,
                  nodedef + " requires literal finite or connected float input 'mix'");
        return finish(false);
      }
    }
  }
  /* ND_bump_vector3 is a geometric-nodegroup id, but its reader is
   * read_default_basis_bump_output(), a shared service of the
   * surface-terminal readers that needs this chain's input/manifest
   * selection locals, which the registry hook cannot pass. The id stays
   * unregistered and this branch keeps dispatching it unchanged. */
  else if (nodedef == bump_vector3_id) {
    /* stdlib_ng.mtlx NG_bump_vector3 is normalmap(heighttonormal(height),
     * scale) with the default Nworld/Tworld/Bworld basis -- not Cycles'
     * BumpNode. read_default_basis_bump_output() lowers exactly that graph
     * (already used for standard_surface normal terminals); reuse it so a
     * bump output is also admitted anywhere a vector3 is consumed. Authored
     * basis inputs and a literal scale-less/unsupported form stay refusals. */
    if (selected && source.GetPrim() != selected->GetPrim()) {
      /* A dot-fronted bump chain is refused on the connected-input path:
       * read_default_basis_bump_output() re-resolves the raw input there and
       * the dot's NodeDef mismatches ND_bump_vector3. Keep the manifest path
       * identically fail-closed instead of accepting the post-elision shader:
       * the manifest must select the bump output itself. */
      set_error(error_message,
                "Manifest selection of " + nodedef +
                    " through an identity dot is not supported; select the node output directly");
      return finish(false);
    }
    std::unordered_map<string, string> emitted_bump_shaders;
    Link bump_result;
    if (!read_default_basis_bump_output(input,
                                        graph,
                                        &bump_result,
                                        &emitted_bump_shaders,
                                        error_message,
                                        selected ? &source : nullptr))
    {
      return finish(false);
    }
    *result = bump_result;
    return finish(true);
  }
  /* The normalmap reader branch STAYS with the bump branch above: it calls
   * read_normalmap_output with the vector3 chain's `input`/`selected`
   * prologue locals, which the registry hook cannot pass. Its lowering also
   * stays (create/connect share lower_nodes()-local NormalMapScaleNodes
   * state); both are deferred to the lower_core carve-out (step 15). */
  else if (nodedef == normalmap_float_id || nodedef == normalmap_vector2_id) {
    /* ND_normalmap_float was previously only reachable as the direct source of
     * an OpenPBR normal/coat_normal terminal input (read_normal_terminal_input);
     * wire it into the general vector3 dispatch so it is also recognized when
     * used as a connected source anywhere else a vector3 is required. */
    if (selected && source.GetPrim() != selected->GetPrim()) {
      /* Same fail-closed rule as the bump branch above: a dot-fronted
       * normalmap chain is refused on the connected-input path (the
       * re-resolved dot fails the normalmap NodeDef check), so the manifest
       * path refuses it too instead of accepting the post-elision shader. */
      set_error(error_message,
                "Manifest selection of " + nodedef +
                    " through an identity dot is not supported; select the node output directly");
      return finish(false);
    }
    std::unordered_map<string, string> emitted_normalmap_shaders;
    Link normalmap_result;
    if (!read_normalmap_output(input,
                               graph,
                               &normalmap_result,
                               &emitted_normalmap_shaders,
                               error_message,
                               selected ? &source : nullptr))
    {
      return finish(false);
    }
    *result = normalmap_result;
    return finish(true);
  }
  else {
    set_error(error_message,
              string("MaterialX vector input requires a supported vector3 node, got ") + nodedef);
    return finish(false);
  }
  *result = {node.name,
             (node.nodedef == chiang_hair_absorption_from_color_id ||
              node.nodedef == deon_hair_absorption_from_melanin_id) ?
                 "absorption" :
                 "out",
             Type::Vector3};
  graph->nodes.push_back(std::move(node));
  return finish(true);
}

bool read_normalmap_output(const pxr::UsdShadeInput &input,
                           Graph *graph,
                           Link *result,
                           std::unordered_map<string, string> *emitted_shaders,
                           string *error_message,
                           const pxr::UsdShadeShader *selected_shader)
{
  pxr::UsdShadeShader normalmap;
  if (selected_shader) {
    normalmap = *selected_shader;
  }
  else if (!connected_shader(input, nullptr, &normalmap, error_message)) {
    return false;
  }
  pxr::TfToken normalmap_id;
  if (!normalmap.GetShaderId(&normalmap_id) ||
      (normalmap_id != pxr::TfToken(normalmap_float_id) &&
       normalmap_id != pxr::TfToken(normalmap_vector2_id)))
  {
    set_error(error_message,
              "normal terminal requires ND_normalmap_float or ND_normalmap_vector2");
    return false;
  }
  const string normalmap_path = normalmap.GetPath().GetString();
  if (const auto emitted = emitted_shaders->find(normalmap_path);
      emitted != emitted_shaders->end())
  {
    *result = {emitted->second, "out", Type::Vector3};
    return true;
  }

  for (const pxr::UsdShadeInput &normalmap_input : normalmap.GetInputs()) {
    const string name = normalmap_input.GetBaseName().GetString();
    if (name != "in" && name != "scale") {
      /* Declared geometry defaults are not explicit basis overrides. Resolve
       * connections so a legal stronger-layer disconnect preserves defaults. */
      pxr::SdfPathVector connections;
      normalmap_input.GetAttr().GetConnections(&connections);
      if ((name == "normal" || name == "tangent" || name == "bitangent") &&
          is_usd_vector3_type(normalmap_input.GetTypeName()) &&
          !normalmap_input.GetAttr().HasAuthoredValueOpinion() && connections.empty())
      {
        continue;
      }
      set_error(error_message,
                normalmap_id.GetString() + " has unsupported explicit basis/input '" + name + "'");
      return false;
    }
  }

  Node node;
  node.name = unique_node_name(
      *graph, normalmap.GetPrim().GetName().GetString(), normalmap.GetPath().GetString());
  node.nodedef = normalmap_id.GetString();
  node.outputs["out"] = Type::Vector3;

  const pxr::UsdShadeInput scale = normalmap.GetInput(pxr::TfToken("scale"));
  if (scale) {
    if (normalmap_id == pxr::TfToken(normalmap_float_id)) {
      if (scale.GetAttr().GetNumTimeSamples() != 0) {
        set_error(error_message, "ND_normalmap_float scale does not support time samples");
        return false;
      }
      /* Batch 18 (b16x packet m K1), mirroring the batch-16 vector2 path: a
       * scale connected to a static literal ND_constant_float is that
       * literal. Dangling, multi-source, linked or time-sampled constants and
       * non-finite values stay refused. */
      float scale_value;
      pxr::UsdAttribute scale_attribute = scale.GetAttr();
      if (scale.GetTypeName() == pxr::SdfValueTypeNames->Float &&
          composed_connection_count(scale.GetAttr()) == 1 && scale.HasConnectedSource())
      {
        pxr::UsdShadeShader constant;
        string constant_error;
        const pxr::UsdShadeInput constant_value =
            connected_shader(scale, "ND_constant_float", &constant, &constant_error) ?
                constant.GetInput(pxr::TfToken("value")) :
                pxr::UsdShadeInput();
        if (!constant_value || constant.GetInputs().size() != 1 ||
            constant_value.GetTypeName() != pxr::SdfValueTypeNames->Float ||
            constant_value.HasConnectedSource())
        {
          set_error(error_message,
                    "ND_normalmap_float scale must be omitted, a finite literal value or a "
                    "static literal ND_constant_float");
          return false;
        }
        scale_attribute = constant_value.GetAttr();
      }
      else if (composed_connection_count(scale.GetAttr()) != 0) {
        scale_attribute = pxr::UsdAttribute();
      }
      if (scale.GetTypeName() != pxr::SdfValueTypeNames->Float || !scale_attribute ||
          scale_attribute.GetNumTimeSamples() != 0 || !scale_attribute.Get(&scale_value) ||
          !std::isfinite(scale_value))
      {
        set_error(error_message,
                  "ND_normalmap_float scale must be omitted, a finite literal value or a "
                  "static literal ND_constant_float");
        return false;
      }
      node.inputs["scale"] = scale_value;
    }
    else {
      /* Batch 16: mx_normalmap_vector2 scales decoded X by scale.x and Y by
       * scale.y, so unequal components are exact (graph.cpp pre-scales the
       * encoded sample). A scale connected to a static literal
       * ND_constant_vector2 (b15x packet n K1) is that literal. */
      pxr::GfVec2f scale_value;
      pxr::UsdAttribute scale_attribute = scale.GetAttr();
      if (scale.GetTypeName() == pxr::SdfValueTypeNames->Float2 &&
          composed_connection_count(scale.GetAttr()) == 1 && scale.HasConnectedSource())
      {
        pxr::UsdShadeShader constant;
        string constant_error;
        const pxr::UsdShadeInput constant_value =
            connected_shader(scale, "ND_constant_vector2", &constant, &constant_error) ?
                constant.GetInput(pxr::TfToken("value")) :
                pxr::UsdShadeInput();
        if (!constant_value || constant.GetInputs().size() != 1 ||
            constant_value.GetTypeName() != pxr::SdfValueTypeNames->Float2 ||
            constant_value.HasConnectedSource())
        {
          set_error(error_message,
                    "ND_normalmap_vector2 scale must be a finite literal or a static literal "
                    "ND_constant_vector2");
          return false;
        }
        scale_attribute = constant_value.GetAttr();
      }
      else if (composed_connection_count(scale.GetAttr()) != 0) {
        scale_attribute = pxr::UsdAttribute();
      }
      if (scale.GetTypeName() != pxr::SdfValueTypeNames->Float2 || !scale_attribute ||
          scale_attribute.GetNumTimeSamples() != 0 || !scale_attribute.Get(&scale_value) ||
          !std::isfinite(scale_value[0]) || !std::isfinite(scale_value[1]))
      {
        set_error(error_message,
                  "ND_normalmap_vector2 scale must be a finite literal or a static literal "
                  "ND_constant_vector2");
        return false;
      }
      node.vector2_inputs["scale"] = make_float2(scale_value[0], scale_value[1]);
    }
  }

  const pxr::UsdShadeInput normal_input = normalmap.GetInput(pxr::TfToken("in"));
  if (!normal_input || !is_usd_vector3_type(normal_input.GetTypeName())) {
    set_error(error_message, "ND_normalmap_float requires float3 input 'in'");
    return false;
  }
  if (composed_connection_count(normal_input.GetAttr()) != 0) {
    pxr::UsdShadeShader image;
    string image_error;
    if (!connected_shader(normal_input, image_vector3_id, &image, &image_error)) {
      /* The direct-image fast path is only one possible source. Its expected-ID
       * diagnostic must not mask a later, more specific vector3 rejection. */
      if (error_message) {
        error_message->clear();
      }
      std::unordered_set<string> active_vector_shaders;
      Link vector_source;
      if (!read_vector3_output(
              normal_input, graph, &vector_source, &active_vector_shaders, 0, error_message))
      {
        return false;
      }
      node.links["in"] = vector_source;
      *result = {node.name, "out", Type::Vector3};
      graph->nodes.push_back(std::move(node));
      return true;
    }
    string file_path;
    if (!read_filename_value_input(image.GetInput(pxr::TfToken("file")),
                                   "ND_image_vector3",
                                   "file",
                                   &file_path,
                                   error_message))
    {
      return false;
    }
    if (file_path.empty() || path_is_relative(file_path) || !path_is_file(file_path) ||
        path_file_size(file_path) == 0)
    {
      set_error(error_message, "ND_image_vector3 file asset is unavailable or invalid");
      return false;
    }
    Link texcoord;
    std::unordered_set<string> active_vector2_shaders;
    if (!read_vector2_output(image.GetInput(pxr::TfToken("texcoord")),
                             graph,
                             &texcoord,
                             &active_vector2_shaders,
                             0,
                             error_message))
    {
      return false;
    }

    Node image_node;
    image_node.name = unique_node_name(
        *graph, image.GetPrim().GetName().GetString(), image.GetPath().GetString());
    image_node.nodedef = image_vector3_id;
    image_node.asset_inputs["file"] = file_path;
    image_node.links["texcoord"] = texcoord;
    image_node.outputs["out"] = Type::Vector3;
    node.links["in"] = {image_node.name, "out", Type::Vector3};
    graph->nodes.push_back(std::move(image_node));
  }
  else {
    pxr::GfVec3f value;
    if (!normal_input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
        !std::isfinite(value[2]))
    {
      set_error(error_message,
                "normalmap 'in' must be a finite literal or a supported connection");
      return false;
    }
    node.vector3_inputs["in"] = make_float3(value[0], value[1], value[2]);
  }

  *result = {node.name, "out", Type::Vector3};
  emitted_shaders->emplace(normalmap_path, node.name);
  graph->nodes.push_back(std::move(node));
  return true;
}

bool read_default_basis_bump_output(const pxr::UsdShadeInput &input,
                                    Graph *graph,
                                    Link *result,
                                    std::unordered_map<string, string> *emitted_shaders,
                                    string *error_message,
                                    const pxr::UsdShadeShader *selected_shader)
{
  pxr::UsdShadeShader bump;
  if (selected_shader) {
    bump = *selected_shader;
  }
  else if (!connected_shader(input, bump_vector3_id, &bump, error_message)) {
    return false;
  }
  const string path = bump.GetPath().GetString();
  if (const auto emitted = emitted_shaders->find(path); emitted != emitted_shaders->end()) {
    *result = {emitted->second, "out", Type::Vector3};
    return true;
  }
  const pxr::UsdShadeOutput output = bump.GetOutput(pxr::TfToken("out"));
  if (!output || !is_usd_vector3_type(output.GetTypeName())) {
    set_error(error_message, "ND_bump_vector3 requires vector3 output 'out'");
    return false;
  }
  for (const pxr::UsdShadeInput &bump_input : bump.GetInputs()) {
    const string name = bump_input.GetBaseName().GetString();
    if (name == "height" || name == "scale") {
      continue;
    }
    pxr::SdfPathVector connections;
    bump_input.GetAttr().GetConnections(&connections);
    if ((name == "normal" || name == "tangent" || name == "bitangent") &&
        is_usd_vector3_type(bump_input.GetTypeName()) &&
        !bump_input.GetAttr().HasAuthoredValueOpinion() && connections.empty())
    {
      continue;
    }
    set_error(error_message,
              "ND_bump_vector3 has unsupported explicit basis/input '" + name + "'");
    return false;
  }
  const pxr::UsdShadeInput height = bump.GetInput(pxr::TfToken("height"));
  /* stdlib_defs.mtlx declares height default 0. An omitted or literal height
   * is a constant field, which heighttonormal turns into the flat normal. */
  float height_value = 0.0f;
  const bool height_linked = height && height.HasConnectedSource();
  if (height && (height.GetTypeName() != pxr::SdfValueTypeNames->Float ||
                 height.GetAttr().GetNumTimeSamples() != 0 ||
                 (!height_linked && composed_connection_count(height.GetAttr()) != 0) ||
                 (!height_linked && height.GetAttr().HasAuthoredValueOpinion() &&
                  (!height.Get(&height_value) || !std::isfinite(height_value)))))
  {
    set_error(
        error_message,
        "ND_bump_vector3 requires a static float height (connected, finite literal or omitted)");
    return false;
  }
  /* Batch 43 (b49x n K1): NG_bump_vector3 forwards 'scale' to
   * normalmap.scale, which may be connected like any float input. A connected
   * scale becomes a runtime link on the expanded normalmap; a literal or
   * omitted one stays a finite literal (stdlib default 1). */
  float scale_value = 1.0f;
  const pxr::UsdShadeInput scale = bump.GetInput(pxr::TfToken("scale"));
  const bool scale_linked = scale && scale.HasConnectedSource();
  if (scale) {
    if (scale.GetTypeName() != pxr::SdfValueTypeNames->Float ||
        scale.GetAttr().GetNumTimeSamples() != 0 ||
        (!scale_linked && composed_connection_count(scale.GetAttr()) != 0) ||
        (!scale_linked && scale.GetAttr().HasAuthoredValueOpinion() && !scale.Get(&scale_value)) ||
        !std::isfinite(scale_value))
    {
      set_error(error_message,
                "ND_bump_vector3 requires a static float scale (connected, finite literal or "
                "omitted)");
      return false;
    }
  }

  std::unordered_set<string> active_float_shaders;
  std::unordered_map<string, string> emitted_float_shaders;
  std::unordered_map<string, string> emitted_color4_shaders;
  Link height_link;
  if (height_linked && !read_float_output(height,
                                          graph,
                                          &height_link,
                                          &active_float_shaders,
                                          &emitted_float_shaders,
                                          &emitted_color4_shaders,
                                          0,
                                          error_message))
  {
    return false;
  }
  Link scale_link;
  if (scale_linked && !read_float_output(scale,
                                         graph,
                                         &scale_link,
                                         &active_float_shaders,
                                         &emitted_float_shaders,
                                         &emitted_color4_shaders,
                                         0,
                                         error_message))
  {
    return false;
  }
  Node uv;
  uv.name = unique_node_name(
      *graph, bump.GetPrim().GetName().GetString() + ".texcoord", path + ".texcoord");
  uv.nodedef = geompropvalue_vector2_id;
  uv.string_inputs["geomprop"] = texcoord_attribute_name(0);
  uv.outputs["out"] = Type::Vector2;
  Node heighttonormal;
  heighttonormal.name = unique_node_name(
      *graph, bump.GetPrim().GetName().GetString() + ".heighttonormal", path + ".heighttonormal");
  heighttonormal.nodedef = heighttonormal_vector3_id;
  if (height_linked) {
    heighttonormal.links["in"] = height_link;
  }
  else {
    heighttonormal.inputs["in"] = height_value;
  }
  heighttonormal.links["texcoord"] = {uv.name, "out", Type::Vector2};
  heighttonormal.inputs["scale"] = 1.0f;
  heighttonormal.outputs["out"] = Type::Vector3;
  Node normalmap;
  normalmap.name = unique_node_name(
      *graph, bump.GetPrim().GetName().GetString() + ".normalmap", path + ".normalmap");
  normalmap.nodedef = normalmap_float_id;
  normalmap.links["in"] = {heighttonormal.name, "out", Type::Vector3};
  if (scale_linked) {
    normalmap.links["scale"] = scale_link;
  }
  else {
    normalmap.inputs["scale"] = scale_value;
  }
  normalmap.outputs["out"] = Type::Vector3;
  *result = {normalmap.name, "out", Type::Vector3};
  emitted_shaders->emplace(path, normalmap.name);
  graph->nodes.push_back(std::move(uv));
  graph->nodes.push_back(std::move(heighttonormal));
  graph->nodes.push_back(std::move(normalmap));
  return true;
}

bool read_normal_terminal_input(const pxr::UsdShadeShader &surface,
                                const char *input_name,
                                Graph *graph,
                                Node *open_pbr,
                                bool *has_supported_input,
                                std::unordered_map<string, string> *emitted_shaders,
                                string *error_message)
{
  const pxr::UsdShadeInput input = surface.GetInput(pxr::TfToken(input_name));
  if (!input) {
    return true;
  }
  const bool vector_type = input.GetTypeName() == pxr::SdfValueTypeNames->Float3 ||
                           input.GetTypeName() == pxr::SdfValueTypeNames->Vector3f;
  /* Declaring a NodeDef port does not author a normal. Preserve OpenPBR's
   * defaultgeomprop=Nworld when the typed port has no value or connection.
   * In particular, an explicitly authored zero vector is not this default. */
  if (vector_type && !input.GetAttr().HasAuthoredValueOpinion() &&
      !input.GetAttr().HasAuthoredConnections())
  {
    return true;
  }
  if (!vector_type || !input.HasConnectedSource()) {
    set_error(error_message,
              string("OpenPBR ") + input_name + " must be a connected float3 normalmap");
    return false;
  }
  Link source;
  pxr::UsdShadeShader connected;
  pxr::TfToken connected_id;
  const bool is_bump = connected_shader(input, nullptr, &connected, nullptr) &&
                       connected.GetShaderId(&connected_id) &&
                       connected_id == pxr::TfToken(bump_vector3_id);
  /* NG_bump_vector3 is a world-space normal (normalmap of heighttonormal),
   * exactly like the normalmap sources admitted here; standard_surface's
   * normal terminals already take it through the same expansion. */
  /* Batch 36: mx_hextilednormalmap_vector3 also returns a world-space
   * shading normal (mx_gradient_blend_3_normals), so it is admitted here
   * through the general vector3 reader. */
  const bool is_hextiled = !is_bump && connected_id == pxr::TfToken(hextilednormalmap_vector3_id);
  std::unordered_set<string> active_vector_shaders;
  if (!(is_bump ?
            read_default_basis_bump_output(input, graph, &source, emitted_shaders, error_message) :
        is_hextiled ?
            read_vector3_output(input, graph, &source, &active_vector_shaders, 0, error_message) :
            read_normalmap_output(input, graph, &source, emitted_shaders, error_message)))
  {
    return false;
  }
  open_pbr->links[input_name] = source;
  *has_supported_input = true;
  return true;
}

bool read_displacement_float_input(const pxr::UsdShadeShader &displacement,
                                   const char *input_name,
                                   const char *nodedef_id,
                                   const float default_value,
                                   Graph *graph,
                                   FloatInput *result,
                                   std::unordered_map<string, string> *emitted_shaders,
                                   string *error_message)
{
  const pxr::UsdShadeInput input = displacement.GetInput(pxr::TfToken(input_name));
  if (!input) {
    result->value = default_value;
    result->is_linked = false;
    return true;
  }
  if (input.GetTypeName() != pxr::SdfValueTypeNames->Float) {
    set_error(error_message, string(nodedef_id) + " '" + input_name + "' must be a float");
    return false;
  }
  if (!input.HasConnectedSource()) {
    if (!input.Get(&result->value)) {
      set_error(error_message,
                string(nodedef_id) + " '" + input_name + "' must be a literal float");
      return false;
    }
    result->is_linked = false;
    return true;
  }
  std::unordered_set<string> active_shaders;
  if (!read_float_output(
          input, graph, &result->link, &active_shaders, emitted_shaders, 0, error_message))
  {
    return false;
  }
  result->is_linked = true;
  return true;
}

/**
 * ND_displacement_vector3's 'displacement' input (real MaterialX 1.39
 * nodedef: pbrlib/pbrlib_defs.mtlx declares it as vector3 -- "Vector
 * displacement in (dPdu, dPdv, N) tangent/normal space"). Mirrors
 * read_volume_color_input()'s literal-or-linked vector3 handling.
 */
bool read_displacement_vector3_input(const pxr::UsdShadeShader &displacement,
                                     Graph *graph,
                                     Color3Input *result,
                                     string *error_message)
{
  const pxr::UsdShadeInput input = displacement.GetInput(pxr::TfToken("displacement"));
  if (!input) {
    result->is_linked = false;
    return true;
  }
  /* Batch 15: the add-on/OVRTX transports author vector3 as vector3f. */
  if (!is_usd_vector3_type(input.GetTypeName())) {
    set_error(error_message, "ND_displacement_vector3 'displacement' must be a vector3");
    return false;
  }
  if (!input.HasConnectedSource()) {
    pxr::GfVec3f value;
    if (!input.Get(&value)) {
      set_error(error_message, "ND_displacement_vector3 'displacement' has no vector3 value");
      return false;
    }
    result->value = make_float3(value[0], value[1], value[2]);
    result->is_linked = false;
    return true;
  }
  std::unordered_set<string> active_shaders;
  if (!read_vector3_output(input, graph, &result->link, &active_shaders, 0, error_message)) {
    return false;
  }
  result->is_linked = true;
  return true;
}

struct DisplacementValue {
  bool is_vector3 = false;
  FloatInput scalar;
  Color3Input vector;
  FloatInput scale = {1.0f};
};

Link emit_scaled_scalar_displacement(Graph *graph,
                                     const FloatInput &height,
                                     const FloatInput &scale,
                                     const string &synth_path)
{
  Node math;
  math.name = unique_node_name(*graph, synth_path, synth_path + "#");
  math.nodedef = multiply_float_id;
  if (height.is_linked) {
    math.links["in1"] = height.link;
  }
  else {
    math.inputs["in1"] = height.value;
  }
  if (scale.is_linked) {
    math.links["in2"] = scale.link;
  }
  else {
    math.inputs["in2"] = scale.value;
  }
  math.outputs["out"] = Type::Float;
  const Link link{math.name, "out", Type::Float};
  graph->nodes.push_back(std::move(math));
  return link;
}

Link emit_scaled_vector_displacement(Graph *graph,
                                     const Color3Input &vector,
                                     const FloatInput &scale,
                                     const string &synth_path)
{
  Node math;
  math.name = unique_node_name(*graph, synth_path, synth_path + "#");
  math.nodedef = multiply_vector3_fa_id;
  if (vector.is_linked) {
    math.links["in1"] = vector.link;
  }
  else {
    math.vector3_inputs["in1"] = vector.value;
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

bool read_displacement_shader(const pxr::UsdShadeShader &displacement,
                              Graph *graph,
                              DisplacementValue *result,
                              std::unordered_map<string, string> *emitted_float_shaders,
                              std::unordered_set<string> *active_displacement_shaders,
                              string *error_message)
{
  const string shader_path = displacement.GetPath().GetString();
  if (!active_displacement_shaders->insert(shader_path).second) {
    set_error(error_message, "MaterialX displacementshader graph connection is cyclic");
    return false;
  }
  const auto finish = [&](const bool success) {
    active_displacement_shaders->erase(shader_path);
    return success;
  };

  pxr::TfToken displacement_id;
  displacement.GetShaderId(&displacement_id);
  const string nodedef = displacement_id.GetString();

  if (nodedef == displacement_float_id) {
    result->is_vector3 = false;
    if (!read_displacement_float_input(displacement,
                                       "displacement",
                                       displacement_float_id,
                                       0.0f,
                                       graph,
                                       &result->scalar,
                                       emitted_float_shaders,
                                       error_message) ||
        !read_displacement_float_input(displacement,
                                       "scale",
                                       displacement_float_id,
                                       1.0f,
                                       graph,
                                       &result->scale,
                                       emitted_float_shaders,
                                       error_message))
    {
      return finish(false);
    }
    for (const pxr::UsdShadeInput &input : displacement.GetInputs()) {
      const string name = input.GetBaseName().GetString();
      if (name != "displacement" && name != "scale") {
        set_error(error_message,
                  string(displacement_float_id) + " has no direct Cycles equivalent: " + name);
        return finish(false);
      }
    }
    return finish(true);
  }

  if (nodedef == displacement_vector3_id) {
    result->is_vector3 = true;
    if (!read_displacement_vector3_input(displacement, graph, &result->vector, error_message) ||
        !read_displacement_float_input(displacement,
                                       "scale",
                                       displacement_vector3_id,
                                       1.0f,
                                       graph,
                                       &result->scale,
                                       emitted_float_shaders,
                                       error_message))
    {
      return finish(false);
    }
    for (const pxr::UsdShadeInput &input : displacement.GetInputs()) {
      const string name = input.GetBaseName().GetString();
      if (name != "displacement" && name != "scale") {
        set_error(error_message,
                  string(displacement_vector3_id) + " has no direct Cycles equivalent: " + name);
        return finish(false);
      }
    }
    return finish(true);
  }

  if (nodedef == mix_displacementshader_id) {
    DisplacementValue bg;
    DisplacementValue fg;
    pxr::UsdShadeShader bg_shader;
    pxr::UsdShadeShader fg_shader;
    const pxr::UsdShadeInput bg_input = displacement.GetInput(pxr::TfToken("bg"));
    const pxr::UsdShadeInput fg_input = displacement.GetInput(pxr::TfToken("fg"));
    if (!bg_input || bg_input.GetTypeName() != pxr::SdfValueTypeNames->Token || !fg_input ||
        fg_input.GetTypeName() != pxr::SdfValueTypeNames->Token)
    {
      set_error(error_message,
                string(mix_displacementshader_id) +
                    " requires displacementshader 'bg' and 'fg' inputs");
      return finish(false);
    }
    if (!connected_shader_eliding_identity_dot(
            bg_input, dot_displacementshader_id, &bg_shader, error_message) ||
        !connected_shader_eliding_identity_dot(
            fg_input, dot_displacementshader_id, &fg_shader, error_message) ||
        !read_displacement_shader(bg_shader,
                                  graph,
                                  &bg,
                                  emitted_float_shaders,
                                  active_displacement_shaders,
                                  error_message) ||
        !read_displacement_shader(fg_shader,
                                  graph,
                                  &fg,
                                  emitted_float_shaders,
                                  active_displacement_shaders,
                                  error_message))
    {
      return finish(false);
    }
    if (bg.is_vector3 != fg.is_vector3) {
      set_error(error_message,
                string(mix_displacementshader_id) +
                    " requires bg and fg to use the same displacement flavor");
      return finish(false);
    }

    FloatInput mix;
    if (displacement.GetInput(pxr::TfToken("mix"))) {
      if (!read_displacement_float_input(displacement,
                                         "mix",
                                         mix_displacementshader_id,
                                         0.0f,
                                         graph,
                                         &mix,
                                         emitted_float_shaders,
                                         error_message))
      {
        return finish(false);
      }
    }

    Node mix_node;
    mix_node.name = unique_node_name(
        *graph, displacement.GetPrim().GetName().GetString(), shader_path);
    mix_node.nodedef = bg.is_vector3 ? mix_vector3_id : mix_float_id;
    if (mix.is_linked) {
      mix_node.links["mix"] = mix.link;
    }
    else {
      mix_node.inputs["mix"] = mix.value;
    }
    if (bg.is_vector3) {
      mix_node.links["bg"] = emit_scaled_vector_displacement(
          graph, bg.vector, bg.scale, shader_path + ".bg_scale");
      mix_node.links["fg"] = emit_scaled_vector_displacement(
          graph, fg.vector, fg.scale, shader_path + ".fg_scale");
      mix_node.outputs["out"] = Type::Vector3;
      result->is_vector3 = true;
      result->vector = {};
      result->vector.is_linked = true;
      result->vector.link = {mix_node.name, "out", Type::Vector3};
    }
    else {
      mix_node.links["bg"] = emit_scaled_scalar_displacement(
          graph, bg.scalar, bg.scale, shader_path + ".bg_scale");
      mix_node.links["fg"] = emit_scaled_scalar_displacement(
          graph, fg.scalar, fg.scale, shader_path + ".fg_scale");
      mix_node.outputs["out"] = Type::Float;
      result->is_vector3 = false;
      result->scalar = {};
      result->scalar.is_linked = true;
      result->scalar.link = {mix_node.name, "out", Type::Float};
    }
    result->scale = {1.0f};

    for (const pxr::UsdShadeInput &input : displacement.GetInputs()) {
      const string name = input.GetBaseName().GetString();
      if (name != "fg" && name != "bg" && name != "mix") {
        set_error(error_message,
                  string(mix_displacementshader_id) + " has no direct Cycles equivalent: " + name);
        return finish(false);
      }
    }
    graph->nodes.push_back(std::move(mix_node));
    return finish(true);
  }

  set_error(error_message,
            string("MaterialX displacement: USDShade connection requires ") +
                displacement_float_id + ", " + displacement_vector3_id + ", or " +
                mix_displacementshader_id);
  return finish(false);
}

/**
 * Shared fallback for read_usdshade_graph's surface terminal and this
 * function's displacement/volume terminals: when the standard Material
 * output-getter (GetSurfaceOutput/GetDisplacementOutput/GetVolumeOutput)
 * finds nothing connected, look for a sibling
 * "<material's parent>/Graphs/Root/Nested" NodeGraph exposing a plain
 * (non-"mtlx"-render-context) output under the same name
 * ("surface"/"displacement"/"volume"). This is the shape
 * some external MaterialX authoring tools emit -- an intentionally empty
 * Material prim with
 * no outputs:mtlx:* connections at all, real graph content living in this
 * disconnected sibling scope instead. A private, add-on-specific authoring
 * convention, not a MaterialX/UsdShade standard -- consulted only as a
 * fallback when the standard Material output is absent/unconnected, so
 * every other caller's behavior (a real Material with a real
 * outputs:mtlx:* or outputs:* connection) is unchanged.
 */
pxr::UsdShadeOutput resolve_controlled_scoped_output(const pxr::UsdShadeMaterial &material,
                                                     const char *output_name)
{
  const pxr::SdfPath material_path = material.GetPrim().GetPath();
  const pxr::SdfPath nested_path = material_path.GetParentPath()
                                       .AppendChild(pxr::TfToken("Graphs"))
                                       .AppendChild(pxr::TfToken("Root"))
                                       .AppendChild(pxr::TfToken("Nested"));
  const pxr::UsdPrim nested_prim = material.GetPrim().GetStage()->GetPrimAtPath(nested_path);
  if (!nested_prim) {
    return pxr::UsdShadeOutput();
  }
  const pxr::UsdShadeNodeGraph nested_graph(nested_prim);
  if (!nested_graph) {
    return pxr::UsdShadeOutput();
  }
  return nested_graph.GetOutput(pxr::TfToken(output_name));
}

bool read_displacement_terminal(const pxr::UsdShadeMaterial &material,
                                Graph *graph,
                                std::unordered_map<string, string> *emitted_shaders,
                                string *error_message)
{
  pxr::UsdShadeOutput output = material.GetDisplacementOutput(mtlx_render_context);
  if (!output) {
    output = material.GetDisplacementOutput();
  }
  if (!output || !output.HasConnectedSource()) {
    const pxr::UsdShadeOutput controlled_output = resolve_controlled_scoped_output(material,
                                                                                   "displacement");
    if (controlled_output && controlled_output.HasConnectedSource()) {
      output = controlled_output;
    }
  }
  if (!output) {
    return true;
  }
  if (!output.HasConnectedSource()) {
    /* Material outputs are optional terminals. USDShade can return the standard
     * displacement output even when it has not been authored, so only lower a
     * displacement graph when there is an actual source connection. */
    return true;
  }
  const auto sources = output.GetConnectedSources();
  if (sources.size() != 1) {
    set_error(error_message, "MaterialX displacement output must have exactly one source");
    return false;
  }

  pxr::UsdShadeShader displacement_source;
  bool null_displacement_default = false;
  if (!resolve_terminal_source_eliding_identity_dot(sources[0].source,
                                                    sources[0].sourceName,
                                                    sources[0].sourceType,
                                                    dot_displacementshader_id,
                                                    output.GetTypeName(),
                                                    &displacement_source,
                                                    error_message,
                                                    &null_displacement_default))
  {
    return false;
  }
  if (null_displacement_default) {
    /* SDK null displacementshader: vector(0.0) offset, i.e. a zero vector
     * displacement. Lower exactly that rather than dropping the terminal. */
    graph->displacement_is_vector3 = true;
    graph->displacement_vector3 = Color3Input{};
    graph->displacement_scale = FloatInput{1.0f};
    graph->has_displacement = true;
    return true;
  }

  DisplacementValue displacement;
  std::unordered_set<string> active_displacement_shaders;
  if (!read_displacement_shader(displacement_source,
                                graph,
                                &displacement,
                                emitted_shaders,
                                &active_displacement_shaders,
                                error_message))
  {
    return false;
  }

  graph->displacement_is_vector3 = displacement.is_vector3;
  if (displacement.is_vector3) {
    graph->displacement_vector3 = displacement.vector;
  }
  else {
    graph->displacement = displacement.scalar;
  }
  graph->displacement_scale = displacement.scale;
  graph->has_displacement = true;
  return true;
}

/**
 * Task 3: volume terminal. Read one literal-or-linked vector3 VDF input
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
  if (!is_usd_vector3_type(input.GetTypeName())) {
    set_error(error_message, string("MaterialX volume '") + input_name + "' must be a vector3");
    return false;
  }
  if (!input.HasConnectedSource()) {
    pxr::GfVec3f value;
    if (!input.Get(&value)) {
      set_error(error_message,
                string("MaterialX volume '") + input_name + "' has no vector3 value");
      return false;
    }
    result->value = make_float3(value[0], value[1], value[2]);
    result->is_linked = false;
    return true;
  }
  std::unordered_set<string> active_shaders;
  if (!read_vector3_output(input, graph, &result->link, &active_shaders, 0, error_message)) {
    return false;
  }
  result->is_linked = true;
  return true;
}

/**
 * Task 3: read ND_uniform_edf's `color` input (real MaterialX 1.39 nodedef:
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
    set_error(error_message, "MaterialX volume 'edf' color input must be a color3f");
    return false;
  }
  if (!input.HasConnectedSource()) {
    pxr::GfVec3f value;
    if (!input.Get(&value)) {
      set_error(error_message, "MaterialX volume 'edf' color input has no color3f value");
      return false;
    }
    result->value = make_float3(value[0], value[1], value[2]);
    result->is_linked = false;
    return true;
  }
  std::unordered_set<string> active_shaders;
  if (!read_color_output(input, graph, &result->link, &active_shaders, 0, error_message)) {
    return false;
  }
  result->is_linked = true;
  return true;
}

/** Task 3: read one literal-or-linked float VDF input (`anisotropy`). */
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
    set_error(error_message, string("MaterialX volume '") + input_name + "' must be a float");
    return false;
  }
  if (!input.HasConnectedSource()) {
    if (!input.Get(&result->value)) {
      set_error(error_message, string("MaterialX volume '") + input_name + "' has no float value");
      return false;
    }
    result->is_linked = false;
    return true;
  }
  std::unordered_set<string> active_shaders;
  std::unordered_map<string, string> emitted_shaders;
  if (!read_float_output(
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
struct VdfCoefficients {
  Color3Input absorption;
  Color3Input scattering;
  FloatInput anisotropy;
  bool has_scattering = false;
};

/** Emit a real binary vector3 math node (ND_add_vector3, ND_multiply_vector3)
 *  combining two absorption/scattering operands, each either literal or
 *  already-linked -- mirroring read_vector3_output()'s own construction of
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
  math.name = unique_node_name(*graph, synth_path, synth_path + "#");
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
 *  mirrors read_vector3_output()'s own construction of the same nodedef,
 *  whose float 'in2' may be a literal or a linked float. */
Link scale_vector3(Graph *graph,
                   const Color3Input &in1,
                   const FloatInput &scale,
                   const string &synth_path)
{
  Node math;
  math.name = unique_node_name(*graph, synth_path, synth_path + "#");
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
 *  above, and read_vector3_output()'s own construction of the same nodedef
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
  math.name = unique_node_name(*graph, synth_path, synth_path + "#");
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
  mix.name = unique_node_name(*graph, synth_path, synth_path + "#");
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

/** Task 3 EndpointResolver, generalized for closure combinators: resolve a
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
    if (resolve_connected_shader(source,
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
  if (composed_connection_count(input.GetAttr()) != 0) {
    return false; /* dangling connection: not empty */
  }
  if (!input.GetAttr().HasAuthoredValueOpinion()) {
    return true;
  }
  pxr::TfToken literal;
  return input.Get(&literal) && literal.IsEmpty();
}

bool read_vdf_coefficients(const pxr::UsdShadeConnectableAPI &source,
                           const pxr::TfToken &source_name,
                           const pxr::UsdShadeAttributeType source_type,
                           const pxr::SdfValueTypeName &expected_type,
                           Graph *graph,
                           const int depth,
                           VdfCoefficients *result,
                           string *error_message);

/** Batch 34: read one VDF-typed combinator operand. An omitted operand (or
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
    set_error(error_message,
              node_id + " '" + operand_name +
                  "' VDF input must be connected or the empty VDF (value \"\")");
    return false;
  }
  const auto sources = operand.GetConnectedSources();
  if (sources.size() != 1) {
    set_error(error_message,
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
    set_error(error_message, "MaterialX VDF graph nesting exceeds maximum depth");
    return false;
  }

  pxr::UsdShadeShader vdf;
  string matched_id;
  if (!resolve_vdf_shader(source, source_name, source_type, expected_type, &vdf, &matched_id)) {
    set_error(error_message,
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
        set_error(error_message,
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
      set_error(error_message, matched_id + " requires a weight ('in2') input");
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
        set_error(error_message, "ND_multiply_vdfC 'in2' must be a color3f");
        return false;
      }
      if (in2.HasConnectedSource()) {
        /* ND_multiply_vector3 takes a vector3 'in2': route the color3 weight
         * through the stdlib ND_convert_color3_vector3 (component-exact). */
        Link color_link;
        std::unordered_set<string> active_shaders;
        if (!read_color_output(in2, graph, &color_link, &active_shaders, 0, error_message)) {
          return false;
        }
        Node convert;
        const string convert_path = vdf.GetPath().GetString() + ".in2";
        convert.name = unique_node_name(*graph, convert_path, convert_path + "#");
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
          set_error(error_message,
                    "ND_multiply_vdfC requires a finite literal or connected 'in2'");
          return false;
        }
        color_weight_input.value = make_float3(value[0], value[1], value[2]);
      }
    }
    else {
      if (in2.GetTypeName() != pxr::SdfValueTypeNames->Float) {
        set_error(error_message, "ND_multiply_vdfF 'in2' must be a float");
        return false;
      }
      if (!read_volume_float_input(vdf, "in2", 1.0f, graph, &scalar_weight, error_message)) {
        return false;
      }
      if (!scalar_weight.is_linked && !std::isfinite(scalar_weight.value)) {
        set_error(error_message, "ND_multiply_vdfF requires a finite literal or connected 'in2'");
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
        set_error(error_message, matched_id + " has no direct Cycles equivalent: " + name);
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
        set_error(error_message, "ND_add_vdf inputs must each have exactly one source");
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
        set_error(error_message,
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
        set_error(error_message, string("ND_add_vdf has no direct Cycles equivalent: ") + name);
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
      set_error(error_message, "ND_mix_vdf requires float input 'mix'");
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
      set_error(error_message, "ND_mix_vdf requires a finite literal or connected 'mix' weight");
      return false;
    }

    if (a.has_scattering && b.has_scattering) {
      const bool anisotropy_matches = !a.anisotropy.is_linked && !b.anisotropy.is_linked &&
                                      a.anisotropy.value == b.anisotropy.value;
      if (!anisotropy_matches) {
        set_error(error_message,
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
        set_error(error_message, string("ND_mix_vdf has no direct Cycles equivalent: ") + name);
        return false;
      }
    }
    return true;
  }

  set_error(error_message, "MaterialX VDF resolution reached an unhandled matched NodeDef");
  return false;
}

/** A resolved volumeshader terminal: the VDF coefficient bundle plus the
 *  optional emission color ND_volume's 'edf' input contributes -- the same
 *  shape read_volume_terminal() used to build inline, now factored out so
 *  ND_mix_volumeshader (mix_volumeshader_id below) can recurse on it. */
struct VolumeTerminal {
  VdfCoefficients coefficients;
  Color3Input emission;
};

bool resolve_volume_terminal_source(const pxr::UsdShadeConnectableAPI &source,
                                    const pxr::TfToken &source_name,
                                    const pxr::UsdShadeAttributeType source_type,
                                    const pxr::SdfValueTypeName &expected_type,
                                    Graph *graph,
                                    const int depth,
                                    VolumeTerminal *result,
                                    string *error_message);

/** Batch 34: read one volumeshader-typed combinator operand (ND_mix_volumeshader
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
    set_error(error_message,
              node_id + " '" + operand_name +
                  "' volumeshader input must be connected or the empty volumeshader (value \"\")");
    return false;
  }
  const auto sources = operand.GetConnectedSources();
  if (sources.size() != 1) {
    set_error(error_message,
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
 * Task 3 TerminalRouter: volume terminal, generalized for recursion. Accepts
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
    set_error(error_message, "MaterialX volumeshader graph nesting exceeds maximum depth");
    return false;
  }

  {
    std::unordered_set<string> active_endpoints;
    pxr::UsdShadeShader dot;
    if (resolve_connected_shader(source,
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
          set_error(error_message,
                    string(dot_volumeshader_id) + " has no direct Cycles equivalent: " + name);
          return false;
        }
        if (name == "note" && !dot_note_is_organizational(dot_input)) {
          set_error(error_message,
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
    if (resolve_connected_shader(source,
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
        set_error(error_message, "ND_volumematerial requires a connected 'volumeshader' input");
        return false;
      }
      if (input.GetTypeName() != expected_type) {
        set_error(error_message,
                  "ND_volumematerial 'volumeshader' input must match the volume terminal type");
        return false;
      }
      for (const pxr::UsdShadeInput &material_input : material.GetInputs()) {
        const string name = material_input.GetBaseName().GetString();
        if (name != "volumeshader") {
          set_error(error_message,
                    string(volume_material_id) + " has no direct Cycles equivalent: " + name);
          return false;
        }
      }
      const auto sources = input.GetConnectedSources();
      if (sources.size() != 1) {
        set_error(error_message,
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
    if (resolve_connected_shader(source,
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
          set_error(error_message, "ND_mix_volumeshader requires float input 'mix'");
          return false;
        }
        if (!read_volume_float_input(mix, "mix", 0.0f, graph, &mix_weight, error_message)) {
          return false;
        }
        if (!mix_weight.is_linked && !std::isfinite(mix_weight.value)) {
          set_error(error_message,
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
          set_error(error_message,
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
          set_error(error_message,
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
    matched_combinator = resolve_connected_shader(source,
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
        set_error(error_message,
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
          set_error(error_message, "ND_volume 'edf' input must have exactly one source");
          return false;
        }
        pxr::UsdShadeShader edf;
        std::unordered_set<string> active_endpoints_edf;
        if (!resolve_connected_shader(edf_sources[0].source,
                                      edf_sources[0].sourceName,
                                      edf_sources[0].sourceType,
                                      uniform_edf_id,
                                      edf_input.GetTypeName(),
                                      &edf,
                                      &active_endpoints_edf,
                                      0,
                                      nullptr))
        {
          set_error(error_message,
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
            set_error(error_message,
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
        set_error(error_message,
                  "ND_volume 'vdf' input must be connected or the empty VDF (value \"\")");
        return false;
      }
      pxr::UsdShadeSourceInfoVector vdf_sources;
      if (!empty_vdf) {
        vdf_sources = vdf_input.GetConnectedSources();
      }
      if (!empty_vdf && vdf_sources.size() != 1) {
        set_error(error_message, "ND_volume 'vdf' input must have exactly one source");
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
          set_error(error_message, string("ND_volume has no direct Cycles equivalent: ") + name);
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

/**
 * Task 3 TerminalRouter: volume terminal. Independently discovered -- unlike
 * the pre-Task-3 reader, this is never gated on a surface terminal existing.
 * Thin wrapper over resolve_volume_terminal_source() -- see its docstring
 * for the admitted shapes.
 */
/* An EMPTY material terminal: MaterialX allows <surfacematerial/> or
 * <volumematerial/> with no shader connected (an unconnected shader-typed
 * NodeDef input defaults to no shader).
 * Canonical USD carries it as a terminal whose chain -- through NodeGraph
 * outputs, ND_dot_* pass-throughs and the ND_*material node -- ends at an
 * output or shader input with NO authored connection and no value. That is
 * not an error: it is a material with nothing in that slot. A DANGLING
 * connection (authored path to a missing endpoint) is not empty and keeps
 * failing closed in the normal reader. */
bool terminal_chain_is_empty(const pxr::UsdShadeConnectableAPI &source,
                             const pxr::TfToken &source_name,
                             const pxr::UsdShadeAttributeType source_type,
                             const bool volume,
                             const int depth = 0)
{
  if (depth > 64 || source_type != pxr::UsdShadeAttributeType::Output) {
    return false;
  }
  const auto follow = [&](const pxr::UsdAttribute &attribute, const auto &sources) {
    const size_t connections = composed_connection_count(attribute);
    if (connections == 0) {
      return !attribute.HasAuthoredValueOpinion();
    }
    if (connections != 1 || sources.size() != 1) {
      return false;
    }
    return terminal_chain_is_empty(
        sources[0].source, sources[0].sourceName, sources[0].sourceType, volume, depth + 1);
  };
  const pxr::UsdPrim prim = source.GetPrim();
  const pxr::UsdShadeShader shader(prim);
  if (!shader) {
    const pxr::UsdShadeNodeGraph node_graph(prim);
    if (!node_graph) {
      return false;
    }
    const pxr::UsdShadeOutput output = node_graph.GetOutput(source_name);
    return output && follow(output.GetAttr(), output.GetConnectedSources());
  }
  pxr::TfToken id;
  if (!shader.GetShaderId(&id)) {
    return false;
  }
  const string nodedef = id.GetString();
  const char *pass_input = nullptr;
  if (nodedef == (volume ? volume_material_id : surface_material_id)) {
    pass_input = volume ? "volumeshader" : "surfaceshader";
    /* Any other connected material slot (displacement/back surface) means the
     * material is not empty in this terminal's sense. */
    for (const pxr::UsdShadeInput &input : shader.GetInputs()) {
      if (input.GetBaseName().GetString() != pass_input &&
          composed_connection_count(input.GetAttr()) != 0)
      {
        return false;
      }
    }
  }
  else if (nodedef == (volume ? dot_volumeshader_id : dot_surfaceshader_id)) {
    pass_input = "in";
  }
  else {
    return false;
  }
  const pxr::UsdShadeInput input = shader.GetInput(pxr::TfToken(pass_input));
  if (!input) {
    return true;
  }
  return follow(input.GetAttr(), input.GetConnectedSources());
}

bool read_volume_terminal(const pxr::UsdShadeMaterial &material,
                          Graph *graph,
                          bool *volume_present,
                          string *error_message)
{
  *volume_present = false;
  pxr::UsdShadeOutput output = material.GetVolumeOutput(mtlx_render_context);
  if (!output) {
    output = material.GetVolumeOutput();
  }
  if (!output || !output.HasConnectedSource()) {
    const pxr::UsdShadeOutput controlled_output = resolve_controlled_scoped_output(material,
                                                                                   "volume");
    if (controlled_output && controlled_output.HasConnectedSource()) {
      output = controlled_output;
    }
  }
  if (!output || !output.HasConnectedSource()) {
    /* Optional terminal: absent/unconnected is not an error. */
    return true;
  }
  const auto sources = output.GetConnectedSources();
  if (sources.size() != 1) {
    set_error(error_message, "MaterialX volume output must have exactly one source");
    return false;
  }
  if (terminal_chain_is_empty(
          sources[0].source, sources[0].sourceName, sources[0].sourceType, true))
  {
    /* Empty volume terminal: a volume with zero absorption, scattering and
     * emission -- it contributes nothing and, with no surface, lets Cycles
     * treat the object as volume-only (transparent), as MaterialX's empty
     * <volumematerial/> renders. */
    graph->volume_absorption = Color3Input();
    graph->volume_scattering = Color3Input();
    graph->volume_anisotropy = FloatInput();
    graph->volume_emission = Color3Input();
    *volume_present = true;
    return true;
  }

  VolumeTerminal terminal;
  if (!resolve_volume_terminal_source(sources[0].source,
                                      sources[0].sourceName,
                                      sources[0].sourceType,
                                      output.GetTypeName(),
                                      graph,
                                      0,
                                      &terminal,
                                      error_message))
  {
    return false;
  }

  graph->volume_absorption = terminal.coefficients.absorption;
  graph->volume_scattering = terminal.coefficients.scattering;
  graph->volume_anisotropy = terminal.coefficients.anisotropy;
  graph->volume_emission = terminal.emission;
  *volume_present = true;
  return true;
}

/**
 * Task 3 TerminalRouter: lightshader terminal. A lightshader must never be
 * folded into the material's Surface output -- it is routed through the
 * light path instead. This function only discovers and authenticates it
 * (reachability/shape); binding it to a Light-object shading slot is
 * outside this reader's scope (see Graph::has_light).
 */
bool read_light_terminal(const pxr::UsdShadeMaterial &material,
                         string *light_node_name,
                         string *light_nodedef,
                         bool *light_present,
                         string *error_message)
{
  *light_present = false;
  pxr::UsdShadeOutput output = material.GetOutput(
      pxr::TfToken(mtlx_render_context.GetString() + ":light"));
  if (!output) {
    output = material.GetOutput(pxr::TfToken("light"));
  }
  if (!output || !output.HasConnectedSource()) {
    return true;
  }
  const auto sources = output.GetConnectedSources();
  if (sources.size() != 1) {
    set_error(error_message, "MaterialX light output must have exactly one source");
    return false;
  }
  pxr::UsdShadeShader light;
  if (!resolve_terminal_source_eliding_identity_dot(sources[0].source,
                                                    sources[0].sourceName,
                                                    sources[0].sourceType,
                                                    dot_lightshader_id,
                                                    output.GetTypeName(),
                                                    &light,
                                                    error_message))
  {
    if (error_message) {
      *error_message = string("MaterialX light: ") + *error_message;
    }
    return false;
  }
  pxr::TfToken id;
  light.GetShaderId(&id);
  if (id.GetString() == light_shader_id) {
    const pxr::UsdShadeInput edf = light.GetInput(pxr::TfToken("edf"));
    /* Batch 11: an omitted/unconnected edf is MaterialX's empty EDF (value
     * ""): the light emits nothing, which is well defined. */
    pxr::TfToken edf_literal;
    const bool empty_edf = !edf || (edf.GetTypeName() == pxr::SdfValueTypeNames->Token &&
                                    !edf.HasConnectedSource() &&
                                    (!edf.GetAttr().HasAuthoredValueOpinion() ||
                                     (edf.Get(&edf_literal) && edf_literal.IsEmpty())));
    if (!empty_edf &&
        (edf.GetTypeName() != pxr::SdfValueTypeNames->Token || !edf.HasConnectedSource()))
    {
      set_error(error_message, "ND_light requires a connected EDF 'edf' input");
      return false;
    }
    pxr::UsdShadeShader edf_shader;
    if (empty_edf) {
      /* no EDF shader to authenticate */
    }
    else if (!connected_shader(edf, uniform_edf_id, &edf_shader, error_message)) {
      if (error_message) {
        *error_message = string("ND_light 'edf': ") + *error_message;
      }
      return false;
    }
    const pxr::UsdShadeInput color = empty_edf ? pxr::UsdShadeInput() :
                                                 edf_shader.GetInput(pxr::TfToken("color"));
    if (color) {
      pxr::GfVec3f value;
      if (color.GetTypeName() != pxr::SdfValueTypeNames->Color3f || color.HasConnectedSource() ||
          !color.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
          !std::isfinite(value[2]))
      {
        set_error(error_message,
                  "ND_light requires ND_uniform_edf 'color' to be a literal finite color3f");
        return false;
      }
    }
    for (const pxr::UsdShadeInput &edf_input :
         empty_edf ? std::vector<pxr::UsdShadeInput>() : edf_shader.GetInputs())
    {
      const string name = edf_input.GetBaseName().GetString();
      if (name != "color") {
        set_error(error_message,
                  string(uniform_edf_id) + " has no direct Cycles equivalent: " + name);
        return false;
      }
    }
    for (const char *float_name : {"intensity", "exposure"}) {
      const pxr::UsdShadeInput value_input = light.GetInput(pxr::TfToken(float_name));
      if (!value_input) {
        continue;
      }
      float value;
      if (value_input.GetTypeName() != pxr::SdfValueTypeNames->Float ||
          value_input.HasConnectedSource() || !value_input.Get(&value) || !std::isfinite(value))
      {
        set_error(error_message,
                  string(light_shader_id) + " requires literal finite " + float_name);
        return false;
      }
    }
    for (const pxr::UsdShadeInput &input : light.GetInputs()) {
      const string name = input.GetBaseName().GetString();
      if (name != "edf" && name != "intensity" && name != "exposure") {
        set_error(error_message,
                  string(light_shader_id) + " has no direct Cycles equivalent: " + name);
        return false;
      }
    }
  }
  else if (id.GetString() == point_light_id || id.GetString() == directional_light_id ||
           id.GetString() == spot_light_id)
  {
    const string nodedef = id.GetString();
    const auto require_input = [&](const char *name) {
      if (!light.GetInput(pxr::TfToken(name))) {
        set_error(error_message, nodedef + " requires light input '" + string(name) + "'");
        return false;
      }
      return true;
    };
    if (nodedef == point_light_id) {
      if (!require_input("position") || !require_input("color") || !require_input("intensity")) {
        return false;
      }
    }
    else if (nodedef == directional_light_id) {
      if (!require_input("direction") || !require_input("color") || !require_input("intensity")) {
        return false;
      }
    }
    else if (!require_input("position") || !require_input("direction") ||
             !require_input("color") || !require_input("intensity") ||
             !require_input("inner_angle") || !require_input("outer_angle"))
    {
      return false;
    }
    for (const pxr::UsdShadeInput &input : light.GetInputs()) {
      const string name = input.GetBaseName().GetString();
      const bool expects_vector = name == "position" || name == "direction";
      const bool expects_color = name == "color";
      const bool expects_float = name == "intensity" || name == "decay_rate" ||
                                 name == "inner_angle" || name == "outer_angle";
      const bool allowed = (nodedef == point_light_id &&
                            (name == "position" || name == "color" || name == "intensity" ||
                             name == "decay_rate")) ||
                           (nodedef == directional_light_id &&
                            (name == "direction" || name == "color" || name == "intensity")) ||
                           (nodedef == spot_light_id &&
                            (name == "position" || name == "direction" || name == "color" ||
                             name == "intensity" || name == "decay_rate" ||
                             name == "inner_angle" || name == "outer_angle"));
      if (!allowed) {
        set_error(error_message, nodedef + " has no direct Cycles equivalent: " + name);
        return false;
      }
      if (input.HasConnectedSource()) {
        set_error(error_message, nodedef + " requires literal light input: " + name);
        return false;
      }
      if (expects_vector) {
        pxr::GfVec3f value;
        if (input.GetTypeName() != pxr::SdfValueTypeNames->Float3 || !input.Get(&value) ||
            !std::isfinite(value[0]) || !std::isfinite(value[1]) || !std::isfinite(value[2]))
        {
          set_error(error_message, nodedef + " input '" + name + "' must be a finite vector3");
          return false;
        }
      }
      else if (expects_color) {
        pxr::GfVec3f value;
        if (input.GetTypeName() != pxr::SdfValueTypeNames->Color3f || !input.Get(&value) ||
            !std::isfinite(value[0]) || !std::isfinite(value[1]) || !std::isfinite(value[2]))
        {
          set_error(error_message, nodedef + " input '" + name + "' must be a finite color3f");
          return false;
        }
      }
      else if (expects_float) {
        float value;
        if (input.GetTypeName() != pxr::SdfValueTypeNames->Float || !input.Get(&value) ||
            !std::isfinite(value))
        {
          set_error(error_message, nodedef + " input '" + name + "' must be a finite float");
          return false;
        }
      }
    }
  }
  *light_node_name = light.GetPrim().GetName().GetString();
  *light_nodedef = id.GetString();
  *light_present = true;
  return true;
}

bool is_supported_open_pbr_input(const string &name)
{
  return name == "base_color" || name == "base_weight" || name == "base_diffuse_roughness" ||
         name == "base_metalness" || name == "specular_ior" || name == "specular_roughness" ||
         name == "geometry_opacity" || name == "emission_color" || name == "emission_luminance" ||
         name == "geometry_normal" || name == "geometry_coat_normal" || name == "coat_weight" ||
         name == "coat_color" || name == "coat_roughness" || name == "coat_ior" ||
         name == "fuzz_weight" || name == "fuzz_color" || name == "fuzz_roughness";
}

#ifdef WITH_MATERIALX
MaterialX::DocumentPtr open_pbr_nodedef_document()
{
  static MaterialX::DocumentPtr document = []() {
    MaterialX::DocumentPtr doc = MaterialX::createDocument();
    MaterialX::FilePathVec library_folders;
    library_folders.push_back(MaterialX::FilePath("libraries"));
    MaterialX::FileSearchPath search_path = MaterialX::getDefaultDataSearchPath();
    /* ASK USD WHERE THE LIBRARIES ARE rather than guessing. usdMtlx ships the
     * MaterialX standard libraries as its own plugin resources, so USD has
     * already resolved them for this platform and install layout -- and it is
     * the same answer for a Blender build and for the standalone cycles_test
     * binary, whose layouts differ.
     *
     * The guessed candidates this replaced named lib/linux_x64 paths and relied
     * on path_get(), which is only ever initialised from Blender's python.cpp.
     * Both missed on Windows, so loadLibraries produced an empty document,
     * getNodeDef returned null, the rule fell through to its fail-closed
     * `return false`, and the whole feature was inert:
     * ND_open_pbr_surface_surfaceshader still refused coat_darkening at its
     * declared 1.0, measured 2026-09-15 in real Blender and in cycles_test. */
    if (const pxr::PlugPluginPtr plugin = pxr::PlugRegistry::GetInstance().GetPluginWithName(
            "usdMtlx"))
    {
      search_path.append(MaterialX::FilePath(plugin->GetResourcePath()));
    }
    search_path.append(MaterialX::FilePath(path_join(path_get(), "materialx")));
    search_path.append(MaterialX::FilePath(path_join(path_get(".."), "materialx")));
    MaterialX::loadLibraries(library_folders, search_path, doc);
    return doc;
  }();
  return document;
}
#endif

const pxr::SdfValueTypeName &open_pbr_usd_value_type(const string &materialx_type)
{
  if (materialx_type == "float") {
    return pxr::SdfValueTypeNames->Float;
  }
  if (materialx_type == "color3") {
    return pxr::SdfValueTypeNames->Color3f;
  }
  if (materialx_type == "vector3") {
    return pxr::SdfValueTypeNames->Float3;
  }
  if (materialx_type == "boolean") {
    return pxr::SdfValueTypeNames->Bool;
  }
  return pxr::SdfValueTypeNames->Token;
}

bool is_unsupported_open_pbr_input_at_declared_default(const pxr::UsdShadeInput &input)
{
#ifndef WITH_MATERIALX
  (void)input;
  return false;
#else
  if (!input || input.HasConnectedSource() || input.GetAttr().ValueMightBeTimeVarying()) {
    return false;
  }

  MaterialX::NodeDefPtr nodedef = open_pbr_nodedef_document()->getNodeDef(open_pbr_surface_id);
  if (!nodedef) {
    return false;
  }
  MaterialX::InputPtr declared_input = nodedef->getActiveInput(input.GetBaseName().GetString());
  if (!declared_input || is_supported_open_pbr_input(declared_input->getName())) {
    return false;
  }

  if (input.GetTypeName() != open_pbr_usd_value_type(declared_input->getType()) &&
      !(declared_input->getType() == "vector3" &&
        input.GetTypeName() == pxr::SdfValueTypeNames->Vector3f))
  {
    return false;
  }

  if (declared_input->hasDefaultGeomPropString()) {
    return !input.GetAttr().HasAuthoredValue();
  }
  if (!declared_input->hasValueString()) {
    return false;
  }

  MaterialX::ValuePtr declared_value = declared_input->getValue();
  if (!declared_value) {
    return false;
  }

  if (declared_input->getType() == "float") {
    float value = 0.0f;
    const float default_value = declared_value->asA<float>();
    return input.Get(&value, pxr::UsdTimeCode::Default()) && std::isfinite(value) &&
           std::isfinite(default_value) && value == default_value;
  }
  if (declared_input->getType() == "color3") {
    pxr::GfVec3f value;
    const MaterialX::Color3 &default_value = declared_value->asA<MaterialX::Color3>();
    return input.Get(&value, pxr::UsdTimeCode::Default()) && std::isfinite(value[0]) &&
           std::isfinite(value[1]) && std::isfinite(value[2]) && value[0] == default_value[0] &&
           value[1] == default_value[1] && value[2] == default_value[2];
  }
  if (declared_input->getType() == "boolean") {
    bool value = false;
    return input.Get(&value, pxr::UsdTimeCode::Default()) && value == declared_value->asA<bool>();
  }
  return false;
#endif
}

/* Real, verified against the bundled MaterialX 1.39
 * libraries/stdlib/stdlib_defs.mtlx ND_surface_unlit nodedef: the only five
 * inputs it declares (emission, emission_color, transmission,
 * transmission_color, opacity). surface_unlit is NOT an OpenPBR synonym --
 * it is a minimal emission/transmission surface with its own semantics
 * (see libraries/stdlib/genosl/mx_surface_unlit.osl, the reference
 * implementation this lowerer mirrors). */
bool is_supported_surface_unlit_input(const string &name)
{
  return name == "emission" || name == "emission_color" || name == "transmission" ||
         name == "transmission_color" || name == "opacity";
}

/* Real, verified against the bundled MaterialX 1.39
 * libraries/bxdf/usd_preview_surface.mtlx ND_UsdPreviewSurface_surfaceshader
 * nodedef: all 14 real inputs it declares. diffuseColor, metallic,
 * roughness, clearcoat, clearcoatRoughness, ior, and emissiveColor are
 * lowered to real Cycles Principled BSDF equivalents (connectable); the
 * rest (useSpecularWorkflow, specularColor, opacity, opacityMode,
 * opacityThreshold, normal, displacement, occlusion) are admitted here as
 * "known" real inputs but are further restricted below to their inert
 * default value, since none has a faithful Cycles equivalent yet. */
bool is_supported_usd_preview_surface_input(const string &name)
{
  return name == "diffuseColor" || name == "emissiveColor" || name == "useSpecularWorkflow" ||
         name == "specularColor" || name == "metallic" || name == "roughness" ||
         name == "clearcoat" || name == "clearcoatRoughness" || name == "opacity" ||
         name == "opacityMode" || name == "opacityThreshold" || name == "ior" ||
         name == "normal" || name == "displacement" || name == "occlusion";
}

/* Real, verified against the bundled MaterialX 1.39
 * libraries/bxdf/gltf_pbr.mtlx ND_gltf_pbr_surfaceshader nodedef: all 28
 * real inputs it declares. base_color, metallic, roughness, clearcoat,
 * clearcoat_roughness, ior, emissive, and emissive_strength are lowered to
 * real Cycles Principled BSDF equivalents (connectable); sheen_color and
 * sheen_roughness lower onto Principled sheen as an approximation, refused
 * together with an active clearcoat (layer order) and admitted with active
 * emission as a measured approximation (batch 55); the rest are
 * admitted here as "known" real inputs but are further restricted below --
 * either to their inert default value (normal, tangent, occlusion,
 * transmission, specular, specular_color, alpha, alpha_mode, alpha_cutoff,
 * iridescence, clearcoat_normal, anisotropy_strength), or
 * accepted unconditionally because the real reference nodegraph never
 * wires them to the nodedef's "out" surfaceshader output at all
 * (iridescence_ior, iridescence_thickness, sheen_roughness while
 * sheen_color is inactive, anisotropy_rotation once their gating inputs are forced to their inert
 * default; thickness, attenuation_distance, attenuation_color, which only
 * ever feed a volume closure this surfaceshader-only nodedef never
 * outputs). */
bool is_supported_gltf_pbr_input(const string &name)
{
  return name == "base_color" || name == "metallic" || name == "roughness" || name == "normal" ||
         name == "tangent" || name == "occlusion" || name == "transmission" ||
         name == "specular" || name == "specular_color" || name == "ior" || name == "alpha" ||
         name == "alpha_mode" || name == "alpha_cutoff" || name == "iridescence" ||
         name == "iridescence_ior" || name == "iridescence_thickness" || name == "sheen_color" ||
         name == "sheen_roughness" || name == "clearcoat" || name == "clearcoat_roughness" ||
         name == "clearcoat_normal" || name == "emissive" || name == "emissive_strength" ||
         name == "thickness" || name == "attenuation_distance" || name == "attenuation_color" ||
         name == "anisotropy_strength" || name == "anisotropy_rotation";
}

/* Real, verified against the bundled MaterialX 1.39
 * libraries/bxdf/disney_principled.mtlx ND_disney_principled nodedef: all
 * 14 real inputs it declares. Every one is lowered to a real Cycles
 * Principled BSDF equivalent -- see disney_principled_id's comment in
 * graph.cpp for the field-by-field mapping (and the two inputs,
 * specularTint and sheenTint, that need a real color MixNode rather than a
 * 1:1 socket correspondence). Unlike gltf_pbr/UsdPreviewSurface, no field
 * of this nodedef is admitted-but-inert -- ND_disney_principled has no
 * inputs this delivery phase leaves unmodeled. */
bool is_supported_disney_principled_input(const string &name)
{
  return name == "baseColor" || name == "metallic" || name == "roughness" ||
         name == "anisotropic" || name == "specular" || name == "specularTint" ||
         name == "sheen" || name == "sheenTint" || name == "clearcoat" ||
         name == "clearcoatGloss" || name == "specTrans" || name == "ior" ||
         name == "subsurface" || name == "subsurfaceDistance";
}

bool is_supported_standard_surface_input(const string &name)
{
  return name == "base" || name == "base_color" || name == "diffuse_roughness" ||
         name == "metalness" || name == "specular" || name == "specular_color" ||
         name == "specular_roughness" || name == "specular_IOR" || name == "specular_anisotropy" ||
         name == "specular_rotation" || name == "transmission" || name == "transmission_color" ||
         name == "subsurface" || name == "subsurface_radius" || name == "subsurface_scale" ||
         name == "subsurface_anisotropy" || name == "sheen" || name == "sheen_color" ||
         name == "sheen_roughness" || name == "coat" || name == "coat_color" ||
         name == "coat_roughness" || name == "coat_IOR" || name == "coat_affect_color" ||
         name == "thin_film_thickness" || name == "thin_film_IOR" || name == "emission" ||
         name == "emission_color" || name == "opacity" || name == "thin_walled" ||
         name == "normal" || name == "coat_normal" || name == "tangent" ||
         /* Real ND_standard_surface_surfaceshader_100 inputs admitted only
          * at their inert real default value -- see the comment where these
          * are checked with require_default_float/require_default_color3
          * above. */
         name == "transmission_depth" || name == "transmission_scatter" ||
         name == "transmission_scatter_anisotropy" || name == "transmission_dispersion" ||
         name == "transmission_extra_roughness" || name == "subsurface_color" ||
         name == "coat_anisotropy" || name == "coat_rotation" || name == "coat_affect_roughness";
}

bool read_boolean_terminal_input(const pxr::UsdShadeShader &surface,
                                 const char *input_name,
                                 Node *node,
                                 bool *has_supported_input,
                                 string *error_message)
{
  const pxr::UsdShadeInput input = surface.GetInput(pxr::TfToken(input_name));
  pxr::VtValue fallback;
  if (standard_surface_default_value(surface, input_name, &fallback)) {
    bool use_default;
    if (!inspect_standard_surface_default_input(
            input, pxr::SdfValueTypeNames->Bool, input_name, &use_default, error_message))
      return false;
    if (use_default) {
      node->int_inputs[input_name] = fallback.Get<bool>() ? 1 : 0;
      *has_supported_input = true;
      return true;
    }
  }
  if (!input) {
    return true;
  }
  if (input.GetTypeName() != pxr::SdfValueTypeNames->Bool || input.HasConnectedSource()) {
    set_error(error_message, string("standard_surface ") + input_name + " must be a literal bool");
    return false;
  }
  bool value;
  if (!input.Get(&value)) {
    set_error(error_message, string("standard_surface ") + input_name + " has no bool value");
    return false;
  }
  node->int_inputs[input_name] = value ? 1 : 0;
  *has_supported_input = true;
  return true;
}

bool read_vector3_terminal_input(const pxr::UsdShadeShader &surface,
                                 const char *input_name,
                                 Graph *graph,
                                 Node *node,
                                 bool *has_supported_input,
                                 std::unordered_map<string, string> *emitted_normalmap_shaders,
                                 string *error_message)
{
  const pxr::UsdShadeInput input = surface.GetInput(pxr::TfToken(input_name));
  if (!input) {
    return true;
  }
  const bool vector_type = input.GetTypeName() == pxr::SdfValueTypeNames->Float3 ||
                           input.GetTypeName() == pxr::SdfValueTypeNames->Vector3f;
  if (!vector_type) {
    set_error(error_message,
              string("standard_surface ") + input_name + " must have float3 or vector3f type");
    return false;
  }
  /* A declared but unvalued geometry port retains the NodeDef's Nworld/Tworld
   * default. Resolve connections: an authored empty list is a legal disconnect
   * that hides weaker sources, whereas a nonempty dangling path is an error. */
  const pxr::UsdAttribute attr = input.GetAttr();
  pxr::SdfPathVector connections;
  attr.GetConnections(&connections);
  if (!attr.HasAuthoredValueOpinion() && connections.empty()) {
    return true;
  }
  if (attr.GetNumTimeSamples() != 0) {
    set_error(error_message,
              string("standard_surface ") + input_name + " does not support time samples");
    return false;
  }
  if (!connections.empty() && !input.HasConnectedSource()) {
    set_error(error_message,
              string("standard_surface ") + input_name + " has no valid connected source");
    return false;
  }
  if (input.HasConnectedSource()) {
    Link source;
    pxr::UsdShadeShader connected;
    if (!connected_shader(input, nullptr, &connected, error_message)) {
      return false;
    }
    pxr::TfToken connected_id;
    if (!connected.GetShaderId(&connected_id)) {
      set_error(error_message, "standard_surface normal source has no MaterialX node ID");
      return false;
    }
    /* Batch 36: ND_hextilednormalmap_vector3 (world shading normal) through
     * the general vector3 reader, as for OpenPBR geometry_normal. */
    std::unordered_set<string> active_vector_shaders;
    const bool ok =
        connected_id == pxr::TfToken(bump_vector3_id) ?
            read_default_basis_bump_output(
                input, graph, &source, emitted_normalmap_shaders, error_message) :
        connected_id == pxr::TfToken(hextilednormalmap_vector3_id) ?
            read_vector3_output(input, graph, &source, &active_vector_shaders, 0, error_message) :
            read_normalmap_output(input, graph, &source, emitted_normalmap_shaders, error_message);
    if (!ok) {
      return false;
    }
    node->links[input_name] = source;
  }
  else {
    pxr::GfVec3f value;
    if (!input.Get(&value)) {
      set_error(error_message, string("standard_surface ") + input_name + " has no float3 value");
      return false;
    }
    node->vector3_inputs[input_name] = make_float3(value[0], value[1], value[2]);
  }
  *has_supported_input = true;
  return true;
}

/** Reject a real, admitted-but-out-of-scope input unless it is either
 *  unauthored/absent or authored with exactly its real nodedef default
 *  value (and not connected) -- the same "literal-default-only" delivery
 *  boundary already established for ND_surface_unlit's transmission/opacity,
 *  generalized here since ND_UsdPreviewSurface_surfaceshader and
 *  ND_gltf_pbr_surfaceshader each have several such inert-in-scope fields. */
bool require_default_float(const pxr::UsdShadeShader &surface,
                           const char *input_name,
                           const float default_value,
                           const char *model_name,
                           string *error_message)
{
  const pxr::UsdShadeInput input = surface.GetInput(pxr::TfToken(input_name));
  pxr::VtValue fallback;
  if (standard_surface_default_value(surface, input_name, &fallback)) {
    bool use_default;
    if (!inspect_standard_surface_default_input(
            input, pxr::SdfValueTypeNames->Float, input_name, &use_default, error_message))
      return false;
    if (use_default) {
      /* Retain literal-default-only restrictions below for authored/connected inputs. */
      return true;
    }
  }
  if (!input) {
    return true;
  }
  if (input.GetTypeName() != pxr::SdfValueTypeNames->Float || input.HasConnectedSource()) {
    set_error(error_message,
              string(model_name) + " " + input_name +
                  " has no direct Cycles equivalent when connected (literal default only in "
                  "this delivery phase)");
    return false;
  }
  float value;
  if (!input.Get(&value) || value != default_value) {
    set_error(error_message,
              string(model_name) + " " + input_name +
                  " has no direct Cycles equivalent for a non-default value in this delivery "
                  "phase");
    return false;
  }
  return true;
}

bool require_default_int(const pxr::UsdShadeShader &surface,
                         const char *input_name,
                         const int default_value,
                         const char *model_name,
                         string *error_message)
{
  const pxr::UsdShadeInput input = surface.GetInput(pxr::TfToken(input_name));
  if (!input) {
    return true;
  }
  if (input.GetTypeName() != pxr::SdfValueTypeNames->Int || input.HasConnectedSource()) {
    set_error(error_message,
              string(model_name) + " " + input_name +
                  " has no direct Cycles equivalent when connected (literal default only in "
                  "this delivery phase)");
    return false;
  }
  int value;
  if (!input.Get(&value) || value != default_value) {
    set_error(error_message,
              string(model_name) + " " + input_name +
                  " has no direct Cycles equivalent for a non-default value in this delivery "
                  "phase");
    return false;
  }
  return true;
}

bool require_default_vector3(const pxr::UsdShadeShader &surface,
                             const char *input_name,
                             const pxr::GfVec3f &default_value,
                             const char *model_name,
                             string *error_message)
{
  const pxr::UsdShadeInput input = surface.GetInput(pxr::TfToken(input_name));
  if (!input) {
    return true;
  }
  /* ND_UsdPreviewSurface_surfaceshader declares normal as MaterialX vector3,
   * which the MaterialX->USD conversion authors as vector3f; USD's own
   * UsdPreviewSurface spells it normal3f and older documents float3. All
   * three hold a GfVec3f literal. */
  const pxr::SdfValueTypeName type = input.GetTypeName();
  if ((type != pxr::SdfValueTypeNames->Float3 && type != pxr::SdfValueTypeNames->Vector3f &&
       type != pxr::SdfValueTypeNames->Normal3f) ||
      input.HasConnectedSource())
  {
    set_error(error_message,
              string(model_name) + " " + input_name +
                  " has no direct Cycles equivalent when connected (literal default only in "
                  "this delivery phase)");
    return false;
  }
  pxr::GfVec3f value;
  if (!input.Get(&value) || value != default_value) {
    set_error(error_message,
              string(model_name) + " " + input_name +
                  " has no direct Cycles equivalent for a non-default value in this delivery "
                  "phase");
    return false;
  }
  return true;
}

/** Like require_default_vector3, but for a color3 input: admits it only
 *  when absent or an unconnected Color3f literal equal to default_value;
 *  a connected, mistyped or non-default input is rejected as out of
 *  scope. */
bool require_default_color3(const pxr::UsdShadeShader &surface,
                            const char *input_name,
                            const pxr::GfVec3f &default_value,
                            const char *model_name,
                            string *error_message)
{
  const pxr::UsdShadeInput input = surface.GetInput(pxr::TfToken(input_name));
  pxr::VtValue fallback;
  if (standard_surface_default_value(surface, input_name, &fallback)) {
    bool use_default;
    if (!inspect_standard_surface_default_input(
            input, pxr::SdfValueTypeNames->Color3f, input_name, &use_default, error_message))
      return false;
    if (use_default) {
      /* Retain literal-default-only restrictions below for authored/connected inputs. */
      return true;
    }
  }
  if (!input) {
    return true;
  }
  if (input.GetTypeName() != pxr::SdfValueTypeNames->Color3f || input.HasConnectedSource()) {
    set_error(error_message,
              string(model_name) + " " + input_name +
                  " has no direct Cycles equivalent when connected (literal default only in "
                  "this delivery phase)");
    return false;
  }
  pxr::GfVec3f value;
  if (!input.Get(&value) || value != default_value) {
    set_error(error_message,
              string(model_name) + " " + input_name +
                  " has no direct Cycles equivalent for a non-default value in this delivery "
                  "phase");
    return false;
  }
  return true;
}

/** Like require_default_vector3, but for the real gltf_pbr inputs (normal,
 *  tangent, clearcoat_normal) that declare no literal "value" default at
 *  all -- only a `defaultgeomprop` (the real nodedef falls back to reading
 *  the named geometry primvar, e.g. Nworld/Tworld, when unconnected). An
 *  unconnected input of this kind is exactly Cycles' own default behavior
 *  (no override -- use the true shading normal/tangent), so there is no
 *  literal value to compare against; only a connected source is rejected
 *  as out of scope. */
bool require_unconnected_vector3(const pxr::UsdShadeShader &surface,
                                 const char *input_name,
                                 const char *model_name,
                                 string *error_message)
{
  const pxr::UsdShadeInput input = surface.GetInput(pxr::TfToken(input_name));
  if (!input) {
    return true;
  }
  if (input.HasConnectedSource()) {
    set_error(error_message,
              string(model_name) + " " + input_name +
                  " has no direct Cycles equivalent when connected in this delivery phase");
    return false;
  }
  return true;
}

/* Batch 54 (b85x gltf normal:L_probe): ND_gltf_pbr_surfaceshader `normal` and
 * `clearcoat_normal` (defaultgeomprop Nworld, world space) were admitted and ignored.
 * A declared, unvalued port keeps Nworld; a connection stays refused (above); a literal
 * is read into vector3_inputs and lowered onto Principled Normal / Coat Normal. Cycles
 * normalizes a closure normal and MaterialX 1.39.4 gltf_pbr does not, so only a finite
 * unit-length literal (|len - 1| <= 1e-4) is admitted; others are refused by name. */
bool read_gltf_pbr_literal_normal(const pxr::UsdShadeShader &surface,
                                  const char *input_name,
                                  Node *node,
                                  string *error_message)
{
  if (!require_unconnected_vector3(surface, input_name, "gltf_pbr", error_message)) {
    return false;
  }
  const pxr::UsdShadeInput input = surface.GetInput(pxr::TfToken(input_name));
  if (!input || !input.GetAttr().HasAuthoredValue()) {
    return true;
  }
  if (!is_usd_vector3_type(input.GetTypeName())) {
    set_error(error_message, string("gltf_pbr ") + input_name + " must be a vector3");
    return false;
  }
  pxr::GfVec3f value;
  if (!input.Get(&value)) {
    set_error(error_message, string("gltf_pbr ") + input_name + " literal could not be read");
    return false;
  }
  const double length = std::sqrt(double(value[0]) * value[0] + double(value[1]) * value[1] +
                                  double(value[2]) * value[2]);
  if (!std::isfinite(value[0]) || !std::isfinite(value[1]) || !std::isfinite(value[2]) ||
      !std::isfinite(length) || std::fabs(length - 1.0) > 1e-4)
  {
    set_error(error_message,
              string("gltf_pbr ") + input_name +
                  " literal must be a finite unit-length world-space vector: Cycles normalizes "
                  "closure normals, the MaterialX reference does not (refused, not "
                  "approximated)");
    return false;
  }
  node->vector3_inputs[input_name] = make_float3(value[0], value[1], value[2]);
  return true;
}

/* --- Generic <surface> closure-graph readers --- */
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
    set_error(error_message, string(nodedef) + " input '" + input_name + "' must be a float");
    return false;
  }
  if (string(nodedef) == burley_diffuse_bsdf_id && !input.GetAttr().HasAuthoredValueOpinion() &&
      composed_connection_count(input.GetAttr()) == 0)
  {
    return true;
  }
  if (input.HasConnectedSource()) {
    Link source;
    std::unordered_set<string> active_shaders;
    if (!read_float_output(input,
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
    set_error(error_message,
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
    set_error(error_message, string(nodedef) + " input '" + input_name + "' must be a color3f");
    return false;
  }
  if (string(nodedef) == burley_diffuse_bsdf_id && !input.GetAttr().HasAuthoredValueOpinion() &&
      composed_connection_count(input.GetAttr()) == 0)
  {
    return true;
  }
  if (input.HasConnectedSource()) {
    Link source;
    std::unordered_set<string> active_shaders;
    if (!read_color_output(input,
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
    set_error(error_message,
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
  if (!is_usd_vector3_type(input.GetTypeName())) {
    set_error(error_message, string(nodedef) + " input '" + input_name + "' must be a vector3");
    return false;
  }
  // A declared, unvalued Nworld/Tworld port retains its MaterialX geometry default.
  if (!input.GetAttr().HasAuthoredValueOpinion() &&
      composed_connection_count(input.GetAttr()) == 0)
  {
    return true;
  }
  if (input.HasConnectedSource()) {
    Link source;
    std::unordered_set<string> active_shaders;
    if (!read_vector3_output(input, graph, &source, &active_shaders, 0, error_message)) {
      return false;
    }
    node->links[input_name] = source;
    return true;
  }
  pxr::GfVec3f value;
  if (!input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
      !std::isfinite(value[2]))
  {
    set_error(error_message,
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
    set_error(error_message,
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
      set_error(error_message,
                prefix + "input '" + lobe +
                    "' must be one vector2 connection to an ND_chiang_hair_roughness output");
      return false;
    }
    const pxr::UsdShadeOutput resolved_output = shader.GetOutput(output_name);
    if (!resolved_output || resolved_output.GetTypeName() != pxr::SdfValueTypeNames->Float2) {
      set_error(error_message,
                prefix + "input '" + lobe + "' must connect to a vector2 (float2) output");
      return false;
    }
    if (output_name.GetString() != lobe) {
      set_error(error_message,
                prefix + "input '" + lobe + "' must connect to output '" + lobe + "', not '" +
                    output_name.GetString() + "'");
      return false;
    }
    if (roughness_shader && roughness_shader.GetPath() != shader.GetPath()) {
      set_error(error_message, prefix + "roughness_R/TT/TRT must all come from the same node");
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
        set_error(error_message,
                  prefix + "requires a literal '" + name +
                      "' (a computed value cannot be proven to stay inside the exact subset)");
        return false;
      }
      if (!literal.HasAuthoredValue()) {
        /* An unvalued interface input's default is the enclosing graph's, which is not
         * provably this nodedef's default: refuse rather than guess. */
        set_error(error_message,
                  prefix + "requires a literal '" + name +
                      "' (connected to an interface input without a value)");
        return false;
      }
      attribute = literal;
    }
    if (attribute.GetTypeName() != pxr::SdfValueTypeNames->Float) {
      set_error(error_message, prefix + "input '" + name + "' must be a float");
      return false;
    }
    if (!attribute.HasAuthoredValue()) {
      return true;
    }
    if (!attribute.Get(value) || !std::isfinite(*value)) {
      set_error(error_message, prefix + "requires a literal finite '" + name + "'");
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
    set_error(error_message,
              prefix + "scale_TT must be 0.5: Cycles fixes the TT variance at 0.25 R");
    return false;
  }
  if (scale_trt != 2.0f) {
    set_error(error_message,
              prefix + "scale_TRT must be 2.0: Cycles fixes the TRT variance at 4 R");
    return false;
  }
  for (const pxr::UsdShadeInput &input : roughness_shader.GetInputs()) {
    const string name = input.GetBaseName().GetString();
    if (name != "longitudinal" && name != "azimuthal" && name != "scale_TT" && name != "scale_TRT")
    {
      set_error(error_message, prefix + "unknown input '" + name + "'");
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
    set_error(error_message,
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
    set_error(error_message,
              string(nodedef) + " input '" + input_name +
                  "' must be a literal vector2 in this delivery phase");
    return false;
  }
  pxr::GfVec2f value;
  if (!input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1])) {
    set_error(error_message,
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
    set_error(error_message,
              string(nodedef) + " input '" + input_name + "' must be a literal string");
    return false;
  }
  string value;
  if (!input.Get(&value)) {
    set_error(error_message, string(nodedef) + " input '" + input_name + "' has no string value");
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
    set_error(error_message,
              string(nodedef) + " input '" + input_name + "' must be a literal boolean");
    return false;
  }
  bool value = false;
  if (!input.Get(&value)) {
    set_error(error_message,
              string(nodedef) + " input '" + input_name + "' must have a boolean value");
    return false;
  }
  node->int_inputs[input_name] = value ? 1 : 0;
  return true;
}

enum class SurfaceClosureKind {
  BSDF,
  EDF,
};

const char *surface_closure_kind_name(const SurfaceClosureKind kind)
{
  return kind == SurfaceClosureKind::BSDF ? "BSDF" : "EDF";
}

bool is_lama_leaf_bsdf(const string &nodedef)
{
  return nodedef == lama_diffuse_id || nodedef == lama_translucent_id || nodedef == lama_sss_id ||
         nodedef == lama_sheen_id || nodedef == lama_conductor_id ||
         nodedef == lama_iridescence_id;
}

bool require_lama_default_float_input(const pxr::UsdShadeShader &shader,
                                      const char *nodedef,
                                      const char *input_name,
                                      const float default_value,
                                      string *error_message)
{
  const pxr::UsdShadeInput input = shader.GetInput(pxr::TfToken(input_name));
  if (!input) {
    return true;
  }
  if (input.GetTypeName() != pxr::SdfValueTypeNames->Float || input.HasConnectedSource()) {
    set_error(error_message,
              string(nodedef) + " input '" + input_name +
                  "' has no direct Cycles equivalent when connected");
    return false;
  }
  float value;
  if (!input.Get(&value) || value != default_value) {
    set_error(error_message,
              string(nodedef) + " input '" + input_name +
                  "' has no direct Cycles equivalent for a non-default value");
    return false;
  }
  return true;
}

bool require_lama_default_integer_input(const pxr::UsdShadeShader &shader,
                                        const char *nodedef,
                                        const char *input_name,
                                        const int default_value,
                                        string *error_message)
{
  const pxr::UsdShadeInput input = shader.GetInput(pxr::TfToken(input_name));
  if (!input) {
    return true;
  }
  if (input.GetTypeName() != pxr::SdfValueTypeNames->Int || input.HasConnectedSource()) {
    set_error(error_message,
              string(nodedef) + " input '" + input_name + "' must be a literal integer default");
    return false;
  }
  int value;
  if (!input.Get(&value) || value != default_value) {
    set_error(error_message,
              string(nodedef) + " input '" + input_name +
                  "' has no direct Cycles equivalent for a non-default value");
    return false;
  }
  return true;
}

bool require_lama_default_color_input(const pxr::UsdShadeShader &shader,
                                      const char *nodedef,
                                      const char *input_name,
                                      const float3 default_value,
                                      string *error_message)
{
  const pxr::UsdShadeInput input = shader.GetInput(pxr::TfToken(input_name));
  if (!input) {
    return true;
  }
  if (input.GetTypeName() != pxr::SdfValueTypeNames->Color3f || input.HasConnectedSource()) {
    set_error(error_message,
              string(nodedef) + " input '" + input_name + "' must be a literal color3f default");
    return false;
  }
  pxr::GfVec3f value;
  if (!input.Get(&value) || value[0] != default_value.x || value[1] != default_value.y ||
      value[2] != default_value.z)
  {
    set_error(error_message,
              string(nodedef) + " input '" + input_name +
                  "' has no direct Cycles equivalent for a non-default value");
    return false;
  }
  return true;
}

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
  /* Batch 11: an absent or unconnected EDF operand of a combinator is
   * MaterialX's empty EDF (value ""), i.e. no emission. Lower it as an exact
   * zero-color ND_uniform_edf. An authored non-empty token stays refused. */
  if (expected_kind == SurfaceClosureKind::EDF &&
      (!input || (input.GetTypeName() == pxr::SdfValueTypeNames->Token &&
                  !input.HasConnectedSource() && composed_connection_count(input.GetAttr()) == 0)))
  {
    pxr::TfToken literal;
    if (!input || !input.GetAttr().HasAuthoredValueOpinion() ||
        (input.Get(&literal) && literal.IsEmpty()))
    {
      Node zero;
      const string base_name = input ? input.GetPrim().GetName().GetString() + "." +
                                           input.GetBaseName().GetString() :
                                       string("empty_edf");
      zero.name = unique_node_name(*graph, base_name + ".empty_edf", base_name + ".empty_edf");
      zero.nodedef = uniform_edf_id;
      zero.color3_inputs["color"] = make_float3(0.0f, 0.0f, 0.0f);
      zero.outputs["out"] = Type::SurfaceShader;
      *result = {zero.name, "out", Type::SurfaceShader};
      graph->nodes.push_back(std::move(zero));
      return true;
    }
  }
  if (!input) {
    set_error(error_message,
              string("ND_surface requires a connected ") +
                  surface_closure_kind_name(expected_kind) + " closure input");
    return false;
  }
  if (input.GetTypeName() != pxr::SdfValueTypeNames->Token) {
    set_error(error_message, "ND_surface closure input must be a token");
    return false;
  }
  if (!input.HasConnectedSource()) {
    set_error(error_message,
              string("ND_surface requires a connected ") +
                  surface_closure_kind_name(expected_kind) + " closure input");
    return false;
  }

  pxr::UsdShadeShader closure;
  if (!connected_shader(input, nullptr, &closure, error_message)) {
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
    set_error(error_message, "MaterialX surface closure graph connection is cyclic");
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
    set_error(error_message,
              "ND_surface closure input has no direct Cycles equivalent: " + nodedef +
                  " cannot lower as " + surface_closure_kind_name(expected_kind));
    return finish(false);
  }

  Node closure_node;
  closure_node.name = unique_node_name(
      *graph, closure.GetPrim().GetName().GetString(), closure.GetPath().GetString());
  closure_node.nodedef = nodedef;
  closure_node.outputs["out"] = Type::SurfaceShader;
  if (closure_node.nodedef == oren_nayar_diffuse_bsdf_id ||
      closure_node.nodedef == burley_diffuse_bsdf_id)
  {
    if (!read_surface_float_input(closure,
                                  closure_node.nodedef.c_str(),
                                  "weight",
                                  graph,
                                  &closure_node,
                                  emitted_float_shaders,
                                  emitted_color4_shaders,
                                  error_message) ||
        !read_surface_color_input(closure,
                                  closure_node.nodedef.c_str(),
                                  "color",
                                  graph,
                                  &closure_node,
                                  emitted_float_shaders,
                                  emitted_color4_shaders,
                                  error_message) ||
        !read_surface_float_input(closure,
                                  closure_node.nodedef.c_str(),
                                  "roughness",
                                  graph,
                                  &closure_node,
                                  emitted_float_shaders,
                                  emitted_color4_shaders,
                                  error_message) ||
        !read_surface_vector3_input(closure,
                                    closure_node.nodedef.c_str(),
                                    "normal",
                                    graph,
                                    &closure_node,
                                    error_message) ||
        (closure_node.nodedef == oren_nayar_diffuse_bsdf_id &&
         !read_surface_boolean_input(closure,
                                     closure_node.nodedef.c_str(),
                                     "energy_compensation",
                                     &closure_node,
                                     error_message)))
    {
      return finish(false);
    }
    for (const pxr::UsdShadeInput &closure_input : closure.GetInputs()) {
      const string name = closure_input.GetBaseName().GetString();
      if (name != "weight" && name != "color" && name != "roughness" && name != "normal" &&
          (name != "energy_compensation" || closure_node.nodedef == burley_diffuse_bsdf_id))
      {
        set_error(error_message,
                  closure_node.nodedef + " has no direct Cycles equivalent: " + name);
        return finish(false);
      }
    }
  }
  else if (closure_node.nodedef == translucent_bsdf_id || closure_node.nodedef == sheen_bsdf_id ||
           closure_node.nodedef == subsurface_bsdf_id ||
           closure_node.nodedef == conductor_bsdf_id || closure_node.nodedef == dielectric_bsdf_id)
  {
    /* Real pbrlib BSDF leaves, verified against MaterialX 1.39
     * libraries/pbrlib/pbrlib_defs.mtlx and its genosl implementations:
     * translucent -> translucent_bsdf(normal,color); sheen -> sheen_bsdf
     * (mode="zeltner" exact, mode="conty_kulla"/default approximated -- both map to Cycles'
     * SheenBsdfNode); subsurface -> subsurface_bssrdf; conductor ->
     * conductor_bsdf/MetallicBsdfNode physical-conductor; dielectric ->
     * dielectric_bsdf/GlassBsdfNode for the explicit scatter_mode="RT" case.
     * Unsupported sibling closures (generalized
     * Schlick, Chiang hair, layer, conical/measured/generalized EDF) remain
     * absent from surface_closure_kind() and fail closed by name. */
    const char *id = closure_node.nodedef.c_str();
    if (!read_surface_float_input(closure,
                                  id,
                                  "weight",
                                  graph,
                                  &closure_node,
                                  emitted_float_shaders,
                                  emitted_color4_shaders,
                                  error_message))
    {
      return finish(false);
    }
    if (closure_node.nodedef == translucent_bsdf_id || closure_node.nodedef == sheen_bsdf_id ||
        closure_node.nodedef == subsurface_bsdf_id)
    {
      if (!read_surface_color_input(closure,
                                    id,
                                    "color",
                                    graph,
                                    &closure_node,
                                    emitted_float_shaders,
                                    emitted_color4_shaders,
                                    error_message))
      {
        return finish(false);
      }
    }
    if (closure_node.nodedef == sheen_bsdf_id) {
      if (!read_surface_float_input(closure,
                                    id,
                                    "roughness",
                                    graph,
                                    &closure_node,
                                    emitted_float_shaders,
                                    emitted_color4_shaders,
                                    error_message) ||
          !read_surface_string_literal_input(closure, id, "mode", &closure_node, error_message))
      {
        return finish(false);
      }
    }
    if (closure_node.nodedef == subsurface_bsdf_id) {
      if (!read_surface_color_input(closure,
                                    id,
                                    "radius",
                                    graph,
                                    &closure_node,
                                    emitted_float_shaders,
                                    emitted_color4_shaders,
                                    error_message) ||
          !read_surface_float_input(closure,
                                    id,
                                    "anisotropy",
                                    graph,
                                    &closure_node,
                                    emitted_float_shaders,
                                    emitted_color4_shaders,
                                    error_message))
      {
        return finish(false);
      }
    }
    if (closure_node.nodedef == conductor_bsdf_id) {
      if (!read_surface_color_input(closure,
                                    id,
                                    "ior",
                                    graph,
                                    &closure_node,
                                    emitted_float_shaders,
                                    emitted_color4_shaders,
                                    error_message) ||
          !read_surface_color_input(closure,
                                    id,
                                    "extinction",
                                    graph,
                                    &closure_node,
                                    emitted_float_shaders,
                                    emitted_color4_shaders,
                                    error_message) ||
          !read_surface_vector2_literal_input(
              closure, id, "roughness", &closure_node, error_message) ||
          !read_surface_float_input(closure,
                                    id,
                                    "thinfilm_thickness",
                                    graph,
                                    &closure_node,
                                    emitted_float_shaders,
                                    emitted_color4_shaders,
                                    error_message) ||
          !read_surface_float_input(closure,
                                    id,
                                    "thinfilm_ior",
                                    graph,
                                    &closure_node,
                                    emitted_float_shaders,
                                    emitted_color4_shaders,
                                    error_message) ||
          !read_surface_string_literal_input(
              closure, id, "distribution", &closure_node, error_message))
      {
        return finish(false);
      }
    }
    if (closure_node.nodedef == dielectric_bsdf_id) {
      if (!read_surface_color_input(closure,
                                    id,
                                    "tint",
                                    graph,
                                    &closure_node,
                                    emitted_float_shaders,
                                    emitted_color4_shaders,
                                    error_message) ||
          !read_surface_float_input(closure,
                                    id,
                                    "ior",
                                    graph,
                                    &closure_node,
                                    emitted_float_shaders,
                                    emitted_color4_shaders,
                                    error_message) ||
          !read_surface_vector2_literal_input(
              closure, id, "roughness", &closure_node, error_message) ||
          !read_surface_float_input(closure,
                                    id,
                                    "thinfilm_thickness",
                                    graph,
                                    &closure_node,
                                    emitted_float_shaders,
                                    emitted_color4_shaders,
                                    error_message) ||
          !read_surface_float_input(closure,
                                    id,
                                    "thinfilm_ior",
                                    graph,
                                    &closure_node,
                                    emitted_float_shaders,
                                    emitted_color4_shaders,
                                    error_message) ||
          !read_surface_string_literal_input(
              closure, id, "distribution", &closure_node, error_message) ||
          !read_surface_string_literal_input(
              closure, id, "scatter_mode", &closure_node, error_message))
      {
        return finish(false);
      }
    }
    if (!read_surface_vector3_input(closure, id, "normal", graph, &closure_node, error_message)) {
      return finish(false);
    }
    if (closure_node.nodedef == conductor_bsdf_id || closure_node.nodedef == dielectric_bsdf_id) {
      if (!read_surface_vector3_input(closure, id, "tangent", graph, &closure_node, error_message))
      {
        return finish(false);
      }
    }
    for (const pxr::UsdShadeInput &closure_input : closure.GetInputs()) {
      const string name = closure_input.GetBaseName().GetString();
      if (name != "weight" && name != "color" && name != "roughness" && name != "normal" &&
          name != "mode" && name != "radius" && name != "anisotropy" && name != "ior" &&
          name != "extinction" && name != "thinfilm_thickness" && name != "thinfilm_ior" &&
          name != "tangent" && name != "distribution" &&
          !(closure_node.nodedef == dielectric_bsdf_id && name == "tint") &&
          name != "scatter_mode")
      {
        set_error(error_message,
                  closure_node.nodedef + " has no direct Cycles equivalent: " + name);
        return finish(false);
      }
    }
  }
  else if (closure_node.nodedef == generalized_schlick_bsdf_id) {
    /* pbrlib generalized_schlick_bsdf. Every input is read as authored;
     * graph.cpp validate() admits only the exact Cycles F82-tint conductor
     * subset (literal color0/color82, color90 = 1, exponent = 5,
     * scatter_mode R, no thin film). */
    const char *id = generalized_schlick_bsdf_id;
    if (!read_surface_float_input(closure,
                                  id,
                                  "weight",
                                  graph,
                                  &closure_node,
                                  emitted_float_shaders,
                                  emitted_color4_shaders,
                                  error_message) ||
        !read_surface_color_input(closure,
                                  id,
                                  "color0",
                                  graph,
                                  &closure_node,
                                  emitted_float_shaders,
                                  emitted_color4_shaders,
                                  error_message) ||
        !read_surface_color_input(closure,
                                  id,
                                  "color82",
                                  graph,
                                  &closure_node,
                                  emitted_float_shaders,
                                  emitted_color4_shaders,
                                  error_message) ||
        !read_surface_color_input(closure,
                                  id,
                                  "color90",
                                  graph,
                                  &closure_node,
                                  emitted_float_shaders,
                                  emitted_color4_shaders,
                                  error_message) ||
        !read_surface_float_input(closure,
                                  id,
                                  "exponent",
                                  graph,
                                  &closure_node,
                                  emitted_float_shaders,
                                  emitted_color4_shaders,
                                  error_message) ||
        !read_surface_vector2_literal_input(
            closure, id, "roughness", &closure_node, error_message) ||
        !read_surface_float_input(closure,
                                  id,
                                  "thinfilm_thickness",
                                  graph,
                                  &closure_node,
                                  emitted_float_shaders,
                                  emitted_color4_shaders,
                                  error_message) ||
        !read_surface_float_input(closure,
                                  id,
                                  "thinfilm_ior",
                                  graph,
                                  &closure_node,
                                  emitted_float_shaders,
                                  emitted_color4_shaders,
                                  error_message) ||
        !read_surface_vector3_input(closure, id, "normal", graph, &closure_node, error_message) ||
        !read_surface_vector3_input(closure, id, "tangent", graph, &closure_node, error_message) ||
        !read_surface_string_literal_input(
            closure, id, "distribution", &closure_node, error_message) ||
        !read_surface_string_literal_input(
            closure, id, "scatter_mode", &closure_node, error_message))
    {
      return finish(false);
    }
    for (const pxr::UsdShadeInput &closure_input : closure.GetInputs()) {
      const string name = closure_input.GetBaseName().GetString();
      if (name != "weight" && name != "color0" && name != "color82" && name != "color90" &&
          name != "exponent" && name != "roughness" && name != "thinfilm_thickness" &&
          name != "thinfilm_ior" && name != "normal" && name != "tangent" &&
          name != "distribution" && name != "scatter_mode")
      {
        set_error(error_message, string(id) + " has no direct Cycles equivalent: " + name);
        return finish(false);
      }
    }
  }
  else if (closure_node.nodedef == chiang_hair_bsdf_id) {
    /* Cycles' Principled Hair BSDF has no Normal input (its fiber frame comes from
     * the curve tangent), so a connected `normal` has nothing to drive. Refuse it by
     * name here instead of letting it reach lower(). A literal normal stays admitted
     * and unused, as before. */
    if (const pxr::UsdShadeInput normal = closure.GetInput(pxr::TfToken("normal"));
        normal && normal.HasConnectedSource())
    {
      set_error(error_message,
                string(chiang_hair_bsdf_id) +
                    " input 'normal' is connected, but Cycles' Principled Hair BSDF has no "
                    "Normal input");
      return finish(false);
    }
    if (!read_chiang_hair_linked_roughness(closure, &closure_node, error_message)) {
      return finish(false);
    }
    if (!read_surface_color_input(closure,
                                  chiang_hair_bsdf_id,
                                  "tint_R",
                                  graph,
                                  &closure_node,
                                  emitted_float_shaders,
                                  emitted_color4_shaders,
                                  error_message) ||
        !read_surface_color_input(closure,
                                  chiang_hair_bsdf_id,
                                  "tint_TT",
                                  graph,
                                  &closure_node,
                                  emitted_float_shaders,
                                  emitted_color4_shaders,
                                  error_message) ||
        !read_surface_color_input(closure,
                                  chiang_hair_bsdf_id,
                                  "tint_TRT",
                                  graph,
                                  &closure_node,
                                  emitted_float_shaders,
                                  emitted_color4_shaders,
                                  error_message) ||
        !read_surface_float_input(closure,
                                  chiang_hair_bsdf_id,
                                  "ior",
                                  graph,
                                  &closure_node,
                                  emitted_float_shaders,
                                  emitted_color4_shaders,
                                  error_message) ||
        (!closure_node.vector2_inputs.contains("roughness_R") &&
         (!read_surface_vector2_literal_input(
              closure, chiang_hair_bsdf_id, "roughness_R", &closure_node, error_message) ||
          !read_surface_vector2_literal_input(
              closure, chiang_hair_bsdf_id, "roughness_TT", &closure_node, error_message) ||
          !read_surface_vector2_literal_input(
              closure, chiang_hair_bsdf_id, "roughness_TRT", &closure_node, error_message))) ||
        !read_surface_float_input(closure,
                                  chiang_hair_bsdf_id,
                                  "cuticle_angle",
                                  graph,
                                  &closure_node,
                                  emitted_float_shaders,
                                  emitted_color4_shaders,
                                  error_message) ||
        !read_surface_vector3_input(closure,
                                    chiang_hair_bsdf_id,
                                    "absorption_coefficient",
                                    graph,
                                    &closure_node,
                                    error_message) ||
        !read_surface_vector3_input(
            closure, chiang_hair_bsdf_id, "normal", graph, &closure_node, error_message) ||
        !read_surface_vector3_input(
            closure, chiang_hair_bsdf_id, "curve_direction", graph, &closure_node, error_message))
    {
      return finish(false);
    }
    for (const pxr::UsdShadeInput &closure_input : closure.GetInputs()) {
      const string name = closure_input.GetBaseName().GetString();
      if (name != "tint_R" && name != "tint_TT" && name != "tint_TRT" && name != "ior" &&
          name != "roughness_R" && name != "roughness_TT" && name != "roughness_TRT" &&
          name != "cuticle_angle" && name != "absorption_coefficient" && name != "normal" &&
          name != "curve_direction")
      {
        set_error(error_message,
                  string(chiang_hair_bsdf_id) + " has no direct Cycles equivalent: " + name);
        return finish(false);
      }
    }
  }
  else if (is_lama_leaf_bsdf(closure_node.nodedef)) {
    /* LAMA leaf nodegraphs verified against MaterialX 1.39
     * libraries/bxdf/lama: diffuse -> oren_nayar with roughness^2*0.5
     * (energyCompensation 1 lowered to Cycles' compensated Oren-Nayar closure as a
     * reviewed approximation; 0 only at roughness 0, where both lobes are Lambert --
     * batch 54); translucent -> translucent_bsdf
     * (roughness/energyCompensation are unused by the real reference graph);
     * sheen -> sheen_bsdf with pow(0.9 * roughness + 0.1, 2); sss ->
     * subsurface_bsdf with radius*sssScale*sssUnitLength. */
    if (closure_node.nodedef == lama_diffuse_id) {
      /* energyCompensation mixes the compensated (fg) and uncompensated (bg)
       * oren_nayar lobes; Cycles' Oren-Nayar closure is the compensated one (see
       * graph.cpp validate()). The literal end points 0 and 1 are admitted (0 only at
       * roughness 0, below); the nodedef default 1 also applies when the value is
       * unauthored. */
      float energy_value = 1.0f;
      const pxr::UsdShadeInput energy = closure.GetInput(pxr::TfToken("energyCompensation"));
      if (energy) {
        if (energy.GetTypeName() != pxr::SdfValueTypeNames->Float || energy.HasConnectedSource()) {
          set_error(error_message,
                    string(lama_diffuse_id) +
                        " requires a literal float energyCompensation (0 or 1)");
          return finish(false);
        }
        if (energy.GetAttr().HasAuthoredValue() &&
            (!energy.Get(&energy_value) || !std::isfinite(energy_value) ||
             (energy_value != 0.0f && energy_value != 1.0f)))
        {
          set_error(error_message,
                    string(lama_diffuse_id) +
                        " energyCompensation must be 0 or 1: a fractional blend of the "
                        "compensated and uncompensated Oren-Nayar lobes is not admitted");
          return finish(false);
        }
      }
      closure_node.inputs["energyCompensation"] = energy_value;
      const pxr::UsdShadeInput roughness = closure.GetInput(pxr::TfToken("roughness"));
      if (roughness) {
        float roughness_value = 0.0f;
        if (roughness.GetTypeName() != pxr::SdfValueTypeNames->Float ||
            roughness.HasConnectedSource() || !roughness.Get(&roughness_value) ||
            !std::isfinite(roughness_value))
        {
          set_error(error_message,
                    string(lama_diffuse_id) +
                        " requires literal finite roughness because its reference graph squares "
                        "the value");
          return finish(false);
        }
        closure_node.inputs["roughness"] = roughness_value;
      }
      /* Batch 54 (b85x P3 E2 == E4): energyCompensation 0 selects the uncompensated
       * oren_nayar lobe, which Cycles does not have (bsdf_oren_nayar.h always adds the
       * multi-scatter term). Both lobes are Lambert at roughness 0 -- the nodedef
       * default -- so 0 is exact there and refused by name everywhere else. */
      if (energy_value == 0.0f && closure_node.inputs.contains("roughness") &&
          closure_node.inputs.at("roughness") != 0.0f)
      {
        set_error(error_message,
                  string(lama_diffuse_id) +
                      " energyCompensation 0 (uncompensated Oren-Nayar) with roughness > 0 has no "
                      "Cycles equivalent: Cycles' Oren-Nayar closure is always energy-compensated "
                      "(refused, not approximated)");
        return finish(false);
      }
      if (!read_surface_color_input(closure,
                                    lama_diffuse_id,
                                    "color",
                                    graph,
                                    &closure_node,
                                    emitted_float_shaders,
                                    emitted_color4_shaders,
                                    error_message) ||
          !read_surface_vector3_input(
              closure, lama_diffuse_id, "normal", graph, &closure_node, error_message))
      {
        return finish(false);
      }
      for (const pxr::UsdShadeInput &closure_input : closure.GetInputs()) {
        const string name = closure_input.GetBaseName().GetString();
        if (name != "color" && name != "roughness" && name != "normal" &&
            name != "energyCompensation")
        {
          set_error(error_message,
                    string(lama_diffuse_id) + " has no direct Cycles equivalent: " + name);
          return finish(false);
        }
      }
    }
    else if (closure_node.nodedef == lama_translucent_id) {
      if (!read_surface_color_input(closure,
                                    lama_translucent_id,
                                    "color",
                                    graph,
                                    &closure_node,
                                    emitted_float_shaders,
                                    emitted_color4_shaders,
                                    error_message) ||
          !read_surface_vector3_input(
              closure, lama_translucent_id, "normal", graph, &closure_node, error_message) ||
          !require_lama_default_float_input(
              closure, lama_translucent_id, "roughness", 0.0f, error_message) ||
          !require_lama_default_float_input(
              closure, lama_translucent_id, "energyCompensation", 1.0f, error_message))
      {
        return finish(false);
      }
      for (const pxr::UsdShadeInput &closure_input : closure.GetInputs()) {
        const string name = closure_input.GetBaseName().GetString();
        if (name != "color" && name != "normal" && name != "roughness" &&
            name != "energyCompensation")
        {
          set_error(error_message,
                    string(lama_translucent_id) + " has no direct Cycles equivalent: " + name);
          return finish(false);
        }
      }
    }
    else if (closure_node.nodedef == lama_sheen_id) {
      if (!read_surface_color_input(closure,
                                    lama_sheen_id,
                                    "color",
                                    graph,
                                    &closure_node,
                                    emitted_float_shaders,
                                    emitted_color4_shaders,
                                    error_message) ||
          !read_surface_vector3_input(
              closure, lama_sheen_id, "normal", graph, &closure_node, error_message))
      {
        return finish(false);
      }
      const pxr::UsdShadeInput roughness = closure.GetInput(pxr::TfToken("roughness"));
      if (roughness) {
        float roughness_value = 0.0f;
        if (roughness.GetTypeName() != pxr::SdfValueTypeNames->Float ||
            roughness.HasConnectedSource() || !roughness.Get(&roughness_value) ||
            !std::isfinite(roughness_value))
        {
          set_error(error_message,
                    string(lama_sheen_id) +
                        " requires literal finite roughness because its reference graph remaps "
                        "the value");
          return finish(false);
        }
        closure_node.inputs["roughness"] = roughness_value;
      }
      for (const pxr::UsdShadeInput &closure_input : closure.GetInputs()) {
        const string name = closure_input.GetBaseName().GetString();
        if (name != "color" && name != "roughness" && name != "normal") {
          set_error(error_message,
                    string(lama_sheen_id) + " has no direct Cycles equivalent: " + name);
          return finish(false);
        }
      }
    }
    else if (closure_node.nodedef == lama_conductor_id) {
      int fresnel_mode = 0;
      const pxr::UsdShadeInput fresnel = closure.GetInput(pxr::TfToken("fresnelMode"));
      if (fresnel) {
        if (fresnel.GetTypeName() != pxr::SdfValueTypeNames->Int || fresnel.HasConnectedSource() ||
            !fresnel.Get(&fresnel_mode) || (fresnel_mode != 0 && fresnel_mode != 1))
        {
          set_error(error_message,
                    string(lama_conductor_id) + " requires literal fresnelMode 0 or 1");
          return finish(false);
        }
      }
      /* MaterialX's LAMA nodegraph implements fresnelMode as a switch: Artistic
       * converts reflectivity/edgeColor through ND_artistic_ior, Scientific converts
       * literal vector3 IOR/extinction to the same physical conductor closure. */
      const pxr::UsdShadeInput tint = closure.GetInput(pxr::TfToken("tint"));
      if (tint) {
        pxr::GfVec3f value;
        if (tint.GetTypeName() != pxr::SdfValueTypeNames->Color3f || tint.HasConnectedSource() ||
            !tint.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
            !std::isfinite(value[2]) || value[0] < 0.0f || value[1] < 0.0f || value[2] < 0.0f)
        {
          set_error(error_message,
                    string(lama_conductor_id) + " requires literal finite nonnegative tint");
          return finish(false);
        }
        closure_node.color3_inputs["tint"] = make_float3(value[0], value[1], value[2]);
      }
      float anisotropy = 0.0f;
      const pxr::UsdShadeInput anisotropy_input = closure.GetInput(pxr::TfToken("anisotropy"));
      if (anisotropy_input &&
          (anisotropy_input.GetTypeName() != pxr::SdfValueTypeNames->Float ||
           anisotropy_input.HasConnectedSource() || !anisotropy_input.Get(&anisotropy) ||
           !std::isfinite(anisotropy) || anisotropy < -1.0f || anisotropy > 1.0f))
      {
        set_error(error_message,
                  string(lama_conductor_id) + " requires literal anisotropy in [-1, 1]");
        return finish(false);
      }
      float rotation = 0.0f;
      const pxr::UsdShadeInput rotation_input = closure.GetInput(
          pxr::TfToken("anisotropyRotation"));
      if (rotation_input && (rotation_input.GetTypeName() != pxr::SdfValueTypeNames->Float ||
                             rotation_input.HasConnectedSource() ||
                             !rotation_input.Get(&rotation) || !std::isfinite(rotation)))
      {
        set_error(error_message,
                  string(lama_conductor_id) + " requires literal finite anisotropyRotation");
        return finish(false);
      }
      if (rotation_input) {
        closure_node.inputs["anisotropyRotation"] = rotation;
      }
      if (!read_surface_vector3_input(
              closure, lama_conductor_id, "normal", graph, &closure_node, error_message) ||
          !read_surface_vector3_input(closure,
                                      lama_conductor_id,
                                      "anisotropyDirection",
                                      graph,
                                      &closure_node,
                                      error_message))
      {
        return finish(false);
      }
      if (fresnel_mode == 0) {
        Node artistic;
        artistic.name = unique_node_name(*graph,
                                         closure_node.name + ".artistic_ior",
                                         closure.GetPath().GetString() + ".artistic_ior");
        artistic.nodedef = artistic_ior_id;
        artistic.outputs["ior"] = Type::Color3;
        artistic.outputs["extinction"] = Type::Color3;
        const auto read_artistic_color =
            [&](const char *source_name, const char *artistic_name, const float3 default_value) {
              const pxr::UsdShadeInput input = closure.GetInput(pxr::TfToken(source_name));
              if (!input) {
                artistic.color3_inputs[artistic_name] = default_value;
                return true;
              }
              if (input.GetTypeName() != pxr::SdfValueTypeNames->Color3f) {
                set_error(error_message,
                          string(lama_conductor_id) + " input '" + source_name +
                              "' must be a color3f");
                return false;
              }
              if (input.HasConnectedSource()) {
                Link source;
                std::unordered_set<string> active_color_shaders;
                if (!read_color_output(input,
                                       graph,
                                       &source,
                                       &active_color_shaders,
                                       emitted_color4_shaders,
                                       0,
                                       error_message,
                                       emitted_float_shaders))
                {
                  return false;
                }
                artistic.links[artistic_name] = source;
                return true;
              }
              pxr::GfVec3f value;
              if (!input.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
                  !std::isfinite(value[2]))
              {
                set_error(error_message,
                          string(lama_conductor_id) + " input '" + source_name +
                              "' must be a finite color3f");
                return false;
              }
              artistic.color3_inputs[artistic_name] = make_float3(value[0], value[1], value[2]);
              return true;
            };
        if (!read_artistic_color(
                "reflectivity", "reflectivity", make_float3(0.9450f, 0.7772f, 0.3737f)) ||
            !read_artistic_color(
                "edgeColor", "edge_color", make_float3(0.7137f, 0.7373f, 0.4550f)))
        {
          return finish(false);
        }
        closure_node.links["ior"] = {artistic.name, "ior", Type::Color3};
        closure_node.links["extinction"] = {artistic.name, "extinction", Type::Color3};
        graph->nodes.push_back(std::move(artistic));
      }
      else {
        const pxr::UsdShadeInput ior = closure.GetInput(pxr::TfToken("IOR"));
        if (ior) {
          pxr::GfVec3f value;
          if (!is_usd_vector3_type(ior.GetTypeName()) || ior.HasConnectedSource() ||
              !ior.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
              !std::isfinite(value[2]))
          {
            set_error(error_message, string(lama_conductor_id) + " requires literal finite IOR");
            return finish(false);
          }
          closure_node.color3_inputs["ior"] = make_float3(value[0], value[1], value[2]);
        }
        const pxr::UsdShadeInput extinction = closure.GetInput(pxr::TfToken("extinction"));
        if (extinction) {
          pxr::GfVec3f value;
          if (!is_usd_vector3_type(extinction.GetTypeName()) || extinction.HasConnectedSource() ||
              !extinction.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
              !std::isfinite(value[2]))
          {
            set_error(error_message,
                      string(lama_conductor_id) + " requires literal finite extinction");
            return finish(false);
          }
          closure_node.color3_inputs["extinction"] = make_float3(value[0], value[1], value[2]);
        }
      }
      const pxr::UsdShadeInput roughness = closure.GetInput(pxr::TfToken("roughness"));
      float roughness_value = 0.1f;
      if (roughness &&
          (roughness.GetTypeName() != pxr::SdfValueTypeNames->Float ||
           roughness.HasConnectedSource() || !roughness.Get(&roughness_value) ||
           !std::isfinite(roughness_value) || roughness_value < 0.0f || roughness_value > 1.0f))
      {
        set_error(error_message,
                  string(lama_conductor_id) + " requires literal roughness in [0, 1]");
        return finish(false);
      }
      if (roughness || anisotropy_input) {
        /* IMPL_lama_conductor's ifgreatereq compares value1=anisotropy
         * against value2=0, returning in1=1-r or in2=r. It then clamps
         * r + anisotropy*delta, squares both axes, and floors alpha at 1e-6. */
        const float delta = anisotropy >= 0.0f ? 1.0f - roughness_value : roughness_value;
        const float bitangent = std::clamp(roughness_value + anisotropy * delta, 0.0f, 1.0f);
        closure_node.vector2_inputs["roughness"] = make_float2(
            max(roughness_value * roughness_value, 1.0e-6f), max(bitangent * bitangent, 1.0e-6f));
      }
      for (const pxr::UsdShadeInput &closure_input : closure.GetInputs()) {
        const string name = closure_input.GetBaseName().GetString();
        if (name != "tint" && name != "fresnelMode" && name != "IOR" && name != "extinction" &&
            name != "reflectivity" && name != "edgeColor" && name != "roughness" &&
            name != "normal" && name != "anisotropy" && name != "anisotropyDirection" &&
            name != "anisotropyRotation")
        {
          set_error(error_message,
                    string(lama_conductor_id) + " has no direct Cycles equivalent: " + name);
          return finish(false);
        }
      }
    }
    else if (closure_node.nodedef == lama_iridescence_id) {
      float anisotropy = 0.0f;
      const pxr::UsdShadeInput anisotropy_input = closure.GetInput(pxr::TfToken("anisotropy"));
      if (anisotropy_input &&
          (anisotropy_input.GetTypeName() != pxr::SdfValueTypeNames->Float ||
           anisotropy_input.HasConnectedSource() || !anisotropy_input.Get(&anisotropy) ||
           !std::isfinite(anisotropy) || anisotropy < -1.0f || anisotropy > 1.0f))
      {
        set_error(error_message,
                  string(lama_iridescence_id) + " requires literal anisotropy in [-1, 1]");
        return finish(false);
      }
      float rotation = 0.0f;
      const pxr::UsdShadeInput rotation_input = closure.GetInput(
          pxr::TfToken("anisotropyRotation"));
      if (rotation_input && (rotation_input.GetTypeName() != pxr::SdfValueTypeNames->Float ||
                             rotation_input.HasConnectedSource() ||
                             !rotation_input.Get(&rotation) || !std::isfinite(rotation)))
      {
        set_error(error_message,
                  string(lama_iridescence_id) + " requires literal finite anisotropyRotation");
        return finish(false);
      }
      if (rotation_input) {
        closure_node.inputs["anisotropyRotation"] = rotation;
      }
      if (!read_surface_vector3_input(closure,
                                      lama_iridescence_id,
                                      "anisotropyDirection",
                                      graph,
                                      &closure_node,
                                      error_message))
      {
        return finish(false);
      }
      float roughness_value = 0.01f;
      const pxr::UsdShadeInput roughness = closure.GetInput(pxr::TfToken("roughness"));
      if (roughness && (roughness.GetTypeName() != pxr::SdfValueTypeNames->Float ||
                        roughness.HasConnectedSource() || !roughness.Get(&roughness_value) ||
                        !std::isfinite(roughness_value)))
      {
        set_error(error_message,
                  string(lama_iridescence_id) + " requires literal finite roughness");
        return finish(false);
      }
      if (roughness || anisotropy_input) {
        /* The frozen Lama conditional compares anisotropy >= 0 and
         * selects 1-r or r, respectively; in1/in2 are its result ports.
         * Clamp the bitangent, square both axes, then floor alpha. */
        const float delta = anisotropy >= 0.0f ? 1.0f - roughness_value : roughness_value;
        const float bitangent = std::clamp(roughness_value + anisotropy * delta, 0.0f, 1.0f);
        closure_node.vector2_inputs["roughness"] = make_float2(
            max(roughness_value * roughness_value, 1.0e-6f), max(bitangent * bitangent, 1.0e-6f));
      }
      float relative = 0.5f;
      float min_thickness = 400.0f;
      float max_thickness = 800.0f;
      /* Batch 11: connected film controls. IMPL_lama_iridescence computes
       * thinfilm_thickness = mix(bg=minFilmThickness, fg=maxFilmThickness,
       * mix=relativeFilmThickness) and passes filmIOR straight to the
       * dielectric's thinfilm_ior; a connected operand lowers that ND_mix_float
       * per pixel (Principled thin-film sockets are linkable). */
      Node thickness_mix;
      thickness_mix.nodedef = "ND_mix_float";
      bool thickness_linked = false;
      for (const auto [name, destination, port] :
           {std::tuple{"relativeFilmThickness", &relative, "mix"},
            std::tuple{"minFilmThickness", &min_thickness, "bg"},
            std::tuple{"maxFilmThickness", &max_thickness, "fg"}})
      {
        const pxr::UsdShadeInput input = closure.GetInput(pxr::TfToken(name));
        if (input && input.GetTypeName() == pxr::SdfValueTypeNames->Float &&
            input.HasConnectedSource())
        {
          Node carrier;
          if (!read_surface_float_input(closure,
                                        lama_iridescence_id,
                                        name,
                                        graph,
                                        &carrier,
                                        emitted_float_shaders,
                                        emitted_color4_shaders,
                                        error_message))
          {
            return finish(false);
          }
          thickness_mix.links[port] = carrier.links.at(name);
          thickness_linked = true;
          continue;
        }
        if (input &&
            (input.GetTypeName() != pxr::SdfValueTypeNames->Float || input.HasConnectedSource() ||
             !input.Get(destination) || !std::isfinite(*destination)))
        {
          set_error(error_message,
                    string(lama_iridescence_id) + " requires literal finite " + name);
          return finish(false);
        }
        thickness_mix.inputs[port] = *destination;
      }
      if (thickness_linked) {
        thickness_mix.name = unique_node_name(
            *graph,
            closure.GetPrim().GetName().GetString() + ".thinfilm_thickness",
            closure.GetPath().GetString() + ".thinfilm_thickness");
        thickness_mix.outputs["out"] = Type::Float;
        closure_node.links["thinfilm_thickness"] = {thickness_mix.name, "out", Type::Float};
        graph->nodes.push_back(std::move(thickness_mix));
      }
      else {
        closure_node.inputs["thinfilm_thickness"] = min_thickness +
                                                    (max_thickness - min_thickness) * relative;
      }
      const pxr::UsdShadeInput film_ior = closure.GetInput(pxr::TfToken("filmIOR"));
      if (film_ior && film_ior.GetTypeName() == pxr::SdfValueTypeNames->Float &&
          film_ior.HasConnectedSource())
      {
        Node carrier;
        if (!read_surface_float_input(closure,
                                      lama_iridescence_id,
                                      "filmIOR",
                                      graph,
                                      &carrier,
                                      emitted_float_shaders,
                                      emitted_color4_shaders,
                                      error_message))
        {
          return finish(false);
        }
        closure_node.links["thinfilm_ior"] = carrier.links.at("filmIOR");
      }
      else if (film_ior) {
        float value = 0.0f;
        if (film_ior.GetTypeName() != pxr::SdfValueTypeNames->Float ||
            film_ior.HasConnectedSource() || !film_ior.Get(&value) || !std::isfinite(value))
        {
          set_error(error_message,
                    string(lama_iridescence_id) + " requires literal finite filmIOR");
          return finish(false);
        }
        closure_node.inputs["thinfilm_ior"] = value;
      }
      for (const pxr::UsdShadeInput &closure_input : closure.GetInputs()) {
        const string name = closure_input.GetBaseName().GetString();
        if (name != "roughness" && name != "anisotropy" && name != "anisotropyDirection" &&
            name != "anisotropyRotation" && name != "relativeFilmThickness" &&
            name != "minFilmThickness" && name != "maxFilmThickness" && name != "filmIOR")
        {
          set_error(error_message,
                    string(lama_iridescence_id) + " has no direct Cycles equivalent: " + name);
          return finish(false);
        }
      }
    }
    else if (closure_node.nodedef == lama_sss_id) {
      const pxr::UsdShadeInput radius_input = closure.GetInput(pxr::TfToken("sssRadius"));
      if (radius_input) {
        pxr::GfVec3f value;
        if (radius_input.GetTypeName() != pxr::SdfValueTypeNames->Color3f ||
            radius_input.HasConnectedSource() || !radius_input.Get(&value) ||
            !std::isfinite(value[0]) || !std::isfinite(value[1]) || !std::isfinite(value[2]))
        {
          set_error(error_message,
                    string(lama_sss_id) +
                        " requires literal finite sssRadius because its reference graph scales "
                        "the radius");
          return finish(false);
        }
        closure_node.color3_inputs["sssRadius"] = make_float3(value[0], value[1], value[2]);
      }
      for (const char *scaled_input : {"sssScale", "sssUnitLength"}) {
        const pxr::UsdShadeInput input = closure.GetInput(pxr::TfToken(scaled_input));
        if (input) {
          float value = 0.0f;
          if (input.GetTypeName() != pxr::SdfValueTypeNames->Float || input.HasConnectedSource() ||
              !input.Get(&value) || !std::isfinite(value))
          {
            set_error(error_message,
                      string(lama_sss_id) + " requires literal finite " + scaled_input +
                          " because its reference graph scales the radius");
            return finish(false);
          }
          closure_node.inputs[scaled_input] = value;
        }
      }
      if (!read_surface_color_input(closure,
                                    lama_sss_id,
                                    "color",
                                    graph,
                                    &closure_node,
                                    emitted_float_shaders,
                                    emitted_color4_shaders,
                                    error_message) ||
          !read_surface_float_input(closure,
                                    lama_sss_id,
                                    "sssAnisotropy",
                                    graph,
                                    &closure_node,
                                    emitted_float_shaders,
                                    emitted_color4_shaders,
                                    error_message) ||
          !read_surface_vector3_input(
              closure, lama_sss_id, "normal", graph, &closure_node, error_message) ||
          !require_lama_default_integer_input(closure, lama_sss_id, "sssMode", 0, error_message) ||
          !require_lama_default_float_input(closure, lama_sss_id, "sssIOR", 1.0f, error_message) ||
          !require_lama_default_float_input(
              closure, lama_sss_id, "sssBleed", 0.0f, error_message) ||
          !require_lama_default_float_input(
              closure, lama_sss_id, "sssFollowTopology", 0.0f, error_message) ||
          !require_lama_default_integer_input(
              closure, lama_sss_id, "sssContinuationRays", 0, error_message) ||
          !require_lama_default_integer_input(closure, lama_sss_id, "mode", 0, error_message) ||
          !require_lama_default_integer_input(
              closure, lama_sss_id, "albedoInversionMethod", 0, error_message))
      {
        return finish(false);
      }
      const pxr::UsdShadeInput subset = closure.GetInput(pxr::TfToken("sssSubset"));
      if (subset) {
        /* Batch 14 (b11x q8): the add-on transport declares the uniform
         * string without a value ("uniform string inputs:sssSubset"); an
         * unvalued input IS the nodedef default "", not a non-default value. */
        string value;
        if (subset.GetTypeName() != pxr::SdfValueTypeNames->String ||
            subset.HasConnectedSource() ||
            (subset.GetAttr().HasAuthoredValue() && (!subset.Get(&value) || !value.empty())))
        {
          set_error(
              error_message,
              string(lama_sss_id) +
                  " input 'sssSubset' has no direct Cycles equivalent for a non-default value");
          return finish(false);
        }
      }
      for (const pxr::UsdShadeInput &closure_input : closure.GetInputs()) {
        const string name = closure_input.GetBaseName().GetString();
        if (name != "color" && name != "normal" && name != "sssRadius" && name != "sssScale" &&
            name != "sssUnitLength" && name != "sssAnisotropy" && name != "sssMode" &&
            name != "sssIOR" && name != "sssBleed" && name != "sssFollowTopology" &&
            name != "sssSubset" && name != "sssContinuationRays" && name != "mode" &&
            name != "albedoInversionMethod")
        {
          set_error(error_message,
                    string(lama_sss_id) + " has no direct Cycles equivalent: " + name);
          return finish(false);
        }
      }
    }
  }
  else if (closure_node.nodedef == uniform_edf_id || closure_node.nodedef == lama_emission_id) {
    if (!read_surface_color_input(closure,
                                  nodedef.c_str(),
                                  "color",
                                  graph,
                                  &closure_node,
                                  emitted_float_shaders,
                                  emitted_color4_shaders,
                                  error_message))
    {
      return finish(false);
    }
    for (const pxr::UsdShadeInput &closure_input : closure.GetInputs()) {
      const string name = closure_input.GetBaseName().GetString();
      if (name != "color") {
        set_error(error_message, nodedef + " has no direct Cycles equivalent: " + name);
        return finish(false);
      }
    }
  }
  else if (closure_node.nodedef == mix_bsdf_id || closure_node.nodedef == mix_edf_id ||
           closure_node.nodedef == lama_mix_bsdf_id || closure_node.nodedef == lama_mix_edf_id)
  {
    Link bg;
    Link fg;
    const pxr::TfToken bg_input(closure_node.nodedef == lama_mix_bsdf_id ||
                                        closure_node.nodedef == lama_mix_edf_id ?
                                    "material1" :
                                    "bg");
    const pxr::TfToken fg_input(closure_node.nodedef == lama_mix_bsdf_id ||
                                        closure_node.nodedef == lama_mix_edf_id ?
                                    "material2" :
                                    "fg");
    if (!read_connected_surface_closure(closure.GetInput(bg_input),
                                        expected_kind,
                                        graph,
                                        &bg,
                                        emitted_float_shaders,
                                        emitted_color4_shaders,
                                        emitted_closure_shaders,
                                        active_closure_shaders,
                                        error_message) ||
        !read_connected_surface_closure(closure.GetInput(fg_input),
                                        expected_kind,
                                        graph,
                                        &fg,
                                        emitted_float_shaders,
                                        emitted_color4_shaders,
                                        emitted_closure_shaders,
                                        active_closure_shaders,
                                        error_message) ||
        !read_surface_float_input(closure,
                                  nodedef.c_str(),
                                  "mix",
                                  graph,
                                  &closure_node,
                                  emitted_float_shaders,
                                  emitted_color4_shaders,
                                  error_message))
    {
      return finish(false);
    }
    closure_node.links["bg"] = bg;
    closure_node.links["fg"] = fg;
    for (const pxr::UsdShadeInput &closure_input : closure.GetInputs()) {
      const string name = closure_input.GetBaseName().GetString();
      if (name != "fg" && name != "bg" && name != "material1" && name != "material2" &&
          name != "mix")
      {
        set_error(error_message, nodedef + " has no direct Cycles equivalent: " + name);
        return finish(false);
      }
    }
  }
  else if (closure_node.nodedef == multiply_bsdff_id ||
           closure_node.nodedef == multiply_bsdfc_id || closure_node.nodedef == multiply_edff_id ||
           closure_node.nodedef == multiply_edfc_id)
  {
    /* Scale a BSDF or EDF (per `expected_kind`, already threaded generically
     * through this function) by a literal weight -- 'in1' is the
     * recursively-lowered closure subgraph, 'in2' is a literal-only float
     * (bsdfF/edfF) or literal uniform-channel color3 (bsdfC/edfC): see
     * graph.cpp's multiply_bsdff_id/multiply_bsdfc_id and multiply_edff_id/
     * multiply_edfc_id validate() cases for exactly why 'in2' cannot be
     * linked or, for the color3 flavor, non-uniform -- Cycles has no
     * per-channel closure-weighting primitive (MixClosureNode.fac is a
     * single scalar), matching the same real limitation already documented
     * for ND_multiply_vdfC in read_vdf_coefficients() above. */
    const bool color_weight = closure_node.nodedef == multiply_bsdfc_id ||
                              closure_node.nodedef == multiply_edfc_id;
    Link in1;
    if (!read_connected_surface_closure(closure.GetInput(pxr::TfToken("in1")),
                                        expected_kind,
                                        graph,
                                        &in1,
                                        emitted_float_shaders,
                                        emitted_color4_shaders,
                                        emitted_closure_shaders,
                                        active_closure_shaders,
                                        error_message))
    {
      return finish(false);
    }
    closure_node.links["in1"] = in1;

    const pxr::UsdShadeInput in2 = closure.GetInput(pxr::TfToken("in2"));
    if (color_weight && closure_node.nodedef == multiply_bsdfc_id && in2 &&
        in2.GetTypeName() == pxr::SdfValueTypeNames->Color3f && in2.HasConnectedSource())
    {
      /* A connected (varying) ND_multiply_bsdfC tint: graph.cpp lowers it
       * per channel over a diffuse leaf (multiply_bsdfc_is_per_channel())
       * and rejects any other in1 in validate(). */
      Link tint;
      std::unordered_set<string> active_shaders;
      if (!read_color_output(in2,
                             graph,
                             &tint,
                             &active_shaders,
                             emitted_color4_shaders,
                             0,
                             error_message,
                             emitted_float_shaders))
      {
        return finish(false);
      }
      closure_node.links["in2"] = tint;
    }
    else if (color_weight) {
      if (!in2 || in2.GetTypeName() != pxr::SdfValueTypeNames->Color3f || in2.HasConnectedSource())
      {
        set_error(error_message,
                  nodedef +
                      " weight ('in2') must be a literal color3f -- a "
                      "dynamic/graph-driven or non-uniform-only-representable closure tint is an "
                      "explicit, unsupported boundary this pass");
        return finish(false);
      }
      pxr::GfVec3f value;
      if (!in2.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
          !std::isfinite(value[2]))
      {
        set_error(error_message, nodedef + " requires a finite literal 'in2'");
        return finish(false);
      }
      /* ND_multiply_bsdfC: a non-uniform literal is lowered per channel
       * (graph.cpp multiply_bsdfc_is_per_channel()); EDF tints keep the
       * uniform-only boundary. */
      if (closure_node.nodedef != multiply_bsdfc_id &&
          (value[0] != value[1] || value[1] != value[2]))
      {
        /* Cycles has no per-channel closure-weighting primitive -- only a
         * uniform (R==G==B) tint degenerates exactly to MixClosureNode.fac
         * with no loss. See graph.cpp's multiply_bsdfc_id/multiply_edfc_id
         * validate() comments for the rejected non-uniform-folding
         * alternative and why it was not implemented. */
        set_error(error_message,
                  nodedef +
                      " 'in2' must be a uniform-channel (R==G==B) color3f -- "
                      "Cycles has no per-channel closure-weighting primitive");
        return finish(false);
      }
      closure_node.color3_inputs["in2"] = make_float3(value[0], value[1], value[2]);
    }
    else {
      if (!in2 || in2.GetTypeName() != pxr::SdfValueTypeNames->Float || in2.HasConnectedSource()) {
        set_error(error_message,
                  nodedef +
                      " weight ('in2') must be a literal float -- a "
                      "dynamic/graph-driven closure scaling weight is an explicit, unsupported "
                      "boundary this pass");
        return finish(false);
      }
      float value;
      if (!in2.Get(&value) || !std::isfinite(value)) {
        set_error(error_message, nodedef + " requires a finite literal 'in2'");
        return finish(false);
      }
      closure_node.inputs["in2"] = value;
    }

    for (const pxr::UsdShadeInput &closure_input : closure.GetInputs()) {
      const string name = closure_input.GetBaseName().GetString();
      if (name != "in1" && name != "in2") {
        set_error(error_message, nodedef + " has no direct Cycles equivalent: " + name);
        return finish(false);
      }
    }
  }
  else if (closure_node.nodedef == generalized_schlick_edf_id) {
    Link base;
    if (!read_connected_surface_closure(closure.GetInput(pxr::TfToken("base")),
                                        expected_kind,
                                        graph,
                                        &base,
                                        emitted_float_shaders,
                                        emitted_color4_shaders,
                                        emitted_closure_shaders,
                                        active_closure_shaders,
                                        error_message))
    {
      return finish(false);
    }
    closure_node.links["base"] = base;

    const auto base_is_uniform_edf = [&]() {
      const auto base_node = std::find_if(
          graph->nodes.begin(), graph->nodes.end(), [&](const Node &candidate) {
            return candidate.name == base.source_node;
          });
      return base_node != graph->nodes.end() && base_node->nodedef == uniform_edf_id;
    };
    for (const char *color_name : {"color0", "color90"}) {
      const pxr::UsdShadeInput color = closure.GetInput(pxr::TfToken(color_name));
      if (!color) {
        closure_node.color3_inputs[color_name] = make_float3(1.0f, 1.0f, 1.0f);
        continue;
      }
      if (color.GetTypeName() == pxr::SdfValueTypeNames->Color3f && color.HasConnectedSource() &&
          base_is_uniform_edf())
      {
        /* Batch 11: connected color0/color90 feed the per-shading-point
         * Schlick mix folded into the base ND_uniform_edf emission color. */
        if (!read_surface_color_input(closure,
                                      nodedef.c_str(),
                                      color_name,
                                      graph,
                                      &closure_node,
                                      emitted_float_shaders,
                                      emitted_color4_shaders,
                                      error_message))
        {
          return finish(false);
        }
        continue;
      }
      if (color.GetTypeName() != pxr::SdfValueTypeNames->Color3f || color.HasConnectedSource()) {
        set_error(error_message,
                  string(generalized_schlick_edf_id) + " requires literal color input '" +
                      color_name + "' in the constant-scalar subset");
        return finish(false);
      }
      pxr::GfVec3f value;
      if (!color.Get(&value) || !std::isfinite(value[0]) || !std::isfinite(value[1]) ||
          !std::isfinite(value[2]))
      {
        set_error(error_message,
                  string(generalized_schlick_edf_id) + " requires finite color input '" +
                      color_name + "'");
        return finish(false);
      }
      closure_node.color3_inputs[color_name] = make_float3(value[0], value[1], value[2]);
    }
    const float3 color0 = closure_node.color3_inputs.contains("color0") ?
                              closure_node.color3_inputs.at("color0") :
                              make_float3(-1.0f, 0.0f, 0.0f);
    const float3 color90 = closure_node.color3_inputs.contains("color90") ?
                               closure_node.color3_inputs.at("color90") :
                               make_float3(-1.0f, 0.0f, 0.0f);
    if (color0 != color90 || color0.x != color0.y || color0.y != color0.z) {
      /* Batch 11: a directional (color0 != color90) or chromatic factor is
       * lowered exactly onto the base ND_uniform_edf's emission color (EDFs
       * are linear in color); other base EDFs keep the scalar subset. */
      const auto base_node = std::find_if(
          graph->nodes.begin(), graph->nodes.end(), [&](const Node &candidate) {
            return candidate.name == base.source_node;
          });
      if (base_node == graph->nodes.end() || base_node->nodedef != uniform_edf_id) {
        set_error(error_message,
                  string(generalized_schlick_edf_id) +
                      " supports a directional or chromatic factor only over ND_uniform_edf "
                      "(other bases: color0 == color90, R==G==B)");
        return finish(false);
      }
    }

    const pxr::UsdShadeInput exponent = closure.GetInput(pxr::TfToken("exponent"));
    if (exponent && exponent.GetTypeName() == pxr::SdfValueTypeNames->Float &&
        exponent.HasConnectedSource() && base_is_uniform_edf())
    {
      /* Batch 11: a connected exponent drives the per-shading-point Schlick
       * power on the ND_uniform_edf route. */
      if (!read_surface_float_input(closure,
                                    nodedef.c_str(),
                                    "exponent",
                                    graph,
                                    &closure_node,
                                    emitted_float_shaders,
                                    emitted_color4_shaders,
                                    error_message))
      {
        return finish(false);
      }
    }
    else if (exponent) {
      float value = 0.0f;
      if (exponent.GetTypeName() != pxr::SdfValueTypeNames->Float ||
          exponent.HasConnectedSource() || !exponent.Get(&value) || !std::isfinite(value))
      {
        set_error(error_message,
                  string(generalized_schlick_edf_id) +
                      " requires literal finite exponent in the constant-scalar subset");
        return finish(false);
      }
      closure_node.inputs["exponent"] = value;
    }
    for (const pxr::UsdShadeInput &closure_input : closure.GetInputs()) {
      const string name = closure_input.GetBaseName().GetString();
      if (name != "base" && name != "color0" && name != "color90" && name != "exponent") {
        set_error(error_message,
                  string(generalized_schlick_edf_id) +
                      " has no direct Cycles equivalent: " + name);
        return finish(false);
      }
    }
  }
  else {
    Link in1;
    Link in2;
    const bool lama_add = closure_node.nodedef == lama_add_bsdf_id ||
                          closure_node.nodedef == lama_add_edf_id;
    const pxr::TfToken in1_input(lama_add ? "material1" : "in1");
    const pxr::TfToken in2_input(lama_add ? "material2" : "in2");
    if (lama_add) {
      for (const char *weight_name : {"weight1", "weight2"}) {
        const pxr::UsdShadeInput weight = closure.GetInput(pxr::TfToken(weight_name));
        if (!weight) {
          closure_node.inputs[weight_name] = string(weight_name) == "weight1" ? 1.0f : 0.0f;
          continue;
        }
        float value = 0.0f;
        if (weight.GetTypeName() == pxr::SdfValueTypeNames->Float && weight.HasConnectedSource()) {
          /* Batch 11: a connected weight drives the MixClosureNode factor
           * per shading point (Cycles saturates the factor to [0, 1], the
           * LamaAdd weight UI range). */
          if (!read_surface_float_input(closure,
                                        nodedef.c_str(),
                                        weight_name,
                                        graph,
                                        &closure_node,
                                        emitted_float_shaders,
                                        emitted_color4_shaders,
                                        error_message))
          {
            return finish(false);
          }
          continue;
        }
        if (weight.GetTypeName() != pxr::SdfValueTypeNames->Float || weight.HasConnectedSource() ||
            !weight.Get(&value) || !std::isfinite(value))
        {
          set_error(error_message, nodedef + " requires a finite float " + weight_name);
          return finish(false);
        }
        closure_node.inputs[weight_name] = value;
      }
    }
    if (!read_connected_surface_closure(closure.GetInput(in1_input),
                                        expected_kind,
                                        graph,
                                        &in1,
                                        emitted_float_shaders,
                                        emitted_color4_shaders,
                                        emitted_closure_shaders,
                                        active_closure_shaders,
                                        error_message) ||
        !read_connected_surface_closure(closure.GetInput(in2_input),
                                        expected_kind,
                                        graph,
                                        &in2,
                                        emitted_float_shaders,
                                        emitted_color4_shaders,
                                        emitted_closure_shaders,
                                        active_closure_shaders,
                                        error_message))
    {
      return finish(false);
    }
    closure_node.links["in1"] = in1;
    closure_node.links["in2"] = in2;
    for (const pxr::UsdShadeInput &closure_input : closure.GetInputs()) {
      const string name = closure_input.GetBaseName().GetString();
      if (name != "in1" && name != "in2" && name != "material1" && name != "material2" &&
          name != "weight1" && name != "weight2")
      {
        set_error(error_message, nodedef + " has no direct Cycles equivalent: " + name);
        return finish(false);
      }
    }
  }

  *result = {closure_node.name, "out", Type::SurfaceShader};
  emitted_closure_shaders->emplace(shader_path, closure_node.name);
  graph->nodes.push_back(std::move(closure_node));
  return finish(true);
}

bool read_surface_closure_input(const pxr::UsdShadeShader &surface,
                                const char *input_name,
                                const SurfaceClosureKind expected_kind,
                                Graph *graph,
                                Node *node,
                                std::unordered_map<string, string> *emitted_float_shaders,
                                std::unordered_map<string, string> *emitted_color4_shaders,
                                std::unordered_map<string, string> *emitted_closure_shaders,
                                string *error_message)
{
  const pxr::UsdShadeInput input = surface.GetInput(pxr::TfToken(input_name));
  if (!input) {
    return true;
  }
  if (!input.HasConnectedSource()) {
    return true;
  }
  Link closure;
  std::unordered_set<string> active_closure_shaders;
  if (!read_connected_surface_closure(input,
                                      expected_kind,
                                      graph,
                                      &closure,
                                      emitted_float_shaders,
                                      emitted_color4_shaders,
                                      emitted_closure_shaders,
                                      &active_closure_shaders,
                                      error_message))
  {
    return false;
  }
  node->links[input_name] = closure;
  return true;
}

bool read_standard_surface_inputs(const pxr::UsdShadeShader &surface,
                                  Graph *graph,
                                  Node *standard_surface,
                                  bool *has_supported_input,
                                  std::unordered_map<string, string> *emitted_float_shaders,
                                  std::unordered_map<string, string> *emitted_color4_shaders,
                                  std::unordered_map<string, string> *emitted_normalmap_shaders,
                                  string *error_message)
{
  const pxr::UsdShadeInput depth_input = surface.GetInput(pxr::TfToken("transmission_depth"));
  if (depth_input && depth_input.HasConnectedSource()) {
    set_error(
        error_message,
        "standard_surface transmission_depth requires a literal value for Cycles Beer absorption");
    return false;
  }
  if (!read_float_terminal_input(surface,
                                 "base",
                                 graph,
                                 standard_surface,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message))
  {
    return false;
  }
  if (!read_color_terminal_input(surface,
                                 "base_color",
                                 graph,
                                 standard_surface,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message))
  {
    if (error_message) {
      *error_message = "standard_surface " + surface.GetPath().GetString() +
                       ".base_color: " + *error_message;
    }
    return false;
  }
  if (!read_float_terminal_input(surface,
                                 "diffuse_roughness",
                                 graph,
                                 standard_surface,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_float_terminal_input(surface,
                                 "metalness",
                                 graph,
                                 standard_surface,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_float_terminal_input(surface,
                                 "specular",
                                 graph,
                                 standard_surface,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_color_terminal_input(surface,
                                 "specular_color",
                                 graph,
                                 standard_surface,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_float_terminal_input(surface,
                                 "specular_roughness",
                                 graph,
                                 standard_surface,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_float_terminal_input(surface,
                                 "specular_IOR",
                                 graph,
                                 standard_surface,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_float_terminal_input(surface,
                                 "specular_anisotropy",
                                 graph,
                                 standard_surface,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_float_terminal_input(surface,
                                 "specular_rotation",
                                 graph,
                                 standard_surface,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_float_terminal_input(surface,
                                 "transmission",
                                 graph,
                                 standard_surface,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_color_terminal_input(surface,
                                 "transmission_color",
                                 graph,
                                 standard_surface,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_float_terminal_input(surface,
                                 "transmission_depth",
                                 graph,
                                 standard_surface,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_float_terminal_input(surface,
                                 "subsurface",
                                 graph,
                                 standard_surface,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_color_terminal_input(surface,
                                 "subsurface_color",
                                 graph,
                                 standard_surface,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_color_terminal_input(surface,
                                 "subsurface_radius",
                                 graph,
                                 standard_surface,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_float_terminal_input(surface,
                                 "subsurface_scale",
                                 graph,
                                 standard_surface,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_float_terminal_input(surface,
                                 "subsurface_anisotropy",
                                 graph,
                                 standard_surface,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_float_terminal_input(surface,
                                 "sheen",
                                 graph,
                                 standard_surface,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_color_terminal_input(surface,
                                 "sheen_color",
                                 graph,
                                 standard_surface,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_float_terminal_input(surface,
                                 "sheen_roughness",
                                 graph,
                                 standard_surface,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_float_terminal_input(surface,
                                 "coat",
                                 graph,
                                 standard_surface,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_color_terminal_input(surface,
                                 "coat_color",
                                 graph,
                                 standard_surface,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_float_terminal_input(surface,
                                 "coat_roughness",
                                 graph,
                                 standard_surface,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_float_terminal_input(surface,
                                 "coat_IOR",
                                 graph,
                                 standard_surface,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_float_terminal_input(surface,
                                 "coat_affect_color",
                                 graph,
                                 standard_surface,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_float_terminal_input(surface,
                                 "thin_film_thickness",
                                 graph,
                                 standard_surface,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_float_terminal_input(surface,
                                 "thin_film_IOR",
                                 graph,
                                 standard_surface,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_float_terminal_input(surface,
                                 "emission",
                                 graph,
                                 standard_surface,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_color_terminal_input(surface,
                                 "emission_color",
                                 graph,
                                 standard_surface,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_color_terminal_input(surface,
                                 "opacity",
                                 graph,
                                 standard_surface,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_boolean_terminal_input(
          surface, "thin_walled", standard_surface, has_supported_input, error_message) ||
      !read_vector3_terminal_input(surface,
                                   "normal",
                                   graph,
                                   standard_surface,
                                   has_supported_input,
                                   emitted_normalmap_shaders,
                                   error_message) ||
      !read_vector3_terminal_input(surface,
                                   "coat_normal",
                                   graph,
                                   standard_surface,
                                   has_supported_input,
                                   emitted_normalmap_shaders,
                                   error_message) ||
      !read_vector3_terminal_input(surface,
                                   "tangent",
                                   graph,
                                   standard_surface,
                                   has_supported_input,
                                   emitted_normalmap_shaders,
                                   error_message))
  {
    return false;
  }
  const float depth = standard_surface->inputs.contains("transmission_depth") ?
                          standard_surface->inputs.at("transmission_depth") :
                          0.0f;
  if (!std::isfinite(depth) || depth < 0.0f) {
    set_error(error_message, "standard_surface transmission_depth must be finite and nonnegative");
    return false;
  }
  if (depth > 0.0f && !(standard_surface->links.contains("transmission") ||
                        (standard_surface->inputs.contains("transmission") &&
                         standard_surface->inputs.at("transmission") > 0.0f)))
  {
    set_error(error_message,
              "standard_surface positive transmission_depth requires active transmission");
    return false;
  }
  if (standard_surface->links.contains("coat_affect_color") ||
      (standard_surface->inputs.contains("coat_affect_color") &&
       standard_surface->inputs.at("coat_affect_color") != 0.0f &&
       (standard_surface->links.contains("coat") ||
        standard_surface->links.contains("metalness") ||
        standard_surface->links.contains("subsurface") ||
        (standard_surface->inputs.contains("metalness") &&
         standard_surface->inputs.at("metalness") != 0.0f) ||
        (standard_surface->inputs.contains("subsurface") &&
         standard_surface->inputs.at("subsurface") != 0.0f))))
  {
    set_error(error_message,
              "standard_surface coat_affect_color requires literal coat and nonmetal, "
              "non-subsurface base");
    return false;
  }
  /* The rest of ND_standard_surface_surfaceshader_100's real 40-input field
   * set (see libraries/bxdf/standard_surface.mtlx) has no faithful Cycles
   * equivalent yet in this delivery phase -- same "admitted only at its
   * real nodedef default value" boundary already established for
   * gltf_pbr/UsdPreviewSurface's own inert fields above.
   * coat_anisotropy/coat_rotation/coat_affect_roughness remain
   * unsupported, while coat_affect_color is limited to a literal coat and
   * nonmetal, non-subsurface diffuse base.
   * transmission_scatter/_anisotropy/_dispersion/_extra_roughness remain
   * unsupported. Positive literal depth is lowered as Beer absorption. */
  if (!require_default_color3(surface,
                              "transmission_scatter",
                              pxr::GfVec3f(0.0f, 0.0f, 0.0f),
                              "standard_surface",
                              error_message) ||
      !require_default_float(
          surface, "transmission_scatter_anisotropy", 0.0f, "standard_surface", error_message) ||
      !require_default_float(
          surface, "transmission_dispersion", 0.0f, "standard_surface", error_message) ||
      !require_default_float(
          surface, "transmission_extra_roughness", 0.0f, "standard_surface", error_message) ||
      !require_default_float(
          surface, "coat_anisotropy", 0.0f, "standard_surface", error_message) ||
      !require_default_float(surface, "coat_rotation", 0.0f, "standard_surface", error_message) ||
      !require_default_float(
          surface, "coat_affect_roughness", 0.0f, "standard_surface", error_message))
  {
    return false;
  }
  for (const pxr::UsdShadeInput &input : surface.GetInputs()) {
    if (!is_supported_standard_surface_input(input.GetBaseName().GetString())) {
      set_error(error_message,
                "standard_surface input has no direct Cycles equivalent: " +
                    input.GetBaseName().GetString());
      return false;
    }
  }
  if (!*has_supported_input) {
    set_error(error_message, "standard_surface has no supported inputs");
    return false;
  }
  return true;
}

/* The OpenPBR terminal's admitted input set (is_supported_open_pbr_input),
 * shared by the material surface terminal and, since batch 36, by the
 * unit-opacity surfaceshader operand reader (two-sided surfacematerial
 * backsurfaceshader / mix_surfaceshader operands). */
bool read_open_pbr_surface_inputs(const pxr::UsdShadeShader &surface,
                                  Graph *graph,
                                  Node *open_pbr,
                                  bool *has_supported_input,
                                  std::unordered_map<string, string> *emitted_float_shaders,
                                  std::unordered_map<string, string> *emitted_color4_shaders,
                                  std::unordered_map<string, string> *emitted_normalmap_shaders,
                                  string *error_message)
{
  if (!read_color_terminal_input(surface,
                                 "base_color",
                                 graph,
                                 open_pbr,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_float_terminal_input(surface,
                                 "base_weight",
                                 graph,
                                 open_pbr,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_float_terminal_input(surface,
                                 "base_diffuse_roughness",
                                 graph,
                                 open_pbr,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_float_terminal_input(surface,
                                 "base_metalness",
                                 graph,
                                 open_pbr,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_float_terminal_input(surface,
                                 "specular_ior",
                                 graph,
                                 open_pbr,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_float_terminal_input(surface,
                                 "specular_roughness",
                                 graph,
                                 open_pbr,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_float_terminal_input(surface,
                                 "geometry_opacity",
                                 graph,
                                 open_pbr,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_color_terminal_input(surface,
                                 "emission_color",
                                 graph,
                                 open_pbr,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_float_terminal_input(surface,
                                 "emission_luminance",
                                 graph,
                                 open_pbr,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_normal_terminal_input(surface,
                                  "geometry_normal",
                                  graph,
                                  open_pbr,
                                  has_supported_input,
                                  emitted_normalmap_shaders,
                                  error_message) ||
      !read_normal_terminal_input(surface,
                                  "geometry_coat_normal",
                                  graph,
                                  open_pbr,
                                  has_supported_input,
                                  emitted_normalmap_shaders,
                                  error_message) ||
      !read_float_terminal_input(surface,
                                 "coat_weight",
                                 graph,
                                 open_pbr,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_color_terminal_input(surface,
                                 "coat_color",
                                 graph,
                                 open_pbr,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_float_terminal_input(surface,
                                 "coat_roughness",
                                 graph,
                                 open_pbr,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_float_terminal_input(surface,
                                 "coat_ior",
                                 graph,
                                 open_pbr,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_float_terminal_input(surface,
                                 "fuzz_weight",
                                 graph,
                                 open_pbr,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_color_terminal_input(surface,
                                 "fuzz_color",
                                 graph,
                                 open_pbr,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message) ||
      !read_float_terminal_input(surface,
                                 "fuzz_roughness",
                                 graph,
                                 open_pbr,
                                 has_supported_input,
                                 emitted_float_shaders,
                                 emitted_color4_shaders,
                                 error_message))
  {
    return false;
  }
  return true;
}

bool read_connected_unit_opacity_surface_shader(
    const pxr::UsdShadeInput &input,
    Graph *graph,
    Link *result,
    std::unordered_map<string, string> *emitted_float_shaders,
    std::unordered_map<string, string> *emitted_color4_shaders,
    std::unordered_map<string, string> *emitted_closure_shaders,
    std::unordered_map<string, string> *emitted_normalmap_shaders,
    std::unordered_map<string, string> *emitted_surface_shaders,
    std::unordered_set<string> *active_surface_shaders,
    string *error_message)
{
  if (!input || input.GetTypeName() != pxr::SdfValueTypeNames->Token ||
      !input.HasConnectedSource())
  {
    set_error(error_message, "ND_mix_surfaceshader requires connected surfaceshader inputs");
    return false;
  }

  pxr::UsdShadeShader surface;
  if (!connected_shader_eliding_identity_dot(input, dot_surfaceshader_id, &surface, error_message))
  {
    return false;
  }
  const string shader_path = surface.GetPath().GetString();
  if (const auto emitted = emitted_surface_shaders->find(shader_path);
      emitted != emitted_surface_shaders->end())
  {
    *result = {emitted->second, "out", Type::SurfaceShader};
    return true;
  }
  if (!active_surface_shaders->insert(shader_path).second) {
    set_error(error_message, "MaterialX surfaceshader graph connection is cyclic");
    return false;
  }
  const auto finish = [&](const bool success) {
    active_surface_shaders->erase(shader_path);
    return success;
  };

  pxr::TfToken surface_id;
  surface.GetShaderId(&surface_id);
  const string nodedef = surface_id.GetString();
  Node node;
  node.name = unique_node_name(*graph, surface.GetPrim().GetName().GetString(), shader_path);
  node.nodedef = nodedef;
  node.outputs["out"] = Type::SurfaceShader;

  if (nodedef == generic_surface_id) {
    if (!read_surface_closure_input(surface,
                                    "bsdf",
                                    SurfaceClosureKind::BSDF,
                                    graph,
                                    &node,
                                    emitted_float_shaders,
                                    emitted_color4_shaders,
                                    emitted_closure_shaders,
                                    error_message) ||
        !read_surface_closure_input(surface,
                                    "edf",
                                    SurfaceClosureKind::EDF,
                                    graph,
                                    &node,
                                    emitted_float_shaders,
                                    emitted_color4_shaders,
                                    emitted_closure_shaders,
                                    error_message))
    {
      return finish(false);
    }
    if (!node.links.contains("bsdf") && !node.links.contains("edf")) {
      set_error(error_message,
                "ND_mix_surfaceshader input ND_surface requires a connected bsdf or edf");
      return finish(false);
    }
    const pxr::UsdShadeInput opacity = surface.GetInput(pxr::TfToken("opacity"));
    if (opacity && opacity.HasConnectedSource()) {
      set_error(error_message,
                "ND_mix_surfaceshader cannot yet mix non-unit surfaceshader opacity: " + nodedef);
      return finish(false);
    }
    if (opacity) {
      float value = 1.0f;
      if (opacity.GetTypeName() != pxr::SdfValueTypeNames->Float || !opacity.Get(&value) ||
          value != 1.0f)
      {
        set_error(error_message,
                  "ND_mix_surfaceshader currently admits only unit-opacity ND_surface inputs");
        return finish(false);
      }
    }
    const pxr::UsdShadeInput thin_walled = surface.GetInput(pxr::TfToken("thin_walled"));
    if (thin_walled && (!read_surface_boolean_input(
                            surface, nodedef.c_str(), "thin_walled", &node, error_message) ||
                        node.int_inputs.at("thin_walled") != 0))
    {
      set_error(error_message,
                "ND_surface thin_walled has no Cycles equivalent in mix_surfaceshader");
      return finish(false);
    }
    for (const pxr::UsdShadeInput &surface_input : surface.GetInputs()) {
      const string name = surface_input.GetBaseName().GetString();
      if (name != "bsdf" && name != "edf" && name != "opacity" && name != "thin_walled") {
        set_error(error_message, nodedef + " has no direct Cycles equivalent: " + name);
        return finish(false);
      }
    }
  }
  else if (nodedef == standard_surface_id || nodedef == standard_surface_100_id) {
    /* Mixing a partially transparent Standard Surface needs different closure
     * semantics. The MaterialX default is unit opacity when the port is absent. */
    const pxr::UsdShadeInput opacity = surface.GetInput(pxr::TfToken("opacity"));
    if (opacity) {
      pxr::GfVec3f value;
      if (opacity.GetTypeName() != pxr::SdfValueTypeNames->Color3f ||
          opacity.GetAttr().GetNumTimeSamples() != 0 ||
          composed_connection_count(opacity.GetAttr()) != 0 || !opacity.Get(&value) ||
          value != pxr::GfVec3f(1.0f, 1.0f, 1.0f))
      {
        set_error(
            error_message,
            "ND_mix_surfaceshader admits only omitted or literal white standard_surface opacity");
        return finish(false);
      }
    }
    node.nodedef = standard_surface_id;
    bool has_supported_input = false;
    if (!read_standard_surface_inputs(surface,
                                      graph,
                                      &node,
                                      &has_supported_input,
                                      emitted_float_shaders,
                                      emitted_color4_shaders,
                                      emitted_normalmap_shaders,
                                      error_message))
    {
      return finish(false);
    }
  }
  else if (nodedef == mix_surfaceshader_id) {
    Link bg;
    Link fg;
    if (!read_connected_unit_opacity_surface_shader(surface.GetInput(pxr::TfToken("bg")),
                                                    graph,
                                                    &bg,
                                                    emitted_float_shaders,
                                                    emitted_color4_shaders,
                                                    emitted_closure_shaders,
                                                    emitted_normalmap_shaders,
                                                    emitted_surface_shaders,
                                                    active_surface_shaders,
                                                    error_message) ||
        !read_connected_unit_opacity_surface_shader(surface.GetInput(pxr::TfToken("fg")),
                                                    graph,
                                                    &fg,
                                                    emitted_float_shaders,
                                                    emitted_color4_shaders,
                                                    emitted_closure_shaders,
                                                    emitted_normalmap_shaders,
                                                    emitted_surface_shaders,
                                                    active_surface_shaders,
                                                    error_message) ||
        !read_surface_float_input(surface,
                                  mix_surfaceshader_id,
                                  "mix",
                                  graph,
                                  &node,
                                  emitted_float_shaders,
                                  emitted_color4_shaders,
                                  error_message))
    {
      return finish(false);
    }
    node.links["bg"] = bg;
    node.links["fg"] = fg;
    for (const pxr::UsdShadeInput &surface_input : surface.GetInputs()) {
      const string name = surface_input.GetBaseName().GetString();
      if (name != "fg" && name != "bg" && name != "mix") {
        set_error(error_message,
                  string(mix_surfaceshader_id) + " has no direct Cycles equivalent: " + name);
        return finish(false);
      }
    }
  }
  else if (nodedef == open_pbr_surface_id || nodedef_inherits_from(surface, open_pbr_surface_id)) {
    /* Batch 36: OpenPBR as a unit-opacity operand (two-sided surfacematerial
     * backsurfaceshader, mix_surfaceshader fg/bg). The front-path OpenPBR
     * reader and input set are reused verbatim; graph.cpp lowers it to the
     * same PrincipledBsdf whose BSDF output becomes the closure operand.
     * Opacity semantics as for standard_surface above: geometry_opacity
     * (open_pbr_surface.mtlx float, default 1.0) must be omitted, unvalued
     * or an unconnected, non-time-sampled literal 1.0 -- a partially
     * transparent OpenPBR would need its Alpha mix inside the operand. */
    const pxr::UsdShadeInput opacity = surface.GetInput(pxr::TfToken("geometry_opacity"));
    if (opacity && (opacity.GetAttr().HasAuthoredValueOpinion() ||
                    composed_connection_count(opacity.GetAttr()) != 0))
    {
      float value = 0.0f;
      if (opacity.GetTypeName() != pxr::SdfValueTypeNames->Float ||
          opacity.GetAttr().GetNumTimeSamples() != 0 ||
          composed_connection_count(opacity.GetAttr()) != 0 || !opacity.Get(&value) ||
          value != 1.0f)
      {
        set_error(error_message,
                  "ND_mix_surfaceshader admits only omitted or literal 1.0 OpenPBR "
                  "geometry_opacity");
        return finish(false);
      }
    }
    node.nodedef = open_pbr_surface_id;
    bool has_supported_input = false;
    if (!read_open_pbr_surface_inputs(surface,
                                      graph,
                                      &node,
                                      &has_supported_input,
                                      emitted_float_shaders,
                                      emitted_color4_shaders,
                                      emitted_normalmap_shaders,
                                      error_message))
    {
      return finish(false);
    }
    for (const pxr::UsdShadeInput &surface_input : surface.GetInputs()) {
      if (!is_supported_open_pbr_input(surface_input.GetBaseName().GetString()) &&
          !is_unsupported_open_pbr_input_at_declared_default(surface_input))
      {
        set_error(error_message,
                  "OpenPBR input has no direct Cycles equivalent: " +
                      surface_input.GetBaseName().GetString());
        return finish(false);
      }
    }
    if (!has_supported_input) {
      set_error(error_message, "OpenPBR has no supported inputs");
      return finish(false);
    }
    if (node.links.contains("geometry_opacity") ||
        (node.inputs.contains("geometry_opacity") && node.inputs.at("geometry_opacity") != 1.0f))
    {
      set_error(
          error_message,
          "ND_mix_surfaceshader admits only omitted or literal 1.0 OpenPBR geometry_opacity");
      return finish(false);
    }
  }
  else {
    set_error(error_message,
              "ND_mix_surfaceshader input has no registered unit-opacity surfaceshader lowerer: " +
                  nodedef);
    return finish(false);
  }

  graph->nodes.push_back(std::move(node));
  emitted_surface_shaders->emplace(shader_path, graph->nodes.back().name);
  *result = {graph->nodes.back().name, "out", Type::SurfaceShader};
  return finish(true);
}

/** Real ND_convert_*_surfaceshader semantic lowerer: reads the single real
 *  `in` input (its declared type is exactly determined by `convert_id`,
 *  matching the real nodedef in libraries/stdlib/stdlib_defs.mtlx) and
 *  populates `unlit` with the emission_color (and, for color4/vector4,
 *  opacity) that the real NG_convert_<type>_surfaceshader reference
 *  nodegraph in stdlib_ng.mtlx computes. Connected inputs are resolved by
 *  the existing typed value readers and inserted into `graph` before the
 *  constructed terminal surface is committed. */
bool read_convert_to_surfaceshader_in(const pxr::UsdShadeShader &surface,
                                      const string &convert_id,
                                      Graph *graph,
                                      Node *unlit,
                                      std::unordered_map<string, string> *emitted_float_shaders,
                                      std::unordered_map<string, string> *emitted_color4_shaders,
                                      string *error_message)
{
  const pxr::UsdShadeInput input = surface.GetInput(pxr::TfToken("in"));
  if (!input) {
    set_error(error_message, convert_id + " has no 'in' value");
    return false;
  }
  if (convert_id == convert_color3_surfaceshader_id) {
    if (input.GetTypeName() != pxr::SdfValueTypeNames->Color3f) {
      set_error(error_message, convert_id + " 'in' must have color3f type");
      return false;
    }
    if (input.HasConnectedSource()) {
      Link value;
      std::unordered_set<string> active_shaders;
      if (!read_color_output(input,
                             graph,
                             &value,
                             &active_shaders,
                             emitted_color4_shaders,
                             0,
                             error_message,
                             emitted_float_shaders))
      {
        return false;
      }
      unlit->links["emission_color"] = value;
      return true;
    }
    pxr::GfVec3f value;
    if (!input.Get(&value)) {
      set_error(error_message, convert_id + " 'in' has no color3f value");
      return false;
    }
    unlit->color3_inputs["emission_color"] = make_float3(value[0], value[1], value[2]);
    return true;
  }
  if (convert_id == convert_color4_surfaceshader_id) {
    if (input.GetTypeName() != pxr::SdfValueTypeNames->Color4f) {
      set_error(error_message, convert_id + " 'in' must have color4f type");
      return false;
    }
    if (input.HasConnectedSource()) {
      Link value;
      std::unordered_set<string> active_shaders;
      if (!read_color4_output(
              input, graph, &value, &active_shaders, emitted_color4_shaders, 0, error_message))
      {
        return false;
      }
      Node convert;
      convert.name = unique_node_name(*graph,
                                      surface.GetPrim().GetName().GetString() + ".emission_color",
                                      surface.GetPath().GetString() + ".emission_color");
      convert.nodedef = convert_color4_color3_id;
      convert.links["in"] = value;
      convert.outputs["out"] = Type::Color3;
      unlit->links["emission_color"] = {convert.name, "out", Type::Color3};
      Node opacity;
      opacity.name = unique_node_name(*graph,
                                      surface.GetPrim().GetName().GetString() + ".opacity",
                                      surface.GetPath().GetString() + ".opacity");
      opacity.nodedef = extract_color4_id;
      opacity.links["in"] = value;
      opacity.int_inputs["index"] = 3;
      opacity.outputs["out"] = Type::Float;
      unlit->links["opacity"] = {opacity.name, "out", Type::Float};
      graph->nodes.push_back(std::move(convert));
      graph->nodes.push_back(std::move(opacity));
      return true;
    }
    pxr::GfVec4f value;
    if (!input.Get(&value)) {
      set_error(error_message, convert_id + " 'in' has no color4f value");
      return false;
    }
    unlit->color3_inputs["emission_color"] = make_float3(value[0], value[1], value[2]);
    unlit->inputs["opacity"] = value[3];
    return true;
  }
  if (convert_id == convert_float_surfaceshader_id) {
    if (input.GetTypeName() != pxr::SdfValueTypeNames->Float) {
      set_error(error_message, convert_id + " 'in' must have float type");
      return false;
    }
    if (input.HasConnectedSource()) {
      Link value;
      std::unordered_set<string> active_shaders;
      if (!read_float_output(input,
                             graph,
                             &value,
                             &active_shaders,
                             emitted_float_shaders,
                             emitted_color4_shaders,
                             0,
                             error_message))
      {
        return false;
      }
      Node convert;
      convert.name = unique_node_name(*graph,
                                      surface.GetPrim().GetName().GetString() + ".emission_color",
                                      surface.GetPath().GetString() + ".emission_color");
      convert.nodedef = convert_float_color3_id;
      convert.links["in"] = value;
      convert.outputs["out"] = Type::Color3;
      unlit->links["emission_color"] = {convert.name, "out", Type::Color3};
      graph->nodes.push_back(std::move(convert));
      return true;
    }
    float value;
    if (!input.Get(&value)) {
      set_error(error_message, convert_id + " 'in' has no float value");
      return false;
    }
    unlit->color3_inputs["emission_color"] = make_float3(value, value, value);
    return true;
  }
  if (convert_id == convert_vector2_surfaceshader_id) {
    if (input.GetTypeName() != pxr::SdfValueTypeNames->Float2) {
      set_error(error_message, convert_id + " 'in' must have float2 type");
      return false;
    }
    if (input.HasConnectedSource()) {
      Link value;
      std::unordered_set<string> active_shaders;
      if (!read_vector2_output(input, graph, &value, &active_shaders, 0, error_message)) {
        return false;
      }
      Node convert;
      convert.name = unique_node_name(*graph,
                                      surface.GetPrim().GetName().GetString() + ".emission_color",
                                      surface.GetPath().GetString() + ".emission_color");
      convert.nodedef = convert_vector2_color3_id;
      convert.links["in"] = value;
      convert.outputs["out"] = Type::Color3;
      unlit->links["emission_color"] = {convert.name, "out", Type::Color3};
      graph->nodes.push_back(std::move(convert));
      return true;
    }
    pxr::GfVec2f value;
    if (!input.Get(&value)) {
      set_error(error_message, convert_id + " 'in' has no float2 value");
      return false;
    }
    unlit->color3_inputs["emission_color"] = make_float3(value[0], value[1], 0.0f);
    return true;
  }
  if (convert_id == convert_vector3_surfaceshader_id) {
    if (!is_usd_vector3_type(input.GetTypeName())) {
      set_error(error_message, convert_id + " 'in' must have float3 or vector3f type");
      return false;
    }
    if (input.HasConnectedSource()) {
      Link value;
      std::unordered_set<string> active_shaders;
      if (!read_vector3_output(input, graph, &value, &active_shaders, 0, error_message)) {
        return false;
      }
      Node convert;
      convert.name = unique_node_name(*graph,
                                      surface.GetPrim().GetName().GetString() + ".emission_color",
                                      surface.GetPath().GetString() + ".emission_color");
      convert.nodedef = convert_vector3_color3_id;
      convert.links["in"] = value;
      convert.outputs["out"] = Type::Color3;
      unlit->links["emission_color"] = {convert.name, "out", Type::Color3};
      graph->nodes.push_back(std::move(convert));
      return true;
    }
    pxr::GfVec3f value;
    if (!input.Get(&value)) {
      set_error(error_message, convert_id + " 'in' has no float3 value");
      return false;
    }
    unlit->color3_inputs["emission_color"] = make_float3(value[0], value[1], value[2]);
    return true;
  }
  if (convert_id == convert_vector4_surfaceshader_id) {
    if (input.GetTypeName() != pxr::SdfValueTypeNames->Float4) {
      set_error(error_message, convert_id + " 'in' must have float4 type");
      return false;
    }
    if (input.HasConnectedSource()) {
      Link value;
      std::unordered_set<string> active_shaders;
      std::unordered_map<string, string> emitted_vector4_shaders;
      if (!read_vector4_output(
              input, graph, &value, &active_shaders, &emitted_vector4_shaders, 0, error_message))
      {
        return false;
      }
      Node convert;
      convert.name = unique_node_name(*graph,
                                      surface.GetPrim().GetName().GetString() + ".emission_color",
                                      surface.GetPath().GetString() + ".emission_color");
      convert.nodedef = convert_vector4_color3_id;
      convert.links["in"] = value;
      convert.outputs["out"] = Type::Color3;
      unlit->links["emission_color"] = {convert.name, "out", Type::Color3};
      Node opacity;
      opacity.name = unique_node_name(*graph,
                                      surface.GetPrim().GetName().GetString() + ".opacity",
                                      surface.GetPath().GetString() + ".opacity");
      opacity.nodedef = extract_vector4_id;
      opacity.links["in"] = value;
      opacity.int_inputs["index"] = 3;
      opacity.outputs["out"] = Type::Float;
      unlit->links["opacity"] = {opacity.name, "out", Type::Float};
      graph->nodes.push_back(std::move(convert));
      graph->nodes.push_back(std::move(opacity));
      return true;
    }
    pxr::GfVec4f value;
    if (!input.Get(&value)) {
      set_error(error_message, convert_id + " 'in' has no float4 value");
      return false;
    }
    unlit->color3_inputs["emission_color"] = make_float3(value[0], value[1], value[2]);
    unlit->inputs["opacity"] = value[3];
    return true;
  }
  if (convert_id == convert_integer_surfaceshader_id) {
    if (input.GetTypeName() != pxr::SdfValueTypeNames->Int) {
      set_error(error_message, convert_id + " 'in' must have int type");
      return false;
    }
    if (input.HasConnectedSource()) {
      Link value;
      std::unordered_set<string> active_shaders;
      std::unordered_map<string, string> emitted_integer_shaders;
      if (!read_integer_output(
              input, graph, &value, &active_shaders, &emitted_integer_shaders, 0, error_message))
      {
        return false;
      }
      Node convert;
      convert.name = unique_node_name(*graph,
                                      surface.GetPrim().GetName().GetString() + ".emission_color",
                                      surface.GetPath().GetString() + ".emission_color");
      convert.nodedef = convert_integer_color3_id;
      convert.links["in"] = value;
      convert.outputs["out"] = Type::Color3;
      unlit->links["emission_color"] = {convert.name, "out", Type::Color3};
      graph->nodes.push_back(std::move(convert));
      return true;
    }
    int value;
    if (!input.Get(&value)) {
      set_error(error_message, convert_id + " 'in' has no int value");
      return false;
    }
    const float f = float(value);
    unlit->color3_inputs["emission_color"] = make_float3(f, f, f);
    return true;
  }
  if (convert_id == convert_boolean_surfaceshader_id) {
    if (input.GetTypeName() != pxr::SdfValueTypeNames->Bool) {
      set_error(error_message, convert_id + " 'in' must have bool type");
      return false;
    }
    if (input.HasConnectedSource()) {
      Link value;
      std::unordered_set<string> active_shaders;
      std::unordered_map<string, string> emitted_boolean_shaders;
      if (!read_boolean_output(
              input, graph, &value, &active_shaders, &emitted_boolean_shaders, 0, error_message))
      {
        return false;
      }
      Node convert;
      convert.name = unique_node_name(*graph,
                                      surface.GetPrim().GetName().GetString() + ".emission_color",
                                      surface.GetPath().GetString() + ".emission_color");
      convert.nodedef = convert_boolean_color3_id;
      convert.links["in"] = value;
      convert.outputs["out"] = Type::Color3;
      unlit->links["emission_color"] = {convert.name, "out", Type::Color3};
      graph->nodes.push_back(std::move(convert));
      return true;
    }
    bool value;
    if (!input.Get(&value)) {
      set_error(error_message, convert_id + " 'in' has no bool value");
      return false;
    }
    const float f = value ? 1.0f : 0.0f;
    unlit->color3_inputs["emission_color"] = make_float3(f, f, f);
    return true;
  }
  set_error(error_message, convert_id + " is not a recognized convert-to-surfaceshader NodeDef");
  return false;
}

/** ND_surface thin_walled=true admission.
 *
 * MaterialX 1.39 thin_walled only changes how *transmitted* light enters
 * the object: a non-thin surface bounds a closed volume (refraction into a
 * medium, subsurface random walk), while a thin-walled surface scatters
 * transmitted light straight out of the far side of the same sheet. The OSL
 * reference mx_surface (pbrlib/genosl/mx_surface.osl) ignores the flag
 * altogether; MDL forwards it to material(thin_walled:).
 *
 * Every Cycles surface closure that neither refracts nor enters a volume is
 * already a thin, two-sided sheet: Translucent is diffuse transmission
 * through the sheet, diffuse/sheen/metal only reflect. For a bsdf tree built
 * solely from such closures thin_walled=true therefore lowers to exactly the
 * same Cycles closures as thin_walled=false. Refracting or volumetric leaves
 * (dielectric, subsurface, LAMA sss/iridescence, hair) still fail closed. */
bool thin_walled_invariant_bsdf(const Graph &graph, const string &node_name, const int depth = 0)
{
  if (depth > 64) {
    return false;
  }
  const auto node = std::find_if(
      graph.nodes.begin(), graph.nodes.end(), [&](const Node &n) { return n.name == node_name; });
  if (node == graph.nodes.end()) {
    return false;
  }
  const string &nodedef = node->nodedef;
  if (nodedef == translucent_bsdf_id || nodedef == oren_nayar_diffuse_bsdf_id ||
      nodedef == burley_diffuse_bsdf_id || nodedef == sheen_bsdf_id ||
      nodedef == conductor_bsdf_id || nodedef == lama_diffuse_id ||
      nodedef == lama_translucent_id || nodedef == lama_sheen_id || nodedef == lama_conductor_id ||
      nodedef == generalized_schlick_bsdf_id)
  {
    /* generalized_schlick_bsdf: validate() admits scatter_mode R only. */
    return true;
  }
  if (nodedef == mix_bsdf_id || nodedef == add_bsdf_id || nodedef == multiply_bsdff_id ||
      nodedef == multiply_bsdfc_id || nodedef == lama_add_bsdf_id || nodedef == lama_mix_bsdf_id)
  {
    bool has_closure = false;
    for (const auto &[name, link] : node->links) {
      if (link.type != Type::SurfaceShader && link.type != Type::BSDF) {
        continue; /* weights / mix factors / tints */
      }
      has_closure = true;
      if (!thin_walled_invariant_bsdf(graph, link.source_node, depth + 1)) {
        return false;
      }
    }
    return has_closure;
  }
  return false;
}

/** ND_surfacematerial displacementshader input (shared by the single- and
 *  two-sided surfacematerial paths of read_usdshade_graph()). */
bool read_surface_material_displacement(const pxr::UsdShadeShader &surface_material,
                                        Graph *parsed,
                                        std::unordered_map<string, string> *emitted_float_shaders,
                                        string *error_message)
{
  const pxr::UsdShadeInput displacement = surface_material.GetInput(
      pxr::TfToken("displacementshader"));
  if (!displacement || !displacement.HasConnectedSource()) {
    return true;
  }
  pxr::UsdShadeShader displacement_source;
  bool null_displacement_default = false;
  if (!connected_shader_eliding_identity_dot(displacement,
                                             dot_displacementshader_id,
                                             &displacement_source,
                                             error_message,
                                             &null_displacement_default))
  {
    return false;
  }
  DisplacementValue displacement_value;
  if (null_displacement_default) {
    /* SDK null displacementshader default: zero vector offset. */
    displacement_value.is_vector3 = true;
  }
  std::unordered_set<string> active_displacement_shaders;
  if (!null_displacement_default && !read_displacement_shader(displacement_source,
                                                              parsed,
                                                              &displacement_value,
                                                              emitted_float_shaders,
                                                              &active_displacement_shaders,
                                                              error_message))
  {
    return false;
  }
  parsed->displacement_is_vector3 = displacement_value.is_vector3;
  if (displacement_value.is_vector3) {
    parsed->displacement_vector3 = displacement_value.vector;
  }
  else {
    parsed->displacement = displacement_value.scalar;
  }
  parsed->displacement_scale = displacement_value.scale;
  parsed->has_displacement = true;
  return true;
}

/** Two-sided ND_surfacematerial (MaterialX 1.39 stdlib_defs.mtlx): a connected
 *  backsurfaceshader shades back-facing geometry and surfaceshader shades
 *  front-facing geometry. Lowered as one IR node (nodedef ND_surfacematerial,
 *  links surfaceshader/backsurfaceshader). graph.cpp renders the front
 *  surfaceshader on BOTH faces with no Geometry.Backfacing split (user rulings
 *  2026-11-22 Q9/Q9b, matching the MaterialX 1.39.4 genosl/genglsl/genmsl/genmdl
 *  back ends; ND_lama_surface materialBack likewise, Q8); the back operand is
 *  still read, validated and lowered, but left unconnected. Both operands go
 *  through the ND_mix_surfaceshader operand reader, so the admitted surface
 *  models and the unit-opacity restriction are exactly mix_surfaceshader's
 *  (batch 36: including unit-opacity OpenPBR); anything else stays an explicit
 *  refusal. */
bool read_two_sided_surface_material(const pxr::UsdShadeShader &surface_material,
                                     Graph *parsed,
                                     string *error_message)
{
  const pxr::UsdShadeInput front = surface_material.GetInput(pxr::TfToken("surfaceshader"));
  const pxr::UsdShadeInput back = surface_material.GetInput(pxr::TfToken("backsurfaceshader"));
  for (const pxr::UsdShadeInput &material_input : surface_material.GetInputs()) {
    const string name = material_input.GetBaseName().GetString();
    if (name != "surfaceshader" && name != "backsurfaceshader" && name != "displacementshader") {
      set_error(error_message,
                string(surface_material_id) + " has no direct Cycles equivalent: " + name);
      return false;
    }
  }
  if (!front || !front.HasConnectedSource()) {
    /* MaterialX: an unconnected surfaceshader is an empty front-face shader;
     * that one-sided combination is not lowered here. */
    set_error(error_message,
              "ND_surfacematerial backsurfaceshader requires a connected 'surfaceshader' input");
    return false;
  }
  if (front.GetConnectedSources().size() != 1 || back.GetConnectedSources().size() != 1) {
    set_error(error_message,
              "ND_surfacematerial surfaceshader/backsurfaceshader must each have exactly one "
              "source");
    return false;
  }

  std::unordered_map<string, string> emitted_float_shaders;
  std::unordered_map<string, string> emitted_color4_shaders;
  std::unordered_map<string, string> emitted_closure_shaders;
  std::unordered_map<string, string> emitted_normalmap_shaders;
  std::unordered_map<string, string> emitted_surface_shaders;
  std::unordered_set<string> active_surface_shaders;
  Link front_link;
  Link back_link;
  const std::pair<const pxr::UsdShadeInput *, Link *> operands[] = {{&front, &front_link},
                                                                    {&back, &back_link}};
  for (const auto &[input, link] : operands) {
    if (!read_connected_unit_opacity_surface_shader(*input,
                                                    parsed,
                                                    link,
                                                    &emitted_float_shaders,
                                                    &emitted_color4_shaders,
                                                    &emitted_closure_shaders,
                                                    &emitted_normalmap_shaders,
                                                    &emitted_surface_shaders,
                                                    &active_surface_shaders,
                                                    error_message))
    {
      if (error_message) {
        *error_message = "ND_surfacematerial " + input->GetBaseName().GetString() + ": " +
                         *error_message;
      }
      return false;
    }
  }
  if (!read_surface_material_displacement(
          surface_material, parsed, &emitted_float_shaders, error_message))
  {
    return false;
  }

  Node node;
  node.name = unique_node_name(*parsed,
                               surface_material.GetPrim().GetName().GetString(),
                               surface_material.GetPath().GetString());
  node.nodedef = surface_material_id;
  node.outputs["out"] = Type::SurfaceShader;
  node.links["surfaceshader"] = front_link;
  node.links["backsurfaceshader"] = back_link;
  parsed->nodes.push_back(std::move(node));
  return true;
}

}  // namespace

/* Shared reader services declared in read_registry.h for per-family reader
 * files. They forward to this file's internal helpers; when a read_core.cpp
 * is carved out, the definitions move there and these forwarders dissolve
 * into the real names. */

void core_set_error(string *error_message, const string &message)
{
  set_error(error_message, message);
}

string core_unique_node_name(const Graph &graph, const string &base_name, const string &shader_path)
{
  return unique_node_name(graph, base_name, shader_path);
}

ProceduralControl core_procedural_control_state(const pxr::UsdShadeInput &input)
{
  return procedural_control_state(input);
}

bool core_is_usd_vector3_type(const pxr::SdfValueTypeName &type)
{
  return is_usd_vector3_type(type);
}

size_t core_composed_connection_count(const pxr::UsdAttribute &attribute)
{
  return composed_connection_count(attribute);
}

bool core_color4_is_finite(const pxr::GfVec4f &value)
{
  return color4_is_finite(value);
}

bool core_read_filename_value_input(const pxr::UsdShadeInput &input,
                                    const string &consumer_nodedef,
                                    const char *input_name,
                                    string *file_path,
                                    string *error_message,
                                    const bool allow_empty)
{
  return read_filename_value_input(
      input, consumer_nodedef, input_name, file_path, error_message, allow_empty);
}

bool core_read_non_color_file_colorspace(const pxr::UsdShadeInput &file,
                                         const string &nodedef,
                                         const string &input_name,
                                         string *colorspace,
                                         string *error_message)
{
  return read_non_color_file_colorspace(file, nodedef, input_name, colorspace, error_message);
}

bool core_connected_shader(const pxr::UsdShadeInput &input,
                           const char *expected_id,
                           pxr::UsdShadeShader *shader,
                           string *error_message,
                           const char *expected_output_name,
                           pxr::UsdAttribute *literal_attribute)
{
  return connected_shader(
      input, expected_id, shader, error_message, expected_output_name, literal_attribute);
}

bool core_read_matrix33_output(const pxr::UsdShadeInput &input,
                               Graph *graph,
                               Link *result,
                               std::unordered_set<string> *active_shaders,
                               std::unordered_map<string, string> *emitted_shaders,
                               const int depth,
                               string *error_message)
{
  return read_matrix33_output(
      input, graph, result, active_shaders, emitted_shaders, depth, error_message);
}

bool core_read_matrix44_output(const pxr::UsdShadeInput &input,
                               Graph *graph,
                               Link *result,
                               std::unordered_set<string> *active_shaders,
                               std::unordered_map<string, string> *emitted_shaders,
                               const int depth,
                               string *error_message)
{
  return read_matrix44_output(
      input, graph, result, active_shaders, emitted_shaders, depth, error_message);
}

bool core_read_matrix33_conditional_operand(const pxr::UsdShadeShader &shader,
                                            const string &nodedef,
                                            const char *input_name,
                                            Graph *graph,
                                            Node *node,
                                            std::unordered_set<string> *active_shaders,
                                            std::unordered_map<string, string> *emitted_shaders,
                                            const int depth,
                                            string *error_message,
                                            const char *usd_input_name)
{
  return read_matrix33_conditional_operand(shader,
                                           nodedef,
                                           input_name,
                                           graph,
                                           node,
                                           active_shaders,
                                           emitted_shaders,
                                           depth,
                                           error_message,
                                           usd_input_name);
}

bool core_read_matrix44_conditional_operand(const pxr::UsdShadeShader &shader,
                                            const string &nodedef,
                                            const char *input_name,
                                            Graph *graph,
                                            Node *node,
                                            std::unordered_set<string> *active_shaders,
                                            std::unordered_map<string, string> *emitted_shaders,
                                            const int depth,
                                            string *error_message,
                                            const bool allow_affine_delta,
                                            const bool allow_projective,
                                            const char *usd_input_name)
{
  return read_matrix44_conditional_operand(shader,
                                           nodedef,
                                           input_name,
                                           graph,
                                           node,
                                           active_shaders,
                                           emitted_shaders,
                                           depth,
                                           error_message,
                                           allow_affine_delta,
                                           allow_projective,
                                           usd_input_name);
}

bool core_read_vector4_operand(const pxr::UsdShadeShader &shader,
                               const string &nodedef,
                               const char *input_name,
                               Graph *graph,
                               Node *node,
                               std::unordered_set<string> *active_shaders,
                               const int depth,
                               string *error_message)
{
  return read_vector4_operand(
      shader, nodedef, input_name, graph, node, active_shaders, depth, error_message);
}

RuntimeMatrixSelect core_read_runtime_matrix_select_consumer(
    const pxr::UsdShadeShader &consumer,
    const string &nodedef,
    const Type vector_type,
    Graph *graph,
    std::unordered_set<string> *active_shaders,
    const int depth,
    Link *result,
    string *error_message)
{
  return read_runtime_matrix_select_consumer(
      consumer, nodedef, vector_type, graph, active_shaders, depth, result, error_message);
}

int core_fold_static_affine_divisor44(const pxr::UsdShadeShader &shader,
                                      Node *node,
                                      const int depth,
                                      string *error_message)
{
  return fold_static_affine_divisor44(shader, node, depth, error_message);
}

bool core_full16_inverse(const std::array<float, 16> &m, std::array<float, 16> *out)
{
  return full16_inverse(m, out);
}

bool core_inspect_vector2_math_combine_sdk_default(const pxr::UsdShadeShader &shader,
                                                   const string &nodedef,
                                                   const char *input_name,
                                                   bool *use_default,
                                                   float *default_value,
                                                   string *error_message)
{
  return inspect_vector2_math_combine_sdk_default(
      shader, nodedef, input_name, use_default, default_value, error_message);
}

bool core_inspect_convert3_sdk_default(const pxr::UsdShadeShader &shader,
                                       const string &nodedef,
                                       bool *is_default,
                                       string *error_message)
{
  return inspect_convert3_sdk_default(shader, nodedef, is_default, error_message);
}

bool core_inspect_convert_vector_sdk_default(const pxr::UsdShadeShader &shader,
                                             const string &nodedef,
                                             bool *is_default,
                                             string *error_message)
{
  return inspect_convert_vector_sdk_default(shader, nodedef, is_default, error_message);
}

bool core_read_constant_vector4_output(const pxr::UsdShadeShader &source,
                                       pxr::GfVec4f *value,
                                       string *error_message)
{
  return read_constant_vector4_output(source, value, error_message);
}

bool core_scalar_math_nodedef_default(const string &nodedef,
                                      const char *input_name,
                                      float *value)
{
  return scalar_math_nodedef_default(nodedef, input_name, value);
}

bool core_shader_has_exact_signature(const pxr::UsdShadeShader &shader,
                                     const std::initializer_list<const char *> expected_inputs,
                                     const std::initializer_list<const char *> expected_outputs,
                                     string *error_message)
{
  return shader_has_exact_signature(shader, expected_inputs, expected_outputs, error_message);
}

bool core_shader_inputs_within_signature(
    const pxr::UsdShadeShader &shader,
    const string &nodedef,
    const std::initializer_list<const char *> declared_inputs,
    const std::initializer_list<const char *> expected_outputs,
    string *error_message)
{
  return shader_inputs_within_signature(
      shader, nodedef, declared_inputs, expected_outputs, error_message);
}

bool core_constant_source_value(const pxr::UsdShadeInput &input, pxr::VtValue *value)
{
  return constant_source_value(input, value);
}

bool core_usd_value_types_match(const pxr::SdfValueTypeName &actual,
                                const pxr::SdfValueTypeName &expected)
{
  return usd_value_types_match(actual, expected);
}

bool core_read_procedural_float_control(const pxr::UsdShadeShader &source,
                                        const string &nodedef,
                                        const char *name,
                                        const float default_value,
                                        const bool require_positive,
                                        Graph *graph,
                                        Node *node,
                                        std::unordered_set<string> *active_shaders,
                                        std::unordered_map<string, string> *emitted_shaders,
                                        std::unordered_map<string, string> *emitted_color4_shaders,
                                        const int depth,
                                        string *error_message)
{
  return read_procedural_float_control(source,
                                       nodedef,
                                       name,
                                       default_value,
                                       require_positive,
                                       graph,
                                       node,
                                       depth,
                                       error_message,
                                       {active_shaders, emitted_shaders, emitted_color4_shaders});
}

bool core_read_integer_output(const pxr::UsdShadeInput &input,
                              Graph *graph,
                              Link *result,
                              std::unordered_set<string> *active_shaders,
                              std::unordered_map<string, string> *emitted_shaders,
                              const int depth,
                              string *error_message)
{
  return read_integer_output(
      input, graph, result, active_shaders, emitted_shaders, depth, error_message);
}

/* Typed wrappers over the shared read_uniform_procedural_control template (a
 * selector or uniform control: literal, constant-driven or omitted). */
bool core_read_uniform_procedural_control(const pxr::UsdShadeShader &source,
                                          const string &nodedef,
                                          const char *name,
                                          const pxr::SdfValueTypeName &type,
                                          const int default_value,
                                          int *result,
                                          string *error_message)
{
  return read_uniform_procedural_control(
      source, nodedef, name, type, default_value, result, error_message);
}

bool core_read_uniform_procedural_control(const pxr::UsdShadeShader &source,
                                          const string &nodedef,
                                          const char *name,
                                          const pxr::SdfValueTypeName &type,
                                          const float default_value,
                                          float *result,
                                          string *error_message)
{
  return read_uniform_procedural_control(
      source, nodedef, name, type, default_value, result, error_message);
}

bool core_read_uniform_procedural_control(const pxr::UsdShadeShader &source,
                                          const string &nodedef,
                                          const char *name,
                                          const pxr::SdfValueTypeName &type,
                                          const bool default_value,
                                          bool *result,
                                          string *error_message)
{
  return read_uniform_procedural_control(
      source, nodedef, name, type, default_value, result, error_message);
}

bool core_read_uniform_procedural_control(const pxr::UsdShadeShader &source,
                                          const string &nodedef,
                                          const char *name,
                                          const pxr::SdfValueTypeName &type,
                                          const pxr::GfVec2f &default_value,
                                          pxr::GfVec2f *result,
                                          string *error_message)
{
  return read_uniform_procedural_control(
      source, nodedef, name, type, default_value, result, error_message);
}

bool core_read_uniform_procedural_control(const pxr::UsdShadeShader &source,
                                          const string &nodedef,
                                          const char *name,
                                          const pxr::SdfValueTypeName &type,
                                          const pxr::GfVec3f &default_value,
                                          pxr::GfVec3f *result,
                                          string *error_message)
{
  return read_uniform_procedural_control(
      source, nodedef, name, type, default_value, result, error_message);
}

bool core_read_uniform_integer_selector(const pxr::UsdShadeInput &input,
                                        const string &consumer_nodedef,
                                        const char *input_name,
                                        int *value,
                                        string *error_message)
{
  return read_uniform_integer_selector(input, consumer_nodedef, input_name, value, error_message);
}

bool core_read_constant_color4_output(const pxr::UsdShadeShader &source,
                                      pxr::GfVec4f *value,
                                      string *error_message)
{
  return read_constant_color4_output(source, value, error_message);
}

bool core_read_color3_operand(const pxr::UsdShadeShader &shader,
                              const string &nodedef,
                              const char *input_name,
                              Graph *graph,
                              Node *node,
                              std::unordered_set<string> *active_shaders,
                              std::unordered_map<string, string> *emitted_color4_shaders,
                              const int depth,
                              string *error_message)
{
  return read_color3_operand(shader,
                             nodedef,
                             input_name,
                             graph,
                             node,
                             active_shaders,
                             emitted_color4_shaders,
                             depth,
                             error_message);
}

bool core_read_boolean_output(const pxr::UsdShadeInput &input,
                              Graph *graph,
                              Link *result,
                              std::unordered_set<string> *active_shaders,
                              std::unordered_map<string, string> *emitted_shaders,
                              const int depth,
                              string *error_message)
{
  return read_boolean_output(
      input, graph, result, active_shaders, emitted_shaders, depth, error_message);
}

bool core_read_literal_vector2_input(const pxr::UsdShadeShader &shader,
                                     const string &nodedef,
                                     const char *input_name,
                                     Node *node,
                                     string *error_message)
{
  return read_literal_vector2_input(shader, nodedef, input_name, node, error_message);
}

bool core_read_literal_vector3_input(const pxr::UsdShadeShader &shader,
                                     const string &nodedef,
                                     const char *input_name,
                                     Node *node,
                                     string *error_message)
{
  return read_literal_vector3_input(shader, nodedef, input_name, node, error_message);
}

bool core_read_image_vector_texcoord(const pxr::UsdShadeShader &source,
                                     const string &nodedef,
                                     Graph *graph,
                                     Link *result,
                                     const int depth,
                                     string *error_message)
{
  return read_image_vector_texcoord(source, nodedef, graph, result, depth, error_message);
}

bool core_read_image_sdk_empty_filename(const pxr::UsdShadeShader &source,
                                        const string &nodedef,
                                        bool *empty_file,
                                        string *error_message)
{
  return read_image_sdk_empty_filename(source, nodedef, empty_file, error_message);
}

string core_texcoord_attribute_name(const int index)
{
  return texcoord_attribute_name(index);
}

bool core_read_string_value_input(const pxr::UsdShadeInput &input,
                                  const string &consumer_nodedef,
                                  const char *input_name,
                                  const bool require_non_empty,
                                  string *value,
                                  string *error_message)
{
  return read_string_value_input(
      input, consumer_nodedef, input_name, require_non_empty, value, error_message);
}

bool core_read_integer_b_constant_arm(const pxr::UsdShadeInput &input,
                                      const string &nodedef,
                                      const char *name,
                                      int *value,
                                      string *error_message)
{
  return read_integer_b_constant_arm(input, nodedef, name, value, error_message);
}

bool core_read_literal_switch_output(const pxr::UsdShadeShader &shader,
                                     const string &nodedef,
                                     const Type type,
                                     Graph *graph,
                                     Node *node,
                                     string *error_message,
                                     std::unordered_set<string> *active_vector4_shaders,
                                     std::unordered_map<string, string> *emitted_vector4_shaders,
                                     const int depth)
{
  return read_literal_switch_output(shader,
                                    nodedef,
                                    type,
                                    graph,
                                    node,
                                    error_message,
                                    active_vector4_shaders,
                                    emitted_vector4_shaders,
                                    depth);
}

bool core_read_integer_predicate_operands(const pxr::UsdShadeShader &shader,
                                          const string &nodedef,
                                          Graph *graph,
                                          Node *node,
                                          const int depth,
                                          string *error_message)
{
  return read_integer_predicate_operands(shader, nodedef, graph, node, depth, error_message);
}

bool core_read_boolean_predicate_operands(
    const pxr::UsdShadeShader &shader,
    const string &nodedef,
    Graph *graph,
    Node *node,
    std::unordered_set<string> *active_boolean_shaders,
    std::unordered_map<string, string> *emitted_boolean_shaders,
    const int depth,
    string *error_message)
{
  return read_boolean_predicate_operands(shader,
                                         nodedef,
                                         graph,
                                         node,
                                         active_boolean_shaders,
                                         emitted_boolean_shaders,
                                         depth,
                                         error_message);
}

bool core_read_float_predicate_operands(
    const pxr::UsdShadeShader &shader,
    const string &nodedef,
    Graph *graph,
    Node *node,
    std::unordered_set<string> *active_float_shaders,
    std::unordered_map<string, string> *emitted_float_shaders,
    std::unordered_map<string, string> *emitted_color4_shaders,
    const int depth,
    string *error_message)
{
  return read_float_predicate_operands(shader,
                                       nodedef,
                                       graph,
                                       node,
                                       active_float_shaders,
                                       emitted_float_shaders,
                                       emitted_color4_shaders,
                                       depth,
                                       error_message);
}

bool core_read_conditional_value_operand(
    const pxr::UsdShadeShader &shader,
    const string &nodedef,
    const char *input_name,
    const Type type,
    Graph *graph,
    Node *node,
    std::unordered_set<string> *active_shaders,
    std::unordered_map<string, string> *emitted_color4_shaders,
    std::unordered_map<string, string> *emitted_vector4_shaders,
    const int depth,
    string *error_message)
{
  return read_conditional_value_operand(shader,
                                        nodedef,
                                        input_name,
                                        type,
                                        graph,
                                        node,
                                        active_shaders,
                                        emitted_color4_shaders,
                                        emitted_vector4_shaders,
                                        depth,
                                        error_message);
}

bool core_read_projected_uniform_float_name(const pxr::UsdShadeShader &consumer,
                                            string *value,
                                            bool *handled,
                                            string *error_message)
{
  return read_projected_uniform_float_name(consumer, value, handled, error_message);
}

bool core_read_vector3_operand(const pxr::UsdShadeShader &shader,
                               const string &nodedef,
                               const char *input_name,
                               Graph *graph,
                               Node *node,
                               std::unordered_set<string> *active_shaders,
                               const int depth,
                               string *error_message)
{
  return read_vector3_operand(
      shader, nodedef, input_name, graph, node, active_shaders, depth, error_message);
}

bool core_read_vector2_operand(const pxr::UsdShadeShader &shader,
                               const string &nodedef,
                               const char *input_name,
                               Graph *graph,
                               Node *node,
                               std::unordered_set<string> *active_shaders,
                               const int depth,
                               string *error_message)
{
  return read_vector2_operand(
      shader, nodedef, input_name, graph, node, active_shaders, depth, error_message);
}

bool core_read_float_operand(const pxr::UsdShadeShader &shader,
                             const string &nodedef,
                             const char *input_name,
                             Graph *graph,
                             Node *node,
                             std::unordered_set<string> *active_shaders,
                             std::unordered_map<string, string> *emitted_shaders,
                             std::unordered_map<string, string> *emitted_color4_shaders,
                             const int depth,
                             string *error_message)
{
  return read_float_operand(shader,
                            nodedef,
                            input_name,
                            graph,
                            node,
                            active_shaders,
                            emitted_shaders,
                            emitted_color4_shaders,
                            depth,
                            error_message);
}

bool core_read_float_output(const pxr::UsdShadeInput &input,
                            Graph *graph,
                            Link *result,
                            std::unordered_set<string> *active_shaders,
                            std::unordered_map<string, string> *emitted_shaders,
                            std::unordered_map<string, string> *emitted_color4_shaders,
                            const int depth,
                            string *error_message)
{
  return read_float_output(input,
                           graph,
                           result,
                           active_shaders,
                           emitted_shaders,
                           emitted_color4_shaders,
                           depth,
                           error_message);
}

bool core_read_float_output(const pxr::UsdShadeInput &input,
                            Graph *graph,
                            Link *result,
                            std::unordered_set<string> *active_shaders,
                            std::unordered_map<string, string> *emitted_shaders,
                            const int depth,
                            string *error_message)
{
  return read_float_output(
      input, graph, result, active_shaders, emitted_shaders, depth, error_message);
}

bool core_read_color_output(const pxr::UsdShadeInput &input,
                            Graph *graph,
                            Link *result,
                            std::unordered_set<string> *active_shaders,
                            std::unordered_map<string, string> *emitted_color4_shaders,
                            const int depth,
                            string *error_message)
{
  return read_color_output(
      input, graph, result, active_shaders, emitted_color4_shaders, depth, error_message);
}

bool core_read_color_output(const pxr::UsdShadeInput &input,
                            Graph *graph,
                            Link *result,
                            std::unordered_set<string> *active_shaders,
                            const int depth,
                            string *error_message)
{
  return read_color_output(input, graph, result, active_shaders, depth, error_message);
}

bool core_read_color4_output(const pxr::UsdShadeInput &input,
                             Graph *graph,
                             Link *result,
                             std::unordered_set<string> *active_shaders,
                             std::unordered_map<string, string> *emitted_shaders,
                             const int depth,
                             string *error_message)
{
  return read_color4_output(
      input, graph, result, active_shaders, emitted_shaders, depth, error_message);
}

bool core_read_vector2_output(const pxr::UsdShadeInput &input,
                              Graph *graph,
                              Link *result,
                              std::unordered_set<string> *active_shaders,
                              const int depth,
                              string *error_message)
{
  return read_vector2_output(input, graph, result, active_shaders, depth, error_message);
}

bool core_read_vector3_output(const pxr::UsdShadeInput &input,
                              Graph *graph,
                              Link *result,
                              std::unordered_set<string> *active_shaders,
                              const int depth,
                              string *error_message)
{
  return read_vector3_output(input, graph, result, active_shaders, depth, error_message);
}

bool core_read_vector4_output(const pxr::UsdShadeInput &input,
                              Graph *graph,
                              Link *result,
                              std::unordered_set<string> *active_shaders,
                              std::unordered_map<string, string> *emitted_shaders,
                              const int depth,
                              string *error_message)
{
  return read_vector4_output(
      input, graph, result, active_shaders, emitted_shaders, depth, error_message);
}

bool read_usdshade_graph(const pxr::UsdShadeMaterial &material,
                         Graph *graph,
                         string *error_message)
{
  if (!material || !graph) {
    set_error(error_message, "A valid USDShade material and destination graph are required");
    return false;
  }

  /* Task 3 TerminalEnumerator: every authored terminal is discovered
   * independently. Previously this function returned immediately when no
   * surface terminal was connected, which meant a volume-only (or
   * displacement-only, or light-only) material was silently rejected even
   * though its volume/displacement/light content was completely valid --
   * this is the volume early-return the compiler is meant to remove. All
   * terminals are still committed atomically: nothing is written to
   * `*graph` until every authored terminal below has independently
   * validated. */
  Graph parsed;
  bool has_any_terminal = false;

  string light_node_name;
  string light_nodedef;
  bool light_present = false;
  if (!read_light_terminal(
          material, &light_node_name, &light_nodedef, &light_present, error_message))
  {
    return false;
  }
  if (light_present) {
    has_any_terminal = true;
  }

  pxr::UsdShadeOutput surface_output = material.GetSurfaceOutput(mtlx_render_context);
  if (!surface_output) {
    surface_output = material.GetSurfaceOutput();
  }
  if (!surface_output || !surface_output.HasConnectedSource()) {
    const pxr::UsdShadeOutput controlled_surface_output = resolve_controlled_scoped_output(
        material, "surface");
    if (controlled_surface_output && controlled_surface_output.HasConnectedSource()) {
      surface_output = controlled_surface_output;
    }
  }
  bool surface_present = surface_output && surface_output.HasConnectedSource();
  if (surface_present) {
    const auto sources = surface_output.GetConnectedSources();
    if (sources.size() == 1 &&
        terminal_chain_is_empty(
            sources[0].source, sources[0].sourceName, sources[0].sourceType, false))
    {
      /* Empty surface terminal (<surfacematerial/> with no shader): no
       * surface closure, which Cycles renders black like MaterialX. It is
       * still an authored terminal, so the material is not "unbound". */
      surface_present = false;
      has_any_terminal = true;
    }
  }
  if (surface_present) {
    /* Two-sided ND_surfacematerial (connected backsurfaceshader): lowered by
     * its own reader, so the single-surface model dispatch below is skipped. */
    const auto sources = surface_output.GetConnectedSources();
    pxr::UsdShadeShader surface_material;
    std::unordered_set<string> active_endpoints;
    if (sources.size() == 1 && resolve_connected_shader(sources[0].source,
                                                        sources[0].sourceName,
                                                        sources[0].sourceType,
                                                        surface_material_id,
                                                        surface_output.GetTypeName(),
                                                        &surface_material,
                                                        &active_endpoints,
                                                        0,
                                                        nullptr))
    {
      const pxr::UsdShadeInput back = surface_material.GetInput(pxr::TfToken("backsurfaceshader"));
      if (back && back.HasConnectedSource()) {
        if (!read_two_sided_surface_material(surface_material, &parsed, error_message)) {
          return false;
        }
        surface_present = false;
        has_any_terminal = true;
      }
    }
  }

  Node open_pbr;
  string open_pbr_path_for_naming;
  Node standard_surface;
  string standard_surface_path_for_naming;
  Node unlit;
  string unlit_path_for_naming;
  Node usd_preview;
  string usd_preview_path_for_naming;
  Node gltf_pbr_node;
  string gltf_pbr_path_for_naming;
  Node disney_principled;
  string disney_principled_path_for_naming;
  Node generic_surface;
  string generic_surface_path_for_naming;
  Node mix_surface;
  string mix_surface_path_for_naming;
  Node lama_surface;
  string lama_surface_path_for_naming;
  bool committed_is_open_pbr_family = false;
  bool committed_is_standard_surface = false;
  bool committed_is_usd_preview_surface = false;
  bool committed_is_gltf_pbr = false;
  bool committed_is_disney_principled = false;
  bool committed_is_generic_surface = false;
  bool committed_is_mix_surface = false;
  bool committed_is_lama_surface = false;
  bool has_supported_input = false;
  std::unordered_map<string, string> emitted_float_shaders;
  std::unordered_map<string, string> emitted_color4_shaders;
  std::unordered_map<string, string> emitted_closure_shaders;
  std::unordered_map<string, string> emitted_normalmap_shaders;

  if (surface_present) {
    const auto surface_sources = surface_output.GetConnectedSources();
    if (surface_sources.size() != 1) {
      set_error(error_message, "USDShade MaterialX surface output has an invalid source");
      return false;
    }

    pxr::UsdShadeConnectableAPI effective_surface_source = surface_sources[0].source;
    pxr::TfToken effective_surface_source_name = surface_sources[0].sourceName;
    pxr::UsdShadeAttributeType effective_surface_source_type = surface_sources[0].sourceType;
    pxr::SdfValueTypeName effective_surface_type = surface_output.GetTypeName();

    {
      std::unordered_set<string> active_endpoints;
      pxr::UsdShadeShader surface_material;
      if (resolve_connected_shader(effective_surface_source,
                                   effective_surface_source_name,
                                   effective_surface_source_type,
                                   surface_material_id,
                                   effective_surface_type,
                                   &surface_material,
                                   &active_endpoints,
                                   0,
                                   nullptr))
      {
        const pxr::UsdShadeInput front = surface_material.GetInput(pxr::TfToken("surfaceshader"));
        if (!front || !front.HasConnectedSource()) {
          set_error(error_message,
                    "ND_surfacematerial requires a connected 'surfaceshader' input");
          return false;
        }
        if (front.GetTypeName() != effective_surface_type) {
          set_error(error_message,
                    "ND_surfacematerial 'surfaceshader' input must match the material surface "
                    "terminal type");
          return false;
        }
        if (!read_surface_material_displacement(
                surface_material, &parsed, &emitted_float_shaders, error_message))
        {
          return false;
        }
        for (const pxr::UsdShadeInput &material_input : surface_material.GetInputs()) {
          const string name = material_input.GetBaseName().GetString();
          if (name != "surfaceshader" && name != "backsurfaceshader" &&
              name != "displacementshader")
          {
            set_error(error_message,
                      string(surface_material_id) + " has no direct Cycles equivalent: " + name);
            return false;
          }
        }
        const auto front_sources = front.GetConnectedSources();
        if (front_sources.size() != 1) {
          set_error(error_message,
                    "ND_surfacematerial 'surfaceshader' input must have exactly one source");
          return false;
        }
        effective_surface_source = front_sources[0].source;
        effective_surface_source_name = front_sources[0].sourceName;
        effective_surface_source_type = front_sources[0].sourceType;
        effective_surface_type = front.GetTypeName();
      }
    }

    pxr::UsdShadeShader surface;
    if (!resolve_terminal_source_eliding_identity_dot(effective_surface_source,
                                                      effective_surface_source_name,
                                                      effective_surface_source_type,
                                                      dot_surfaceshader_id,
                                                      effective_surface_type,
                                                      &surface,
                                                      error_message))
    {
      if (error_message) {
        *error_message = string("USDShade MaterialX surface: ") + *error_message;
      }
      return false;
    }

    /* Task 3 NodeDefProvider: admit ND_open_pbr_surface_surfaceshader itself,
     * or any NodeDef that explicitly declares (via the single-hop
     * `info:mtlx:inherit` attribute) that it inherits from it. Any other
     * surface model -- Standard Surface, surface_unlit, glTF PBR, Disney,
     * ... -- authenticates as a real, reachable surfaceshader terminal but
     * has no registered Semantic Lowerer yet in this delivery phase, and
     * fails closed with a complete, named boundary record rather than being
     * silently coerced into OpenPBR or crashing. Registry-driven support for
     * the remaining surface models is planned follow-up work. */
    pxr::TfToken surface_id;
    surface.GetShaderId(&surface_id);
    const bool is_open_pbr_family = surface_id.GetString() == open_pbr_surface_id ||
                                    nodedef_inherits_from(surface, open_pbr_surface_id);
    /* Real semantic lowerer for ND_surface_unlit (see
     * is_supported_surface_unlit_input above) -- this is NOT treated as
     * OpenPBR-family; it gets its own field-name mapping below and in
     * graph.cpp's lower()/validate(). */
    const bool is_standard_surface = surface_id.GetString() == standard_surface_id ||
                                     surface_id.GetString() == standard_surface_100_id;
    const bool is_convert_to_surfaceshader = is_convert_to_surfaceshader_id(
        surface_id.GetString());
    const bool is_surface_unlit = surface_id.GetString() == surface_unlit_id ||
                                  is_convert_to_surfaceshader;
    /* Real semantic lowerers for USD's own preview surface and glTF's
     * metallic-roughness PBR terminal -- neither is OpenPBR- or
     * surface_unlit-family; each gets its own real field-name mapping below
     * and in graph.cpp's lower()/validate(). */
    const bool is_usd_preview_surface = surface_id.GetString() == usd_preview_surface_id;
    const bool is_gltf_pbr = surface_id.GetString() == gltf_pbr_id;
    /* Real semantic lowerer for libraries/bxdf/disney_principled.mtlx's
     * ND_disney_principled -- also not OpenPBR-/standard_surface-family; gets
     * its own field-name mapping below and in graph.cpp's lower()/validate().
     * See disney_principled_id's comment in graph.cpp for the field-by-field
     * correspondence with Cycles' PrincipledBsdfNode. */
    const bool is_disney_principled = surface_id.GetString() == disney_principled_id;
    /* Real semantic lowerer for the generic <surface> closure-composition
     * terminal -- also not OpenPBR- or surface_unlit-family; composes
     * whatever real BSDF/EDF closures are connected to its bsdf/edf inputs
     * (see generic_surface_id / read_surface_closure_input above). */
    const bool is_generic_surface = surface_id.GetString() == generic_surface_id;
    const bool is_mix_surface = surface_id.GetString() == mix_surfaceshader_id;
    const bool is_lama_surface = surface_id.GetString() == lama_surface_id;
    committed_is_open_pbr_family = is_open_pbr_family;
    committed_is_standard_surface = is_standard_surface;
    committed_is_usd_preview_surface = is_usd_preview_surface;
    committed_is_gltf_pbr = is_gltf_pbr;
    committed_is_disney_principled = is_disney_principled;
    committed_is_generic_surface = is_generic_surface;
    committed_is_mix_surface = is_mix_surface;
    committed_is_lama_surface = is_lama_surface;
    if (!is_open_pbr_family && !is_standard_surface && !is_surface_unlit &&
        !is_usd_preview_surface && !is_gltf_pbr && !is_disney_principled && !is_generic_surface &&
        !is_mix_surface && !is_lama_surface)
    {
      const char *known_model = nullptr;
      set_error(error_message,
                string("MaterialX surface model has no registered semantic lowerer yet: ") +
                    surface_id.GetString() +
                    (known_model ? string(" (recognized as ") + known_model + ", but only " :
                                   string(" (only ")) +
                    "ND_open_pbr_surface_surfaceshader, ND_standard_surface_surfaceshader, "
                    "ND_standard_surface_surfaceshader_100, ND_disney_principled, "
                    "ND_surface_unlit, ND_UsdPreviewSurface_surfaceshader, "
                    "ND_gltf_pbr_surfaceshader, ND_surface, ND_mix_surfaceshader, "
                    "ND_lama_surface, one of the eight "
                    "ND_convert_*_surfaceshader NodeDefs, or a NodeDef that declares "
                    "info:mtlx:inherit=ND_open_pbr_surface_surfaceshader, is supported for the "
                    "surfaceshader slot in this delivery phase)");
      return false;
    }

    if (is_open_pbr_family) {
      open_pbr.name = surface.GetPrim().GetName().GetString();
      open_pbr_path_for_naming = surface.GetPath().GetString();
      open_pbr.nodedef = open_pbr_surface_id;
      open_pbr.outputs["out"] = Type::SurfaceShader;

      if (!read_open_pbr_surface_inputs(surface,
                                        &parsed,
                                        &open_pbr,
                                        &has_supported_input,
                                        &emitted_float_shaders,
                                        &emitted_color4_shaders,
                                        &emitted_normalmap_shaders,
                                        error_message))
      {
        return false;
      }
    }
    else if (is_standard_surface) {
      standard_surface.name = surface.GetPrim().GetName().GetString();
      standard_surface_path_for_naming = surface.GetPath().GetString();
      standard_surface.nodedef = standard_surface_id;
      standard_surface.outputs["out"] = Type::SurfaceShader;

      if (!read_standard_surface_inputs(surface,
                                        &parsed,
                                        &standard_surface,
                                        &has_supported_input,
                                        &emitted_float_shaders,
                                        &emitted_color4_shaders,
                                        &emitted_normalmap_shaders,
                                        error_message))
      {
        return false;
      }
    }
    else if (is_convert_to_surfaceshader) {
      /* Real ND_convert_*_surfaceshader semantic lowerer -- see
       * read_convert_to_surfaceshader_in() and the comment on
       * convert_color3_surfaceshader_id above for why this reuses
       * ND_surface_unlit's lowering verbatim. */
      unlit.name = surface.GetPrim().GetName().GetString();
      unlit_path_for_naming = surface.GetPath().GetString();
      unlit.nodedef = surface_unlit_id;
      unlit.outputs["out"] = Type::SurfaceShader;
      if (!read_convert_to_surfaceshader_in(surface,
                                            surface_id.GetString(),
                                            &parsed,
                                            &unlit,
                                            &emitted_float_shaders,
                                            &emitted_color4_shaders,
                                            error_message))
      {
        return false;
      }
      has_supported_input = true;
    }
    else if (is_surface_unlit) {
      /* Real ND_surface_unlit semantic lowerer. Field names and
       * defaults are taken directly from the bundled
       * libraries/stdlib/stdlib_defs.mtlx ND_surface_unlit nodedef -- this is
       * not a reuse of OpenPBR's field names. */
      unlit.name = surface.GetPrim().GetName().GetString();
      unlit_path_for_naming = surface.GetPath().GetString();
      unlit.nodedef = surface_unlit_id;
      unlit.outputs["out"] = Type::SurfaceShader;

      if (!read_float_terminal_input(surface,
                                     "emission",
                                     &parsed,
                                     &unlit,
                                     &has_supported_input,
                                     &emitted_float_shaders,
                                     &emitted_color4_shaders,
                                     error_message) ||
          !read_color_terminal_input(surface,
                                     "emission_color",
                                     &parsed,
                                     &unlit,
                                     &has_supported_input,
                                     &emitted_float_shaders,
                                     &emitted_color4_shaders,
                                     error_message) ||
          !read_float_terminal_input(surface,
                                     "transmission",
                                     &parsed,
                                     &unlit,
                                     &has_supported_input,
                                     &emitted_float_shaders,
                                     &emitted_color4_shaders,
                                     error_message) ||
          !read_color_terminal_input(surface,
                                     "transmission_color",
                                     &parsed,
                                     &unlit,
                                     &has_supported_input,
                                     &emitted_float_shaders,
                                     &emitted_color4_shaders,
                                     error_message) ||
          !read_float_terminal_input(surface,
                                     "opacity",
                                     &parsed,
                                     &unlit,
                                     &has_supported_input,
                                     &emitted_float_shaders,
                                     &emitted_color4_shaders,
                                     error_message))
      {
        return false;
      }
      /* Batch 16: a connected transmission or opacity is lowered by graph.cpp
       * as the runtime clamp(x, 0, 1) of mx_surface_unlit.osl, scaling the
       * transmission tint by trans and the emission by (1 - trans). */
    }
    else if (is_usd_preview_surface) {
      /* Real ND_UsdPreviewSurface_surfaceshader semantic lowerer. Field names
       * are the real ND_UsdPreviewSurface_surfaceshader inputs from the
       * bundled libraries/bxdf/usd_preview_surface.mtlx nodedef -- see
       * is_supported_usd_preview_surface_input above. */
      usd_preview.name = surface.GetPrim().GetName().GetString();
      usd_preview_path_for_naming = surface.GetPath().GetString();
      usd_preview.nodedef = usd_preview_surface_id;
      usd_preview.outputs["out"] = Type::SurfaceShader;

      if (!read_color_terminal_input(surface,
                                     "diffuseColor",
                                     &parsed,
                                     &usd_preview,
                                     &has_supported_input,
                                     &emitted_float_shaders,
                                     &emitted_color4_shaders,
                                     error_message) ||
          !read_float_terminal_input(surface,
                                     "metallic",
                                     &parsed,
                                     &usd_preview,
                                     &has_supported_input,
                                     &emitted_float_shaders,
                                     &emitted_color4_shaders,
                                     error_message) ||
          !read_float_terminal_input(surface,
                                     "roughness",
                                     &parsed,
                                     &usd_preview,
                                     &has_supported_input,
                                     &emitted_float_shaders,
                                     &emitted_color4_shaders,
                                     error_message) ||
          !read_float_terminal_input(surface,
                                     "clearcoat",
                                     &parsed,
                                     &usd_preview,
                                     &has_supported_input,
                                     &emitted_float_shaders,
                                     &emitted_color4_shaders,
                                     error_message) ||
          !read_float_terminal_input(surface,
                                     "clearcoatRoughness",
                                     &parsed,
                                     &usd_preview,
                                     &has_supported_input,
                                     &emitted_float_shaders,
                                     &emitted_color4_shaders,
                                     error_message) ||
          !read_float_terminal_input(surface,
                                     "ior",
                                     &parsed,
                                     &usd_preview,
                                     &has_supported_input,
                                     &emitted_float_shaders,
                                     &emitted_color4_shaders,
                                     error_message) ||
          !read_color_terminal_input(surface,
                                     "emissiveColor",
                                     &parsed,
                                     &usd_preview,
                                     &has_supported_input,
                                     &emitted_float_shaders,
                                     &emitted_color4_shaders,
                                     error_message))
      {
        return false;
      }
      /* A bare-default UsdPreviewSurface (no authored inputs at all) is still
       * a real, meaningful, renderable surface -- unlike OpenPBR/surface_unlit
       * this delivery phase never requires at least one authored core input. */
      has_supported_input = true;

      /* useSpecularWorkflow=1: the reference nodegraph layers
       * generalized_schlick_bsdf(color0=specularColor, color90=1) over a weight-1
       * Lambert diffuse. graph.cpp lowers it onto Principled's dielectric
       * specular layer (F0 = specularColor via specular_tint, F90 = 1) -- an
       * APPROXIMATION documented there. Only a literal specularColor is admitted. */
      if (const pxr::UsdShadeInput spec_wf = surface.GetInput(pxr::TfToken("useSpecularWorkflow")))
      {
        int use_specular_workflow = 0;
        if (spec_wf.GetTypeName() != pxr::SdfValueTypeNames->Int || spec_wf.HasConnectedSource() ||
            !spec_wf.Get(&use_specular_workflow) ||
            (use_specular_workflow != 0 && use_specular_workflow != 1))
        {
          set_error(error_message,
                    "UsdPreviewSurface useSpecularWorkflow must be a literal integer 0 or 1");
          return false;
        }
        if (use_specular_workflow == 1) {
          float3 specular_color = make_float3(0.0f, 0.0f, 0.0f);
          if (const pxr::UsdShadeInput spec = surface.GetInput(pxr::TfToken("specularColor"))) {
            pxr::GfVec3f value;
            if (spec.GetTypeName() != pxr::SdfValueTypeNames->Color3f ||
                spec.HasConnectedSource() || !spec.Get(&value) || !std::isfinite(value[0]) ||
                !std::isfinite(value[1]) || !std::isfinite(value[2]) || value[0] < 0.0f ||
                value[1] < 0.0f || value[2] < 0.0f)
            {
              set_error(error_message,
                        "UsdPreviewSurface specularColor must be a literal finite nonnegative "
                        "color3f with useSpecularWorkflow=1");
              return false;
            }
            specular_color = make_float3(value[0], value[1], value[2]);
          }
          usd_preview.int_inputs["useSpecularWorkflow"] = 1;
          usd_preview.color3_inputs["specularColor"] = specular_color;
        }
      }
      if (!require_default_int(surface, "opacityMode", 0, "UsdPreviewSurface", error_message) ||
          !require_default_float(surface, "opacity", 1.0f, "UsdPreviewSurface", error_message) ||
          !require_default_vector3(surface,
                                   "normal",
                                   pxr::GfVec3f(0.0f, 0.0f, 1.0f),
                                   "UsdPreviewSurface",
                                   error_message) ||
          !require_default_float(
              surface, "displacement", 0.0f, "UsdPreviewSurface", error_message) ||
          !require_default_float(surface, "occlusion", 1.0f, "UsdPreviewSurface", error_message))
      {
        return false;
      }
      /* opacityThreshold is provably inert once opacityMode/opacity are pinned
       * to their real defaults above, and specularColor is inert in the
       * metalness workflow -- admitted at any authored value there. */
    }
    else if (is_gltf_pbr) {
      /* Real ND_gltf_pbr_surfaceshader semantic lowerer. Field names are the
       * real ND_gltf_pbr_surfaceshader inputs from the bundled
       * libraries/bxdf/gltf_pbr.mtlx nodedef -- see
       * is_supported_gltf_pbr_input above. */
      gltf_pbr_node.name = surface.GetPrim().GetName().GetString();
      gltf_pbr_path_for_naming = surface.GetPath().GetString();
      gltf_pbr_node.nodedef = gltf_pbr_id;
      gltf_pbr_node.outputs["out"] = Type::SurfaceShader;

      if (!read_color_terminal_input(surface,
                                     "base_color",
                                     &parsed,
                                     &gltf_pbr_node,
                                     &has_supported_input,
                                     &emitted_float_shaders,
                                     &emitted_color4_shaders,
                                     error_message) ||
          !read_float_terminal_input(surface,
                                     "metallic",
                                     &parsed,
                                     &gltf_pbr_node,
                                     &has_supported_input,
                                     &emitted_float_shaders,
                                     &emitted_color4_shaders,
                                     error_message) ||
          !read_float_terminal_input(surface,
                                     "roughness",
                                     &parsed,
                                     &gltf_pbr_node,
                                     &has_supported_input,
                                     &emitted_float_shaders,
                                     &emitted_color4_shaders,
                                     error_message) ||
          !read_float_terminal_input(surface,
                                     "clearcoat",
                                     &parsed,
                                     &gltf_pbr_node,
                                     &has_supported_input,
                                     &emitted_float_shaders,
                                     &emitted_color4_shaders,
                                     error_message) ||
          !read_float_terminal_input(surface,
                                     "clearcoat_roughness",
                                     &parsed,
                                     &gltf_pbr_node,
                                     &has_supported_input,
                                     &emitted_float_shaders,
                                     &emitted_color4_shaders,
                                     error_message) ||
          !read_float_terminal_input(surface,
                                     "ior",
                                     &parsed,
                                     &gltf_pbr_node,
                                     &has_supported_input,
                                     &emitted_float_shaders,
                                     &emitted_color4_shaders,
                                     error_message) ||
          !read_color_terminal_input(surface,
                                     "emissive",
                                     &parsed,
                                     &gltf_pbr_node,
                                     &has_supported_input,
                                     &emitted_float_shaders,
                                     &emitted_color4_shaders,
                                     error_message) ||
          !read_float_terminal_input(surface,
                                     "emissive_strength",
                                     &parsed,
                                     &gltf_pbr_node,
                                     &has_supported_input,
                                     &emitted_float_shaders,
                                     &emitted_color4_shaders,
                                     error_message) ||
          !read_color_terminal_input(surface,
                                     "sheen_color",
                                     &parsed,
                                     &gltf_pbr_node,
                                     &has_supported_input,
                                     &emitted_float_shaders,
                                     &emitted_color4_shaders,
                                     error_message))
      {
        return false;
      }
      /* A bare-default gltf_pbr (no authored inputs at all) is still a real,
       * meaningful, renderable surface. */
      has_supported_input = true;

      /* normal / clearcoat_normal literals lower onto Principled Normal / Coat Normal
       * (batch 54). A tangent literal stays admitted and unused: the reference feeds it only
       * to microfacet lobes whose roughness_uv is isotropic while anisotropy_strength is 0
       * (required below), so it is inert there exactly as in Cycles. */
      if (!read_gltf_pbr_literal_normal(surface, "normal", &gltf_pbr_node, error_message) ||
          !require_unconnected_vector3(surface, "tangent", "gltf_pbr", error_message) ||
          !read_gltf_pbr_literal_normal(
              surface, "clearcoat_normal", &gltf_pbr_node, error_message) ||
          !require_default_float(surface, "occlusion", 1.0f, "gltf_pbr", error_message) ||
          !require_default_float(surface, "transmission", 0.0f, "gltf_pbr", error_message) ||
          !require_default_float(surface, "specular", 1.0f, "gltf_pbr", error_message) ||
          !require_default_color3(surface,
                                  "specular_color",
                                  pxr::GfVec3f(1.0f, 1.0f, 1.0f),
                                  "gltf_pbr",
                                  error_message) ||
          !require_default_int(surface, "alpha_mode", 0, "gltf_pbr", error_message) ||
          !require_default_float(surface, "iridescence", 0.0f, "gltf_pbr", error_message) ||
          !require_default_float(surface, "anisotropy_strength", 0.0f, "gltf_pbr", error_message))
      {
        return false;
      }
      /* sheen_color / sheen_roughness lower onto Principled sheen as an
       * approximation (graph.cpp gltf_pbr_sheen_active()). Sheen is active when
       * sheen_color is connected or has a positive channel. The reference layers
       * clearcoat over sheen over base, Cycles Principled layers sheen above the
       * coat, so active sheen with a non-zero or connected clearcoat is refused
       * rather than approximated. Active sheen with active emission is admitted as
       * a measured approximation (see below). sheen_roughness is read only for active sheen;
       * otherwise it stays inert and is admitted unchecked, as before. */
      {
        const auto sheen_value = gltf_pbr_node.color3_inputs.find("sheen_color");
        const bool sheen_active = gltf_pbr_node.links.contains("sheen_color") ||
                                  (sheen_value != gltf_pbr_node.color3_inputs.end() &&
                                   std::max({sheen_value->second.x,
                                             sheen_value->second.y,
                                             sheen_value->second.z}) > 0.0f);
        const auto clearcoat_value = gltf_pbr_node.inputs.find("clearcoat");
        const bool clearcoat_active = gltf_pbr_node.links.contains("clearcoat") ||
                                      (clearcoat_value != gltf_pbr_node.inputs.end() &&
                                       clearcoat_value->second != 0.0f);
        if (sheen_active && clearcoat_active) {
          set_error(error_message,
                    "gltf_pbr sheen_color with clearcoat has no faithful Cycles equivalent: the "
                    "reference layers clearcoat over sheen over base, Cycles Principled layers "
                    "sheen above the coat (refused, not approximated)");
          return false;
        }
        /* Active sheen with active emission is admitted:
         * Principled attenuates emission by the sheen
         * layer while the reference adds it beside the BSDF layers, but the measured
         * dimming stays inside the 0.5-2x band (graph.cpp gltf_pbr_sheen_active()). */
        if (sheen_active && !read_float_terminal_input(surface,
                                                       "sheen_roughness",
                                                       &parsed,
                                                       &gltf_pbr_node,
                                                       &has_supported_input,
                                                       &emitted_float_shaders,
                                                       &emitted_color4_shaders,
                                                       error_message))
        {
          return false;
        }
      }
      /* alpha, alpha_cutoff, iridescence_ior, iridescence_thickness,
       * anisotropy_rotation are provably inert once their
       * gating inputs above are pinned to their real defaults; thickness,
       * attenuation_distance, attenuation_color feed a volume closure the
       * real reference nodegraph never wires to this nodedef's "out"
       * surfaceshader output at all -- all eight are admitted at any authored
       * value without further checks (see is_supported_gltf_pbr_input's
       * comment). */
    }
    else if (is_disney_principled) {
      /* Real ND_disney_principled semantic lowerer. Field names are the real
       * ND_disney_principled inputs from the bundled
       * libraries/bxdf/disney_principled.mtlx nodedef -- see
       * is_supported_disney_principled_input above and disney_principled_id's
       * comment in graph.cpp for the Cycles Principled BSDF field mapping. */
      disney_principled.name = surface.GetPrim().GetName().GetString();
      disney_principled_path_for_naming = surface.GetPath().GetString();
      disney_principled.nodedef = disney_principled_id;
      disney_principled.outputs["out"] = Type::SurfaceShader;

      if (!read_color_terminal_input(surface,
                                     "baseColor",
                                     &parsed,
                                     &disney_principled,
                                     &has_supported_input,
                                     &emitted_float_shaders,
                                     &emitted_color4_shaders,
                                     error_message) ||
          !read_float_terminal_input(surface,
                                     "metallic",
                                     &parsed,
                                     &disney_principled,
                                     &has_supported_input,
                                     &emitted_float_shaders,
                                     &emitted_color4_shaders,
                                     error_message) ||
          !read_float_terminal_input(surface,
                                     "roughness",
                                     &parsed,
                                     &disney_principled,
                                     &has_supported_input,
                                     &emitted_float_shaders,
                                     &emitted_color4_shaders,
                                     error_message) ||
          !read_float_terminal_input(surface,
                                     "anisotropic",
                                     &parsed,
                                     &disney_principled,
                                     &has_supported_input,
                                     &emitted_float_shaders,
                                     &emitted_color4_shaders,
                                     error_message) ||
          !read_float_terminal_input(surface,
                                     "specular",
                                     &parsed,
                                     &disney_principled,
                                     &has_supported_input,
                                     &emitted_float_shaders,
                                     &emitted_color4_shaders,
                                     error_message) ||
          !read_float_terminal_input(surface,
                                     "specularTint",
                                     &parsed,
                                     &disney_principled,
                                     &has_supported_input,
                                     &emitted_float_shaders,
                                     &emitted_color4_shaders,
                                     error_message) ||
          !read_float_terminal_input(surface,
                                     "sheen",
                                     &parsed,
                                     &disney_principled,
                                     &has_supported_input,
                                     &emitted_float_shaders,
                                     &emitted_color4_shaders,
                                     error_message) ||
          !read_float_terminal_input(surface,
                                     "sheenTint",
                                     &parsed,
                                     &disney_principled,
                                     &has_supported_input,
                                     &emitted_float_shaders,
                                     &emitted_color4_shaders,
                                     error_message) ||
          !read_float_terminal_input(surface,
                                     "clearcoat",
                                     &parsed,
                                     &disney_principled,
                                     &has_supported_input,
                                     &emitted_float_shaders,
                                     &emitted_color4_shaders,
                                     error_message) ||
          !read_float_terminal_input(surface,
                                     "clearcoatGloss",
                                     &parsed,
                                     &disney_principled,
                                     &has_supported_input,
                                     &emitted_float_shaders,
                                     &emitted_color4_shaders,
                                     error_message) ||
          !read_float_terminal_input(surface,
                                     "specTrans",
                                     &parsed,
                                     &disney_principled,
                                     &has_supported_input,
                                     &emitted_float_shaders,
                                     &emitted_color4_shaders,
                                     error_message) ||
          !read_float_terminal_input(surface,
                                     "ior",
                                     &parsed,
                                     &disney_principled,
                                     &has_supported_input,
                                     &emitted_float_shaders,
                                     &emitted_color4_shaders,
                                     error_message) ||
          !read_float_terminal_input(surface,
                                     "subsurface",
                                     &parsed,
                                     &disney_principled,
                                     &has_supported_input,
                                     &emitted_float_shaders,
                                     &emitted_color4_shaders,
                                     error_message) ||
          !read_color_terminal_input(surface,
                                     "subsurfaceDistance",
                                     &parsed,
                                     &disney_principled,
                                     &has_supported_input,
                                     &emitted_float_shaders,
                                     &emitted_color4_shaders,
                                     error_message))
      {
        return false;
      }
      /* A bare-default disney_principled (no authored inputs at all) is still a
       * real, meaningful, renderable surface -- same as UsdPreviewSurface and
       * gltf_pbr. */
      has_supported_input = true;
    }
    else if (is_generic_surface) {
      generic_surface.name = surface.GetPrim().GetName().GetString();
      generic_surface_path_for_naming = surface.GetPath().GetString();
      generic_surface.nodedef = generic_surface_id;
      generic_surface.outputs["out"] = Type::SurfaceShader;

      if (!read_surface_closure_input(surface,
                                      "bsdf",
                                      SurfaceClosureKind::BSDF,
                                      &parsed,
                                      &generic_surface,
                                      &emitted_float_shaders,
                                      &emitted_color4_shaders,
                                      &emitted_closure_shaders,
                                      error_message) ||
          !read_surface_closure_input(surface,
                                      "edf",
                                      SurfaceClosureKind::EDF,
                                      &parsed,
                                      &generic_surface,
                                      &emitted_float_shaders,
                                      &emitted_color4_shaders,
                                      &emitted_closure_shaders,
                                      error_message) ||
          !read_surface_float_input(surface,
                                    generic_surface_id,
                                    "opacity",
                                    &parsed,
                                    &generic_surface,
                                    &emitted_float_shaders,
                                    &emitted_color4_shaders,
                                    error_message) ||
          !read_surface_boolean_input(
              surface, generic_surface_id, "thin_walled", &generic_surface, error_message))
      {
        return false;
      }
      for (const pxr::UsdShadeInput &input : surface.GetInputs()) {
        const string name = input.GetBaseName().GetString();
        if (name != "bsdf" && name != "edf" && name != "opacity" && name != "thin_walled") {
          set_error(error_message, string("ND_surface has no direct Cycles equivalent: ") + name);
          return false;
        }
      }
      if (generic_surface.links.find("bsdf") == generic_surface.links.end() &&
          generic_surface.links.find("edf") == generic_surface.links.end())
      {
        set_error(error_message, "ND_surface requires a supported connected bsdf or edf input");
        return false;
      }
      if (generic_surface.int_inputs.find("thin_walled") != generic_surface.int_inputs.end() &&
          generic_surface.int_inputs.at("thin_walled") != 0)
      {
        /* See thin_walled_invariant_bsdf(): admitted only when no closure in
         * the bsdf tree refracts or enters a volume, where it is exact. */
        const auto bsdf_link = generic_surface.links.find("bsdf");
        if (bsdf_link != generic_surface.links.end() &&
            !thin_walled_invariant_bsdf(parsed, bsdf_link->second.source_node))
        {
          set_error(error_message,
                    "ND_surface thin_walled=true is only supported by the Cycles lowerer for "
                    "non-refracting, non-volumetric bsdf trees");
          return false;
        }
      }
      has_supported_input = true;
    }
    else if (is_mix_surface) {
      mix_surface.name = surface.GetPrim().GetName().GetString();
      mix_surface_path_for_naming = surface.GetPath().GetString();
      mix_surface.nodedef = mix_surfaceshader_id;
      mix_surface.outputs["out"] = Type::SurfaceShader;
      Link bg;
      Link fg;
      std::unordered_map<string, string> emitted_surface_shaders;
      std::unordered_set<string> active_surface_shaders;
      if (!read_connected_unit_opacity_surface_shader(surface.GetInput(pxr::TfToken("bg")),
                                                      &parsed,
                                                      &bg,
                                                      &emitted_float_shaders,
                                                      &emitted_color4_shaders,
                                                      &emitted_closure_shaders,
                                                      &emitted_normalmap_shaders,
                                                      &emitted_surface_shaders,
                                                      &active_surface_shaders,
                                                      error_message) ||
          !read_connected_unit_opacity_surface_shader(surface.GetInput(pxr::TfToken("fg")),
                                                      &parsed,
                                                      &fg,
                                                      &emitted_float_shaders,
                                                      &emitted_color4_shaders,
                                                      &emitted_closure_shaders,
                                                      &emitted_normalmap_shaders,
                                                      &emitted_surface_shaders,
                                                      &active_surface_shaders,
                                                      error_message) ||
          !read_surface_float_input(surface,
                                    mix_surfaceshader_id,
                                    "mix",
                                    &parsed,
                                    &mix_surface,
                                    &emitted_float_shaders,
                                    &emitted_color4_shaders,
                                    error_message))
      {
        return false;
      }
      mix_surface.links["bg"] = bg;
      mix_surface.links["fg"] = fg;
      for (const pxr::UsdShadeInput &input : surface.GetInputs()) {
        const string name = input.GetBaseName().GetString();
        if (name != "fg" && name != "bg" && name != "mix") {
          set_error(error_message,
                    string(mix_surfaceshader_id) + " has no direct Cycles equivalent: " + name);
          return false;
        }
      }
      has_supported_input = true;
    }
    else {
      lama_surface.name = surface.GetPrim().GetName().GetString();
      lama_surface_path_for_naming = surface.GetPath().GetString();
      lama_surface.nodedef = lama_surface_id;
      lama_surface.outputs["out"] = Type::SurfaceShader;
      if (!read_surface_closure_input(surface,
                                      "materialFront",
                                      SurfaceClosureKind::BSDF,
                                      &parsed,
                                      &lama_surface,
                                      &emitted_float_shaders,
                                      &emitted_color4_shaders,
                                      &emitted_closure_shaders,
                                      error_message) ||
          !read_surface_closure_input(surface,
                                      "materialBack",
                                      SurfaceClosureKind::BSDF,
                                      &parsed,
                                      &lama_surface,
                                      &emitted_float_shaders,
                                      &emitted_color4_shaders,
                                      &emitted_closure_shaders,
                                      error_message) ||
          !read_surface_float_input(surface,
                                    lama_surface_id,
                                    "presence",
                                    &parsed,
                                    &lama_surface,
                                    &emitted_float_shaders,
                                    &emitted_color4_shaders,
                                    error_message))
      {
        return false;
      }
      for (const pxr::UsdShadeInput &input : surface.GetInputs()) {
        const string name = input.GetBaseName().GetString();
        if (name != "materialFront" && name != "materialBack" && name != "presence") {
          set_error(error_message,
                    string(lama_surface_id) + " has no direct Cycles equivalent: " + name);
          return false;
        }
      }
      if (!lama_surface.links.contains("materialFront")) {
        set_error(error_message,
                  "ND_lama_surface requires a supported connected materialFront BSDF");
        return false;
      }
      has_supported_input = true;
    }

    /* generic_surface's own field set (bsdf/edf/opacity/thin_walled) was
     * already fully validated by name inline above -- this catch-all pass
     * covers the five fixed-shape terminals, whose supported-input sets are
     * each real, verified nodedef input lists (is_supported_*_input). */
    if (!is_generic_surface && !is_mix_surface && !is_lama_surface) {
      for (const pxr::UsdShadeInput &input : surface.GetInputs()) {
        const bool supported_input =
            is_convert_to_surfaceshader ?
                input.GetBaseName().GetString() == "in" :
            is_open_pbr_family ?
                is_supported_open_pbr_input(input.GetBaseName().GetString()) :
            is_standard_surface ?
                is_supported_standard_surface_input(input.GetBaseName().GetString()) :
            is_surface_unlit ?
                is_supported_surface_unlit_input(input.GetBaseName().GetString()) :
            is_usd_preview_surface ?
                is_supported_usd_preview_surface_input(input.GetBaseName().GetString()) :
            is_gltf_pbr ? is_supported_gltf_pbr_input(input.GetBaseName().GetString()) :
                          is_supported_disney_principled_input(input.GetBaseName().GetString());
        if (!supported_input) {
          if (is_open_pbr_family && is_unsupported_open_pbr_input_at_declared_default(input)) {
            continue;
          }
          const string model_name = is_convert_to_surfaceshader ? surface_id.GetString() :
                                    is_open_pbr_family          ? "OpenPBR" :
                                    is_standard_surface         ? "standard_surface" :
                                    is_surface_unlit            ? "surface_unlit" :
                                    is_usd_preview_surface      ? "UsdPreviewSurface" :
                                    is_gltf_pbr                 ? "gltf_pbr" :
                                                                  "disney_principled";
          set_error(error_message,
                    model_name + " input has no direct Cycles equivalent: " +
                        input.GetBaseName().GetString());
          return false;
        }
      }
    }

    if (!has_supported_input) {
      set_error(error_message,
                is_open_pbr_family     ? "OpenPBR has no supported inputs" :
                is_standard_surface    ? "standard_surface has no supported inputs" :
                is_usd_preview_surface ? "UsdPreviewSurface has no supported inputs" :
                is_gltf_pbr            ? "gltf_pbr has no supported inputs" :
                is_disney_principled   ? "disney_principled has no supported inputs" :
                is_generic_surface     ? "ND_surface has no supported inputs" :
                is_mix_surface         ? "ND_mix_surfaceshader has no supported inputs" :
                is_lama_surface        ? "ND_lama_surface has no supported inputs" :
                                         "surface_unlit has no supported inputs");
      return false;
    }

    has_any_terminal = true;
  }  // if (surface_present)

  /* Task 3 TerminalRouter: volume terminal, discovered and validated
   * independently of whether a surface terminal exists at all -- this is
   * the change that removes the volume early-return. */
  bool volume_present = false;
  if (!read_volume_terminal(material, &parsed, &volume_present, error_message)) {
    return false;
  }
  if (volume_present) {
    has_any_terminal = true;
  }
  if (volume_present && committed_is_standard_surface &&
      standard_surface.inputs.contains("transmission_depth") &&
      standard_surface.inputs.at("transmission_depth") > 0.0f)
  {
    set_error(error_message,
              "standard_surface positive transmission_depth cannot be combined with an authored "
              "volume terminal");
    return false;
  }

  /* Displacement terminal, likewise independent of surface presence. */
  if (!read_displacement_terminal(material, &parsed, &emitted_float_shaders, error_message)) {
    return false;
  }
  if (parsed.has_displacement) {
    has_any_terminal = true;
  }

  if (!has_any_terminal) {
    set_error(error_message,
              "USDShade material has no connected MaterialX surface, volume, displacement, or "
              "light output");
    return false;
  }

  /* Task 3: co-authored surface/volume/displacement/light terminal slots are
   * preserved atomically -- every branch above returns false, leaving
   * `*graph` untouched, before any authored slot fails to validate. Only
   * once every authored terminal has independently validated is any of
   * them committed, together, in one assignment. */
  if (surface_present) {
    if (committed_is_open_pbr_family) {
      open_pbr.name = unique_node_name(parsed, open_pbr.name, open_pbr_path_for_naming);
      parsed.nodes.push_back(std::move(open_pbr));
    }
    else if (committed_is_standard_surface) {
      standard_surface.name = unique_node_name(
          parsed, standard_surface.name, standard_surface_path_for_naming);
      parsed.nodes.push_back(std::move(standard_surface));
    }
    else if (committed_is_usd_preview_surface) {
      usd_preview.name = unique_node_name(parsed, usd_preview.name, usd_preview_path_for_naming);
      parsed.nodes.push_back(std::move(usd_preview));
    }
    else if (committed_is_gltf_pbr) {
      gltf_pbr_node.name = unique_node_name(parsed, gltf_pbr_node.name, gltf_pbr_path_for_naming);
      parsed.nodes.push_back(std::move(gltf_pbr_node));
    }
    else if (committed_is_disney_principled) {
      disney_principled.name = unique_node_name(
          parsed, disney_principled.name, disney_principled_path_for_naming);
      parsed.nodes.push_back(std::move(disney_principled));
    }
    else if (committed_is_generic_surface) {
      generic_surface.name = unique_node_name(
          parsed, generic_surface.name, generic_surface_path_for_naming);
      parsed.nodes.push_back(std::move(generic_surface));
    }
    else if (committed_is_mix_surface) {
      mix_surface.name = unique_node_name(parsed, mix_surface.name, mix_surface_path_for_naming);
      parsed.nodes.push_back(std::move(mix_surface));
    }
    else if (committed_is_lama_surface) {
      lama_surface.name = unique_node_name(
          parsed, lama_surface.name, lama_surface_path_for_naming);
      parsed.nodes.push_back(std::move(lama_surface));
    }
    else {
      unlit.name = unique_node_name(parsed, unlit.name, unlit_path_for_naming);
      parsed.nodes.push_back(std::move(unlit));
    }
  }
  parsed.has_volume = volume_present;
  parsed.has_light = light_present;
  parsed.light_node_name = light_node_name;
  parsed.light_nodedef = light_nodedef;
  *graph = std::move(parsed);
  return true;
}

namespace {

/** Map a manifest-declared output-port type to the exact USD type the
 *  Phase 1 typed resolver authenticates the selected output against. */
const pxr::SdfValueTypeName &manifest_output_usd_type(const Type type)
{
  switch (type) {
    case Type::Float:
      return pxr::SdfValueTypeNames->Float;
    case Type::Color3:
      return pxr::SdfValueTypeNames->Color3f;
    case Type::Vector2:
      return pxr::SdfValueTypeNames->Float2;
    case Type::Vector3:
      return pxr::SdfValueTypeNames->Float3;
    /* Task 4: four-component observation. Color4 keeps its color-role USD
     * type (Color4f); Vector4 uses the non-color-role Float4 -- the same
     * type-name distinction the IR's Type::Color4 vs Type::Vector4 split
     * enforces. */
    case Type::Color4:
      return pxr::SdfValueTypeNames->Color4f;
    case Type::Vector4:
      return pxr::SdfValueTypeNames->Float4;
    /* Task 5: boolean/integer exact-domain observation. */
    case Type::Boolean:
      return pxr::SdfValueTypeNames->Bool;
    case Type::Integer:
      return pxr::SdfValueTypeNames->Int;
    /* Task 6: matrix boundary. */
    case Type::Matrix33:
      return pxr::SdfValueTypeNames->Matrix3d;
    case Type::Matrix44:
      return pxr::SdfValueTypeNames->Matrix4d;
    default:
      break;
  }
  return pxr::SdfValueTypeNames->Float;
}

/**
 * Dispatch to exactly one of the four existing typed readers by the
 * manifest-declared output type.
 *
 * This is the one typed output resolver that unifies the previously
 * duplicated float/color3/vector2/vector3 entry points: a caller supplies
 * only the manifest-authenticated type, and dispatch happens once, here,
 * rather than requiring every call site to already know which of the four
 * reader functions applies. No device ABI is added or widened -- the same
 * four already-tested typed IR paths are reused unchanged.
 */
bool dispatch_typed_output(const pxr::UsdShadeOutput &selected_output,
                           const Type type,
                           Graph *graph,
                           Link *result,
                           string *error_message)
{
  /* The typed readers consume the manifest selection directly through their
   * `selected` query parameter; `no_input` is never dereferenced on that
   * path. Nothing is authored into any stage or layer to resolve outputs. */
  const pxr::UsdShadeInput no_input;
  std::unordered_set<string> active_shaders;
  switch (type) {
    case Type::Float: {
      std::unordered_map<string, string> emitted_shaders;
      std::unordered_map<string, string> emitted_color4_shaders;
      return read_float_output(no_input,
                               graph,
                               result,
                               &active_shaders,
                               &emitted_shaders,
                               &emitted_color4_shaders,
                               0,
                               error_message,
                               &selected_output);
    }
    case Type::Color3: {
      std::unordered_map<string, string> emitted_color4_shaders;
      return read_color_output(no_input,
                               graph,
                               result,
                               &active_shaders,
                               &emitted_color4_shaders,
                               0,
                               error_message,
                               nullptr,
                               &selected_output);
    }
    case Type::Vector2:
      return read_vector2_output(
          no_input, graph, result, &active_shaders, 0, error_message, &selected_output);
    case Type::Vector3:
      return read_vector3_output(
          no_input, graph, result, &active_shaders, 0, error_message, &selected_output);
    case Type::Color4: {
      std::unordered_map<string, string> emitted_shaders;
      return read_color4_output(no_input,
                                graph,
                                result,
                                &active_shaders,
                                &emitted_shaders,
                                0,
                                error_message,
                                &selected_output);
    }
    case Type::Vector4: {
      std::unordered_map<string, string> emitted_shaders;
      return read_vector4_output(no_input,
                                 graph,
                                 result,
                                 &active_shaders,
                                 &emitted_shaders,
                                 0,
                                 error_message,
                                 &selected_output);
    }
    case Type::Boolean: {
      std::unordered_map<string, string> emitted_shaders;
      return read_boolean_output(no_input,
                                 graph,
                                 result,
                                 &active_shaders,
                                 &emitted_shaders,
                                 0,
                                 error_message,
                                 &selected_output);
    }
    case Type::Integer: {
      std::unordered_map<string, string> emitted_shaders;
      return read_integer_output(no_input,
                                 graph,
                                 result,
                                 &active_shaders,
                                 &emitted_shaders,
                                 0,
                                 error_message,
                                 &selected_output);
    }
    case Type::Matrix33: {
      std::unordered_map<string, string> emitted_shaders;
      return read_matrix33_output(no_input,
                                  graph,
                                  result,
                                  &active_shaders,
                                  &emitted_shaders,
                                  0,
                                  error_message,
                                  &selected_output);
    }
    case Type::Matrix44: {
      std::unordered_map<string, string> emitted_shaders;
      return read_matrix44_output(no_input,
                                  graph,
                                  result,
                                  &active_shaders,
                                  &emitted_shaders,
                                  0,
                                  error_message,
                                  &selected_output);
    }
    default:
      set_error(error_message, "Manifest output type is not supported by Phase 1 admission");
      return false;
  }
}

}  // namespace

bool resolve_manifest_outputs(const pxr::UsdShadeMaterial &material,
                              const string &render_context,
                              const vector<SelectedOutput> &selected_outputs,
                              Graph *graph,
                              vector<Link> *results,
                              string *error_message)
{
  if (!material || graph == nullptr || results == nullptr) {
    set_error(error_message, "A valid USDShade material and destination outputs are required");
    return false;
  }
  if (selected_outputs.empty()) {
    set_error(error_message, "Manifest requires at least one selected output");
    return false;
  }

  const pxr::UsdStageWeakPtr stage = material.GetPrim().GetStage();
  if (!stage) {
    set_error(error_message, "USDShade material has no owning stage");
    return false;
  }

  /* Authenticate the exact, non-fallback render context. There is no
   * "try mtlx, then fall back to universal" step here: missing, changed,
   * ambiguous, or fallback context selection all fail closed. */
  pxr::UsdShadeOutput terminal;
  if (render_context.empty()) {
    const pxr::UsdShadeOutput mtlx_terminal = material.GetSurfaceOutput(pxr::TfToken("mtlx"));
    if (mtlx_terminal && mtlx_terminal.HasConnectedSource()) {
      set_error(error_message,
                "Manifest render context is ambiguous: the material authors a named 'mtlx' "
                "surface terminal but the manifest selected the universal context");
      return false;
    }
    terminal = material.GetSurfaceOutput();
  }
  else {
    terminal = material.GetSurfaceOutput(pxr::TfToken(render_context));
  }
  if (!terminal || !terminal.HasConnectedSource()) {
    set_error(error_message, "Manifest render context has no connected material surface terminal");
    return false;
  }
  const auto terminal_sources = terminal.GetConnectedSources();
  if (terminal_sources.size() != 1) {
    set_error(error_message, "Manifest material surface terminal has an invalid source");
    return false;
  }

  /* Authenticate reachability once for the whole manifest: every selected
   * node must be part of the same terminal-rooted graph, with no NodeDef
   * allowlist applied during the walk. */
  std::unordered_set<string> visited_endpoints;
  std::unordered_set<string> reachable_shader_paths;
  if (!collect_reachable_shader_paths(terminal_sources[0].source,
                                      terminal_sources[0].sourceName,
                                      terminal_sources[0].sourceType,
                                      &visited_endpoints,
                                      &reachable_shader_paths,
                                      0,
                                      error_message))
  {
    return false;
  }

  /* Resolve into a local graph/result set first; the caller-visible
   * destinations are only replaced after every selected output has
   * authenticated and resolved, so a mid-list failure clears the complete
   * observation instead of leaving a partial multi-output receipt. */
  Graph local_graph;
  vector<Link> local_results;
  local_results.reserve(selected_outputs.size());

  /* Output resolution is a pure read: every selected output is resolved
   * through UsdShade API queries on the composed stage. Nothing is authored
   * into any layer, no edit target is consulted, and the input layer stack is
   * byte-identical after this call (proved by gtest). */
  for (const SelectedOutput &selected : selected_outputs) {
    switch (selected.type) {
      case Type::Float:
      case Type::Color3:
      case Type::Vector2:
      case Type::Vector3:
      /* Task 4: four-component observation admitted into the same manifest
       * resolver. */
      case Type::Color4:
      case Type::Vector4:
      /* Task 5: boolean/integer exact-domain observation admitted into the
       * same manifest resolver. */
      case Type::Boolean:
      case Type::Integer:
      /* Task 6: matrix boundary admitted into the same manifest resolver
       * -- affine-only for Matrix44, enforced by read_matrix44_output. */
      case Type::Matrix33:
      case Type::Matrix44:
        break;
      default:
        set_error(error_message,
                  "Selected output '" + selected.output_name +
                      "' uses a type not supported by Phase 1/4/5/6 manifest admission");
        return false;
    }

    const pxr::UsdPrim node_prim = stage->GetPrimAtPath(pxr::SdfPath(selected.node_path));
    const pxr::UsdShadeShader node_shader(node_prim);
    if (!node_prim || !node_shader) {
      set_error(error_message,
                "Selected output node path does not exist or is not a shader: " +
                    selected.node_path);
      return false;
    }

    /* Generic NodeDef admission: any identifier authenticates as long as it
     * matches the manifest exactly. No fixed allowlist is consulted. */
    pxr::TfToken actual_id;
    if (!node_shader.GetShaderId(&actual_id) || actual_id.GetString() != selected.nodedef) {
      set_error(error_message,
                "Selected output NodeDef mismatch at " + selected.node_path +
                    ": manifest requires " + selected.nodedef);
      return false;
    }

    if (reachable_shader_paths.find(selected.node_path) == reachable_shader_paths.end()) {
      set_error(
          error_message,
          "Selected output node is not reachable from the authenticated material terminal: " +
              selected.node_path);
      return false;
    }

    const pxr::UsdShadeOutput node_output = node_shader.GetOutput(
        pxr::TfToken(selected.output_name));
    if (!node_output) {
      set_error(error_message,
                "Selected output does not exist on " + selected.node_path + ": " +
                    selected.output_name);
      return false;
    }
    const pxr::SdfValueTypeName &expected_usd_type = manifest_output_usd_type(selected.type);
    if (node_output.GetTypeName() != expected_usd_type) {
      set_error(error_message,
                "Selected output type mismatch at " + selected.node_path + "." +
                    selected.output_name);
      return false;
    }

    /* Mirror resolve_connected_shader()'s terminal gate: a source output
     * named anything but "out" must belong to a NodeDef that declares
     * multiple outputs. A user-authored extra output on a single-output
     * NodeDef was refused on the pre-manifest probe path (every probe
     * resolved through resolve_connected_shader) and stays refused here. */
    if (selected.output_name != "out" && !is_multi_output_source_nodedef(selected.nodedef)) {
      set_error(error_message,
                "Selected output '" + selected.output_name + "' at " + selected.node_path +
                    " is not an output of a multi-output NodeDef: " + selected.nodedef);
      return false;
    }

    /* Reuse the existing, already-tested typed readers by handing them the
     * selected output directly as a UsdShade query object. */
    Link resolved;
    if (!dispatch_typed_output(node_output, selected.type, &local_graph, &resolved, error_message))
    {
      return false;
    }
    local_results.push_back(resolved);
  }

  *graph = std::move(local_graph);
  *results = std::move(local_results);
  return true;
}

}  // namespace materialx

CCL_NAMESPACE_END
