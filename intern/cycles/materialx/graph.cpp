/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/graph.h"
#include "materialx/nodedef_registry.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <exception>
#include <functional>
#include <limits>
#include <optional>
#include <tuple>
#include <type_traits>

#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "scene/shader_nodes_materialx.h"
#include "util/colorspace.h"
#include "util/path.h"
#include "util/set.h"
#include "util/transform.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

constexpr const char *add_float_id = "ND_add_float";
constexpr const char *subtract_float_id = "ND_subtract_float";
constexpr const char *multiply_float_id = "ND_multiply_float";
constexpr const char *power_float_id = "ND_power_float";
constexpr const char *modulo_float_id = "ND_modulo_float";
constexpr const char *ifgreater_float_id = "ND_ifgreater_float";
constexpr const char *ifgreatereq_float_id = "ND_ifgreatereq_float";
constexpr const char *ifequal_float_id = "ND_ifequal_float";
constexpr const char *ifgreater_integer_id = "ND_ifgreater_integer";
constexpr const char *ifgreatereq_integer_id = "ND_ifgreatereq_integer";
constexpr const char *ifequal_integer_id = "ND_ifequal_integer";
constexpr const char *ifgreater_color3_id = "ND_ifgreater_color3";
constexpr const char *ifgreatereq_color3_id = "ND_ifgreatereq_color3";
constexpr const char *ifequal_color3_id = "ND_ifequal_color3";
constexpr const char *ifgreater_boolean_id = "ND_ifgreater_boolean";
constexpr const char *ifgreatereq_boolean_id = "ND_ifgreatereq_boolean";
constexpr const char *ifequal_boolean_id = "ND_ifequal_boolean";
constexpr const char *ifgreater_vector3_id = "ND_ifgreater_vector3";
constexpr const char *ifgreatereq_vector3_id = "ND_ifgreatereq_vector3";
constexpr const char *ifequal_vector3_id = "ND_ifequal_vector3";
/* MaterialX stdlib_defs.mtlx declares these value-typed conditional siblings
 * with float value1/value2 predicates and vector2/color4/vector4 result arms.
 * The reference implementation is the same select-by-predicate semantics as the
 * already lowered float/color3/vector3 conditional family; color4/vector4
 * preserve RGB/XYZ plus the sidecar alpha/W scalar exactly. */
constexpr const char *ifgreater_vector2_id = "ND_ifgreater_vector2";
constexpr const char *ifgreatereq_vector2_id = "ND_ifgreatereq_vector2";
constexpr const char *ifequal_vector2_id = "ND_ifequal_vector2";
constexpr const char *ifgreater_color4_id = "ND_ifgreater_color4";
constexpr const char *ifgreatereq_color4_id = "ND_ifgreatereq_color4";
constexpr const char *ifequal_color4_id = "ND_ifequal_color4";
constexpr const char *ifgreater_vector4_id = "ND_ifgreater_vector4";
constexpr const char *ifgreatereq_vector4_id = "ND_ifgreatereq_vector4";
constexpr const char *ifequal_vector4_id = "ND_ifequal_vector4";
/* MaterialX stdlib_defs.mtlx also declares integer-predicate conditional
 * siblings in the same conditional nodegroup: value1/value2 are integer,
 * while in1/in2 keep the same output value type.  genosl/stdlib_genosl_impl.mtlx
 * implements these as mx_ternary(value1 OP value2, in1, in2).  Only literal
 * integer predicates are admitted here so the comparison remains exact over
 * the full int32 domain, instead of being coerced through Cycles float sockets. */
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
 * (ND_ifequal_*B) in the same conditional nodegroup; genosl implements each
 * as mx_ternary(value1 == value2, in1, in2).  Boolean values are already
 * carried in this IR as exact 0/1 int_inputs or Type::Boolean links, so the
 * equality predicate can reuse the same 0/1 select lowering without inventing
 * a float-domain approximation. */
constexpr const char *ifequal_float_b_id = "ND_ifequal_floatB";
constexpr const char *ifequal_integer_b_id = "ND_ifequal_integerB";
constexpr const char *ifequal_color3_b_id = "ND_ifequal_color3B";
constexpr const char *ifequal_color4_b_id = "ND_ifequal_color4B";
constexpr const char *ifequal_vector2_b_id = "ND_ifequal_vector2B";
constexpr const char *ifequal_vector3_b_id = "ND_ifequal_vector3B";
constexpr const char *ifequal_vector4_b_id = "ND_ifequal_vector4B";
constexpr const char *ifequal_boolean_b_id = "ND_ifequal_booleanB";
/* Matrix-valued conditional NodeDefs are admitted only for literal predicates
 * and literal matrix arms.  There is no native Cycles matrix-mix socket, but
 * MaterialX's mx_ternary semantics are exact when the predicate is known at
 * read/lower time, so the selected affine/native Transform value can be folded
 * without approximation. */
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
/* MaterialX stdlib_defs.mtlx switch nodes choose one of ten typed input
 * streams with the same nested ifgreater ladder used by stdlib_ng.mtlx:
 * which < 1 -> in1, 1 <= which < 2 -> in2, ... 9 <= which < 10 -> in10,
 * otherwise the terminal zero/default value.  This lowering folds only
 * literal selectors and literal arms, preserving exact integer selector
 * domains for the *I siblings and avoiding a runtime ten-way matrix/vector
 * switch that Cycles does not expose as a native socket. */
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
 * ND_mix_vector2*, ND_mix_vector3_vector3) are all real mix(bg, fg, mix)
 * operations; genosl/stdlib_genosl_impl.mtlx implements each as
 * sourcecode="mix({{bg}}, {{fg}}, {{mix}})". */
constexpr const char *mix_color4_id = "ND_mix_color4";
constexpr const char *mix_color4_color4_id = "ND_mix_color4_color4";
constexpr const char *mix_vector2_id = "ND_mix_vector2";
constexpr const char *mix_vector2_vector2_id = "ND_mix_vector2_vector2";
constexpr const char *mix_vector3_id = "ND_mix_vector3";
constexpr const char *mix_vector3_vector3_id = "ND_mix_vector3_vector3";
/* MaterialX stdlib_defs.mtlx declares vector4 compositing mix siblings;
 * genosl/stdlib_genosl_impl.mtlx maps them to sourcecode="mix({{bg}}, {{fg}}, {{mix}})". */
constexpr const char *mix_vector4_id = "ND_mix_vector4";
constexpr const char *mix_vector4_vector4_id = "ND_mix_vector4_vector4";
/* MaterialX stdlib_defs.mtlx compositing premult/unpremult color4 nodes:
 * premult multiplies RGB by alpha; unpremult divides RGB by alpha and passes
 * alpha through (genosl/stdlib_genosl_impl.mtlx delegates to mx_*_color4). */
constexpr const char *premult_color4_id = "ND_premult_color4";
constexpr const char *unpremult_color4_id = "ND_unpremult_color4";
/* MaterialX stdlib_defs.mtlx ND_inside_* and ND_outside_* (compositing):
 * inside = in * mask, outside = in * (1 - mask), for float/color3/color4. */
constexpr const char *inside_float_id = "ND_inside_float";
constexpr const char *outside_float_id = "ND_outside_float";
constexpr const char *inside_color3_id = "ND_inside_color3";
constexpr const char *outside_color3_id = "ND_outside_color3";
constexpr const char *inside_color4_id = "ND_inside_color4";
constexpr const char *outside_color4_id = "ND_outside_color4";
/* MaterialX stdlib_defs.mtlx declares color4 compositing blend siblings with
 * the same float mix factor as the float/color3 family. The RGB path uses
 * Cycles' native MixColor node; alpha is carried through exact scalar math so
 * RGBA stays componentwise and downstream Color4 alpha readback is a real
 * Value socket rather than an RGB proxy. */
constexpr const char *plus_color4_id = "ND_plus_color4";
constexpr const char *minus_color4_id = "ND_minus_color4";
constexpr const char *difference_color4_id = "ND_difference_color4";
constexpr const char *burn_color4_id = "ND_burn_color4";
constexpr const char *dodge_color4_id = "ND_dodge_color4";
constexpr const char *screen_color4_id = "ND_screen_color4";
constexpr const char *overlay_color4_id = "ND_overlay_color4";
constexpr const char *disjointover_color4_id = "ND_disjointover_color4";
constexpr const char *in_color4_id = "ND_in_color4";
constexpr const char *mask_color4_id = "ND_mask_color4";
constexpr const char *matte_color4_id = "ND_matte_color4";
constexpr const char *out_color4_id = "ND_out_color4";
constexpr const char *over_color4_id = "ND_over_color4";
constexpr const char *divide_float_id = "ND_divide_float";
constexpr const char *invert_float_id = "ND_invert_float";
constexpr const char *clamp_float_id = "ND_clamp_float";
constexpr const char *absval_float_id = "ND_absval_float";
constexpr const char *floor_float_id = "ND_floor_float";
constexpr const char *ceil_float_id = "ND_ceil_float";
constexpr const char *round_integer_id = "ND_round_integer";
constexpr const char *round_float_id = "ND_round_float";
constexpr const char *sqrt_float_id = "ND_sqrt_float";
constexpr const char *fract_float_id = "ND_fract_float";
constexpr const char *sign_float_id = "ND_sign_float";
constexpr const char *min_float_id = "ND_min_float";
constexpr const char *max_float_id = "ND_max_float";
constexpr const char *sin_float_id = "ND_sin_float";
constexpr const char *cos_float_id = "ND_cos_float";
constexpr const char *tan_float_id = "ND_tan_float";
constexpr const char *exp_float_id = "ND_exp_float";
constexpr const char *acos_float_id = "ND_acos_float";
constexpr const char *asin_float_id = "ND_asin_float";
constexpr const char *atan2_float_id = "ND_atan2_float";
constexpr const char *ln_float_id = "ND_ln_float";
/* MaterialX stdlib_defs.mtlx declares ND_safepower_float and stdlib_ng.mtlx
 * NG_safepower_float implements sign(in1) * pow(abs(in1), in2). */
constexpr const char *safepower_float_id = "ND_safepower_float";
/* MaterialX stdlib_defs.mtlx declares ND_trianglewave_float and stdlib_ng.mtlx
 * NG_trianglewave_float implements 0.5 - abs(modulo(abs(in), 1.0) - 0.5). */
constexpr const char *trianglewave_float_id = "ND_trianglewave_float";
/* MaterialX stdlib_defs.mtlx declares smoothstep color/vector adjustment
 * siblings; stdlib_ng.mtlx implements them componentwise through the scalar
 * smoothstep nodedef, preserving the fourth color/vector component when
 * present. */
constexpr const char *smoothstep_color4_id = "ND_smoothstep_color4";
constexpr const char *smoothstep_color4fa_id = "ND_smoothstep_color4FA";
constexpr const char *remap_float_id = "ND_remap_float";
constexpr const char *range_float_id = "ND_range_float";
constexpr const char *remap_color3_id = "ND_remap_color3";
constexpr const char *remap_color3fa_id = "ND_remap_color3FA";
constexpr const char *range_color3_id = "ND_range_color3";
constexpr const char *range_color3fa_id = "ND_range_color3FA";
/* MaterialX stdlib_defs.mtlx adjustment remap/range Color4/Vector4 siblings
 * share the exact linear componentwise formula of the already-supported
 * color3/vector3 family; stdlib_ng.mtlx additionally applies gamma for range,
 * which this lowering admits only at the identity gamma=1 reader boundary. */
constexpr const char *remap_color4_id = "ND_remap_color4";
constexpr const char *remap_color4fa_id = "ND_remap_color4FA";
constexpr const char *range_color4_id = "ND_range_color4";
constexpr const char *range_color4fa_id = "ND_range_color4FA";
constexpr const char *contrast_vector3_id = "ND_contrast_vector3";
constexpr const char *contrast_vector3fa_id = "ND_contrast_vector3FA";
/* MaterialX stdlib_defs.mtlx declares the Color4 contrast siblings in the
 * adjustment nodegroup, and stdlib_ng.mtlx NG_contrast_color4/Color4FA plus
 * genosl/include/mx_funcs.h mx_contrast(color4, ...) implement the exact
 * per-channel formula (in - pivot) * amount + pivot, preserving alpha. */
constexpr const char *contrast_color4_id = "ND_contrast_color4";
constexpr const char *contrast_color4fa_id = "ND_contrast_color4FA";
/* MaterialX stdlib_defs.mtlx declares ND_contrast_vector4 / Vector4FA in the
 * adjustment nodegroup, and stdlib_ng.mtlx NG_contrast_vector4/Vector4FA
 * implements the same exact per-component formula as the lower-dimensional
 * contrast siblings: (in - pivot) * amount + pivot. Cycles carries Vector4 as
 * XYZ plus a real W sidecar, so W is lowered through the matching MathNode
 * chain rather than being dropped. */
constexpr const char *contrast_vector4_id = "ND_contrast_vector4";
constexpr const char *contrast_vector4fa_id = "ND_contrast_vector4FA";
constexpr const char *noise2d_float_id = "ND_noise2d_float";
constexpr const char *noise2d_color3_id = "ND_noise2d_color3";
constexpr const char *noise2d_color3fa_id = "ND_noise2d_color3FA";
constexpr const char *noise2d_vector2_id = "ND_noise2d_vector2";
constexpr const char *noise2d_vector2fa_id = "ND_noise2d_vector2FA";
/* MaterialX unifiednoise is an artist-facing switch over the already-supported
 * procedural noise families. Cycles has no dynamic MaterialX noise-family
 * switch, so this pass admits only a literal type selector and lowers the
 * selected branch exactly, followed by the documented range remap. */
constexpr const char *unifiednoise3d_float_id = "ND_unifiednoise3d_float";
constexpr const char *noise3d_float_id = "ND_noise3d_float";
constexpr const char *noise3d_color3_id = "ND_noise3d_color3";
constexpr const char *noise3d_color3fa_id = "ND_noise3d_color3FA";
constexpr const char *noise3d_vector2_id = "ND_noise3d_vector2";
constexpr const char *noise3d_vector2fa_id = "ND_noise3d_vector2FA";
constexpr const char *fractal2d_float_id = "ND_fractal2d_float";
constexpr const char *fractal3d_float_id = "ND_fractal3d_float";
constexpr const char *fractal2d_color3_id = "ND_fractal2d_color3";
constexpr const char *fractal3d_color3_id = "ND_fractal3d_color3";
constexpr const char *fractal2d_color3fa_id = "ND_fractal2d_color3FA";
constexpr const char *fractal3d_color3fa_id = "ND_fractal3d_color3FA";
constexpr const char *fractal2d_vector2_id = "ND_fractal2d_vector2";
constexpr const char *fractal3d_vector2_id = "ND_fractal3d_vector2";
constexpr const char *fractal2d_vector2fa_id = "ND_fractal2d_vector2FA";
constexpr const char *fractal3d_vector2fa_id = "ND_fractal3d_vector2FA";
/* stdlib_defs.mtlx declares the four-channel Perlin/fBm siblings in the same
 * procedural2d/procedural3d families as the existing float/color3/vector2/3
 * lowerers; genosl mx_noise*_vector4.osl and mx_fractal*_vector4.osl compute
 * RGB from the native color noise plus a distinct fourth scalar sample. */
constexpr const char *noise2d_color4_id = "ND_noise2d_color4";
constexpr const char *noise2d_color4fa_id = "ND_noise2d_color4FA";
constexpr const char *noise3d_color4_id = "ND_noise3d_color4";
constexpr const char *noise3d_color4fa_id = "ND_noise3d_color4FA";
constexpr const char *fractal2d_color4_id = "ND_fractal2d_color4";
constexpr const char *fractal2d_color4fa_id = "ND_fractal2d_color4FA";
constexpr const char *fractal3d_color4_id = "ND_fractal3d_color4";
constexpr const char *fractal3d_color4fa_id = "ND_fractal3d_color4FA";
/* MaterialX cmlib_defs.mtlx declares the default color transforms as
 * colortransform nodedefs; cmlib_ng.mtlx provides their exact reference
 * nodegraphs in terms of max/power, transformmatrix, and the piecewise sRGB
 * EOTF. Color4 siblings convert RGB through the matching color3 transform
 * and pass alpha through unchanged. */
constexpr const char *g18_rec709_to_lin_rec709_color4_id = "ND_g18_rec709_to_lin_rec709_color4";
constexpr const char *g22_rec709_to_lin_rec709_color4_id = "ND_g22_rec709_to_lin_rec709_color4";
constexpr const char *rec709_display_to_lin_rec709_color4_id =
    "ND_rec709_display_to_lin_rec709_color4";
constexpr const char *acescg_to_lin_rec709_color4_id = "ND_acescg_to_lin_rec709_color4";
constexpr const char *g22_ap1_to_lin_rec709_color4_id = "ND_g22_ap1_to_lin_rec709_color4";
constexpr const char *srgb_texture_to_lin_rec709_color4_id =
    "ND_srgb_texture_to_lin_rec709_color4";
constexpr const char *lin_adobergb_to_lin_rec709_color4_id =
    "ND_lin_adobergb_to_lin_rec709_color4";
constexpr const char *adobergb_to_lin_rec709_color4_id = "ND_adobergb_to_lin_rec709_color4";
constexpr const char *srgb_displayp3_to_lin_rec709_color4_id =
    "ND_srgb_displayp3_to_lin_rec709_color4";
constexpr const char *lin_displayp3_to_lin_rec709_color4_id =
    "ND_lin_displayp3_to_lin_rec709_color4";
/* MaterialX application nodes expose host timeline values. Frame maps directly
 * to Cycles' native SceneTimeNode::Frame; time is MaterialX frame/fps, so it is
 * lowered as a divide fed by the same dynamic Frame output and the literal fps
 * input rather than SceneTimeNode::Seconds (which is the host scene-rate time). */
/* MaterialX stdlib_defs.mtlx declares ND_randomcolor_float and
 * ND_randomcolor_integer in the procedural3d group. stdlib_ng.mtlx implements
 * them as three seeded randomfloat() lanes remapped to HSV ranges, then
 * hsvtorgb(); randomcolor_integer first converts its integer input to float
 * and reuses the same graph. */
constexpr const char *randomcolor_float_id = "ND_randomcolor_float";
constexpr const char *randomcolor_integer_id = "ND_randomcolor_integer";
constexpr const char *rgbtohsv_color4_id = "ND_rgbtohsv_color4";
constexpr const char *hsvtorgb_color4_id = "ND_hsvtorgb_color4";
constexpr const char *remap_vector2_id = "ND_remap_vector2";
constexpr const char *range_vector2_id = "ND_range_vector2";
constexpr const char *remap_vector2fa_id = "ND_remap_vector2FA";
constexpr const char *range_vector2fa_id = "ND_range_vector2FA";
constexpr const char *remap_vector3_id = "ND_remap_vector3";
constexpr const char *remap_vector3fa_id = "ND_remap_vector3FA";
constexpr const char *range_vector3_id = "ND_range_vector3";
constexpr const char *range_vector3fa_id = "ND_range_vector3FA";
constexpr const char *clamp_vector2_id = "ND_clamp_vector2";
constexpr const char *clamp_vector2fa_id = "ND_clamp_vector2FA";
constexpr const char *clamp_vector3_id = "ND_clamp_vector3";
constexpr const char *clamp_vector3fa_id = "ND_clamp_vector3FA";
/* MaterialX stdlib_defs.mtlx declares ND_luminance_color4 in nodegroup="adjustment";
 * genglsl/stdlib mx_luminance_color4 computes vec4(vec3(dot(in.rgb, coeffs)), in.a). */
constexpr const char *luminance_color4_id = "ND_luminance_color4";
/* MaterialX stdlib_defs.mtlx saturate nodes mix the grayscale luminance of
 * `in` toward the original color by scalar `amount`; color4 preserves alpha. */
constexpr const char *saturate_color4_id = "ND_saturate_color4";
/* MaterialX hsvadjust converts RGB to HSV, adds amount.x to hue, multiplies
 * saturation/value by amount.yz, then converts back to RGB. */
constexpr const char *hsvadjust_color4_id = "ND_hsvadjust_color4";
/* MaterialX colorcorrect is the stdlib adjustment macro: hue rotation,
 * saturation, gamma, lift/gain, contrast, and exposure. Color4 preserves alpha. */
constexpr const char *colorcorrect_color4_id = "ND_colorcorrect_color4";
constexpr const char *convert_boolean_vector4_id = "ND_convert_boolean_vector4";
constexpr const char *convert_integer_vector4_id = "ND_convert_integer_vector4";
constexpr const char *convert_vector2_vector3_id = "ND_convert_vector2_vector3";
constexpr const char *constant_float_id = "ND_constant_float";
constexpr const char *add_color3_id = "ND_add_color3";
constexpr const char *subtract_color3_id = "ND_subtract_color3";
constexpr const char *multiply_color3_id = "ND_multiply_color3";
constexpr const char *divide_color3_id = "ND_divide_color3";
constexpr const char *min_color3_id = "ND_min_color3";
constexpr const char *max_color3_id = "ND_max_color3";
constexpr const char *invert_color3_id = "ND_invert_color3";
constexpr const char *invert_color3fa_id = "ND_invert_color3FA";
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
constexpr const char *modulo_color3_id = "ND_modulo_color3";
constexpr const char *power_color3_id = "ND_power_color3";
constexpr const char *modulo_color3fa_id = "ND_modulo_color3FA";
constexpr const char *power_color3fa_id = "ND_power_color3FA";
constexpr const char *clamp_color3_id = "ND_clamp_color3";
constexpr const char *clamp_color3fa_id = "ND_clamp_color3FA";
constexpr const char *safepower_color3_id = "ND_safepower_color3";
constexpr const char *safepower_color3fa_id = "ND_safepower_color3FA";
constexpr const char *geompropvalue_float_id = "ND_geompropvalue_float";
constexpr const char *geompropvalue_color3_id = "ND_geompropvalue_color3";
constexpr const char *geompropvalue_vector2_id = "ND_geompropvalue_vector2";
constexpr const char *geompropvalue_integer_id = "ND_geompropvalue_integer";
constexpr const char *geompropvalue_vector4_id = "ND_geompropvalue_vector4";
constexpr const char *invert_vector2_id = "ND_invert_vector2";
constexpr const char *invert_vector2_fa_id = "ND_invert_vector2FA";
/* USD's MaterialX library declares ND_UsdTransform2d in the math group as a
 * direct wrapper around place2d: in * scale * rotate + translation, with
 * origin pivot and SRT operation order. */
constexpr const char *extract_vector2_id = "ND_extract_vector2";
/* Retained ramps-family ids: the color4/vector4 ramplr/ramptb ids, ND_ramp,
 * ND_ramp_gradient and the ramp4 ids below are still referenced by the shared
 * color4/vector4 literal-admission checks in validate() (through
 * is_color4_ramp / is_color4_ramp4 / is_vector4_ramp / is_vector_ramp4);
 * everything else about the family lives in lower_ramps.cpp. */
constexpr const char *ramplr_color4_id = "ND_ramplr_color4";
constexpr const char *ramptb_color4_id = "ND_ramptb_color4";
constexpr const char *ramp_id = "ND_ramp";
constexpr const char *ramp_gradient_id = "ND_ramp_gradient";
constexpr const char *ramplr_vector4_id = "ND_ramplr_vector4";
constexpr const char *ramptb_vector4_id = "ND_ramptb_vector4";
constexpr const char *ramp4_color4_id = "ND_ramp4_color4";
constexpr const char *ramp4_vector2_id = "ND_ramp4_vector2";
constexpr const char *ramp4_vector3_id = "ND_ramp4_vector3";
constexpr const char *ramp4_vector4_id = "ND_ramp4_vector4";
/* Retained 2D-shapes-family ids: the color4/vector4 split ids are still
 * referenced by the shared color4/vector4 literal-admission checks in
 * validate() (through is_color4_split / is_vector4_split); everything else
 * about the family lives in lower_shapes2d.cpp / lower_shapes2d_tiled.cpp. */
constexpr const char *splitlr_color4_id = "ND_splitlr_color4";
constexpr const char *splittb_color4_id = "ND_splittb_color4";
constexpr const char *splitlr_vector4_id = "ND_splitlr_vector4";
constexpr const char *splittb_vector4_id = "ND_splittb_vector4";
constexpr const char *geompropvalue_vector3_id = "ND_geompropvalue_vector3";
/** Geometric-source observation (real gap closed): see usdshade_reader.cpp's
 *  matching declaration comment. World lowers through GeometryNode directly;
 *  object lowers through TextureCoordinateNode's object-space Position/Normal
 *  outputs so the space input affects generated Cycles code. */
constexpr const char *position_vector3_id = "ND_position_vector3";
/** ND_UsdPrimvarReader_float/_vector2/_vector3 (usd_preview_surface.mtlx):
 *  the reader admits only a literal 'varname' string (usdshade_reader.cpp's
 *  usdprimvarreader_*_id cases) -- lowered here as a Cycles AttributeNode
 *  reading that named primvar, the same generic node
 *  ND_geompropvalue_float/_color3/_color4 already reuse below. */
constexpr const char *usdprimvarreader_float_id = "ND_UsdPrimvarReader_float";
constexpr const char *usdprimvarreader_vector2_id = "ND_UsdPrimvarReader_vector2";
constexpr const char *usdprimvarreader_vector3_id = "ND_UsdPrimvarReader_vector3";
/** ND_texcoord_vector2/_vector3 (stdlib_defs.mtlx): UV-indexed geometry
 *  sources. Index 0 uses Cycles' standard/default UV attribute for MaterialX
 *  UV0, not USD's generic "st" primvar name. The vector3 form reuses the same
 *  UVMapNode class but reads its native "UV" Point output directly instead of
 *  truncating to Vector2. */
constexpr const char *texcoord_vector2_id = "ND_texcoord_vector2";
/* nprlib_defs.mtlx declares ND_facingratio_float as the NPR node computing
 * the facing ratio from viewdirection, normal, faceforward, and invert.
 * nprlib_ng.mtlx NG_facingratio_float is the authority: dot(view, normal),
 * optional faceforward selection between abs(dot) and -dot, then optional
 * invert as 1 - facing. */
constexpr const char *facingratio_float_id = "ND_facingratio_float";
/* nprlib_defs.mtlx declares ND_gooch_shade as an NPR color3 utility. Its
 * nodegraph is exact scalar/vector/color math over world normal, world
 * viewdirection, a literal light direction, warm/cool colors, and literal
 * specular controls; lower() mirrors that graph with native Cycles nodes. */
constexpr const char *gooch_shade_id = "ND_gooch_shade";
constexpr const char *image_color3_id = "ND_image_color3";
constexpr const char *image_color4_id = "ND_image_color4";
/* MaterialX stdlib_defs.mtlx/stdlib_ng.mtlx ND_latlongimage maps a vector3
 * view direction to equirectangular UVs (atan2/asin plus degree rotation) and
 * samples a color3 image with periodic U / mirror V addressing. The computed V
 * is always in [0, 1], so Cycles' repeat extension preserves the only wrapping
 * that can occur while the native math graph mirrors the reference nodegraph. */
constexpr const char *latlongimage_id = "ND_latlongimage";
/* MaterialX stdlib_defs.mtlx declares tiledimage as texture2d supplemental
 * siblings for float/color/vector values. stdlib_ng.mtlx implements each as:
 *   ((texcoord * uvtiling) - uvoffset) / realworldimagesize * realworldtilesize
 * feeding the matching <image> nodedef with periodic addressing. This lowering
 * builds that exact coordinate subgraph and then reuses Cycles' ImageTextureNode
 * output sockets exactly like the already-supported ND_image_* family. */
constexpr const char *tiledimage_color4_id = "ND_tiledimage_color4";
constexpr const char *tiledimage_vector4_id = "ND_tiledimage_vector4";
/* The triplanarprojection family is implemented in lower_triplanar.cpp; the
 * two ids below stay here for the shared color4/vector4 admission checks. */
constexpr const char *triplanarprojection_color4_id = "ND_triplanarprojection_color4";
constexpr const char *triplanarprojection_vector4_id = "ND_triplanarprojection_vector4";
/* MaterialX stdlib_defs.mtlx declares ND_blur_{float,color3,color4,vector2,
 * vector3,vector4} as convolution2d nodes with inputs: in, size, and uniform
 * filtertype {box, gaussian}. stdlib_ng.mtlx explicitly marks its blur
 * nodegraphs as pass-throughs that do not implement the blur specification.
 * Cycles has no MaterialX-space 2D convolution/image-sampling kernel here, so
 * only the exact degenerate size=0 case is admitted: a zero-radius blur is the
 * identity for both box and gaussian filters. heighttonormal admits the exact
 * constant-height subset: dFdx(height)=dFdy(height)=0, so the encoded normal is
 * flat for any finite literal scale. Nonzero, varying height remains an
 * explicit fail-closed architectural boundary, not an approximation. */
constexpr const char *blur_float_id = "ND_blur_float";
constexpr const char *blur_color3_id = "ND_blur_color3";
constexpr const char *blur_color4_id = "ND_blur_color4";
constexpr const char *blur_vector2_id = "ND_blur_vector2";
constexpr const char *blur_vector3_id = "ND_blur_vector3";
constexpr const char *blur_vector4_id = "ND_blur_vector4";
constexpr const char *heighttonormal_vector3_id = "ND_heighttonormal_vector3";
constexpr const char *constant_color4_id = "ND_constant_color4";
/**
 * <geompropvalue> with an authored color4 'geomprop' (stdlib_defs.mtlx
 * ND_geompropvalue_color4). Lowered like ND_geompropvalue_color3 below --
 * reusing a single AttributeNode -- except its "Alpha" output socket is wired
 * as this node's Color4 alpha channel instead of a fabricated constant.
 * AttributeNode declares SOCKET_OUT_COLOR "Color" and SOCKET_OUT_FLOAT "Alpha"
 * side by side on the one attribute read (NODE_DEFINE, scene/shader_nodes.cpp).
 *
 * This node was fail-closed between 274a5d78ee00 and 2026-09-15 because it
 * killed the renderer. The fault was never AttributeNode::Alpha -- see
 * color4_alpha_is_on_lowered_node(). RENDER-VERIFIED 2026-09-15 on the
 * measured host, both with the geomprop absent (falls back to the MaterialX
 * `default`) and present (extract index 0 -> 0.625, index 3 -> 0.875 read off
 * a real FLOAT_COLOR attribute whose `default` was a different 0.1/0.4, so the
 * attribute is genuinely sampled rather than constant-folded).
 */
constexpr const char *geompropvalue_color4_id = "ND_geompropvalue_color4";
/** Task 4: the only native Vector4 lowerer implemented in this pass --
 *  everything else (image_vector4, arithmetic ops, ramps, splits) is a
 *  documented boundary, matching how constant_color4/image_color4/color4
 *  operations were each added incrementally. */
constexpr const char *constant_vector4_id = "ND_constant_vector4";
/* MaterialX stdlib_defs.mtlx declares ND_convert_vector3_vector4 as a
 * vector3-to-vector4 adapter. stdlib_ng.mtlx's NG_convert_vector3_vector4
 * copies XYZ and feeds combine4 with W fixed to 1.0. */
constexpr const char *convert_vector3_vector4_id = "ND_convert_vector3_vector4";
/* MaterialX stdlib_ng.mtlx declares these as channel-preserving Vector4
 * adapters with W fixed to 1.0; Vector2 additionally fixes Z to 0.0. */
constexpr const char *convert_color3_vector4_id = "ND_convert_color3_vector4";
constexpr const char *convert_vector2_vector4_id = "ND_convert_vector2_vector4";
/* MaterialX stdlib_defs.mtlx declares ND_convert_vector4_vector3 as the
 * reciprocal truncating adapter; stdlib_ng.mtlx's NG_convert_vector4_vector3
 * separates the source Vector4 and combines only XYZ. */
/* MaterialX stdlib_defs.mtlx declares ND_extract_vector4 as a uniform-index
 * vector4 channel extractor, the four-component sibling of the already
 * lowered vector2/vector3 extract nodes. */
constexpr const char *extract_vector4_id = "ND_extract_vector4";
/* MaterialX stdlib_defs.mtlx / stdlib_ng.mtlx declare scalar-to-vector4
 * adapters by first converting the source to float, then broadcasting that
 * single scalar into all four vector components. convert_boolean_vector4_id
 * and convert_integer_vector4_id are declared above alongside the other
 * bool/int vector converts. */
constexpr const char *convert_float_vector4_id = "ND_convert_float_vector4";
/** MaterialX 1.39 stdlib_ng.mtlx declares contrast as
 *  (in - pivot) * amount + pivot for float/color/vector values, with the FA
 *  forms broadcasting scalar pivot/amount to every component. */
constexpr const char *usd_primvar_reader_integer_id = "ND_UsdPrimvarReader_integer";
constexpr const char *usd_primvar_reader_vector4_id = "ND_UsdPrimvarReader_vector4";
/** Task 5: boolean/integer exact-domain observation. */
/* MaterialX stdlib_defs.mtlx declares these boolean-valued conditional nodes;
 * stdlib_genosl_impl.mtlx implements and/or/not as native boolean operators,
 * and stdlib_ng.mtlx implements xor as (in1 && !in2) || (in2 && !in1). */
/** MaterialX 1.39 stdlib_defs.mtlx declares the value-typed <dot> family as
 * organization-only identity nodes: input "in" and output "out" share the
 * same type with defaultinput="in"; genosl/genglsl/genmdl all implement
 * them as sourcecode="{{in}}". */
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
/** Task 6: matrix boundary. */
constexpr const char *constant_matrix33_id = "ND_constant_matrix33";
constexpr const char *constant_matrix44_id = "ND_constant_matrix44";
/* Matrix determinant nodes are scalar-valued, so their exact literal subset can
 * be lowered without exposing a runtime Cycles matrix socket: the matrix input
 * must be literal (Matrix44 still affine-authenticated like every other native
 * Matrix44 in this IR), and the determinant is folded to a ValueNode. */
constexpr const char *determinant_matrix33_id = "ND_determinant_matrix33";
constexpr const char *determinant_matrix44_id = "ND_determinant_matrix44";
/* Matrix arithmetic NodeDefs are exact for finite literal operands in the native
 * Transform-backed matrix subset.  Matrix44 results are admitted only when the
 * computed last column remains affine {0,0,0,1}; division/inversion reject singular
 * divisors instead of producing infinities. */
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
/* Literal matrix construction/transform nodes are exact inside the same
 * Transform-backed native matrix subset as the matrix arithmetic family. */
constexpr const char *creatematrix_vector3_matrix33_id = "ND_creatematrix_vector3_matrix33";
constexpr const char *creatematrix_vector3_matrix44_id = "ND_creatematrix_vector3_matrix44";
constexpr const char *creatematrix_vector4_matrix44_id = "ND_creatematrix_vector4_matrix44";
constexpr const char *transformmatrix_vector2m3_id = "ND_transformmatrix_vector2M3";
constexpr const char *transformmatrix_vector3_id = "ND_transformmatrix_vector3";
constexpr const char *transformmatrix_vector3m4_id = "ND_transformmatrix_vector3M4";
constexpr const char *transformmatrix_vector4_id = "ND_transformmatrix_vector4";
/* MaterialX stdlib_defs.mtlx declares ND_randomfloat_float and
 * ND_randomfloat_integer in nodegroup="procedural" (not procedural2d/3d).
 * stdlib_ng.mtlx implements them exactly as: build a Vector2 from the input
 * signal and seed (float input first scaled by 4096, integer input converted
 * directly to float), sample cellnoise2d_float, then range-remap/clamp to
 * min/max. Cycles' existing cellnoise lowering is WhiteNoise fed by a floored
 * Vector2 coordinate, so the same nodes plus MapRange reproduce this native
 * lowering subset. */
constexpr const char *randomfloat_float_id = "ND_randomfloat_float";
constexpr const char *randomfloat_integer_id = "ND_randomfloat_integer";
constexpr const char *absval_color4_id = "ND_absval_color4";
constexpr const char *ceil_color4_id = "ND_ceil_color4";
constexpr const char *floor_color4_id = "ND_floor_color4";
constexpr const char *fract_color4_id = "ND_fract_color4";
constexpr const char *round_color4_id = "ND_round_color4";
constexpr const char *sign_color4_id = "ND_sign_color4";
constexpr const char *invert_color4_id = "ND_invert_color4";
constexpr const char *safepower_color4_id = "ND_safepower_color4";
constexpr const char *invert_color4fa_id = "ND_invert_color4FA";
constexpr const char *safepower_color4fa_id = "ND_safepower_color4FA";
/* MaterialX stdlib_defs.mtlx declares ND_clamp_color4 as the Color4 sibling
 * of ND_clamp_color3: color4 input plus color4 low/high bounds, clamped per
 * RGBA channel. */
constexpr const char *clamp_color4_id = "ND_clamp_color4";
constexpr const char *clamp_color4fa_id = "ND_clamp_color4FA";
constexpr const char *add_color4_id = "ND_add_color4";
constexpr const char *subtract_color4_id = "ND_subtract_color4";
constexpr const char *multiply_color4_id = "ND_multiply_color4";
constexpr const char *divide_color4_id = "ND_divide_color4";
constexpr const char *min_color4_id = "ND_min_color4";
constexpr const char *max_color4_id = "ND_max_color4";
constexpr const char *modulo_color4_id = "ND_modulo_color4";
constexpr const char *power_color4_id = "ND_power_color4";
constexpr const char *add_color4fa_id = "ND_add_color4FA";
constexpr const char *subtract_color4fa_id = "ND_subtract_color4FA";
constexpr const char *multiply_color4fa_id = "ND_multiply_color4FA";
constexpr const char *divide_color4fa_id = "ND_divide_color4FA";
constexpr const char *min_color4fa_id = "ND_min_color4FA";
constexpr const char *max_color4fa_id = "ND_max_color4FA";
constexpr const char *modulo_color4fa_id = "ND_modulo_color4FA";
constexpr const char *power_color4fa_id = "ND_power_color4FA";
constexpr const char *image_vector3_id = "ND_image_vector3";
/* MaterialX stdlib_defs.mtlx declares ND_image_vector4 as the non-color-role
 * sibling of ND_image_color4: sampled RGBA is exposed as XYZW. Cycles carries
 * XYZ through ImageTextureNode::Color (with data colorspace, like ND_image_vector3)
 * and W through ImageTextureNode::Alpha via the existing Vector4 sidecar path. */
constexpr const char *image_vector4_id = "ND_image_vector4";
constexpr const char *extract_color4_id = "ND_extract_color4";
constexpr const char *convert_color4_color3_id = "ND_convert_color4_color3";
/* MaterialX stdlib_defs.mtlx / stdlib_ng.mtlx declare Color4/Vector4 role
 * adapters as channel-preserving separate4/combineN graphs: color4->vector2/3
 * drops A, color4->vector4 preserves RGBA as XYZW, and vector4->color4
 * preserves XYZW as RGBA. */
constexpr const char *convert_color4_vector2_id = "ND_convert_color4_vector2";
constexpr const char *convert_color4_vector3_id = "ND_convert_color4_vector3";
constexpr const char *convert_color4_vector4_id = "ND_convert_color4_vector4";
constexpr const char *convert_vector4_color4_id = "ND_convert_vector4_color4";
/* MaterialX stdlib_ng.mtlx declares vector2/vector3-to-color4 adapters as
 * channel-preserving conversions with missing channels filled as Z=0 and
 * alpha=1, matching the vector4 siblings but with Color4 role semantics. */
/* MaterialX stdlib_defs.mtlx / stdlib_ng.mtlx declare these Color4 channel
 * adapters as exact scalar/color component assembly: float/bool/int broadcast
 * through convert-to-float, combine2_color4CF preserves Color3 RGB plus a
 * scalar alpha, and combine4_color4 maps four scalar inputs to RGBA. */
constexpr const char *convert_float_color4_id = "ND_convert_float_color4";
constexpr const char *convert_boolean_color4_id = "ND_convert_boolean_color4";
constexpr const char *convert_integer_color4_id = "ND_convert_integer_color4";
constexpr const char *combine4_color4_id = "ND_combine4_color4";
/* MaterialX stdlib_defs.mtlx declares ND_separate4_color4 as the Color4
 * sibling of ND_separate4_vector4, exposing RGBA as outr/outg/outb/outa; the
 * RGB channels map to Cycles SeparateColor and A uses the existing Color4
 * alpha sidecar. */
constexpr const char *separate4_color4_id = "ND_separate4_color4";
/* MaterialX stdlib_defs.mtlx declares the Vector4 combine/separate channel
 * family as the non-color-role siblings of the existing Color4 adapters:
 * ND_combine2_vector4VF(vector3,float), ND_combine2_vector4VV(vector2,vector2),
 * ND_combine4_vector4(four floats), and ND_separate4_vector4(vector4 -> four
 * float outputs). stdlib genosl/genglsl implementations assemble/extract
 * exactly {x,y,z,w}; Cycles represents that as CombineXYZ plus a W sidecar. */
constexpr const char *combine2_vector4vf_id = "ND_combine2_vector4VF";
constexpr const char *combine2_vector4vv_id = "ND_combine2_vector4VV";
constexpr const char *combine4_vector4_id = "ND_combine4_vector4";
constexpr const char *separate4_vector4_id = "ND_separate4_vector4";
/* MaterialX stdlib_defs.mtlx declares the Vector4 math siblings in the MATH
 * nodegroup. stdlib/genglsl/stdlib_genglsl_impl.mtlx implements add/subtract/
 * multiply/divide/min/max/modulo/power as exact component-wise expressions
 * (lines 204-281, 339-350, and 417-440 in the vendored 1.39 stdlib), plus
 * normalize/magnitude/distance/dotproduct (lines 443-456), with FA forms
 * broadcasting the scalar second operand; clamp is component-wise
 * min(max(in, low), high). Cycles has native VectorMathNode support for XYZ;
 * the existing Vector4 sidecar carries W through an equivalent MathNode chain. */
constexpr const char *add_vector4_id = "ND_add_vector4";
constexpr const char *subtract_vector4_id = "ND_subtract_vector4";
constexpr const char *multiply_vector4_id = "ND_multiply_vector4";
constexpr const char *divide_vector4_id = "ND_divide_vector4";
constexpr const char *add_vector4fa_id = "ND_add_vector4FA";
constexpr const char *subtract_vector4fa_id = "ND_subtract_vector4FA";
constexpr const char *multiply_vector4fa_id = "ND_multiply_vector4FA";
constexpr const char *divide_vector4fa_id = "ND_divide_vector4FA";
constexpr const char *min_vector4_id = "ND_min_vector4";
constexpr const char *max_vector4_id = "ND_max_vector4";
constexpr const char *modulo_vector4_id = "ND_modulo_vector4";
constexpr const char *power_vector4_id = "ND_power_vector4";
constexpr const char *min_vector4fa_id = "ND_min_vector4FA";
constexpr const char *max_vector4fa_id = "ND_max_vector4FA";
constexpr const char *modulo_vector4fa_id = "ND_modulo_vector4FA";
constexpr const char *power_vector4fa_id = "ND_power_vector4FA";
/* MaterialX stdlib_defs.mtlx MATH vector4 remainder: component-wise unary
 * functions and atan2 are declared at lines 2386-2459 of the vendored 1.39
 * stdlib, with genglsl/genosl implementations at lines 371-394 mapping them
 * directly to sin/cos/tan/asin/acos/atan2/sqrt/log/exp and sign. Invert and
 * safepower are the same component-wise forms as Color4 (amount - in, and
 * sign(in1)*pow(abs(in1), in2)); this pass lowers the direct component-wise
 * family exactly through XYZ math plus the established W sidecar. */
constexpr const char *absval_vector4_id = "ND_absval_vector4";
constexpr const char *ceil_vector4_id = "ND_ceil_vector4";
constexpr const char *floor_vector4_id = "ND_floor_vector4";
constexpr const char *fract_vector4_id = "ND_fract_vector4";
constexpr const char *round_vector4_id = "ND_round_vector4";
constexpr const char *sign_vector4_id = "ND_sign_vector4";
constexpr const char *safepower_vector4_id = "ND_safepower_vector4";
constexpr const char *safepower_vector4fa_id = "ND_safepower_vector4FA";
constexpr const char *sin_vector4_id = "ND_sin_vector4";
constexpr const char *cos_vector4_id = "ND_cos_vector4";
constexpr const char *tan_vector4_id = "ND_tan_vector4";
constexpr const char *asin_vector4_id = "ND_asin_vector4";
constexpr const char *acos_vector4_id = "ND_acos_vector4";
constexpr const char *atan2_vector4_id = "ND_atan2_vector4";
constexpr const char *sqrt_vector4_id = "ND_sqrt_vector4";
constexpr const char *ln_vector4_id = "ND_ln_vector4";
constexpr const char *exp_vector4_id = "ND_exp_vector4";
constexpr const char *invert_vector4_id = "ND_invert_vector4";
constexpr const char *invert_vector4fa_id = "ND_invert_vector4FA";
constexpr const char *clamp_vector4_id = "ND_clamp_vector4";
constexpr const char *clamp_vector4fa_id = "ND_clamp_vector4FA";
constexpr const char *normalize_vector4_id = "ND_normalize_vector4";
constexpr const char *magnitude_vector4_id = "ND_magnitude_vector4";
constexpr const char *distance_vector4_id = "ND_distance_vector4";
constexpr const char *dotproduct_vector4_id = "ND_dotproduct_vector4";
/* MaterialX stdlib_defs.mtlx declares ND_convert_color3_color4 as a
 * color3-to-color4 adapter; stdlib_ng.mtlx's NG_convert_color3_color4
 * separates the source RGB and feeds combine4 with alpha fixed to 1.0. */
constexpr const char *normalmap_float_id = "ND_normalmap_float";
constexpr const char *normalmap_vector2_id = "ND_normalmap_vector2";
constexpr const char *combine3_vector3_id = "ND_combine3_vector3";
constexpr const char *rotate3d_vector3_id = "ND_rotate3d_vector3";
constexpr const char *invert_vector3_id = "ND_invert_vector3";
constexpr const char *invert_vector3_fa_id = "ND_invert_vector3FA";
constexpr const char *smoothstep_vector4_id = "ND_smoothstep_vector4";
constexpr const char *smoothstep_vector4_fa_id = "ND_smoothstep_vector4FA";
constexpr const char *remap_vector4_id = "ND_remap_vector4";
constexpr const char *remap_vector4fa_id = "ND_remap_vector4FA";
constexpr const char *range_vector4_id = "ND_range_vector4";
constexpr const char *range_vector4fa_id = "ND_range_vector4FA";
/* MaterialX 1.39 pbrlib/pbrlib_defs.mtlx declares ND_blackbody as
 * blackbody(float temperature=5000.0) -> color3. Its generator
 * implementations call mx_blackbody/math::blackbody, and Cycles exposes the
 * same blackbody-radiance primitive directly as BlackbodyNode. */
constexpr const char *blackbody_id = "ND_blackbody";
/* Real MaterialX 1.39 nodedefs (pbrlib/pbrlib_defs.mtlx, lines ~381-404):
 *   ND_roughness_anisotropy(float roughness=0.0, float anisotropy=0.0) -> vector2 out
 *   ND_glossiness_anisotropy(float glossiness=1.0, float anisotropy=0.0) -> vector2 out
 * Reference implementation for roughness_anisotropy is pbrlib/genosl/
 * mx_roughness_anisotropy.osl (mx_roughness_anisotropy()):
 *   roughness_sqr = clamp(roughness*roughness, M_FLOAT_EPS, 1.0);
 *   if (anisotropy > 0.0) { aspect = sqrt(1.0 - clamp(anisotropy, 0.0, 0.98));
 *     out.x = min(roughness_sqr/aspect, 1.0); out.y = roughness_sqr*aspect; }
 *   else { out.x = out.y = roughness_sqr; }
 * (M_FLOAT_EPS is MaterialX shadergen's float epsilon constant, 1e-8 --
 * stdlib/genglsl/lib/mx_math.glsl line 1.) The "if (anisotropy > 0.0) ... else"
 * branch is honestly collapsible without a select node: clamp(anisotropy, 0.0,
 * 0.98) floors any anisotropy <= 0.0 to exactly 0.0, making aspect = sqrt(1.0 -
 * 0.0) = 1.0 for every anisotropy <= 0.0 -- which reproduces the else branch's
 * out.x = out.y = roughness_sqr exactly (roughness_sqr/1.0 = roughness_sqr,
 * min(roughness_sqr, 1.0) = roughness_sqr since roughness_sqr is already
 * clamped to <= 1.0). So the single formula from the if-branch, evaluated
 * unconditionally, is bit-for-bit equivalent to the branch for every input --
 * no Cycles select/compare primitive is needed.
 * glossiness_anisotropy has no genosl/genglsl .osl/.glsl implementation of its
 * own -- pbrlib/pbrlib_ng.mtlx's IMP_glossiness_anisotropy nodegraph composes
 * it as <invert> (ND_invert_float, "amount" defaulting to 1.0 per stdlib_defs.
 * mtlx ND_invert_float, so roughness = 1.0 - glossiness) feeding the same
 * <roughness_anisotropy> above; lowered here by reusing the identical chain
 * with an extra leading MathNode(SUBTRACT) for that invert. */
constexpr const char *roughness_anisotropy_id = "ND_roughness_anisotropy";
constexpr const char *glossiness_anisotropy_id = "ND_glossiness_anisotropy";
/* Real MaterialX 1.39 nodedef (pbrlib/pbrlib_defs.mtlx, ~line 391):
 *   ND_roughness_dual(vector2 roughness=0,0) -> vector2 out
 * Reference implementation is pbrlib/genosl/mx_roughness_dual.osl
 * (mx_roughness_dual()):
 *   result.x = clamp(roughness.x * roughness.x, M_FLOAT_EPS, 1.0);
 *   if (roughness.y < 0.0) { result.y = result.x; }
 *   else { result.y = clamp(roughness.y * roughness.y, M_FLOAT_EPS, 1.0); }
 * Unlike roughness_anisotropy's "if (anisotropy > 0.0)" branch above, this
 * "if (roughness.y < 0.0)" branch is a genuine runtime sentinel-value
 * select -- roughness.y < 0 is an out-of-domain artist convention meaning
 * "isotropic, derive the second lobe from the first," and there is no
 * clamp expression that reproduces both sides for every input (unlike
 * anisotropy's clamp(anisotropy, 0.0, 0.98) trick, clamping roughness.y
 * itself would destroy the >= 0 branch's real value). So this is lowered
 * with the compare+select primitive ifgreater_float_id used before batch 49
 * (MathNode LESS_THAN as a 0/1 factor, then the
 * exact select-by-arithmetic form result = in2 + factor*(in1-in2), with
 * in1 = result.x (isotropic pick) and in2 = clamp(roughness.y^2, EPS, 1)
 * (explicit pick) -- bit-for-bit equivalent to the if/else for every
 * input, since factor is exactly 0.0 or 1.0). */
constexpr const char *roughness_dual_id = "ND_roughness_dual";
/* Real MaterialX 1.39 nodedef (pbrlib/pbrlib_defs.mtlx lines 439-445) and
 * implementation (pbrlib/genglsl/mx_chiang_hair_bsdf.glsl,
 * mx_chiang_hair_absorption_from_color(); mdl/materialx/pbrlib_1_6.mdl
 * carries the same formula):
 *   b2 = betaN^2; b4 = b2^2;
 *   b_fac = 5.969 - 0.215*betaN + 2.532*b2 - 10.73*b2*betaN +
 *           5.574*b4 + 0.245*b4*betaN;
 *   sigma = log(clamp(color, 0.001, 1.0)) / b_fac;
 *   absorption = sigma * sigma.
 * This is pure arithmetic over color3/float inputs, so it lowers exactly to
 * existing MathNode/SeparateColor/CombineXYZ primitives. */
constexpr const char *chiang_hair_absorption_from_color_id =
    "ND_chiang_hair_absorption_from_color";
/* Real MaterialX 1.39 nodedef (pbrlib/pbrlib_defs.mtlx lines 452-459) and
 * implementation (pbrlib/genglsl/mx_chiang_hair_bsdf.glsl lines 39-61;
 * mdl/materialx/pbrlib_1_6.mdl lines 1066-1085): clamp longitudinal and
 * azimuthal roughness to [0.001, 1.0], compute Chiang longitudinal variance
 * v and azimuthal scale s, then expose three vector2 outputs:
 * roughness_R=(v,s), roughness_TT=(v*scale_TT^2,s),
 * roughness_TRT=(v*scale_TRT^2,s). */
constexpr const char *chiang_hair_roughness_id = "ND_chiang_hair_roughness";
/* Real MaterialX 1.39 nodedef/implementation (pbrlib/pbrlib_defs.mtlx
 * lines 419-423; pbrlib/genglsl/mx_artistic_ior.glsl): converts artist
 * reflectivity/edge_color controls to conductor ior/extinction by Gulbrandsen
 * 2014's closed-form per-channel arithmetic. */
constexpr const char *artistic_ior_id = "ND_artistic_ior";
/* Real MaterialX 1.39 nodedef/implementation (pbrlib/pbrlib_defs.mtlx
 * lines 430-435; pbrlib/genglsl/mx_chiang_hair_bsdf.glsl
 * mx_deon_hair_absorption_from_melanin()): computes Deon hair absorption
 * from melanin concentration/redness and the authored eumelanin/pheomelanin
 * color constants by pure per-channel log/multiply/add arithmetic. */
constexpr const char *deon_hair_absorption_from_melanin_id =
    "ND_deon_hair_absorption_from_melanin";
/* libraries/bxdf/open_pbr_surface.mtlx declares ND_open_pbr_anisotropy as a
 * float roughness/anisotropy -> vector2 helper. Its NG_open_pbr_anisotropy
 * graph computes:
 *   aniso_invert = 1 - anisotropy
 *   sqrt = sqrt(2 / ((aniso_invert * aniso_invert) + 1))
 *   rough_sq = roughness * roughness
 *   out.x = rough_sq * sqrt
 *   out.y = aniso_invert * out.x
 * This is a direct arithmetic nodegraph expansion, not an approximation. */
constexpr const char *open_pbr_anisotropy_id = "ND_open_pbr_anisotropy";
constexpr const char *safepower_vector2_id = "ND_safepower_vector2";
constexpr const char *safepower_vector2_fa_id = "ND_safepower_vector2FA";
constexpr const char *safepower_vector3_id = "ND_safepower_vector3";
constexpr const char *safepower_vector3_fa_id = "ND_safepower_vector3FA";
constexpr const char *open_pbr_surface_id = "ND_open_pbr_surface_surfaceshader";
constexpr const char *surface_unlit_id = "ND_surface_unlit";
/** Real semantic lowerer for USD's own preview surface terminal, verified
 *  against the bundled libraries/bxdf/usd_preview_surface.mtlx nodedef
 *  (14 real inputs). Only the subset with a direct, non-proxy Cycles
 *  Principled BSDF equivalent is admitted as connectable in this delivery
 *  phase (diffuseColor, metallic, roughness, clearcoat, clearcoatRoughness,
 *  ior, emissiveColor); everything else (specular workflow, opacity/cutout,
 *  tangent-space normal mapping, occlusion, displacement) has no faithful
 *  Cycles equivalent yet and is admitted only at its inert default value --
 *  see is_supported_usd_preview_surface_input in usdshade_reader.cpp. */
constexpr const char *usd_preview_surface_id = "ND_UsdPreviewSurface_surfaceshader";
/** Real semantic lowerer for glTF's metallic-roughness PBR terminal,
 *  verified against the bundled libraries/bxdf/gltf_pbr.mtlx nodedef (28
 *  real inputs). Same delivery-phase scoping rationale as
 *  usd_preview_surface_id above: base_color, metallic, roughness,
 *  clearcoat, clearcoat_roughness, ior, emissive, emissive_strength map
 *  directly onto Principled BSDF, with the gltf_pbr nodedef defaults applied
 *  where they differ from Principled's socket defaults. sheen_color /
 *  sheen_roughness lower onto Principled sheen as an APPROXIMATION (see
 *  gltf_pbr_sheen_active()): the reference sheen_bsdf is Conty-Kulla,
 *  Cycles' is microfiber, bridged by the energy-matched roughness remap also
 *  used by ND_sheen_bsdf; sheen together with a clearcoat (layer order)
 *  stays fail-closed. Emission under sheen or clearcoat is a documented,
 *  measured approximation (Principled attenuates it; see
 *  gltf_pbr_sheen_active()).
 *  transmission, specular/specular_color, iridescence, anisotropy, alpha
 *  MASK/BLEND modes, and connected normal/tangent/clearcoat_normal have no
 *  faithful Cycles equivalent yet
 *  and are admitted only at their inert default value. thickness /
 *  attenuation_distance / attenuation_color feed a volume closure that the
 *  real nodedef never wires to its "out" surfaceshader output (dead in the
 *  reference nodegraph itself), so they are accepted unconditionally. */
constexpr const char *gltf_pbr_id = "ND_gltf_pbr_surfaceshader";
constexpr const char *standard_surface_id = "ND_standard_surface_surfaceshader";
/* MaterialX 1.39 libraries/bxdf/translation/ declares four translation
 * nodedefs as nodegroup="translation". Their nodegraphs expose many outputs;
 * this exact Cycles subset only admits outputs whose implementation is a real
 * identity/pass-through of a single interface input (typically via a <dot>
 * node), and rejects computed translation outputs rather than approximating
 * the full OpenPBR/StandardSurface/USD/glTF conversion nodegraphs. */
constexpr const char *open_pbr_to_standard_surface_id = "ND_open_pbr_surface_to_standard_surface";
constexpr const char *standard_surface_to_usd_id = "ND_standard_surface_to_UsdPreviewSurface";
constexpr const char *standard_surface_to_gltf_pbr_id = "ND_standard_surface_to_gltf_pbr";
constexpr const char *standard_surface_to_open_pbr_id = "ND_standard_surface_to_open_pbr_surface";
/** Real semantic lowerer for Disney's classic Principled BSDF, verified
 *  against the bundled libraries/bxdf/disney_principled.mtlx
 *  ND_disney_principled nodedef and NG_disney_principled implementation.
 *  All fourteen inputs map onto Cycles' PrincipledBsdfNode,
 *  which itself already has the same physically-based-F0 / native
 *  coat-weight / native sheen-weight / native transmission-weight design as
 *  gltf_pbr_id/usd_preview_surface_id use above -- so, like those two, this
 *  is a direct field-by-field lowering (see the node-creation block below),
 *  not the standard_surface_id closure-composition style:
 *   baseColor -> Base Color; metallic -> Metallic; roughness -> Roughness;
 *   anisotropic -> Anisotropic; ior -> IOR; subsurface -> Subsurface
 *   Weight; subsurfaceDistance -> Subsurface Radius (both are literally the
 *   same "radius" concept -- NG_disney_principled's subsurface_bsdf wires
 *   subsurfaceDistance straight into its own "radius" input); specTrans ->
 *   Transmission Weight; sheen -> Sheen Weight; clearcoat -> Coat Weight.
 *   specular is disney_principled's own 0..1 F0-intensity knob, with the
 *   same real default (0.5) as Principled's own "Specular IOR Level" --
 *   both scale the same physically-based F0 derived from IOR (see
 *   kernel/svm/closure.h's `f0 *= 2.0f * specular_ior_level`), so this is a
 *   direct, not scaled, correspondence -> Specular IOR Level.
 *   specularTint/sheenTint are each a real 0..1 blend factor between white
 *   and baseColor (NG_disney_principled's dielectric_tint/sheen_color mix
 *   nodes) rather than a 1:1 socket value -- lowered via a real Cycles
 *   MixNode (color, NODE_MIX_BLEND) computing that same
 *   mix(white, baseColor, tint) into Principled's Specular Tint/Sheen Tint
 *   color sockets. clearcoatGloss is disney's inverse-roughness knob
 *   (0=rough, 1=glossy) with no native Cycles equivalent socket; lowered
 *   via a real Cycles MathNode computing 1-clearcoatGloss into Coat
 *   Roughness. */
constexpr const char *disney_principled_id = "ND_disney_principled";

float luminance(const float3 color)
{
  return color.x * 0.2126f + color.y * 0.7152f + color.z * 0.0722f;
}

bool is_supported_standard_surface_float_input(const string &name)
{
  return name == "base" || name == "diffuse_roughness" || name == "metalness" ||
         name == "specular" || name == "specular_roughness" || name == "specular_IOR" ||
         name == "specular_anisotropy" || name == "specular_rotation" || name == "transmission" ||
         name == "transmission_depth" || name == "subsurface" || name == "subsurface_scale" ||
         name == "subsurface_anisotropy" || name == "sheen" || name == "sheen_roughness" ||
         name == "coat" || name == "coat_roughness" || name == "coat_IOR" ||
         name == "coat_affect_color" || name == "thin_film_thickness" || name == "thin_film_IOR" ||
         name == "emission";
}

bool is_supported_standard_surface_color_input(const string &name)
{
  return name == "base_color" || name == "specular_color" || name == "transmission_color" ||
         name == "subsurface_color" || name == "subsurface_radius" || name == "sheen_color" ||
         name == "coat_color" || name == "emission_color" || name == "opacity";
}

bool is_supported_standard_surface_vector_input(const string &name)
{
  return name == "normal" || name == "coat_normal" || name == "tangent";
}

bool is_supported_standard_surface_bool_input(const string &name)
{
  return name == "thin_walled";
}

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

bool has_standard_surface_coat(const Node &node)
{
  return has_standard_surface_parameter(node, "coat") ||
         has_standard_surface_parameter(node, "coat_color") ||
         has_standard_surface_parameter(node, "coat_roughness") ||
         has_standard_surface_parameter(node, "coat_IOR") ||
         has_standard_surface_parameter(node, "coat_normal");
}

/* OpenPBR nodedef defaults (libraries/bxdf/open_pbr_surface.mtlx) that differ from, or
 * must not be taken implicitly from, Cycles Principled socket defaults. */
constexpr float open_pbr_default_base_color = 0.8f;
constexpr float open_pbr_default_specular_ior = 1.5f;
constexpr float open_pbr_default_coat_ior = 1.6f;

/* True when an OpenPBR node's coat can be present: coat_weight linked, or a literal > 0
 * (the Cycles kernel ignores coat_weight <= 0, see svm/closure.h). */
bool open_pbr_coat_may_be_active(const Node &node)
{
  if (node.links.contains("coat_weight")) {
    return true;
  }
  const auto weight = node.inputs.find("coat_weight");
  return weight != node.inputs.end() && weight->second > 0.0f;
}

/* A float or color operand of the OpenPBR coat-on-base lowering: a literal value, or the
 * lowered Cycles output that computes it. */
struct OpenPbrCoatScalar {
  float value = 0.0f;
  ShaderOutput *link = nullptr;
};
struct OpenPbrCoatColor {
  float3 value = zero_float3();
  ShaderOutput *link = nullptr;
};

/* Builds the OpenPBR coat-on-base terms from stock Math/VectorMath nodes. An operation on
 * literals only is evaluated here with the same arithmetic as the SVM node (svm/math_util.h:
 * safe division returns 0), so an all-literal surface adds no nodes and sets Principled
 * socket values directly; any linked operand yields a node named <surface><name>. */
class OpenPbrCoatBaseBuilder {
 public:
  OpenPbrCoatBaseBuilder(ShaderGraph *graph, const string &prefix) : graph_(graph), prefix_(prefix)
  {
  }

  OpenPbrCoatScalar math(const NodeMathType type,
                         const OpenPbrCoatScalar a,
                         const OpenPbrCoatScalar b,
                         const char *name)
  {
    if (a.link == nullptr && b.link == nullptr) {
      switch (type) {
        case NODE_MATH_ADD:
          return {a.value + b.value, nullptr};
        case NODE_MATH_SUBTRACT:
          return {a.value - b.value, nullptr};
        case NODE_MATH_MULTIPLY:
          return {a.value * b.value, nullptr};
        case NODE_MATH_DIVIDE:
          return {b.value != 0.0f ? a.value / b.value : 0.0f, nullptr};
        case NODE_MATH_MAXIMUM:
          return {fmaxf(a.value, b.value), nullptr};
        default:
          break;
      }
    }
    MathNode *created = graph_->create_node<MathNode>();
    created->name = prefix_ + name;
    created->set_math_type(type);
    created->set_value1(a.value);
    created->set_value2(b.value);
    if (a.link != nullptr) {
      graph_->connect(a.link, created->input("Value1"));
    }
    if (b.link != nullptr) {
      graph_->connect(b.link, created->input("Value2"));
    }
    return {0.0f, created->output("Value")};
  }

  OpenPbrCoatColor vmath(const NodeVectorMathType type,
                         const OpenPbrCoatColor a,
                         const OpenPbrCoatColor b,
                         const char *name)
  {
    if (a.link == nullptr && b.link == nullptr) {
      switch (type) {
        case NODE_VECTOR_MATH_ADD:
          return {a.value + b.value, nullptr};
        case NODE_VECTOR_MATH_SUBTRACT:
          return {a.value - b.value, nullptr};
        case NODE_VECTOR_MATH_MULTIPLY:
          return {a.value * b.value, nullptr};
        case NODE_VECTOR_MATH_DIVIDE:
          return {safe_divide(a.value, b.value), nullptr};
        default:
          break;
      }
    }
    VectorMathNode *created = graph_->create_node<VectorMathNode>();
    created->name = prefix_ + name;
    created->set_math_type(type);
    created->set_vector1(a.value);
    created->set_vector2(b.value);
    if (a.link != nullptr) {
      graph_->connect(a.link, created->input("Vector1"));
    }
    if (b.link != nullptr) {
      graph_->connect(b.link, created->input("Vector2"));
    }
    return {zero_float3(), created->output("Vector")};
  }

  OpenPbrCoatColor scale(const OpenPbrCoatColor a, const OpenPbrCoatScalar s, const char *name)
  {
    if (a.link == nullptr && s.link == nullptr) {
      return {a.value * s.value, nullptr};
    }
    VectorMathNode *created = graph_->create_node<VectorMathNode>();
    created->name = prefix_ + name;
    created->set_math_type(NODE_VECTOR_MATH_SCALE);
    created->set_vector1(a.value);
    created->set_scale(s.value);
    if (a.link != nullptr) {
      graph_->connect(a.link, created->input("Vector1"));
    }
    if (s.link != nullptr) {
      graph_->connect(s.link, created->input("Scale"));
    }
    return {zero_float3(), created->output("Vector")};
  }

 private:
  ShaderGraph *graph_;
  string prefix_;
};

struct OpenPbrCoatBase {
  OpenPbrCoatColor base_color;
  OpenPbrCoatScalar ior;
};

/* The two places where NG_open_pbr_surface_surfaceshader
 * (libraries/bxdf/open_pbr_surface.mtlx; identical in the OVRTX-bundled library) changes the
 * base under a coat and Cycles Principled's native coat does not (svm/closure.h attenuates the
 * base only by the coat albedo and Coat Tint):
 *
 * 1. Coat darkening (OpenPBR spec, "Coat darkening"): light reflected by the base is partly
 *    reflected back down at the coat's inner interface, so the base substrate is multiplied by
 *      Kcoat = 1 - (1 - F0(coat_ior)) / coat_ior^2,   F0(n) = ((n - 1) / (n + 1))^2
 *      base_darkening = (1 - Kcoat) / (1 - Ebase * Kcoat)
 *      modulated_base_darkening = mix(1, base_darkening, coat_weight * coat_darkening).
 *    Ebase = mix(mix(base_color, subsurface_color, subsurface_weight),
 *                base_color * specular_weight, base_metalness) = base_color, because
 *    subsurface_weight and specular_weight are admitted only at their declared defaults (0, 1),
 *    and coat_darkening is admitted only at its declared default 1. The factor is applied to
 *    Principled Base Color, which scales the Lambertian diffuse lobe exactly and the metal F0
 *    (base_weight * base_color). Approximations: the metal lobe is darkened at normal
 *    incidence only (its generalized-Schlick curve still rises to unit reflectance at grazing
 *    angles); with base_diffuse_roughness > 0 the Oren-Nayar energy compensation is computed
 *    from the darkened rather than the undarkened albedo; the dielectric base specular lobe is
 *    not darkened (after step 2 its F0 under a full coat is ~0.001 for the default IORs).
 * 2. Base specular IOR under the coat (spec "Coat TIR"): the base dielectric interface is
 *    coat-to-base, eta_s = mix(specular_ior, max(specular_ior / coat_ior,
 *    coat_ior / specular_ior), coat_weight) (the graph's ifgreater ratio > 1 inversion), applied
 *    to Principled IOR (modulated_eta_s == eta_s at the only admitted specular_weight, 1).
 *
 * coat_ior is clamped to >= 1 as the kernel clamps the Coat IOR it renders, and coat_weight to
 * >= 0 as the kernel does, so both terms describe the coat Cycles actually draws. The coat
 * roughening of the base specular roughness is not lowered. */
OpenPbrCoatBase lower_open_pbr_coat_base(OpenPbrCoatBaseBuilder &b,
                                         const OpenPbrCoatColor base_color,
                                         const OpenPbrCoatScalar specular_ior,
                                         const OpenPbrCoatScalar coat_weight,
                                         const OpenPbrCoatScalar coat_ior)
{
  const OpenPbrCoatScalar zero{0.0f, nullptr}, one{1.0f, nullptr};
  const OpenPbrCoatColor ones{one_float3(), nullptr};
  const OpenPbrCoatScalar weight = b.math(
      NODE_MATH_MAXIMUM, coat_weight, zero, ".coat_weight_nonnegative");
  const OpenPbrCoatScalar n = b.math(NODE_MATH_MAXIMUM, coat_ior, one, ".coat_ior_clamped");

  /* 1. Coat darkening. */
  const OpenPbrCoatScalar f0_sqrt = b.math(
      NODE_MATH_DIVIDE,
      b.math(NODE_MATH_SUBTRACT, n, one, ".coat_ior_minus_one"),
      b.math(NODE_MATH_ADD, n, one, ".coat_ior_plus_one"),
      ".coat_ior_to_F0_sqrt");
  const OpenPbrCoatScalar f0 = b.math(NODE_MATH_MULTIPLY, f0_sqrt, f0_sqrt, ".coat_ior_to_F0");
  const OpenPbrCoatScalar one_minus_kcoat = b.math(
      NODE_MATH_DIVIDE,
      b.math(NODE_MATH_SUBTRACT, one, f0, ".one_minus_coat_F0"),
      b.math(NODE_MATH_MULTIPLY, n, n, ".coat_ior_sqr"),
      ".one_minus_Kcoat");
  const OpenPbrCoatScalar kcoat = b.math(NODE_MATH_SUBTRACT, one, one_minus_kcoat, ".Kcoat");
  const OpenPbrCoatColor base_darkening = b.vmath(
      NODE_VECTOR_MATH_DIVIDE,
      b.scale(ones, one_minus_kcoat, ".one_minus_Kcoat_color"),
      b.vmath(NODE_VECTOR_MATH_SUBTRACT,
              ones,
              b.scale(base_color, kcoat, ".Ebase_Kcoat"),
              ".one_minus_Ebase_Kcoat"),
      ".base_darkening");
  const OpenPbrCoatColor modulated = b.vmath(
      NODE_VECTOR_MATH_ADD,
      b.scale(
          b.vmath(NODE_VECTOR_MATH_SUBTRACT, base_darkening, ones, ".base_darkening_minus_one"),
          weight,
          ".weighted_base_darkening_minus_one"),
      ones,
      ".modulated_base_darkening");

  /* 2. Base specular IOR relative to the coat. */
  const OpenPbrCoatScalar ratio = b.math(
      NODE_MATH_MAXIMUM,
      b.math(NODE_MATH_DIVIDE, specular_ior, n, ".specular_to_coat_ior_ratio"),
      b.math(NODE_MATH_DIVIDE, n, specular_ior, ".coat_to_specular_ior_ratio"),
      ".specular_to_coat_ior_ratio_tir_fix");
  const OpenPbrCoatScalar eta_s = b.math(
      NODE_MATH_ADD,
      b.math(NODE_MATH_MULTIPLY,
             b.math(NODE_MATH_SUBTRACT, ratio, specular_ior, ".eta_s_minus_specular_ior"),
             weight,
             ".weighted_eta_s_minus_specular_ior"),
      specular_ior,
      ".eta_s");

  return {b.vmath(NODE_VECTOR_MATH_MULTIPLY, base_color, modulated, ".coat_darkened_base_color"),
          eta_s};
}

/** Real BSDF closure-producer leaves with explicit native model selection. */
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

bool is_lama_leaf_bsdf(const string &nodedef)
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
         nodedef == dielectric_bsdf_id || is_lama_leaf_bsdf(nodedef);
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
 * oren_nayar/lama_diffuse comment in validate()). isfinite first: under fast-math a
 * NaN can compare equal to 0. */
bool lama_diffuse_energy_compensation_ok(const float value)
{
  return std::isfinite(value) && (value == 0.0f || value == 1.0f);
}

/* Batch 54 (b85x gltf normal:L_probe): a gltf_pbr literal normal / clearcoat_normal is
 * admitted only as a finite unit-length vector (Cycles normalizes closure normals, the
 * MaterialX 1.39.4 gltf_pbr reference does not). */
bool gltf_pbr_literal_normal_ok(const float3 &value)
{
  if (!std::isfinite(value.x) || !std::isfinite(value.y) || !std::isfinite(value.z)) {
    return false;
  }
  const double length = std::sqrt(double(value.x) * value.x + double(value.y) * value.y +
                                  double(value.z) * value.z);
  return std::isfinite(length) && std::fabs(length - 1.0) <= 1e-4;
}

/* Batch 54 (b85x P3 E2 == E4): energyCompensation 0 selects MaterialX's uncompensated
 * oren_nayar lobe; Cycles' Oren-Nayar closure is always energy-compensated
 * (kernel/closure/bsdf_oren_nayar.h), so 0 is admitted only where both lobes are Lambert:
 * a literal (or unauthored, nodedef default 0) roughness of exactly 0. Callers refuse a
 * linked roughness separately. */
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
  const float2 roughness_r = node.vector2_inputs.at("roughness_R");
  const float2 roughness_tt = node.vector2_inputs.at("roughness_TT");
  const float2 roughness_trt = node.vector2_inputs.at("roughness_TRT");
  if (!finite_float2(roughness_r) || !finite_float2(roughness_tt) || !finite_float2(roughness_trt))
  {
    return false;
  }
  /* The MaterialX->USD conversion authors every nodedef default explicitly,
   * so the exact default triple is the same documented approximation as the
   * all-absent case above. */
  if (roughness_r.x == 0.1f && roughness_r.y == 0.1f && roughness_tt.x == 0.05f &&
      roughness_tt.y == 0.05f && roughness_trt.x == 0.2f && roughness_trt.y == 0.2f)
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
  return approx_equal(roughness_tt.x, 0.25f * roughness_r.x) &&
         approx_equal(roughness_trt.x, 4.0f * roughness_r.x) &&
         approx_equal(roughness_tt.y, roughness_r.y) &&
         approx_equal(roughness_trt.y, roughness_r.y);
}

bool is_chiang_hair_roughness_output(const string &output)
{
  return output == "roughness_R" || output == "roughness_TT" || output == "roughness_TRT";
}

float chiang_hair_roughness_scale_for_output(const string &output, const Node &node)
{
  if (output == "roughness_TT") {
    return node.inputs.contains("scale_TT") ? node.inputs.at("scale_TT") : 0.5f;
  }
  if (output == "roughness_TRT") {
    return node.inputs.contains("scale_TRT") ? node.inputs.at("scale_TRT") : 2.0f;
  }
  return 1.0f;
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
 *  (falls through to the unsupported-nodedef `return false` below) rather
 *  than implemented. */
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
/* MaterialX stdlib_defs.mtlx declares ND_dot_surfaceshader as an
 * organization-only identity wrapper: surfaceshader input "in", uniform string
 * "note", surfaceshader output "out" with defaultinput="in"; the genosl,
 * genglsl, and genmdl implementations are all sourcecode="{{in}}". */
constexpr const char *dot_surfaceshader_id = "ND_dot_surfaceshader";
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

bool finite_float3(const float3 &value)
{
  return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
}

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

bool validate_link(const Link &link,
                   const Type expected_type,
                   const unordered_map<string, const Node *> &nodes_by_name);

bool multiply_bsdfc_per_channel_valid(const Node &node,
                                      const unordered_map<string, const Node *> &nodes_by_name)
{
  const auto in1 = node.links.find("in1");
  if (in1 == node.links.end()) {
    return false;
  }
  const auto source = nodes_by_name.find(in1->second.source_node);
  if (source == nodes_by_name.end() || (source->second->nodedef != "ND_oren_nayar_diffuse_bsdf" &&
                                        source->second->nodedef != "ND_burley_diffuse_bsdf"))
  {
    return false;
  }
  const auto link = node.links.find("in2");
  const auto literal = node.color3_inputs.find("in2");
  if ((link != node.links.end()) == (literal != node.color3_inputs.end())) {
    return false;
  }
  return link != node.links.end() ?
             validate_link(link->second, Type::Color3, nodes_by_name) :
             (std::isfinite(literal->second.x) && std::isfinite(literal->second.y) &&
              std::isfinite(literal->second.z));
}

bool supported_generic_surface_closure(const string &nodedef)
{
  return nodedef == burley_diffuse_bsdf_id || nodedef == oren_nayar_diffuse_bsdf_id ||
         nodedef == translucent_bsdf_id || nodedef == sheen_bsdf_id ||
         nodedef == subsurface_bsdf_id || nodedef == conductor_bsdf_id ||
         nodedef == dielectric_bsdf_id || nodedef == chiang_hair_bsdf_id ||
         nodedef == generalized_schlick_bsdf_id || is_lama_leaf_bsdf(nodedef) ||
         is_lama_microfacet_surface_bsdf(nodedef) || nodedef == uniform_edf_id ||
         nodedef == lama_emission_id || nodedef == dot_surfaceshader_id ||
         nodedef == mix_bsdf_id || nodedef == mix_edf_id || nodedef == add_bsdf_id ||
         nodedef == add_edf_id || nodedef == multiply_bsdff_id || nodedef == multiply_bsdfc_id ||
         nodedef == multiply_edff_id || nodedef == multiply_edfc_id ||
         nodedef == lama_add_bsdf_id || nodedef == lama_mix_bsdf_id ||
         nodedef == lama_add_edf_id || nodedef == lama_mix_edf_id ||
         nodedef == generalized_schlick_edf_id;
}

/** ND_surface thin_walled=true admission (mirrors the reader's
 *  thin_walled_invariant_bsdf()). MaterialX thin_walled only changes how
 *  transmitted light enters the object (refraction into a closed medium or a
 *  subsurface walk vs. straight through a thin sheet); the OSL reference
 *  mx_surface ignores it entirely. Every Cycles closure that neither refracts
 *  nor enters a volume is already a two-sided thin sheet, so a bsdf tree made
 *  only of such closures lowers identically for thin_walled true and false:
 *  exact, not approximate. Refracting/volumetric leaves fail closed. */
bool thin_walled_invariant_closure(const unordered_map<string, const Node *> &nodes_by_name,
                                   const string &node_name,
                                   const int depth = 0)
{
  const auto it = nodes_by_name.find(node_name);
  if (depth > 64 || it == nodes_by_name.end()) {
    return false;
  }
  const Node &node = *it->second;
  if (node.nodedef == translucent_bsdf_id || node.nodedef == oren_nayar_diffuse_bsdf_id ||
      node.nodedef == burley_diffuse_bsdf_id || node.nodedef == sheen_bsdf_id ||
      node.nodedef == conductor_bsdf_id || node.nodedef == lama_diffuse_id ||
      node.nodedef == lama_translucent_id || node.nodedef == lama_sheen_id ||
      node.nodedef == lama_conductor_id || node.nodedef == generalized_schlick_bsdf_id)
  {
    /* generalized_schlick_bsdf is only ever admitted as scatter_mode R. */
    return true;
  }
  if (node.nodedef == mix_bsdf_id || node.nodedef == add_bsdf_id ||
      node.nodedef == multiply_bsdff_id || node.nodedef == multiply_bsdfc_id ||
      node.nodedef == lama_add_bsdf_id || node.nodedef == lama_mix_bsdf_id)
  {
    bool has_closure = false;
    for (const auto &[name, link] : node.links) {
      if (link.type != Type::SurfaceShader && link.type != Type::BSDF) {
        continue;
      }
      has_closure = true;
      if (!thin_walled_invariant_closure(nodes_by_name, link.source_node, depth + 1)) {
        return false;
      }
    }
    return has_closure;
  }
  return false;
}

/* Batch 11: the pre-existing scalar subset (color0 == color90, R==G==B)
 * lowers as a MixClosure factor; anything else folds into the base
 * ND_uniform_edf emission color. */
bool generalized_schlick_edf_is_scalar(const Node &node)
{
  if (node.links.contains("color0") || node.links.contains("color90") ||
      node.links.contains("exponent"))
  {
    return false;
  }
  const float3 color0 = node.color3_inputs.contains("color0") ? node.color3_inputs.at("color0") :
                                                                make_float3(1.0f, 1.0f, 1.0f);
  const float3 color90 = node.color3_inputs.contains("color90") ?
                             node.color3_inputs.at("color90") :
                             make_float3(1.0f, 1.0f, 1.0f);
  return color0 == color90 && color0.x == color0.y && color0.y == color0.z;
}

const char *generic_surface_closure_output_name(const Node &source)
{
  if (source.nodedef == standard_surface_id) {
    /* The coat is Principled's native coat layer (no extra closure node); only the
     * separate sheen and transmission lobes wrap the base in a closure combinator. */
    return has_standard_surface_sheen(source) || has_standard_surface_transmission(source) ?
               "Closure" :
               "BSDF";
  }
  if ((source.nodedef == conductor_bsdf_id || source.nodedef == generalized_schlick_bsdf_id) &&
      source.inputs.contains("weight") && source.inputs.at("weight") != 1.0f)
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
    /* Batch 36: the OpenPBR PrincipledBsdf as a unit-opacity operand. */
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

Type generic_surface_closure_type(const string &nodedef)
{
  if (nodedef == uniform_edf_id || nodedef == lama_emission_id || nodedef == mix_edf_id ||
      nodedef == add_edf_id || nodedef == lama_mix_edf_id || nodedef == lama_add_edf_id ||
      nodedef == multiply_edff_id || nodedef == multiply_edfc_id ||
      nodedef == generalized_schlick_edf_id)
  {
    return Type::LightShader;
  }
  return Type::SurfaceShader;
}

bool surface_shader_mix_has_unit_opacity(const Node &node,
                                         const unordered_map<string, const Node *> &nodes_by_name,
                                         unordered_set<string> *active_nodes)
{
  if (!active_nodes->insert(node.name).second) {
    return false;
  }
  const auto finish = [&](const bool result) {
    active_nodes->erase(node.name);
    return result;
  };

  if (node.nodedef == generic_surface_id) {
    return finish(!node.links.contains("opacity") && !node.inputs.contains("opacity"));
  }
  if (node.nodedef == standard_surface_id) {
    const auto opacity = node.color3_inputs.find("opacity");
    return finish(!node.links.contains("opacity") &&
                  (opacity == node.color3_inputs.end() || opacity->second == one_float3()));
  }
  if (node.nodedef == open_pbr_surface_id) {
    /* Batch 36: unit geometry_opacity (omitted or literal 1.0, never linked). */
    const auto opacity = node.inputs.find("geometry_opacity");
    return finish(!node.links.contains("geometry_opacity") &&
                  (opacity == node.inputs.end() || opacity->second == 1.0f));
  }
  if (node.nodedef == mix_surfaceshader_id) {
    const auto fg = node.links.find("fg");
    const auto bg = node.links.find("bg");
    if (fg == node.links.end() || bg == node.links.end()) {
      return finish(false);
    }
    const Node *fg_node = nodes_by_name.at(fg->second.source_node);
    const Node *bg_node = nodes_by_name.at(bg->second.source_node);
    return finish(surface_shader_mix_has_unit_opacity(*fg_node, nodes_by_name, active_nodes) &&
                  surface_shader_mix_has_unit_opacity(*bg_node, nodes_by_name, active_nodes));
  }
  if (node.outputs.count("out") && node.outputs.at("out") == Type::SurfaceShader &&
      supported_generic_surface_closure(node.nodedef))
  {
    return finish(true);
  }
  return finish(false);
}

bool surface_shader_mix_has_unit_opacity(const Node &node,
                                         const unordered_map<string, const Node *> &nodes_by_name)
{
  unordered_set<string> active_nodes;
  return surface_shader_mix_has_unit_opacity(node, nodes_by_name, &active_nodes);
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

int unconsumed_surface_shader_output_count(const Graph &source)
{
  int count = 0;
  for (const Node &producer : source.nodes) {
    for (const auto &[output_name, type] : producer.outputs) {
      if (type != Type::SurfaceShader) {
        continue;
      }
      bool consumed = false;
      for (const Node &consumer : source.nodes) {
        for (const auto &input_link : consumer.links) {
          const Link &link = input_link.second;
          if (link.type == Type::SurfaceShader && link.source_node == producer.name &&
              link.source_output == output_name)
          {
            consumed = true;
            break;
          }
        }
        if (consumed) {
          break;
        }
      }
      count += !consumed;
    }
  }
  return count;
}

bool scalar_math_type(const string &nodedef, NodeMathType *math_type)
{
  if (nodedef == add_float_id) {
    *math_type = NODE_MATH_ADD;
  }
  else if (nodedef == subtract_float_id) {
    *math_type = NODE_MATH_SUBTRACT;
  }
  else if (nodedef == multiply_float_id) {
    *math_type = NODE_MATH_MATERIALX_MULTIPLY;
  }
  else if (nodedef == power_float_id) {
    *math_type = NODE_MATH_POWER;
  }
  else if (nodedef == modulo_float_id) {
    *math_type = NODE_MATH_FLOORED_MODULO;
  }
  else if (nodedef == divide_float_id) {
    *math_type = NODE_MATH_MATERIALX_DIVIDE;
  }
  else if (nodedef == invert_float_id) {
    *math_type = NODE_MATH_SUBTRACT;
  }
  else if (nodedef == absval_float_id) {
    *math_type = NODE_MATH_ABSOLUTE;
  }
  else if (nodedef == floor_float_id) {
    *math_type = NODE_MATH_FLOOR;
  }
  else if (nodedef == ceil_float_id) {
    *math_type = NODE_MATH_CEIL;
  }
  else if (nodedef == round_float_id) {
    *math_type = NODE_MATH_ROUND;
  }
  else if (nodedef == sqrt_float_id) {
    *math_type = NODE_MATH_MATERIALX_SQRT;
  }
  else if (nodedef == fract_float_id) {
    *math_type = NODE_MATH_FRACTION;
  }
  else if (nodedef == sign_float_id) {
    *math_type = NODE_MATH_SIGN;
  }
  else if (nodedef == min_float_id) {
    *math_type = NODE_MATH_MINIMUM;
  }
  else if (nodedef == max_float_id) {
    *math_type = NODE_MATH_MAXIMUM;
  }
  else if (nodedef == sin_float_id) {
    *math_type = NODE_MATH_MATERIALX_SINE;
  }
  else if (nodedef == cos_float_id) {
    *math_type = NODE_MATH_MATERIALX_COSINE;
  }
  else if (nodedef == tan_float_id) {
    *math_type = NODE_MATH_TANGENT;
  }
  else if (nodedef == exp_float_id) {
    *math_type = NODE_MATH_EXPONENT;
  }
  else if (nodedef == acos_float_id) {
    *math_type = NODE_MATH_ARCCOSINE;
  }
  else if (nodedef == asin_float_id) {
    *math_type = NODE_MATH_ARCSINE;
  }
  else if (nodedef == atan2_float_id) {
    *math_type = NODE_MATH_ARCTAN2;
  }
  else if (nodedef == ln_float_id) {
    *math_type = NODE_MATH_LOGARITHM;
  }
  else {
    return false;
  }
  return true;
}

bool scalar_math_is_unary(const string &nodedef)
{
  return nodedef == absval_float_id || nodedef == floor_float_id || nodedef == ceil_float_id ||
         nodedef == round_float_id || nodedef == fract_float_id || nodedef == sign_float_id ||
         nodedef == sqrt_float_id || nodedef == sin_float_id || nodedef == cos_float_id ||
         nodedef == tan_float_id || nodedef == exp_float_id || nodedef == acos_float_id ||
         nodedef == asin_float_id || nodedef == ln_float_id;
}

bool is_safepower_float(const string &nodedef)
{
  return nodedef == safepower_float_id;
}

bool is_trianglewave_float(const string &nodedef)
{
  return nodedef == trianglewave_float_id;
}

bool vector_math_type(const string &nodedef, NodeVectorMathType *math_type)
{
  NodeVectorMathType result;
  if (nodedef == "ND_add_vector3" || nodedef == "ND_add_vector3FA")
    result = NODE_VECTOR_MATH_ADD;
  else if (nodedef == "ND_subtract_vector3" || nodedef == "ND_subtract_vector3FA")
    result = NODE_VECTOR_MATH_SUBTRACT;
  else if (nodedef == "ND_multiply_vector3")
    result = NODE_VECTOR_MATH_MATERIALX_MULTIPLY;
  else if (nodedef == "ND_divide_vector3")
    result = NODE_VECTOR_MATH_MATERIALX_DIVIDE;
  else if (nodedef == "ND_crossproduct_vector3")
    result = NODE_VECTOR_MATH_CROSS_PRODUCT;
  else if (nodedef == "ND_reflect_vector3")
    result = NODE_VECTOR_MATH_REFLECT;
  else if (nodedef == "ND_refract_vector3")
    result = NODE_VECTOR_MATH_REFRACT;
  else if (nodedef == "ND_dotproduct_vector3")
    result = NODE_VECTOR_MATH_DOT_PRODUCT;
  else if (nodedef == "ND_distance_vector3")
    result = NODE_VECTOR_MATH_DISTANCE;
  else if (nodedef == "ND_magnitude_vector3")
    result = NODE_VECTOR_MATH_LENGTH;
  else if (nodedef == "ND_normalize_vector3")
    result = NODE_VECTOR_MATH_NORMALIZE;
  else if (nodedef == "ND_absval_vector3")
    result = NODE_VECTOR_MATH_ABSOLUTE;
  else if (nodedef == "ND_floor_vector3")
    result = NODE_VECTOR_MATH_FLOOR;
  else if (nodedef == "ND_ceil_vector3")
    result = NODE_VECTOR_MATH_CEIL;
  else if (nodedef == "ND_fract_vector3")
    result = NODE_VECTOR_MATH_FRACTION;
  else if (nodedef == "ND_sin_vector3")
    result = NODE_VECTOR_MATH_MATERIALX_SINE;
  else if (nodedef == "ND_cos_vector3")
    result = NODE_VECTOR_MATH_MATERIALX_COSINE;
  else if (nodedef == "ND_tan_vector3")
    result = NODE_VECTOR_MATH_TANGENT;
  else if (nodedef == "ND_min_vector3")
    result = NODE_VECTOR_MATH_MINIMUM;
  else if (nodedef == "ND_max_vector3")
    result = NODE_VECTOR_MATH_MAXIMUM;
  else if (nodedef == "ND_sign_vector3")
    result = NODE_VECTOR_MATH_SIGN;
  else
    return false;
  if (math_type)
    *math_type = result;
  return true;
}

bool vector2_math_type(const string &nodedef, NodeVectorMathType *math_type)
{
  if (nodedef == "ND_add_vector2" || nodedef == "ND_add_vector2FA")
    *math_type = NODE_VECTOR_MATH_ADD;
  else if (nodedef == "ND_subtract_vector2" || nodedef == "ND_subtract_vector2FA")
    *math_type = NODE_VECTOR_MATH_SUBTRACT;
  else if (nodedef == "ND_multiply_vector2")
    *math_type = NODE_VECTOR_MATH_MATERIALX_MULTIPLY;
  else if (nodedef == "ND_min_vector2")
    *math_type = NODE_VECTOR_MATH_MINIMUM;
  else if (nodedef == "ND_max_vector2")
    *math_type = NODE_VECTOR_MATH_MAXIMUM;
  else if (nodedef == "ND_divide_vector2")
    *math_type = NODE_VECTOR_MATH_MATERIALX_DIVIDE;
  else if (nodedef == "ND_magnitude_vector2")
    *math_type = NODE_VECTOR_MATH_LENGTH;
  else if (nodedef == "ND_dotproduct_vector2")
    *math_type = NODE_VECTOR_MATH_DOT_PRODUCT;
  else if (nodedef == "ND_distance_vector2")
    *math_type = NODE_VECTOR_MATH_DISTANCE;
  else if (nodedef == "ND_normalize_vector2")
    *math_type = NODE_VECTOR_MATH_NORMALIZE;
  else if (nodedef == "ND_absval_vector2")
    *math_type = NODE_VECTOR_MATH_ABSOLUTE;
  else if (nodedef == "ND_floor_vector2")
    *math_type = NODE_VECTOR_MATH_FLOOR;
  else if (nodedef == "ND_ceil_vector2")
    *math_type = NODE_VECTOR_MATH_CEIL;
  else if (nodedef == "ND_fract_vector2")
    *math_type = NODE_VECTOR_MATH_FRACTION;
  else if (nodedef == "ND_sin_vector2")
    *math_type = NODE_VECTOR_MATH_MATERIALX_SINE;
  else if (nodedef == "ND_cos_vector2")
    *math_type = NODE_VECTOR_MATH_MATERIALX_COSINE;
  else if (nodedef == "ND_tan_vector2")
    *math_type = NODE_VECTOR_MATH_TANGENT;
  else if (nodedef == "ND_sign_vector2")
    *math_type = NODE_VECTOR_MATH_SIGN;
  else
    return false;
  return true;
}

bool vector2_domain_math_type(const string &nodedef, NodeMathType *math_type)
{
  NodeMathType result;
  if (nodedef == "ND_acos_vector2")
    result = NODE_MATH_ARCCOSINE;
  else if (nodedef == "ND_asin_vector2")
    result = NODE_MATH_ARCSINE;
  else if (nodedef == "ND_exp_vector2")
    result = NODE_MATH_EXPONENT;
  else if (nodedef == "ND_ln_vector2")
    result = NODE_MATH_LOGARITHM;
  else if (nodedef == "ND_sqrt_vector2")
    result = NODE_MATH_MATERIALX_SQRT;
  else if (nodedef == "ND_round_vector2")
    result = NODE_MATH_ROUND;
  else
    return false;
  if (math_type)
    *math_type = result;
  return true;
}

bool vector3_domain_math_type(const string &nodedef, NodeMathType *math_type)
{
  NodeMathType result;
  if (nodedef == "ND_acos_vector3")
    result = NODE_MATH_ARCCOSINE;
  else if (nodedef == "ND_asin_vector3")
    result = NODE_MATH_ARCSINE;
  else if (nodedef == "ND_exp_vector3")
    result = NODE_MATH_EXPONENT;
  else if (nodedef == "ND_ln_vector3")
    result = NODE_MATH_LOGARITHM;
  else if (nodedef == "ND_sqrt_vector3")
    result = NODE_MATH_MATERIALX_SQRT;
  else if (nodedef == "ND_round_vector3")
    result = NODE_MATH_ROUND;
  else
    return false;
  if (math_type)
    *math_type = result;
  return true;
}

bool vector2_binary_component_math_type(const string &nodedef, NodeMathType *math_type)
{
  NodeMathType result;
  if (nodedef == "ND_modulo_vector2" || nodedef == "ND_modulo_vector2FA") {
    result = NODE_MATH_FLOORED_MODULO;
  }
  else if (nodedef == "ND_power_vector2" || nodedef == "ND_power_vector2FA") {
    result = NODE_MATH_POWER;
  }
  else if (nodedef == "ND_min_vector2FA") {
    result = NODE_MATH_MINIMUM;
  }
  else if (nodedef == "ND_max_vector2FA") {
    result = NODE_MATH_MAXIMUM;
  }
  else if (nodedef == "ND_divide_vector2FA") {
    result = NODE_MATH_MATERIALX_DIVIDE;
  }
  else if (nodedef == "ND_multiply_vector2FA") {
    result = NODE_MATH_MATERIALX_MULTIPLY;
  }
  else {
    return false;
  }
  if (math_type)
    *math_type = result;
  return true;
}

bool vector3_binary_component_math_type(const string &nodedef, NodeMathType *math_type)
{
  NodeMathType result;
  if (nodedef == "ND_modulo_vector3" || nodedef == "ND_modulo_vector3FA") {
    result = NODE_MATH_FLOORED_MODULO;
  }
  else if (nodedef == "ND_power_vector3" || nodedef == "ND_power_vector3FA") {
    result = NODE_MATH_POWER;
  }
  else if (nodedef == "ND_min_vector3FA") {
    result = NODE_MATH_MINIMUM;
  }
  else if (nodedef == "ND_max_vector3FA") {
    result = NODE_MATH_MAXIMUM;
  }
  else if (nodedef == "ND_divide_vector3FA") {
    result = NODE_MATH_MATERIALX_DIVIDE;
  }
  else if (nodedef == "ND_multiply_vector3FA") {
    result = NODE_MATH_MATERIALX_MULTIPLY;
  }
  else {
    return false;
  }
  if (math_type)
    *math_type = result;
  return true;
}

bool vector2_binary_component_math_uses_scalar_second(const string &nodedef)
{
  return nodedef == "ND_modulo_vector2FA" || nodedef == "ND_power_vector2FA" ||
         nodedef == "ND_min_vector2FA" || nodedef == "ND_max_vector2FA" ||
         nodedef == "ND_divide_vector2FA" || nodedef == "ND_multiply_vector2FA";
}

bool is_safepower_vector2(const string &nodedef)
{
  return nodedef == safepower_vector2_id || nodedef == safepower_vector2_fa_id;
}

bool safepower_vector2_uses_scalar_second(const string &nodedef)
{
  return nodedef == safepower_vector2_fa_id;
}

bool vector3_binary_component_math_uses_scalar_second(const string &nodedef)
{
  return nodedef == "ND_modulo_vector3FA" || nodedef == "ND_power_vector3FA" ||
         nodedef == "ND_min_vector3FA" || nodedef == "ND_max_vector3FA" ||
         nodedef == "ND_divide_vector3FA" || nodedef == "ND_multiply_vector3FA";
}

bool is_safepower_vector3(const string &nodedef)
{
  return nodedef == safepower_vector3_id || nodedef == safepower_vector3_fa_id;
}

bool safepower_vector3_uses_scalar_second(const string &nodedef)
{
  return nodedef == safepower_vector3_fa_id;
}

bool vector2_atan2_type(const string &nodedef, NodeMathType *math_type)
{
  if (nodedef != "ND_atan2_vector2")
    return false;
  if (math_type)
    *math_type = NODE_MATH_ARCTAN2;
  return true;
}

bool vector3_atan2_type(const string &nodedef, NodeMathType *math_type)
{
  if (nodedef != "ND_atan2_vector3")
    return false;
  if (math_type)
    *math_type = NODE_MATH_ARCTAN2;
  return true;
}

bool vector2_invert_type(const string &nodedef, bool *scalar_amount)
{
  if (nodedef == invert_vector2_id) {
    if (scalar_amount)
      *scalar_amount = false;
    return true;
  }
  if (nodedef == invert_vector2_fa_id) {
    if (scalar_amount)
      *scalar_amount = true;
    return true;
  }
  return false;
}

bool vector3_invert_type(const string &nodedef, bool *scalar_amount)
{
  if (nodedef == invert_vector3_id) {
    if (scalar_amount)
      *scalar_amount = false;
    return true;
  }
  if (nodedef == invert_vector3_fa_id) {
    if (scalar_amount)
      *scalar_amount = true;
    return true;
  }
  return false;
}

/* STAYS for the shared vector4 admission/has_native_w surface (see
 * is_smoothstep_color4's annotation); lower_math_smoothstep.cpp carries
 * its own copy. */
bool vector4_smoothstep_type(const string &nodedef, bool *scalar_edges)
{
  if (nodedef == smoothstep_vector4_id) {
    if (scalar_edges)
      *scalar_edges = false;
    return true;
  }
  if (nodedef == smoothstep_vector4_fa_id) {
    if (scalar_edges)
      *scalar_edges = true;
    return true;
  }
  return false;
}

/* The procedural-noise family lowers in lower_noise.cpp. These typed
 * predicates (and native_noise_or_fractal_output_type below) stay behind
 * because shared admission checks name them for every node, registered or
 * not: validate()'s vector4/color4 literal-payload rules and the
 * ND_extract_vector4 native-W source list. The family file carries its own
 * copies. */
bool native_noise_or_fractal_is_float(const string &nodedef)
{
  return nodedef == noise2d_float_id || nodedef == noise3d_float_id ||
         nodedef == fractal2d_float_id || nodedef == fractal3d_float_id;
}

bool native_noise_or_fractal_is_color3(const string &nodedef)
{
  return nodedef == noise2d_color3_id || nodedef == noise2d_color3fa_id ||
         nodedef == noise3d_color3_id || nodedef == noise3d_color3fa_id ||
         nodedef == fractal2d_color3_id || nodedef == fractal2d_color3fa_id ||
         nodedef == fractal3d_color3_id || nodedef == fractal3d_color3fa_id;
}

bool native_noise_or_fractal_is_color4(const string &nodedef)
{
  return nodedef == noise2d_color4_id || nodedef == noise2d_color4fa_id ||
         nodedef == noise3d_color4_id || nodedef == noise3d_color4fa_id ||
         nodedef == fractal2d_color4_id || nodedef == fractal2d_color4fa_id ||
         nodedef == fractal3d_color4_id || nodedef == fractal3d_color4fa_id;
}

bool native_noise_or_fractal_is_vector2(const string &nodedef)
{
  return nodedef == noise2d_vector2_id || nodedef == noise2d_vector2fa_id ||
         nodedef == noise3d_vector2_id || nodedef == noise3d_vector2fa_id ||
         nodedef == fractal2d_vector2_id || nodedef == fractal2d_vector2fa_id ||
         nodedef == fractal3d_vector2_id || nodedef == fractal3d_vector2fa_id;
}

Type native_noise_or_fractal_output_type(const string &nodedef)
{
  if (native_noise_or_fractal_is_float(nodedef)) {
    return Type::Float;
  }
  if (native_noise_or_fractal_is_color3(nodedef)) {
    return Type::Color3;
  }
  if (native_noise_or_fractal_is_vector2(nodedef)) {
    return Type::Vector2;
  }
  if (native_noise_or_fractal_is_color4(nodedef)) {
    return Type::Color4;
  }
  if (nodedef.find("vector4") != string::npos) {
    return Type::Vector4;
  }
  return Type::Vector3;
}

bool vector2_math_is_unary(const string &nodedef)
{
  return nodedef == "ND_magnitude_vector2" || nodedef == "ND_normalize_vector2" ||
         nodedef == "ND_absval_vector2" || nodedef == "ND_floor_vector2" ||
         nodedef == "ND_ceil_vector2" || nodedef == "ND_fract_vector2" ||
         nodedef == "ND_sin_vector2" || nodedef == "ND_cos_vector2" ||
         nodedef == "ND_tan_vector2" || nodedef == "ND_sign_vector2";
}

bool vector2_math_returns_float(const string &nodedef)
{
  return nodedef == "ND_magnitude_vector2" || nodedef == "ND_dotproduct_vector2" ||
         nodedef == "ND_distance_vector2";
}

bool vector2_math_uses_scalar_second(const string &nodedef)
{
  return nodedef == "ND_multiply_vector2FA" || nodedef == "ND_add_vector2FA" ||
         nodedef == "ND_subtract_vector2FA";
}

bool vector2_math_uses_scalar_broadcast_second(const string &nodedef)
{
  return nodedef == "ND_add_vector2FA" || nodedef == "ND_subtract_vector2FA";
}

bool vector_math_returns_float(const string &nodedef)
{
  return nodedef == "ND_dotproduct_vector3" || nodedef == "ND_distance_vector3" ||
         nodedef == "ND_magnitude_vector3";
}

bool vector_math_is_unary(const string &nodedef)
{
  return nodedef == "ND_magnitude_vector3" || nodedef == "ND_normalize_vector3" ||
         nodedef == "ND_absval_vector3" || nodedef == "ND_floor_vector3" ||
         nodedef == "ND_ceil_vector3" || nodedef == "ND_fract_vector3" ||
         nodedef == "ND_sin_vector3" || nodedef == "ND_cos_vector3" ||
         nodedef == "ND_tan_vector3" || nodedef == "ND_sign_vector3";
}

bool vector_math_uses_scalar_second(const string &nodedef)
{
  return nodedef == "ND_multiply_vector3FA" || nodedef == "ND_add_vector3FA" ||
         nodedef == "ND_subtract_vector3FA";
}

bool vector_math_uses_scalar_broadcast_second(const string &nodedef)
{
  return nodedef == "ND_add_vector3FA" || nodedef == "ND_subtract_vector3FA";
}

bool color_mix_type(const string &nodedef, NodeMix *mix_type)
{
  if (nodedef == add_color3_id) {
    *mix_type = NODE_MIX_ADD;
  }
  else if (nodedef == invert_color3fa_id) {
    *mix_type = NODE_MIX_SUB;
  }
  else {
    return false;
  }
  return true;
}

bool color_unary_math_type(const string &nodedef, NodeMathType *math_type)
{
  NodeMathType result;
  if (nodedef == absval_color3_id)
    result = NODE_MATH_ABSOLUTE;
  else if (nodedef == floor_color3_id)
    result = NODE_MATH_FLOOR;
  else if (nodedef == ceil_color3_id)
    result = NODE_MATH_CEIL;
  else if (nodedef == fract_color3_id)
    result = NODE_MATH_FRACTION;
  else if (nodedef == round_color3_id)
    result = NODE_MATH_ROUND;
  else if (nodedef == sign_color3_id)
    result = NODE_MATH_SIGN;
  else
    return false;
  if (math_type)
    *math_type = result;
  return true;
}

bool color_binary_component_math_type(const string &nodedef, NodeMathType *math_type)
{
  NodeMathType result;
  if (nodedef == modulo_color3_id || nodedef == modulo_color3fa_id)
    result = NODE_MATH_FLOORED_MODULO;
  else if (nodedef == power_color3_id || nodedef == power_color3fa_id)
    result = NODE_MATH_POWER;
  else if (nodedef == divide_color3_id || nodedef == divide_color3_fa_id)
    result = NODE_MATH_MATERIALX_DIVIDE;
  else if (nodedef == multiply_color3_id || nodedef == multiply_color3_fa_id)
    result = NODE_MATH_MATERIALX_MULTIPLY;
  /* MaterialX min/max select an operand exactly: Mix interpolation at factor1
   * can cancel a selected finite endpoint. Invert must keep amount-in as an
   * arithmetic operation even when both ports share a possible-NaN producer. */
  else if (nodedef == min_color3_id || nodedef == min_color3_fa_id)
    result = NODE_MATH_MINIMUM;
  else if (nodedef == max_color3_id || nodedef == max_color3_fa_id)
    result = NODE_MATH_MAXIMUM;
  else if (nodedef == invert_color3_id || nodedef == subtract_color3_id)
    result = NODE_MATH_SUBTRACT;
  else
    return false;
  if (math_type)
    *math_type = result;
  return true;
}

bool is_safepower_color3(const string &nodedef)
{
  return nodedef == safepower_color3_id || nodedef == safepower_color3fa_id;
}

bool safepower_color3_uses_scalar_exponent(const string &nodedef)
{
  return nodedef == safepower_color3fa_id;
}

/* The color4-sidecar family lowers in lower_color4.cpp,
 * lower_color4_composite.cpp, lower_color4_mix.cpp and
 * lower_color4_adapters.cpp (which carry their own copies of these
 * predicates and the channel folds). The originals below STAY because
 * shared code inspects nodes of any nodedef through them: the float4
 * literal-payload admission allow-list runs before the validate hook for
 * every node (through is_color4_operation and its callees), and the
 * staying fused mix/blend/composite/burn-dodge, inside/outside,
 * smoothstep and linear-range branches still serve their float, color3
 * and vector members. */
bool color4_unary_math_type(const string &nodedef, NodeMathType *math_type)
{
  NodeMathType result;
  if (nodedef == absval_color4_id) {
    result = NODE_MATH_ABSOLUTE;
  }
  else if (nodedef == ceil_color4_id) {
    result = NODE_MATH_CEIL;
  }
  else if (nodedef == floor_color4_id) {
    result = NODE_MATH_FLOOR;
  }
  else if (nodedef == fract_color4_id) {
    result = NODE_MATH_FRACTION;
  }
  else if (nodedef == round_color4_id) {
    result = NODE_MATH_ROUND;
  }
  else if (nodedef == sign_color4_id) {
    result = NODE_MATH_SIGN;
  }
  else {
    return false;
  }
  if (math_type) {
    *math_type = result;
  }
  return true;
}

bool is_color4_invert(const string &nodedef)
{
  return nodedef == invert_color4_id || nodedef == invert_color4fa_id;
}

bool is_safepower_color4(const string &nodedef)
{
  return nodedef == safepower_color4_id || nodedef == safepower_color4fa_id;
}

bool color4_binary_math_type(const string &nodedef, NodeMathType *math_type)
{
  NodeMathType result;
  if (nodedef == add_color4_id || nodedef == add_color4fa_id) {
    result = NODE_MATH_ADD;
  }
  else if (nodedef == subtract_color4_id || nodedef == subtract_color4fa_id) {
    result = NODE_MATH_SUBTRACT;
  }
  else if (nodedef == multiply_color4_id || nodedef == multiply_color4fa_id) {
    result = NODE_MATH_MATERIALX_MULTIPLY;
  }
  else if (nodedef == divide_color4_id || nodedef == divide_color4fa_id) {
    result = NODE_MATH_MATERIALX_DIVIDE;
  }
  else if (nodedef == min_color4_id || nodedef == min_color4fa_id) {
    result = NODE_MATH_MINIMUM;
  }
  else if (nodedef == max_color4_id || nodedef == max_color4fa_id) {
    result = NODE_MATH_MAXIMUM;
  }
  else if (nodedef == modulo_color4_id || nodedef == modulo_color4fa_id) {
    result = NODE_MATH_FLOORED_MODULO;
  }
  else if (nodedef == power_color4_id || nodedef == power_color4fa_id) {
    result = NODE_MATH_POWER;
  }
  else {
    return false;
  }
  if (math_type) {
    *math_type = result;
  }
  return true;
}

bool color4_binary_uses_scalar_second(const string &nodedef)
{
  return nodedef == add_color4fa_id || nodedef == subtract_color4fa_id ||
         nodedef == multiply_color4fa_id || nodedef == divide_color4fa_id ||
         nodedef == min_color4fa_id || nodedef == max_color4fa_id ||
         nodedef == modulo_color4fa_id || nodedef == power_color4fa_id ||
         nodedef == safepower_color4fa_id || nodedef == invert_color4fa_id;
}

bool color4_binary_uses_identity_second(const string &nodedef)
{
  return nodedef == multiply_color4_id || nodedef == divide_color4_id ||
         nodedef == modulo_color4_id || nodedef == power_color4_id ||
         nodedef == multiply_color4fa_id || nodedef == divide_color4fa_id ||
         nodedef == modulo_color4fa_id || nodedef == power_color4fa_id;
}

bool is_color4_operation(const string &nodedef)
{
  return color4_unary_math_type(nodedef, nullptr) || is_color4_invert(nodedef) ||
         is_safepower_color4(nodedef) || nodedef == clamp_color4_id ||
         nodedef == clamp_color4fa_id || color4_binary_math_type(nodedef, nullptr);
}

/* Shared validate helper; lower_logic.cpp carries its own copy. */
bool color4_has_finite_components(const float4 &value)
{
  return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z) &&
         std::isfinite(value.w);
}

/* The vector family lowers in lower_vector.cpp and
 * lower_combine_separate.cpp (which carry their own copies of these
 * predicates). The originals below STAY because shared validate
 * infrastructure inspects nodes of any nodedef through them: the Vector4
 * literal-payload admission allow-list runs before the validate hook for
 * every node, and the staying separate4_vector4 and
 * convert_color4<->vector4 branches read them through their has_native_w
 * neighbor checks. */
bool is_vector4_combine(const string &nodedef)
{
  return nodedef == combine2_vector4vf_id || nodedef == combine2_vector4vv_id ||
         nodedef == combine4_vector4_id;
}

bool vector4_unary_math_type(const string &nodedef, NodeMathType *math_type)
{
  NodeMathType result;
  if (nodedef == fract_vector4_id) {
    result = NODE_MATH_FRACTION;
  }
  else if (nodedef == absval_vector4_id) {
    result = NODE_MATH_ABSOLUTE;
  }
  else if (nodedef == floor_vector4_id) {
    result = NODE_MATH_FLOOR;
  }
  else if (nodedef == ceil_vector4_id) {
    result = NODE_MATH_CEIL;
  }
  else if (nodedef == round_vector4_id) {
    result = NODE_MATH_ROUND;
  }
  else if (nodedef == sign_vector4_id) {
    result = NODE_MATH_SIGN;
  }
  else if (nodedef == sin_vector4_id) {
    result = NODE_MATH_MATERIALX_SINE;
  }
  else if (nodedef == cos_vector4_id) {
    result = NODE_MATH_MATERIALX_COSINE;
  }
  else if (nodedef == tan_vector4_id) {
    result = NODE_MATH_TANGENT;
  }
  else if (nodedef == asin_vector4_id) {
    result = NODE_MATH_ARCSINE;
  }
  else if (nodedef == acos_vector4_id) {
    result = NODE_MATH_ARCCOSINE;
  }
  else if (nodedef == sqrt_vector4_id) {
    result = NODE_MATH_MATERIALX_SQRT;
  }
  else if (nodedef == ln_vector4_id) {
    result = NODE_MATH_LOGARITHM;
  }
  else if (nodedef == exp_vector4_id) {
    result = NODE_MATH_EXPONENT;
  }
  else {
    return false;
  }
  if (math_type) {
    *math_type = result;
  }
  return true;
}

bool vector4_math_type(const string &nodedef,
                       NodeVectorMathType *vector_type,
                       NodeMathType *w_type)
{
  NodeVectorMathType vector_result;
  NodeMathType w_result;
  if (nodedef == add_vector4_id || nodedef == add_vector4fa_id) {
    vector_result = NODE_VECTOR_MATH_ADD;
    w_result = NODE_MATH_ADD;
  }
  else if (nodedef == subtract_vector4_id || nodedef == subtract_vector4fa_id) {
    vector_result = NODE_VECTOR_MATH_SUBTRACT;
    w_result = NODE_MATH_SUBTRACT;
  }
  else if (nodedef == multiply_vector4_id || nodedef == multiply_vector4fa_id) {
    vector_result = NODE_VECTOR_MATH_MATERIALX_MULTIPLY;
    w_result = NODE_MATH_MATERIALX_MULTIPLY;
  }
  else if (nodedef == divide_vector4_id || nodedef == divide_vector4fa_id) {
    vector_result = NODE_VECTOR_MATH_MATERIALX_DIVIDE;
    w_result = NODE_MATH_MATERIALX_DIVIDE;
  }
  else if (nodedef == min_vector4_id || nodedef == min_vector4fa_id) {
    vector_result = NODE_VECTOR_MATH_MINIMUM;
    w_result = NODE_MATH_MINIMUM;
  }
  else if (nodedef == max_vector4_id || nodedef == max_vector4fa_id) {
    vector_result = NODE_VECTOR_MATH_MAXIMUM;
    w_result = NODE_MATH_MAXIMUM;
  }
  else if (nodedef == modulo_vector4_id || nodedef == modulo_vector4fa_id) {
    vector_result = NODE_VECTOR_MATH_MODULO;
    w_result = NODE_MATH_FLOORED_MODULO;
  }
  else if (nodedef == power_vector4_id || nodedef == power_vector4fa_id) {
    vector_result = NODE_VECTOR_MATH_POWER;
    w_result = NODE_MATH_POWER;
  }
  else {
    return false;
  }
  if (vector_type) {
    *vector_type = vector_result;
  }
  if (w_type) {
    *w_type = w_result;
  }
  return true;
}

bool vector4_math_uses_scalar_second(const string &nodedef)
{
  return nodedef == add_vector4fa_id || nodedef == subtract_vector4fa_id ||
         nodedef == multiply_vector4fa_id || nodedef == divide_vector4fa_id ||
         nodedef == min_vector4fa_id || nodedef == max_vector4fa_id ||
         nodedef == modulo_vector4fa_id || nodedef == power_vector4fa_id;
}

/* STAYS with is_vector4_combine above: shared validate-surface members the
 * vector family's files carry their own copies of. */
bool vector4_math_returns_float(const string &nodedef)
{
  return nodedef == magnitude_vector4_id || nodedef == distance_vector4_id ||
         nodedef == dotproduct_vector4_id;
}

bool is_vector4_norm_or_metric_math(const string &nodedef)
{
  return nodedef == normalize_vector4_id || vector4_math_returns_float(nodedef);
}

bool vector4_atan2_type(const string &nodedef, NodeMathType *math_type)
{
  if (nodedef != atan2_vector4_id) {
    return false;
  }
  if (math_type) {
    *math_type = NODE_MATH_ARCTAN2;
  }
  return true;
}

bool vector4_invert_type(const string &nodedef, bool *scalar_amount)
{
  if (nodedef == invert_vector4_id) {
    if (scalar_amount) {
      *scalar_amount = false;
    }
    return true;
  }
  if (nodedef == invert_vector4fa_id) {
    if (scalar_amount) {
      *scalar_amount = true;
    }
    return true;
  }
  return false;
}

bool is_safepower_vector4(const string &nodedef)
{
  return nodedef == safepower_vector4_id || nodedef == safepower_vector4fa_id;
}

bool safepower_vector4_uses_scalar_second(const string &nodedef)
{
  return nodedef == safepower_vector4fa_id;
}

bool is_vector4_math_or_clamp(const string &nodedef)
{
  return vector4_unary_math_type(nodedef, nullptr) ||
         vector4_math_type(nodedef, nullptr, nullptr) || vector4_atan2_type(nodedef, nullptr) ||
         vector4_invert_type(nodedef, nullptr) || is_safepower_vector4(nodedef) ||
         nodedef == clamp_vector4_id || nodedef == clamp_vector4fa_id;
}


/* The image/tiledimage samplers lower in lower_textures.cpp and the
 * hex-tiled samplers in lower_textures_hextiled.cpp (lower_textures.cpp
 * carries its own copies of image_color3_string_control and a
 * ValidateContext-routed image_vector_controls_valid). image_filter,
 * image_default_is_zero, image_color3_colorspace,
 * image_color3_controls_error and the non_color_image_colorspace helpers
 * stay behind because non-family code inspects image semantics through
 * them: the latlongimage lowering, the non-color-colorspace probe used by
 * the shared ValidateContext forwarder, and lower_nodes' rejected-
 * image_color3 diagnostic; the family files reach them through the
 * image_interpolation / image_colorspace / image_controls_error /
 * non_color_colorspace context forwarders. */
InterpolationType image_filter(const string &filtertype)
{
  if (filtertype == "closest") {
    return INTERPOLATION_CLOSEST;
  }
  if (filtertype == "cubic") {
    return INTERPOLATION_CUBIC;
  }
  return INTERPOLATION_LINEAR;
}


/* True when every authored image "default" literal is exactly zero (an
 * omitted default is the NodeDef's zero). */
bool image_default_is_zero(const Node &node)
{
  const auto zero = [](const float value) { return value == 0.0f; };
  if (const auto v = node.inputs.find("default"); v != node.inputs.end() && !zero(v->second)) {
    return false;
  }
  if (const auto v = node.color3_inputs.find("default");
      v != node.color3_inputs.end() &&
      !(zero(v->second.x) && zero(v->second.y) && zero(v->second.z)))
  {
    return false;
  }
  if (const auto v = node.vector3_inputs.find("default");
      v != node.vector3_inputs.end() &&
      !(zero(v->second.x) && zero(v->second.y) && zero(v->second.z)))
  {
    return false;
  }
  if (const auto v = node.vector2_inputs.find("default");
      v != node.vector2_inputs.end() && !(zero(v->second.x) && zero(v->second.y)))
  {
    return false;
  }
  for (const auto *map : {&node.float4_inputs, &node.vector4_inputs}) {
    if (const auto v = map->find("default");
        v != map->end() &&
        !(zero(v->second.x) && zero(v->second.y) && zero(v->second.z) && zero(v->second.w)))
    {
      return false;
    }
  }
  return true;
}

ustring image_color3_colorspace(const string &colorspace)
{
  if (colorspace.empty()) {
    return u_colorspace_auto;
  }
  if (colorspace == "raw") {
    return u_colorspace_data;
  }
  if (colorspace == "srgb_texture") {
    /* Match stock Blender image decoding. The generic builtin-sRGB conversion
     * path currently encodes its input again; scene-linear-sRGB keeps encoded
     * Rec.709 texels and lets the kernel apply the transfer function once.
     * Other working primaries need the OCIO interop transform instead. */
    if (string(ColorSpaceManager::get_scene_linear_interop_id(false)) == "lin_rec709_scene") {
      return u_colorspace_scene_linear_srgb;
    }
    return ustring("srgb_rec709_scene");
  }
  if (colorspace == "lin_rec709") {
    return u_colorspace_scene_linear;
  }
  return u_colorspace_scene_linear;
}

string image_color3_string_control(const Node &node,
                                   const string &name,
                                   const string &default_value)
{
  const auto value = node.string_inputs.find(name);
  return value == node.string_inputs.end() ? default_value : value->second;
}

string image_color3_controls_error(const Node &node)
{
  for (const auto &item : node.string_inputs) {
    if (item.first != "filtertype" && item.first != "addressmode" && item.first != "colorspace") {
      return "unsupported string control '" + item.first + "'";
    }
  }
  for (const auto &item : node.color3_inputs) {
    if (item.first != "default") {
      return "unsupported color3 control '" + item.first + "'";
    }
  }

  const string filtertype = image_color3_string_control(node, "filtertype", "linear");
  if (filtertype != "closest" && filtertype != "linear") {
    return "unsupported filtertype '" + filtertype + "'";
  }

  const string addressmode = image_color3_string_control(node, "addressmode", "periodic");
  if (addressmode != "periodic" && addressmode != "clamp" && addressmode != "mirror" &&
      !(addressmode == "constant" && image_default_is_zero(node)))
  {
    return "unsupported addressmode '" + addressmode + "'";
  }

  const string colorspace = image_color3_string_control(node, "colorspace", "");
  if (colorspace != "" && colorspace != "raw" && colorspace != "srgb_texture" &&
      colorspace != "lin_rec709")
  {
    return "unsupported colorspace '" + colorspace + "'";
  }
  if (colorspace == "srgb_texture" &&
      string(ColorSpaceManager::get_scene_linear_interop_id(false)) != "lin_rec709_scene")
  {
    const char *interop = ColorSpaceManager::colorspace_interop_id(ustring("srgb_rec709_scene"));
    if (interop == nullptr || string(interop) != "srgb_rec709_scene") {
      return "colorspace srgb_texture requires an sRGB OCIO interop transform for this working "
             "space";
    }
  }
  if (colorspace == "lin_rec709" &&
      string(ColorSpaceManager::get_scene_linear_interop_id(false)) != "lin_rec709_scene")
  {
    return "colorspace lin_rec709 does not match the active scene-linear working space";
  }

  const auto default_value = node.color3_inputs.find("default");
  if (default_value != node.color3_inputs.end()) {
    if (!std::isfinite(default_value->second.x) || !std::isfinite(default_value->second.y) ||
        !std::isfinite(default_value->second.z))
    {
      return "non-finite default";
    }
    if (default_value->second != zero_float3()) {
      return "unsupported nonzero default fallback";
    }
  }
  return "";
}


/* File colorspace of a non-color (float) image: ND_tiledimage_float key
 * "colorspace", ND_triplanarprojection_float keys "colorspacex/y/z". MaterialX
 * 1.39.4 applies no color transform to image data without an authored
 * colorspace, so an absent key or "raw" is Cycles data (never "auto", which
 * decodes 8-bit files as sRGB). An authored lin_rec709 / srgb_texture keeps
 * the image_color3 mapping and its working-space checks. */
bool non_color_image_colorspace_valid(const string &colorspace)
{
  if (colorspace.empty()) {
    return false;
  }
  Node probe;
  probe.string_inputs["colorspace"] = colorspace;
  return image_color3_controls_error(probe).empty();
}

ustring non_color_image_colorspace(const Node &node, const string &key)
{
  const auto colorspace = node.string_inputs.find(key);
  return colorspace == node.string_inputs.end() || colorspace->second.empty() ?
             u_colorspace_data :
             image_color3_colorspace(colorspace->second);
}

bool color_binary_component_math_uses_scalar_second(const string &nodedef)
{
  return nodedef == modulo_color3fa_id || nodedef == power_color3fa_id ||
         nodedef == divide_color3_fa_id || nodedef == multiply_color3_fa_id ||
         nodedef == min_color3_fa_id || nodedef == max_color3_fa_id;
}

bool color_scalar_mix_type(const string &nodedef, NodeMix *mix_type)
{
  NodeMix result;
  if (nodedef == add_color3_fa_id)
    result = NODE_MIX_ADD;
  else if (nodedef == subtract_color3_fa_id)
    result = NODE_MIX_SUB;
  else
    return false;
  if (mix_type)
    *mix_type = result;
  return true;
}

Type mix_value_type(const string &nodedef)
{
  if (nodedef == mix_float_id)
    return Type::Float;
  if (nodedef == mix_color3_id || nodedef == mix_color3_color3_id)
    return Type::Color3;
  if (nodedef == mix_color4_id || nodedef == mix_color4_color4_id)
    return Type::Color4;
  if (nodedef == mix_vector2_id || nodedef == mix_vector2_vector2_id)
    return Type::Vector2;
  if (nodedef == mix_vector4_id || nodedef == mix_vector4_vector4_id)
    return Type::Vector4;
  return Type::Vector3;
}

bool is_mix(const string &nodedef)
{
  return nodedef == mix_float_id || nodedef == mix_color3_id || nodedef == mix_color3_color3_id ||
         nodedef == mix_color4_id || nodedef == mix_color4_color4_id ||
         nodedef == mix_vector2_id || nodedef == mix_vector2_vector2_id ||
         nodedef == mix_vector3_id || nodedef == mix_vector3_vector3_id ||
         nodedef == mix_vector4_id || nodedef == mix_vector4_vector4_id;
}

bool is_inside_outside(const string &nodedef)
{
  return nodedef == inside_float_id || nodedef == outside_float_id ||
         nodedef == inside_color3_id || nodedef == outside_color3_id ||
         nodedef == inside_color4_id || nodedef == outside_color4_id;
}

bool is_premult_unpremult_color4(const string &nodedef)
{
  return nodedef == premult_color4_id || nodedef == unpremult_color4_id;
}

bool is_outside(const string &nodedef)
{
  return nodedef == outside_float_id || nodedef == outside_color3_id ||
         nodedef == outside_color4_id;
}

Type inside_outside_type(const string &nodedef)
{
  if (nodedef == inside_color3_id || nodedef == outside_color3_id) {
    return Type::Color3;
  }
  if (nodedef == inside_color4_id || nodedef == outside_color4_id) {
    return Type::Color4;
  }
  return Type::Float;
}

Type mix_factor_type(const string &nodedef)
{
  if (nodedef == mix_color3_color3_id)
    return Type::Color3;
  if (nodedef == mix_color4_color4_id)
    return Type::Color4;
  if (nodedef == mix_vector2_vector2_id)
    return Type::Vector2;
  if (nodedef == mix_vector3_vector3_id)
    return Type::Vector3;
  if (nodedef == mix_vector4_vector4_id)
    return Type::Vector4;
  return Type::Float;
}

bool scalar_blend_type(const string &nodedef, NodeMix *mix_type)
{
  NodeMix result;
  if (nodedef == plus_float_id)
    result = NODE_MIX_ADD;
  else if (nodedef == minus_float_id)
    result = NODE_MIX_SUB;
  else if (nodedef == difference_float_id)
    result = NODE_MIX_DIFF;
  else if (nodedef == screen_float_id)
    result = NODE_MIX_SCREEN;
  else if (nodedef == overlay_float_id)
    result = NODE_MIX_OVERLAY;
  else
    return false;
  if (mix_type)
    *mix_type = result;
  return true;
}

bool color_blend_type(const string &nodedef, NodeMix *mix_type)
{
  NodeMix result;
  if (nodedef == plus_color3_id)
    result = NODE_MIX_ADD;
  else if (nodedef == minus_color3_id)
    result = NODE_MIX_SUB;
  else if (nodedef == difference_color3_id)
    result = NODE_MIX_DIFF;
  else if (nodedef == burn_color3_id)
    result = NODE_MIX_BURN;
  else if (nodedef == dodge_color3_id)
    result = NODE_MIX_DODGE;
  else if (nodedef == screen_color3_id)
    result = NODE_MIX_SCREEN;
  else if (nodedef == overlay_color3_id)
    result = NODE_MIX_OVERLAY;
  else
    return false;
  if (mix_type)
    *mix_type = result;
  return true;
}

bool color4_blend_type(const string &nodedef, NodeMix *mix_type)
{
  NodeMix result;
  if (nodedef == plus_color4_id)
    result = NODE_MIX_ADD;
  else if (nodedef == minus_color4_id)
    result = NODE_MIX_SUB;
  else if (nodedef == difference_color4_id)
    result = NODE_MIX_DIFF;
  else if (nodedef == screen_color4_id)
    result = NODE_MIX_SCREEN;
  else if (nodedef == overlay_color4_id)
    result = NODE_MIX_OVERLAY;
  else
    return false;
  if (mix_type)
    *mix_type = result;
  return true;
}

bool is_color4_alpha_composite(const string &nodedef)
{
  return nodedef == disjointover_color4_id || nodedef == in_color4_id ||
         nodedef == mask_color4_id || nodedef == matte_color4_id || nodedef == out_color4_id ||
         nodedef == over_color4_id;
}

bool is_exact_color_burn_dodge(const string &nodedef)
{
  return nodedef == burn_color3_id || nodedef == dodge_color3_id || nodedef == burn_color4_id ||
         nodedef == dodge_color4_id;
}

bool is_exact_scalar_burn_dodge(const string &nodedef)
{
  return nodedef == burn_float_id || nodedef == dodge_float_id;
}

Type exact_color_burn_dodge_type(const string &nodedef)
{
  return nodedef == burn_color4_id || nodedef == dodge_color4_id ? Type::Color4 : Type::Color3;
}

/* The conditionals/switch family lowers in lower_conditionals.cpp,
 * lower_conditionals_predicate.cpp and lower_switch.cpp (which carry their
 * own copies of these predicates, the output-type maps, the condition-value
 * folds, the switch selector helpers and the matrix encoders). The originals
 * below STAY because shared code inspects nodes of any nodedef through them:
 * matrix44_node_value() folds family producers while evaluating matrix
 * consumers, the float4/vector4 literal-payload admission allow-lists run
 * before the validate hook for every node, and the extract/convert_color4
 * and normalmap neighbor allow-lists check producers. The family id
 * constants stay with them. */
bool is_float_conditional(const string &nodedef)
{
  return nodedef == ifgreater_float_id || nodedef == ifgreatereq_float_id ||
         nodedef == ifequal_float_id;
}

bool is_integer_result_conditional(const string &nodedef)
{
  return nodedef == ifgreater_integer_id || nodedef == ifgreatereq_integer_id ||
         nodedef == ifequal_integer_id;
}

bool is_boolean_result_conditional(const string &nodedef)
{
  return nodedef == ifgreater_boolean_id || nodedef == ifgreatereq_boolean_id ||
         nodedef == ifequal_boolean_id;
}

bool is_color_conditional(const string &nodedef)
{
  return nodedef == ifgreater_color3_id || nodedef == ifgreatereq_color3_id ||
         nodedef == ifequal_color3_id;
}

bool is_vector2_conditional(const string &nodedef)
{
  return nodedef == ifgreater_vector2_id || nodedef == ifgreatereq_vector2_id ||
         nodedef == ifequal_vector2_id;
}

bool is_vector_conditional(const string &nodedef)
{
  return nodedef == ifgreater_vector3_id || nodedef == ifgreatereq_vector3_id ||
         nodedef == ifequal_vector3_id;
}

bool is_color4_conditional(const string &nodedef)
{
  return nodedef == ifgreater_color4_id || nodedef == ifgreatereq_color4_id ||
         nodedef == ifequal_color4_id;
}

bool is_vector4_conditional(const string &nodedef)
{
  return nodedef == ifgreater_vector4_id || nodedef == ifgreatereq_vector4_id ||
         nodedef == ifequal_vector4_id;
}

/* ND_sheen_bsdf `mode` -> Cycles SheenBsdfNode distribution.
 *
 * "zeltner" (Zeltner/Burley/Chiang 2022 LTC volumetric sheen) IS Cycles'
 * "microfiber" CLOSURE_BSDF_SHEEN_ID -- exact.
 *
 * "conty_kulla" (MaterialX's DEFAULT; Conty & Kulla 2017, "Production
 * Friendly Microfacet Sheen BRDF": a sin^(1/r) "Charlie" microfacet
 * distribution with a fitted shadowing term) has no Cycles closure. It is
 * lowered to "microfiber" with a REMAPPED roughness, see
 * sheen_conty_kulla_microfiber_roughness(). The two models do not share a
 * roughness scale: at the same r, microfiber's directional albedo is far below
 * Conty-Kulla's (r = 0.1369, NdotV 1/0.7/0.5/0.3/0.1: Conty-Kulla
 * 0.017/0.081/0.174/0.357/0.772 (MaterialX fit), Cycles microfiber table
 * 0.000/0.000/0.000/0.002/0.145), so passing r through rendered ND_lama_sheen
 * ~41x too dark (b21x-20261116 q8s). Any other mode string fails closed. */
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

/* Cycles microfiber roughness for an ND_sheen_bsdf / ND_lama_sheen whose
 * roughness is not linked: the NodeDef default when unauthored (0.3 / 0.1),
 * LAMA's reference remap pow(0.9 * r + 0.1, 2), then the Conty-Kulla remap
 * unless mode is "zeltner". */
float sheen_microfiber_literal_roughness(const Node &node)
{
  const bool lama = node.nodedef == lama_sheen_id;
  float roughness = node.inputs.contains("roughness") ? node.inputs.at("roughness") :
                                                        (lama ? 0.1f : 0.3f);
  if (lama) {
    roughness = sqr(0.9f * roughness + 0.1f);
  }
  return sheen_uses_conty_kulla(node) ? sheen_conty_kulla_microfiber_roughness(roughness) :
                                        roughness;
}

/* MaterialX-reference sheen LAYERING for the standard_surface sheen lobe
 * (fix-sheen-layering-20261125, ruling Q26).
 *
 * libraries/bxdf/standard_surface.mtlx composes sheen as
 *   sheen_layer = <layer top: sheen_bsdf(weight sheen, color sheen_color,
 *                  roughness sheen_roughness), base: the lobes below>
 * and a sheen_bsdf top layer ATTENUATES its base. The genglsl reference
 * (libraries/pbrlib/genglsl/mx_sheen_bsdf.glsl) multiplies the base by
 *   throughput = 1 - weight * dirAlbedo(NdotV, roughness)
 * with dirAlbedo = clamp(mx_imageworks_sheen_dir_albedo_analytic(NdotV, roughness), 0, 1),
 * the Conty-Kulla directional-albedo rational fit of
 * libraries/pbrlib/genglsl/lib/mx_microfacet_sheen.glsl:
 *   dirAlbedo = rx / ry,
 *   (rx, ry) = (13.67300, 1.0) + (-68.78018, 61.57746) x + (799.08825, 442.78211) r
 *            + (-905.00061, 2597.49308) x r + (60.28956, 121.81241) x^2
 *            + (1086.96473, 3045.55075) r^2,  x = NdotV.
 * genmdl (libraries/mdl/materialx/pbrlib_1_10.mdl mx_sheen_bsdf) layers the same way
 * through df::weighted_layer over the base. The previous lowering ADDED the lobe beside
 * the unattenuated base, which created energy (white-furnace violation at sheen 1).
 *
 * This builds fac = weight * dirAlbedo from stock nodes into `fac_target`, the Fac of a
 * MixClosure whose second closure is unconnected: the kernel then weights the base by
 * 1 - saturate(fac) (svm/closure.h svm_node_mix_closure), the reference throughput.
 *  - x = clamp(|dot(N, Incoming)|, 0, 1). GeometryNode "Incoming" is sd->wi, the genglsl
 *    V; |.| is the reference's forward-facing normal, and the clamp matches the
 *    reference's clamp(NdotV, eps, 1) except for the negligible eps floor (the fit is
 *    finite and smooth at x = 0). N is what the LOBES actually shade with: the linked
 *    standard_surface `normal`, else the shading normal (GeometryNode "Normal"). A
 *    LITERAL authored `normal` is a pre-existing dead store on the lobes -- their Normal
 *    sockets are LINK_NORMAL, which ShaderGraph::default_inputs force-links to the
 *    shading normal when unlinked -- so the chain deliberately uses the shading normal
 *    too, keeping the attenuation consistent with the lobe it attenuates
 *    (sheenlayer-code-review-20261125-a3f7c21e F1).
 *  - The RAW sheen_roughness feeds the fit (the reference evaluates its own roughness);
 *    the Conty-Kulla -> microfiber energy remap applies to the Cycles lobe only.
 *  - A literal roughness folds the r terms into the two quadratics' coefficients here; a
 *    linked one builds them from MULTIPLY_ADD nodes (constant sources constant-fold).
 *  - dirAlbedo is clamped to [0, 1] (DIVIDE, use_clamp) as the reference clamps it, and
 *    fac to [0, 1] (MULTIPLY, use_clamp), matching the kernel's saturate.
 * The lobe Cycles actually adds is NOT the Conty-Kulla lobe: it is Cycles microfiber
 * (the Zeltner model) at the energy-matched roughness r' of
 * sheen_conty_kulla_microfiber_roughness(). The remap equates cosine-weighted AVERAGE
 * albedo only, so at mid angles the microfiber lobe reflects more than the Conty-Kulla
 * albedo the reference subtracts, and the pure reference throughput would create energy
 * again (measured up to +0.063 at sheen 1, NdotV 0.4, r 0.6 on the production LUT).
 * dirAlbedo is therefore guarded with the SAME reference file's directional albedo of
 * the lobe model actually added: mx_zeltner_sheen_dir_albedo(x, r'), the Gaussian fit
 * ("Practical Multiple-Scattering Sheen Using Linearly Transformed Cosines", Zeltner et
 * al.; libraries/pbrlib/genglsl/lib/mx_microfacet_sheen.glsl):
 *   E_Z = exp(-0.5 ((x - m)/s)^2) / (s sqrt(2 pi)) + o,  with s(y), m(y), o(y) the
 *   fitted rationals in y = r'. (No 0.01 roughness clamp is needed: r' >= 0.247, the
 *   remap of the 0.005 Conty-Kulla roughness floor.)
 *   fac = weight * max(dirAlbedo_conty_kulla(x, r), E_Z(x, r')).
 * Where the Conty-Kulla term dominates (notably grazing angles) the base attenuation is
 * EXACTLY the reference term; where the remapped lobe carries more energy, the base is
 * attenuated by that lobe's own reference albedo instead, which keeps the white-furnace
 * bound to within the zeltner-fit-vs-LTC-table residual (measured <= +0.0023).
 *
 * Documented APPROXIMATIONS: the max() energy guard above (a deviation from the pure
 * reference throughput only where the pre-existing lobe approximation would otherwise
 * create energy); the scalar throughput attenuates the whole Principled base INCLUDING
 * its emission (the reference layers BSDFs only; Cycles' own native Principled sheen
 * attenuates emission the same way, svm/closure.h principled_bsdf_emission) and
 * including the specular/metal lobes, which standard_surface.mtlx composes ABOVE the
 * sheen layer (also matching Cycles' native Principled sheen layering); the sheen layer
 * stays composed outside Principled, so it is not under the coat (the reference nests
 * sheen under the coat; same pre-existing composition-order approximation documented at
 * the coat lowering); and fac is saturated (MixClosure semantics), where the reference
 * throughput 1 - weight * dirAlbedo can go negative for out-of-spec weights > 1. */
constexpr float sheen_dir_albedo_c0[2] = {13.67300f, 1.0f};
constexpr float sheen_dir_albedo_cx[2] = {-68.78018f, 61.57746f};
constexpr float sheen_dir_albedo_cx2[2] = {60.28956f, 121.81241f};
constexpr float sheen_dir_albedo_cr[2] = {799.08825f, 442.78211f};
constexpr float sheen_dir_albedo_cxr[2] = {-905.00061f, 2597.49308f};
constexpr float sheen_dir_albedo_cr2[2] = {1086.96473f, 3045.55075f};

void connect_standard_surface_sheen_layer_attenuation(ShaderGraph *graph,
                                                      const string &name,
                                                      ShaderOutput *normal,
                                                      ShaderOutput *roughness,
                                                      const float literal_roughness,
                                                      ShaderOutput *lobe_roughness,
                                                      const float literal_lobe_roughness,
                                                      ShaderOutput *weight,
                                                      const float literal_weight,
                                                      ShaderInput *fac_target)
{
  GeometryNode *geometry = graph->create_node<GeometryNode>();
  geometry->name = name + ".geometry";
  VectorMathNode *ndotv = graph->create_node<VectorMathNode>();
  ndotv->name = name + ".ndotv";
  ndotv->set_math_type(NODE_VECTOR_MATH_DOT_PRODUCT);
  if (normal != nullptr) {
    graph->connect(normal, ndotv->input("Vector1"));
  }
  else {
    /* Unlinked (unauthored OR literal) `normal`: the lobes' LINK_NORMAL sockets shade
     * with the shading normal (default_inputs), so the chain must too. */
    graph->connect(geometry->output("Normal"), ndotv->input("Vector1"));
  }
  graph->connect(geometry->output("Incoming"), ndotv->input("Vector2"));
  MathNode *x = graph->create_node<MathNode>();
  x->name = name + ".ndotv_clamp";
  x->set_math_type(NODE_MATH_ABSOLUTE);
  x->set_use_clamp(true);
  graph->connect(ndotv->output("Value"), x->input("Value1"));

  /* One half of the rational fit, as Horner MULTIPLY_ADDs in x: (cx2 x + a1) x + a0,
   * a1 = cx + cxr r and a0 = c0 + (cr + cr2 r) r. */
  const auto quadratic = [&](const int half, const string &suffix) {
    ShaderOutput *linear_coefficient = nullptr;
    ShaderOutput *constant_coefficient = nullptr;
    float linear_value = sheen_dir_albedo_cx[half];
    float constant_value = sheen_dir_albedo_c0[half];
    if (roughness != nullptr) {
      MathNode *linear = graph->create_node<MathNode>();
      linear->name = name + suffix + "_r1";
      linear->set_math_type(NODE_MATH_MULTIPLY_ADD);
      linear->set_value2(sheen_dir_albedo_cxr[half]);
      linear->set_value3(sheen_dir_albedo_cx[half]);
      graph->connect(roughness, linear->input("Value1"));
      linear_coefficient = linear->output("Value");
      MathNode *constant_r = graph->create_node<MathNode>();
      constant_r->name = name + suffix + "_r2";
      constant_r->set_math_type(NODE_MATH_MULTIPLY_ADD);
      constant_r->set_value2(sheen_dir_albedo_cr2[half]);
      constant_r->set_value3(sheen_dir_albedo_cr[half]);
      graph->connect(roughness, constant_r->input("Value1"));
      MathNode *constant = graph->create_node<MathNode>();
      constant->name = name + suffix + "_r0";
      constant->set_math_type(NODE_MATH_MULTIPLY_ADD);
      constant->set_value3(sheen_dir_albedo_c0[half]);
      graph->connect(constant_r->output("Value"), constant->input("Value1"));
      graph->connect(roughness, constant->input("Value2"));
      constant_coefficient = constant->output("Value");
    }
    else {
      linear_value = sheen_dir_albedo_cx[half] + sheen_dir_albedo_cxr[half] * literal_roughness;
      constant_value = sheen_dir_albedo_c0[half] +
                       (sheen_dir_albedo_cr[half] +
                        sheen_dir_albedo_cr2[half] * literal_roughness) *
                           literal_roughness;
    }
    MathNode *inner = graph->create_node<MathNode>();
    inner->name = name + suffix + "_x1";
    inner->set_math_type(NODE_MATH_MULTIPLY_ADD);
    inner->set_value2(sheen_dir_albedo_cx2[half]);
    graph->connect(x->output("Value"), inner->input("Value1"));
    if (linear_coefficient != nullptr) {
      graph->connect(linear_coefficient, inner->input("Value3"));
    }
    else {
      inner->set_value3(linear_value);
    }
    MathNode *outer = graph->create_node<MathNode>();
    outer->name = name + suffix;
    outer->set_math_type(NODE_MATH_MULTIPLY_ADD);
    graph->connect(inner->output("Value"), outer->input("Value1"));
    graph->connect(x->output("Value"), outer->input("Value2"));
    if (constant_coefficient != nullptr) {
      graph->connect(constant_coefficient, outer->input("Value3"));
    }
    else {
      outer->set_value3(constant_value);
    }
    return outer->output("Value");
  };

  MathNode *albedo = graph->create_node<MathNode>();
  albedo->name = name + ".albedo";
  albedo->set_math_type(NODE_MATH_DIVIDE);
  albedo->set_use_clamp(true);
  graph->connect(quadratic(0, ".albedo_num"), albedo->input("Value1"));
  graph->connect(quadratic(1, ".albedo_den"), albedo->input("Value2"));

  /* The energy guard: E_Z = mx_zeltner_sheen_dir_albedo(x, y), y the microfiber lobe
   * roughness r'. Gaussian in x with the fitted rationals s(y), m(y), o(y); a literal
   * roughness folds them here, a linked one builds them from Math nodes. */
  ShaderOutput *zeltner = nullptr;
  constexpr float inv_sqrt_two_pi = 0.398942280f;
  if (lobe_roughness == nullptr) {
    const float y = literal_lobe_roughness;
    const float s = y * (0.0206607f + 1.58491f * y) / (0.0379424f + y * (1.32227f + y));
    const float m = y * (-0.193854f + y * (-1.14885f + y * (1.7932f - 0.95943f * y * y))) /
                    (0.046391f + y);
    const float o = y * (0.000654023f + (-0.0207818f + 0.119681f * y) * y) /
                    (1.26264f + y * (-1.92021f + y));
    MathNode *t = graph->create_node<MathNode>();
    t->name = name + ".zeltner_t";
    t->set_math_type(NODE_MATH_MULTIPLY_ADD);
    t->set_value2(1.0f / s);
    t->set_value3(-m / s);
    graph->connect(x->output("Value"), t->input("Value1"));
    MathNode *t2 = graph->create_node<MathNode>();
    t2->name = name + ".zeltner_t2";
    t2->set_math_type(NODE_MATH_MULTIPLY);
    graph->connect(t->output("Value"), t2->input("Value1"));
    graph->connect(t->output("Value"), t2->input("Value2"));
    MathNode *e = graph->create_node<MathNode>();
    e->name = name + ".zeltner_e";
    e->set_math_type(NODE_MATH_MULTIPLY);
    e->set_value2(-0.5f);
    graph->connect(t2->output("Value"), e->input("Value1"));
    MathNode *g = graph->create_node<MathNode>();
    g->name = name + ".zeltner_g";
    g->set_math_type(NODE_MATH_EXPONENT);
    graph->connect(e->output("Value"), g->input("Value1"));
    MathNode *ez = graph->create_node<MathNode>();
    ez->name = name + ".zeltner";
    ez->set_math_type(NODE_MATH_MULTIPLY_ADD);
    ez->set_value2(inv_sqrt_two_pi / s);
    ez->set_value3(o);
    graph->connect(g->output("Value"), ez->input("Value1"));
    zeltner = ez->output("Value");
  }
  else {
    const auto scalar = [&](const char *suffix,
                            const NodeMathType type,
                            ShaderOutput *value1,
                            ShaderOutput *value2_link,
                            const float value2,
                            ShaderOutput *value3_link,
                            const float value3) {
      MathNode *node = graph->create_node<MathNode>();
      node->name = name + suffix;
      node->set_math_type(type);
      graph->connect(value1, node->input("Value1"));
      if (value2_link != nullptr) {
        graph->connect(value2_link, node->input("Value2"));
      }
      else {
        node->set_value2(value2);
      }
      if (value3_link != nullptr) {
        graph->connect(value3_link, node->input("Value3"));
      }
      else {
        node->set_value3(value3);
      }
      return node->output("Value");
    };
    ShaderOutput *y = lobe_roughness;
    ShaderOutput *y2 = scalar(".zeltner_y2", NODE_MATH_MULTIPLY, y, y, 0.0f, nullptr, 0.0f);
    /* s(y) = y (0.0206607 + 1.58491 y) / (0.0379424 + y (1.32227 + y)) */
    ShaderOutput *s_n1 = scalar(
        ".zeltner_s_n1", NODE_MATH_MULTIPLY_ADD, y, nullptr, 1.58491f, nullptr, 0.0206607f);
    ShaderOutput *s_n = scalar(".zeltner_s_n", NODE_MATH_MULTIPLY, s_n1, y, 0.0f, nullptr, 0.0f);
    ShaderOutput *s_d1 = scalar(
        ".zeltner_s_d1", NODE_MATH_ADD, y, nullptr, 1.32227f, nullptr, 0.0f);
    ShaderOutput *s_d = scalar(
        ".zeltner_s_d", NODE_MATH_MULTIPLY_ADD, s_d1, y, 0.0f, nullptr, 0.0379424f);
    ShaderOutput *s = scalar(".zeltner_s", NODE_MATH_DIVIDE, s_n, s_d, 0.0f, nullptr, 0.0f);
    /* m(y) = y (-0.193854 + y (-1.14885 + y (1.7932 - 0.95943 y^2))) / (0.046391 + y) */
    ShaderOutput *m_n1 = scalar(
        ".zeltner_m_n1", NODE_MATH_MULTIPLY_ADD, y2, nullptr, -0.95943f, nullptr, 1.7932f);
    ShaderOutput *m_n2 = scalar(
        ".zeltner_m_n2", NODE_MATH_MULTIPLY_ADD, m_n1, y, 0.0f, nullptr, -1.14885f);
    ShaderOutput *m_n3 = scalar(
        ".zeltner_m_n3", NODE_MATH_MULTIPLY_ADD, m_n2, y, 0.0f, nullptr, -0.193854f);
    ShaderOutput *m_n = scalar(".zeltner_m_n", NODE_MATH_MULTIPLY, m_n3, y, 0.0f, nullptr, 0.0f);
    ShaderOutput *m_d = scalar(
        ".zeltner_m_d", NODE_MATH_ADD, y, nullptr, 0.046391f, nullptr, 0.0f);
    ShaderOutput *m = scalar(".zeltner_m", NODE_MATH_DIVIDE, m_n, m_d, 0.0f, nullptr, 0.0f);
    /* o(y) = y (0.000654023 + (-0.0207818 + 0.119681 y) y) / (1.26264 + y (-1.92021 + y)) */
    ShaderOutput *o_n1 = scalar(
        ".zeltner_o_n1", NODE_MATH_MULTIPLY_ADD, y, nullptr, 0.119681f, nullptr, -0.0207818f);
    ShaderOutput *o_n2 = scalar(
        ".zeltner_o_n2", NODE_MATH_MULTIPLY_ADD, o_n1, y, 0.0f, nullptr, 0.000654023f);
    ShaderOutput *o_n = scalar(".zeltner_o_n", NODE_MATH_MULTIPLY, o_n2, y, 0.0f, nullptr, 0.0f);
    ShaderOutput *o_d1 = scalar(
        ".zeltner_o_d1", NODE_MATH_ADD, y, nullptr, -1.92021f, nullptr, 0.0f);
    ShaderOutput *o_d = scalar(
        ".zeltner_o_d", NODE_MATH_MULTIPLY_ADD, o_d1, y, 0.0f, nullptr, 1.26264f);
    ShaderOutput *o = scalar(".zeltner_o", NODE_MATH_DIVIDE, o_n, o_d, 0.0f, nullptr, 0.0f);
    /* E_Z = exp(-0.5 ((x - m)/s)^2) / (s sqrt(2 pi)) + o */
    ShaderOutput *xm = scalar(
        ".zeltner_xm", NODE_MATH_SUBTRACT, x->output("Value"), m, 0.0f, nullptr, 0.0f);
    ShaderOutput *t = scalar(".zeltner_t", NODE_MATH_DIVIDE, xm, s, 0.0f, nullptr, 0.0f);
    ShaderOutput *t2 = scalar(".zeltner_t2", NODE_MATH_MULTIPLY, t, t, 0.0f, nullptr, 0.0f);
    ShaderOutput *e = scalar(".zeltner_e", NODE_MATH_MULTIPLY, t2, nullptr, -0.5f, nullptr, 0.0f);
    MathNode *g_node = graph->create_node<MathNode>();
    g_node->name = name + ".zeltner_g";
    g_node->set_math_type(NODE_MATH_EXPONENT);
    graph->connect(e, g_node->input("Value1"));
    ShaderOutput *gs = scalar(
        ".zeltner_gs", NODE_MATH_DIVIDE, g_node->output("Value"), s, 0.0f, nullptr, 0.0f);
    zeltner = scalar(".zeltner", NODE_MATH_MULTIPLY_ADD, gs, nullptr, inv_sqrt_two_pi, o, 0.0f);
  }

  MathNode *albedo_max = graph->create_node<MathNode>();
  albedo_max->name = name + ".albedo_max";
  albedo_max->set_math_type(NODE_MATH_MAXIMUM);
  albedo_max->set_use_clamp(true);
  graph->connect(albedo->output("Value"), albedo_max->input("Value1"));
  graph->connect(zeltner, albedo_max->input("Value2"));

  MathNode *fac = graph->create_node<MathNode>();
  fac->name = name + ".fac";
  fac->set_math_type(NODE_MATH_MULTIPLY);
  fac->set_use_clamp(true);
  graph->connect(albedo_max->output("Value"), fac->input("Value1"));
  if (weight != nullptr) {
    graph->connect(weight, fac->input("Value2"));
  }
  else {
    fac->set_value2(literal_weight);
  }
  graph->connect(fac->output("Value"), fac_target);
}

/* ND_gltf_pbr_surfaceshader sheen (gltf_pbr.mtlx, MaterialX 1.39.4): a
 * Conty-Kulla sheen_bsdf with weight = max(sheen_color), color =
 * sheen_color / max(sheen_color) and roughness = sheen_roughness^2, layered
 * over the base. Lowered onto Principled sheen as Sheen Weight 1, Sheen
 * Tint = sheen_color (closure weight = weight * color = sheen_color, with no
 * divide) and Sheen Roughness = the Conty-Kulla -> microfiber energy remap of
 * sheen_roughness^2. Colour, weight and the layering form
 * (1 - max(sheen_color) * albedo) match the reference; the lobe shape does
 * not (the approximation ND_sheen_bsdf already uses, see
 * sheen_conty_kulla_microfiber_roughness()). Cycles clamps a negative tint
 * channel to 0 and saturates the layer throughput; the reference does
 * neither.
 *
 * Emission under sheen or clearcoat is a documented APPROXIMATION, accepted
 * because the measured emission energy ratio stays inside the 0.5-2x
 * band. Principled attenuates its emission by the
 * sheen and coat layers (closure.h "Emission (attenuated by sheen and coat)");
 * the reference adds the edf beside the BSDF layer stack (unattenuated per the
 * MaterialX source; the reference side was not rendered). Measured in Cycles
 * renders, emission under the layer / emission alone, at view angles 0 and
 * 60 degrees:
 * clearcoat 0.910-0.986 on the lowered gltf_pbr graph; sheen 0.846-0.981 on a
 * native Principled diagnostic (white Sheen Tint), not on a lowered gltf_pbr
 * sheen graph. Both are inside 0.5-2x, so the batch-50 sheen+emission refusal
 * is removed (batch 55). Caveat: the dimming grows towards grazing view. An
 * unsourced Schlick estimate (F0 0.04, one coat pass) puts the clearcoat
 * dimming below 0.5 only near 83 degrees; sheen attenuation is not
 * Fresnel-shaped. Neither was rendered at grazing angles.
 *
 * Sheen is active when sheen_color is linked or is a literal with a positive
 * channel: genglsl mx_sheen_bsdf returns no sheen for weight < eps, so the
 * zero default means no sheen and leaves Principled sheen off.
 *
 * The reference layers clearcoat over sheen over base; Principled layers
 * sheen above the coat. Active sheen with a non-zero or linked clearcoat is
 * therefore refused (fail-closed), not approximated. */
bool gltf_pbr_sheen_active(const Node &node)
{
  if (node.links.contains("sheen_color")) {
    return true;
  }
  const auto color = node.color3_inputs.find("sheen_color");
  return color != node.color3_inputs.end() &&
         std::max({color->second.x, color->second.y, color->second.z}) > 0.0f;
}

bool gltf_pbr_clearcoat_active(const Node &node)
{
  if (node.links.contains("clearcoat")) {
    return true;
  }
  const auto clearcoat = node.inputs.find("clearcoat");
  return clearcoat != node.inputs.end() && clearcoat->second != 0.0f;
}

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

bool is_float_predicate_conditional(const string &nodedef)
{
  return is_float_conditional(nodedef) || is_color_conditional(nodedef) ||
         is_integer_result_conditional(nodedef) || is_vector2_conditional(nodedef) ||
         is_vector_conditional(nodedef) || is_color4_conditional(nodedef) ||
         is_vector4_conditional(nodedef) || is_matrix33_conditional(nodedef) ||
         is_matrix44_conditional(nodedef);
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

bool is_conditional_with_integer_predicate(const string &nodedef)
{
  return nodedef == ifgreater_float_i_id || nodedef == ifgreater_integer_i_id ||
         nodedef == ifgreater_color3_i_id || nodedef == ifgreater_color4_i_id ||
         nodedef == ifgreater_vector2_i_id || nodedef == ifgreater_vector3_i_id ||
         nodedef == ifgreater_vector4_i_id || nodedef == ifgreater_matrix33_i_id ||
         nodedef == ifgreater_matrix44_i_id || nodedef == ifgreater_boolean_i_id;
}

bool is_conditional_with_integer_predicate_eq(const string &nodedef)
{
  return nodedef == ifgreatereq_float_i_id || nodedef == ifgreatereq_integer_i_id ||
         nodedef == ifgreatereq_color3_i_id || nodedef == ifgreatereq_color4_i_id ||
         nodedef == ifgreatereq_vector2_i_id || nodedef == ifgreatereq_vector3_i_id ||
         nodedef == ifgreatereq_vector4_i_id || nodedef == ifgreatereq_matrix33_i_id ||
         nodedef == ifgreatereq_matrix44_i_id || nodedef == ifgreatereq_boolean_i_id;
}


float integer_predicate_condition_value(const string &nodedef, const int value1, const int value2)
{
  if (is_conditional_with_integer_predicate(nodedef)) {
    return value1 > value2 ? 1.0f : 0.0f;
  }
  if (is_conditional_with_integer_predicate_eq(nodedef)) {
    return value1 >= value2 ? 1.0f : 0.0f;
  }
  return value1 == value2 ? 1.0f : 0.0f;
}

float float_predicate_condition_value(const string &nodedef,
                                      const float value1,
                                      const float value2)
{
  if (nodedef == ifgreater_float_id || nodedef == ifgreater_integer_id ||
      nodedef == ifgreater_boolean_id || nodedef == ifgreater_color3_id ||
      nodedef == ifgreater_color4_id || nodedef == ifgreater_vector2_id ||
      nodedef == ifgreater_vector3_id || nodedef == ifgreater_vector4_id ||
      nodedef == ifgreater_matrix33_id || nodedef == ifgreater_matrix44_id)
  {
    return value1 > value2 ? 1.0f : 0.0f;
  }
  if (nodedef == ifgreatereq_float_id || nodedef == ifgreatereq_integer_id ||
      nodedef == ifgreatereq_boolean_id || nodedef == ifgreatereq_color3_id ||
      nodedef == ifgreatereq_color4_id || nodedef == ifgreatereq_vector2_id ||
      nodedef == ifgreatereq_vector3_id || nodedef == ifgreatereq_vector4_id ||
      nodedef == ifgreatereq_matrix33_id || nodedef == ifgreatereq_matrix44_id)
  {
    return value1 >= value2 ? 1.0f : 0.0f;
  }
  return value1 == value2 ? 1.0f : 0.0f;
}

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
/* STAYS with the matrix fold/runtime surface; lower_logic.cpp carries its
 * own copy for the constant/dot matrix lowerings. */
Transform transform_from_matrix44(const std::array<float, 16> &value)
{
  Transform transform;
  transform.x = make_float4(value[0], value[4], value[8], value[12]);
  transform.y = make_float4(value[1], value[5], value[9], value[13]);
  transform.z = make_float4(value[2], value[6], value[10], value[14]);
  return transform;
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

Type float_predicate_conditional_output_type(const string &nodedef)
{
  if (is_integer_result_conditional(nodedef)) {
    return Type::Integer;
  }
  if (is_boolean_result_conditional(nodedef)) {
    return Type::Boolean;
  }
  if (is_color_conditional(nodedef)) {
    return Type::Color3;
  }
  if (is_vector2_conditional(nodedef)) {
    return Type::Vector2;
  }
  if (is_vector_conditional(nodedef)) {
    return Type::Vector3;
  }
  if (is_color4_conditional(nodedef)) {
    return Type::Color4;
  }
  if (is_vector4_conditional(nodedef)) {
    return Type::Vector4;
  }
  if (is_matrix33_conditional(nodedef)) {
    return Type::Matrix33;
  }
  if (is_matrix44_conditional(nodedef)) {
    return Type::Matrix44;
  }
  return Type::Float;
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
 * helpers (12ad465a2b22). */
/* STAYS with the matrix fold/runtime surface; lower_logic.cpp carries its
 * own copy for the constant/dot matrix validations. */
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
  const std::array<float, 9> in1 = node.matrix33_inputs.at("in1");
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
    const std::array<float, 9> divisor = node.nodedef == invertmatrix_matrix33_id ?
                                             in1 :
                                             node.matrix33_inputs.at("in2");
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
    const std::array<float, 9> in2 = node.matrix33_inputs.at("in2");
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
  const float scalar = scalar_second ? node.inputs.at("in2") : 0.0f;
  const std::array<float, 9> in2 =
      scalar_second ?
          std::array<float, 9>{
              scalar, scalar, scalar, scalar, scalar, scalar, scalar, scalar, scalar} :
          node.matrix33_inputs.at("in2");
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
  const std::array<float, 16> in1 = node.matrix44_inputs.at("in1");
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
    const std::array<float, 16> divisor = node.nodedef == invertmatrix_matrix44_id ?
                                              in1 :
                                              node.matrix44_inputs.at("in2");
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
    const std::array<float, 16> in2 = node.matrix44_inputs.at("in2");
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
  const float scalar = scalar_second ? node.inputs.at("in2") : 0.0f;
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
                                                    node.matrix44_inputs.at("in2");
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
  const float3 in1 = node.vector3_inputs.at("in1");
  const float3 in2 = node.vector3_inputs.at("in2");
  const float3 in3 = node.vector3_inputs.at("in3");
  return {in1.x, in1.y, in1.z, in2.x, in2.y, in2.z, in3.x, in3.y, in3.z};
}

std::array<float, 16> creatematrix_matrix44_value(const Node &node)
{
  if (node.nodedef == creatematrix_vector3_matrix44_id) {
    const float3 in1 = node.vector3_inputs.at("in1");
    const float3 in2 = node.vector3_inputs.at("in2");
    const float3 in3 = node.vector3_inputs.at("in3");
    const float3 in4 = node.vector3_inputs.at("in4");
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
  const float4 in1 = node.vector4_inputs.at("in1");
  const float4 in2 = node.vector4_inputs.at("in2");
  const float4 in3 = node.vector4_inputs.at("in3");
  const float4 in4 = node.vector4_inputs.at("in4");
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
  if (is_switch(node.nodedef) && switch_output_type(node.nodedef) == Type::Matrix33) {
    const int selected = switch_uses_integer_selector(node.nodedef) ?
                             selected_switch_input_index_from_integer(
                                 node.int_inputs.at("which")) :
                             selected_switch_input_index_from_float(node.inputs.at("which"));
    if (selected == 0) {
      *value = {};
      return true;
    }
    return linked_matrix33_value(node, nodes_by_name, switch_input_name(selected).c_str(), value);
  }
  if (is_float_predicate_conditional(node.nodedef) &&
      float_predicate_conditional_output_type(node.nodedef) == Type::Matrix33)
  {
    const char *selected = float_predicate_condition_value(node.nodedef,
                                                           node.inputs.at("value1"),
                                                           node.inputs.at("value2")) != 0.0f ?
                               "in1" :
                               "in2";
    return linked_matrix33_value(node, nodes_by_name, selected, value);
  }
  if (is_integer_predicate_conditional(node.nodedef) &&
      integer_predicate_conditional_output_type(node.nodedef) == Type::Matrix33 &&
      node.int_inputs.contains("value1") && node.int_inputs.contains("value2"))
  {
    const char *selected = integer_predicate_condition_value(node.nodedef,
                                                             node.int_inputs.at("value1"),
                                                             node.int_inputs.at("value2")) !=
                                   0.0f ?
                               "in1" :
                               "in2";
    return linked_matrix33_value(node, nodes_by_name, selected, value);
  }
  if (is_boolean_predicate_conditional(node.nodedef) &&
      boolean_predicate_conditional_output_type(node.nodedef) == Type::Matrix33)
  {
    const char *selected = node.int_inputs.at("value1") == node.int_inputs.at("value2") ? "in1" :
                                                                                          "in2";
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
  if (is_switch(node.nodedef) && switch_output_type(node.nodedef) == Type::Matrix44) {
    const int selected = switch_uses_integer_selector(node.nodedef) ?
                             selected_switch_input_index_from_integer(
                                 node.int_inputs.at("which")) :
                             selected_switch_input_index_from_float(node.inputs.at("which"));
    if (selected == 0) {
      *value = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1};
      return true;
    }
    return linked_matrix44_value(node, nodes_by_name, switch_input_name(selected).c_str(), value);
  }
  if (is_float_predicate_conditional(node.nodedef) &&
      float_predicate_conditional_output_type(node.nodedef) == Type::Matrix44)
  {
    const char *selected = float_predicate_condition_value(node.nodedef,
                                                           node.inputs.at("value1"),
                                                           node.inputs.at("value2")) != 0.0f ?
                               "in1" :
                               "in2";
    return linked_matrix44_value(node, nodes_by_name, selected, value);
  }
  if (is_integer_predicate_conditional(node.nodedef) &&
      integer_predicate_conditional_output_type(node.nodedef) == Type::Matrix44 &&
      node.int_inputs.contains("value1") && node.int_inputs.contains("value2"))
  {
    const char *selected = integer_predicate_condition_value(node.nodedef,
                                                             node.int_inputs.at("value1"),
                                                             node.int_inputs.at("value2")) !=
                                   0.0f ?
                               "in1" :
                               "in2";
    return linked_matrix44_value(node, nodes_by_name, selected, value);
  }
  if (is_boolean_predicate_conditional(node.nodedef) &&
      boolean_predicate_conditional_output_type(node.nodedef) == Type::Matrix44)
  {
    const char *selected = node.int_inputs.at("value1") == node.int_inputs.at("value2") ? "in1" :
                                                                                          "in2";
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
  const float2 value = node.vector2_inputs.at("in");
  std::array<float, 9> matrix{};
  matrix33_input_value(node, "mat", nodes_by_name, &matrix);
  return make_float2(matrix[0] * value.x + matrix[3] * value.y + matrix[6],
                     matrix[1] * value.x + matrix[4] * value.y + matrix[7]);
}

float3 transformmatrix_vector3_value(const Node &node,
                                     const unordered_map<string, const Node *> &nodes_by_name)
{
  const float3 value = node.vector3_inputs.at("in");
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
  const float4 value = node.vector4_inputs.at("in");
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
 * ND_determinant_matrix44 (batch 40) and ND_transformmatrix_vector3M4 (batch
 * 42) consume it through the same pass. Every other Matrix44 consumer (for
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

/* ND_transformmatrix_vector3M4 with a connected 'in' (batch 41, b51x tf2
 * K0-K2) or a runtime 'mat' (batch 42, b51x tf2 V0-V2: a creatematrix of
 * sixteen primvar cells): [x, y, z, 1] * M per element in the runtime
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
 * operand (batch 41). They lower to identity metadata carriers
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
    /* Batch 41: runtime when either operand link has no static value. */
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

bool finite_value(const float2 &value)
{
  return std::isfinite(value.x) && std::isfinite(value.y);
}

bool finite_value(const float3 &value)
{
  return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
}

bool finite_value(const float4 &value)
{
  return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z) &&
         std::isfinite(value.w);
}


bool is_color4_ramp(const string &nodedef)
{
  return nodedef == ramplr_color4_id || nodedef == ramptb_color4_id;
}

bool is_vector4_ramp(const string &nodedef)
{
  return nodedef == ramplr_vector4_id || nodedef == ramptb_vector4_id;
}

bool is_color4_ramp4(const string &nodedef)
{
  return nodedef == ramp4_color4_id;
}

bool is_vector2_ramp4(const string &nodedef)
{
  return nodedef == ramp4_vector2_id;
}

bool is_vector3_ramp4(const string &nodedef)
{
  return nodedef == ramp4_vector3_id;
}

bool is_vector4_ramp4(const string &nodedef)
{
  return nodedef == ramp4_vector4_id;
}

bool is_vector_ramp4(const string &nodedef)
{
  return is_vector2_ramp4(nodedef) || is_vector3_ramp4(nodedef) || is_vector4_ramp4(nodedef);
}

bool is_color4_split(const string &nodedef)
{
  return nodedef == splitlr_color4_id || nodedef == splittb_color4_id;
}

bool is_vector4_split(const string &nodedef)
{
  return nodedef == splitlr_vector4_id || nodedef == splittb_vector4_id;
}

/* The smoothstep family lowers in lower_math_smoothstep.cpp (which carries
 * its own copies of its predicates). The color4 member and
 * vector4_smoothstep_type below STAY because the shared Color4/Vector4
 * admission allow-lists and the staying has_native_w neighbor checks
 * inspect nodes of any nodedef through them. */
bool is_smoothstep_color4(const string &nodedef)
{
  return nodedef == smoothstep_color4_id || nodedef == smoothstep_color4fa_id;
}

/* The contrast family lowers in lower_color_transform.cpp (the float/color3/
 * vector pairs) and lower_color4.cpp (the color4 pair); each carries its own
 * copies. These predicates stay behind because shared checks inspect
 * NEIGHBOR nodes of any nodedef through them: the normalmap validate
 * allowed-source list (is_contrast_vector3), the convert_vector4_color4 and
 * extract_vector4 neighbor source checks and the vector4 literal-payload
 * admission list (is_contrast_vector4), and the color4 literal-payload
 * admission list (is_contrast_color4). */
bool is_contrast_vector3(const string &nodedef)
{
  return nodedef == contrast_vector3_id || nodedef == contrast_vector3fa_id;
}

bool is_contrast_color4(const string &nodedef)
{
  return nodedef == contrast_color4_id || nodedef == contrast_color4fa_id;
}

bool is_contrast_vector4(const string &nodedef)
{
  return nodedef == contrast_vector4_id || nodedef == contrast_vector4fa_id;
}

/* The remap/range family lowers in lower_math_range.cpp (which carries its
 * own copies of these predicates). The originals below STAY because shared
 * admission surfaces inspect nodes of any nodedef through them: the
 * Color4/Vector4 literal-payload admission allow-lists run before the
 * validate hook for every node, and the staying extract_vector4 /
 * separate4_vector4 / convert_vector4_color4 branches read the vector4
 * member through their has_native_w neighbor checks. */
bool is_linear_range_float(const string &nodedef)
{
  return nodedef == remap_float_id || nodedef == range_float_id;
}

bool is_linear_range_color3(const string &nodedef)
{
  return nodedef == remap_color3_id || nodedef == range_color3_id ||
         nodedef == remap_color3fa_id || nodedef == range_color3fa_id;
}

bool is_linear_range_color4(const string &nodedef)
{
  return nodedef == remap_color4_id || nodedef == range_color4_id ||
         nodedef == remap_color4fa_id || nodedef == range_color4fa_id;
}

bool is_linear_range_vector2(const string &nodedef)
{
  return nodedef == remap_vector2_id || nodedef == range_vector2_id ||
         nodedef == remap_vector2fa_id || nodedef == range_vector2fa_id;
}

bool is_linear_range_vector3(const string &nodedef)
{
  return nodedef == remap_vector3_id || nodedef == remap_vector3fa_id ||
         nodedef == range_vector3_id || nodedef == range_vector3fa_id;
}

bool is_linear_range_vector4(const string &nodedef)
{
  return nodedef == remap_vector4_id || nodedef == remap_vector4fa_id ||
         nodedef == range_vector4_id || nodedef == range_vector4fa_id;
}

bool is_linear_range_scalar_bounds(const string &nodedef)
{
  return nodedef == remap_color3fa_id || nodedef == range_color3fa_id ||
         nodedef == remap_color4fa_id || nodedef == range_color4fa_id ||
         nodedef == remap_vector2fa_id || nodedef == range_vector2fa_id ||
         nodedef == remap_vector3fa_id || nodedef == range_vector3fa_id ||
         nodedef == remap_vector4fa_id || nodedef == range_vector4fa_id;
}

/* The color-operation family lowers in lower_color.cpp and the colorspace
 * transforms in lower_color_transform.cpp (each carries its own copies).
 * These predicates stay behind because the float4 literal-payload admission
 * allow-list inspects nodes of any nodedef through them before the registry
 * hook. */
bool is_color4_rgb_hsv_conversion(const string &nodedef)
{
  return nodedef == rgbtohsv_color4_id || nodedef == hsvtorgb_color4_id;
}

bool is_luminance_color4(const string &nodedef)
{
  return nodedef == luminance_color4_id;
}

bool colortransform_is_color4(const string &nodedef)
{
  return nodedef == g18_rec709_to_lin_rec709_color4_id ||
         nodedef == g22_rec709_to_lin_rec709_color4_id ||
         nodedef == rec709_display_to_lin_rec709_color4_id ||
         nodedef == acescg_to_lin_rec709_color4_id || nodedef == g22_ap1_to_lin_rec709_color4_id ||
         nodedef == srgb_texture_to_lin_rec709_color4_id ||
         nodedef == lin_adobergb_to_lin_rec709_color4_id ||
         nodedef == adobergb_to_lin_rec709_color4_id ||
         nodedef == srgb_displayp3_to_lin_rec709_color4_id ||
         nodedef == lin_displayp3_to_lin_rec709_color4_id;
}

struct TranslationPassthroughSpec {
  const char *nodedef;
  const char *output_name;
  const char *input_name;
  Type type;
};

bool validate_link(const Link &link,
                   const Type expected_type,
                   const unordered_map<string, const Node *> &nodes_by_name);

const TranslationPassthroughSpec *translation_passthrough_spec(const string &nodedef,
                                                               const string &output_name)
{
  /* Exact identity outputs cited from the bundled MaterialX 1.39 sources:
   * - translation/open_pbr_to_standard_surface.mtlx outputs base_out,
   *   diffuse_roughness_out, metalness_out, specular_out, specular_color_out,
   *   specular_IOR_out, specular_anisotropy_out, transmission_out,
   *   transmission_color_out, transmission_depth_out, transmission_scatter_out,
   *   transmission_scatter_anisotropy_out, transmission_dispersion_out,
   *   subsurface_radius_out, subsurface_scale_out, subsurface_anisotropy_out,
   *   coat_out, coat_color_out, coat_roughness_out, coat_anisotropy_out,
   *   coat_IOR_out, thin_film_IOR_out, emission_out, emission_color_out,
   *   thin_walled_out through <dot>/<constant> identity nodes.
   * - translation/standard_surface_to_usd.mtlx outputs metallic_out,
   *   roughness_out, ior_out, clearcoatRoughness_out directly through <dot>.
   * - translation/standard_surface_to_gltf_pbr.mtlx outputs metallic_out,
   *   transmission_out, thickness_out, clearcoat_roughness_out directly.
   * - translation/standard_surface_to_open_pbr.mtlx outputs base_weight_out,
   *   base_metalness_out, specular_roughness_out, specular_ior_out,
   *   specular_roughness_anisotropy_out, transmission_weight_out,
   *   transmission_color_out, transmission_depth_out,
   *   transmission_scatter_out, transmission_scatter_anisotropy_out,
   *   transmission_dispersion_scale_out, subsurface_weight_out,
   *   subsurface_color_out, subsurface_radius_out,
   *   subsurface_radius_scale_out, subsurface_scatter_anisotropy_out,
   *   fuzz_weight_out, fuzz_color_out, coat_color_out, coat_roughness_out,
   *   coat_roughness_anisotropy_out, coat_ior_out, coat_darkening_out,
   *   thin_film_ior_out, emission_luminance_out, emission_color_out,
   *   geometry_thin_walled_out directly. */
  static const TranslationPassthroughSpec specs[] = {
      {open_pbr_to_standard_surface_id, "base_out", "base_weight", Type::Float},
      {open_pbr_to_standard_surface_id,
       "diffuse_roughness_out",
       "base_diffuse_roughness",
       Type::Float},
      {open_pbr_to_standard_surface_id, "metalness_out", "base_metalness", Type::Float},
      {open_pbr_to_standard_surface_id, "specular_out", "specular_weight", Type::Float},
      {open_pbr_to_standard_surface_id, "specular_color_out", "specular_color", Type::Color3},
      {open_pbr_to_standard_surface_id, "specular_IOR_out", "specular_ior", Type::Float},
      {open_pbr_to_standard_surface_id,
       "specular_anisotropy_out",
       "specular_roughness_anisotropy",
       Type::Float},
      {open_pbr_to_standard_surface_id, "transmission_out", "transmission_weight", Type::Float},
      {open_pbr_to_standard_surface_id,
       "transmission_color_out",
       "transmission_color",
       Type::Color3},
      {open_pbr_to_standard_surface_id,
       "transmission_depth_out",
       "transmission_depth",
       Type::Float},
      {open_pbr_to_standard_surface_id,
       "transmission_scatter_out",
       "transmission_scatter",
       Type::Color3},
      {open_pbr_to_standard_surface_id,
       "transmission_scatter_anisotropy_out",
       "transmission_scatter_anisotropy",
       Type::Float},
      {open_pbr_to_standard_surface_id,
       "transmission_dispersion_out",
       "transmission_dispersion_scale",
       Type::Float},
      {open_pbr_to_standard_surface_id,
       "subsurface_radius_out",
       "subsurface_radius_scale",
       Type::Color3},
      {open_pbr_to_standard_surface_id, "subsurface_scale_out", "subsurface_radius", Type::Float},
      {open_pbr_to_standard_surface_id,
       "subsurface_anisotropy_out",
       "subsurface_scatter_anisotropy",
       Type::Float},
      {open_pbr_to_standard_surface_id, "coat_out", "coat_weight", Type::Float},
      {open_pbr_to_standard_surface_id, "coat_color_out", "coat_color", Type::Color3},
      {open_pbr_to_standard_surface_id, "coat_roughness_out", "coat_roughness", Type::Float},
      {open_pbr_to_standard_surface_id,
       "coat_anisotropy_out",
       "coat_roughness_anisotropy",
       Type::Float},
      {open_pbr_to_standard_surface_id, "coat_IOR_out", "coat_ior", Type::Float},
      {open_pbr_to_standard_surface_id, "thin_film_IOR_out", "thin_film_ior", Type::Float},
      {open_pbr_to_standard_surface_id, "emission_out", "emission_luminance", Type::Float},
      {open_pbr_to_standard_surface_id, "emission_color_out", "emission_color", Type::Color3},
      {open_pbr_to_standard_surface_id, "thin_walled_out", "geometry_thin_walled", Type::Boolean},
      {standard_surface_to_usd_id, "metallic_out", "metalness", Type::Float},
      {standard_surface_to_usd_id, "roughness_out", "specular_roughness", Type::Float},
      {standard_surface_to_usd_id, "ior_out", "specular_IOR", Type::Float},
      {standard_surface_to_usd_id, "clearcoatRoughness_out", "coat_roughness", Type::Float},
      {standard_surface_to_gltf_pbr_id, "metallic_out", "metalness", Type::Float},
      {standard_surface_to_gltf_pbr_id, "transmission_out", "transmission", Type::Float},
      {standard_surface_to_gltf_pbr_id, "thickness_out", "transmission_depth", Type::Float},
      {standard_surface_to_gltf_pbr_id, "clearcoat_roughness_out", "coat_roughness", Type::Float},
      {standard_surface_to_open_pbr_id, "base_weight_out", "base", Type::Float},
      {standard_surface_to_open_pbr_id, "base_metalness_out", "metalness", Type::Float},
      {standard_surface_to_open_pbr_id,
       "specular_roughness_out",
       "specular_roughness",
       Type::Float},
      {standard_surface_to_open_pbr_id, "specular_ior_out", "specular_IOR", Type::Float},
      {standard_surface_to_open_pbr_id,
       "specular_roughness_anisotropy_out",
       "specular_anisotropy",
       Type::Float},
      {standard_surface_to_open_pbr_id, "transmission_weight_out", "transmission", Type::Float},
      {standard_surface_to_open_pbr_id,
       "transmission_color_out",
       "transmission_color",
       Type::Color3},
      {standard_surface_to_open_pbr_id,
       "transmission_depth_out",
       "transmission_depth",
       Type::Float},
      {standard_surface_to_open_pbr_id,
       "transmission_scatter_out",
       "transmission_scatter",
       Type::Color3},
      {standard_surface_to_open_pbr_id,
       "transmission_scatter_anisotropy_out",
       "transmission_scatter_anisotropy",
       Type::Float},
      {standard_surface_to_open_pbr_id,
       "transmission_dispersion_scale_out",
       "transmission_dispersion",
       Type::Float},
      {standard_surface_to_open_pbr_id, "subsurface_weight_out", "subsurface", Type::Float},
      {standard_surface_to_open_pbr_id, "subsurface_color_out", "subsurface_color", Type::Color3},
      {standard_surface_to_open_pbr_id, "subsurface_radius_out", "subsurface_scale", Type::Float},
      {standard_surface_to_open_pbr_id,
       "subsurface_radius_scale_out",
       "subsurface_radius",
       Type::Color3},
      {standard_surface_to_open_pbr_id,
       "subsurface_scatter_anisotropy_out",
       "subsurface_anisotropy",
       Type::Float},
      {standard_surface_to_open_pbr_id, "fuzz_weight_out", "sheen", Type::Float},
      {standard_surface_to_open_pbr_id, "fuzz_color_out", "sheen_color", Type::Color3},
      {standard_surface_to_open_pbr_id, "coat_color_out", "coat_color", Type::Color3},
      {standard_surface_to_open_pbr_id, "coat_roughness_out", "coat_roughness", Type::Float},
      {standard_surface_to_open_pbr_id,
       "coat_roughness_anisotropy_out",
       "coat_anisotropy",
       Type::Float},
      {standard_surface_to_open_pbr_id, "coat_ior_out", "coat_IOR", Type::Float},
      {standard_surface_to_open_pbr_id,
       "coat_darkening_out",
       "coat_affect_roughness",
       Type::Float},
      {standard_surface_to_open_pbr_id, "thin_film_ior_out", "thin_film_IOR", Type::Float},
      {standard_surface_to_open_pbr_id, "emission_luminance_out", "emission", Type::Float},
      {standard_surface_to_open_pbr_id, "emission_color_out", "emission_color", Type::Color3},
      {standard_surface_to_open_pbr_id, "geometry_thin_walled_out", "thin_walled", Type::Boolean},
  };
  for (const TranslationPassthroughSpec &spec : specs) {
    if (nodedef == spec.nodedef && output_name == spec.output_name) {
      return &spec;
    }
  }
  return nullptr;
}

bool is_translation_passthrough(const string &nodedef)
{
  return nodedef == open_pbr_to_standard_surface_id || nodedef == standard_surface_to_usd_id ||
         nodedef == standard_surface_to_gltf_pbr_id || nodedef == standard_surface_to_open_pbr_id;
}

bool validate_translation_passthrough_node(
    const Node &node, const unordered_map<string, const Node *> &nodes_by_name)
{
  if (node.outputs.size() != 1) {
    return false;
  }
  const auto output = node.outputs.begin();
  const TranslationPassthroughSpec *spec = translation_passthrough_spec(node.nodedef,
                                                                        output->first);
  if (!spec || output->second != spec->type) {
    return false;
  }
  const string input_name = spec->input_name;
  const bool has_link = node.links.contains(input_name);
  bool has_value = false;
  bool finite_value = true;
  if (spec->type == Type::Float) {
    has_value = node.inputs.contains(input_name);
    finite_value = !has_value || std::isfinite(node.inputs.at(input_name));
  }
  else if (spec->type == Type::Color3) {
    has_value = node.color3_inputs.contains(input_name);
    finite_value = !has_value || finite_float3(node.color3_inputs.at(input_name));
  }
  else if (spec->type == Type::Vector3) {
    has_value = node.vector3_inputs.contains(input_name);
    finite_value = !has_value || finite_float3(node.vector3_inputs.at(input_name));
  }
  else if (spec->type == Type::Boolean) {
    has_value = node.int_inputs.contains(input_name);
    finite_value = !has_value || node.int_inputs.at(input_name) == 0 ||
                   node.int_inputs.at(input_name) == 1;
  }
  else {
    return false;
  }
  if (has_link == has_value || !finite_value ||
      (has_link && !validate_link(node.links.at(input_name), spec->type, nodes_by_name)))
  {
    return false;
  }
  return node.links.size() == size_t(has_link) &&
         node.inputs.size() == size_t(spec->type == Type::Float && has_value) &&
         node.color3_inputs.size() == size_t(spec->type == Type::Color3 && has_value) &&
         node.vector3_inputs.size() == size_t(spec->type == Type::Vector3 && has_value) &&
         node.int_inputs.size() == size_t(spec->type == Type::Boolean && has_value) &&
         node.vector2_inputs.empty() && node.vector4_inputs.empty() &&
         node.float4_inputs.empty() && node.matrix33_inputs.empty() &&
         node.matrix44_inputs.empty() && node.string_inputs.empty() && node.asset_inputs.empty();
}


bool validate_link(const Link &link,
                   const Type expected_type,
                   const unordered_map<string, const Node *> &nodes_by_name)
{
  const auto source_node = nodes_by_name.find(link.source_node);
  if (link.type != expected_type || source_node == nodes_by_name.end()) {
    return false;
  }
  const auto source_output = source_node->second->outputs.find(link.source_output);
  return source_output != source_node->second->outputs.end() &&
         source_output->second == expected_type;
}

bool validate_finite_float_link(const Link &link,
                                const unordered_map<string, const Node *> &nodes_by_name)
{
  if (!validate_link(link, Type::Float, nodes_by_name)) {
    return false;
  }
  const Node &source = *nodes_by_name.at(link.source_node);
  if (source.nodedef != constant_float_id) {
    return true;
  }
  if (source.links.contains("value")) {
    return true;
  }
  const auto value = source.inputs.find("value");
  return value != source.inputs.end() && std::isfinite(value->second);
}


/* The geometric/primvar family lowers in lower_geometric.cpp (which carries
 * its own copies of this, has_typed_fallback and
 * is_linked_attribute_fallback; is_integer_word_leaf moved to
 * lower_math_integer.cpp with the word machinery and lower_geometric.cpp
 * keeps its own copy). These stay behind because shared admission and
 * connection checks inspect NEIGHBOR nodes of any nodedef through them:
 * the heighttonormal and linear-range validate branches (the extract
 * family's connection pass moved to lower_extract.cpp and the
 * ND_add_integer word-operand checks to lower_math_integer.cpp, each with
 * its own copy). */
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



/* Batch 29 (port of candidate is_linked_attribute_fallback, geo2 GEO9/UV17): a
 * named-attribute reader whose 'default'/'fallback' is a typed link. */
bool is_linked_attribute_fallback(const Node &node)
{
  if (!node.links.contains("fallback")) {
    return false;
  }
  return node.nodedef == usdprimvarreader_float_id ||
         node.nodedef == usdprimvarreader_vector2_id ||
         node.nodedef == usdprimvarreader_vector3_id ||
         node.nodedef == usd_primvar_reader_vector4_id || node.nodedef == geompropvalue_float_id ||
         node.nodedef == geompropvalue_vector2_id || node.nodedef == geompropvalue_color3_id ||
         node.nodedef == geompropvalue_color4_id || node.nodedef == geompropvalue_vector3_id ||
         node.nodedef == geompropvalue_vector4_id;
}


/* The value/dot/constant family lowers in lower_logic.cpp (which carries
 * its own copy of this). The original below STAYS because the shared
 * vector4 has_native_w surface (the staying extract_vector4 /
 * separate4_vector4 / convert_vector4_color4 branches) inspects literal
 * dots of any producer through it. */
bool value_dot_type(const string &nodedef, Type *type = nullptr)
{
  Type result;
  if (nodedef == dot_float_id) {
    result = Type::Float;
  }
  else if (nodedef == dot_color3_id) {
    result = Type::Color3;
  }
  else if (nodedef == dot_color4_id) {
    result = Type::Color4;
  }
  else if (nodedef == dot_vector2_id) {
    result = Type::Vector2;
  }
  else if (nodedef == dot_vector3_id) {
    result = Type::Vector3;
  }
  else if (nodedef == dot_vector4_id) {
    result = Type::Vector4;
  }
  else if (nodedef == dot_boolean_id) {
    result = Type::Boolean;
  }
  else if (nodedef == dot_integer_id) {
    result = Type::Integer;
  }
  else if (nodedef == dot_matrix33_id) {
    result = Type::Matrix33;
  }
  else if (nodedef == dot_matrix44_id) {
    result = Type::Matrix44;
  }
  else {
    return false;
  }
  if (type) {
    *type = result;
  }
  return true;
}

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

  Visiting,
  Visited,
};

bool validate_acyclic(const Node &node,
                      const unordered_map<string, const Node *> &nodes_by_name,
                      unordered_map<string, VisitState> *visit_states)
{
  const auto [state, inserted] = visit_states->emplace(node.name, VisitState::Visiting);
  if (!inserted) {
    return state->second == VisitState::Visited;
  }

  for (const auto &item : node.links) {
    const Link &link = item.second;
    const auto source = nodes_by_name.find(link.source_node);
    if (source == nodes_by_name.end() ||
        !validate_acyclic(*source->second, nodes_by_name, visit_states))
    {
      return false;
    }
  }

  state->second = VisitState::Visited;
  return true;
}

bool is_randomfloat(const string &nodedef)
{
  return nodedef == randomfloat_float_id || nodedef == randomfloat_integer_id;
}


bool validate(const Graph &source,
              unordered_map<string, const Node *> *nodes_by_name,
              const Node **failed_node)
{
  /* Every `return false` below rejects the node currently being considered, and
   * every ACCEPTED node ends its branch with `continue`. So recording the
   * current node at the head of each loop is enough to name the culprit,
   * without touching any of the 241 return sites. The loops overwrite it as
   * they advance and the tail clears it, so it is only meaningful on failure. */
  const auto considering = [&](const Node &node) {
    if (failed_node)
      *failed_node = &node;
  };

  for (const Node &node : source.nodes) {
    considering(node);
    if (node.name.empty() || !nodes_by_name->emplace(node.name, &node).second) {
      return false;
    }
  }

  unordered_map<string, VisitState> visit_states;
  for (const Node &node : source.nodes) {
    considering(node);
    if (!validate_acyclic(node, *nodes_by_name, &visit_states)) {
      return false;
    }
  }

  for (const Node &node : source.nodes) {
    considering(node);
    /* The legacy Integer->Vector4 W sidecar reads literal metadata. A live
     * conditional result must not expose its placeholder through that path.
     * (lineage: native-windows private hosts, graph 4c932406.) */
    if (node.nodedef == convert_integer_vector4_id && node.links.contains("in")) {
      const auto producer = nodes_by_name->find(node.links.at("in").source_node);
      if (producer != nodes_by_name->end() &&
          is_integer_result_conditional(producer->second->nodedef) &&
          (producer->second->links.contains("value1") ||
           producer->second->links.contains("value2")))
      {
        return false;
      }
    }
  }

  const ValidateContext validate_ctx{*nodes_by_name};
  for (const Node &node : source.nodes) {
    considering(node);
    if (!node.float4_inputs.empty() && node.nodedef != image_color4_id &&
        node.nodedef != tiledimage_color4_id && node.nodedef != constant_color4_id &&
        node.nodedef != dot_color4_id && node.nodedef != extract_color4_id &&
        node.nodedef != combine4_color4_id && !is_color4_operation(node.nodedef) &&
        !is_color4_conditional(node.nodedef) && node.nodedef != blur_color4_id &&
        node.nodedef != convert_color4_color3_id && node.nodedef != convert_color4_vector4_id &&
        !is_contrast_color4(node.nodedef) && !is_color4_rgb_hsv_conversion(node.nodedef) &&
        !is_luminance_color4(node.nodedef) && node.nodedef != saturate_color4_id &&
        node.nodedef != hsvadjust_color4_id && node.nodedef != colorcorrect_color4_id &&
        !is_smoothstep_color4(node.nodedef) && !is_linear_range_color4(node.nodedef) &&
        node.nodedef != triplanarprojection_color4_id &&
        !is_premult_unpremult_color4(node.nodedef) && node.nodedef != inside_color4_id &&
        node.nodedef != outside_color4_id && !color4_blend_type(node.nodedef, nullptr) &&
        !is_color4_alpha_composite(node.nodedef) && !is_exact_color_burn_dodge(node.nodedef) &&
        node.nodedef != mix_color4_id && node.nodedef != mix_color4_color4_id &&
        node.nodedef != ramp_id && node.nodedef != ramp_gradient_id &&
        node.nodedef != convert_color4_color3_id && node.nodedef != convert_color4_vector2_id &&
        node.nodedef != convert_color4_vector3_id && node.nodedef != convert_color4_vector4_id &&
        node.nodedef != separate4_color4_id && node.nodedef != blur_color4_id &&
        !colortransform_is_color4(node.nodedef) && !is_color4_ramp4(node.nodedef) &&
        !is_color4_ramp(node.nodedef) && !is_color4_split(node.nodedef) &&
        switch_output_type(node.nodedef) != Type::Color4 &&
        !(is_boolean_predicate_conditional(node.nodedef) &&
          boolean_predicate_conditional_output_type(node.nodedef) == Type::Color4) &&
        !(is_integer_predicate_conditional(node.nodedef) &&
          integer_predicate_conditional_output_type(node.nodedef) == Type::Color4))
    {
      return false;
    }
    /* Vector4 literal payloads are accepted only on true Vector4-valued nodes
     * or value-dot/extract wrappers. */
    if (!node.vector4_inputs.empty() && node.nodedef != constant_vector4_id &&
        node.nodedef != dot_vector4_id && node.nodedef != extract_vector4_id &&
        node.nodedef != separate4_vector4_id && node.nodedef != convert_vector4_color4_id &&
        node.nodedef != creatematrix_vector4_matrix44_id && node.nodedef != image_vector4_id &&
        node.nodedef != tiledimage_vector4_id && node.nodedef != triplanarprojection_vector4_id &&
        !is_vector4_conditional(node.nodedef) &&
        !(is_boolean_predicate_conditional(node.nodedef) &&
          boolean_predicate_conditional_output_type(node.nodedef) == Type::Vector4) &&
        !(is_integer_predicate_conditional(node.nodedef) &&
          integer_predicate_conditional_output_type(node.nodedef) == Type::Vector4) &&
        native_noise_or_fractal_output_type(node.nodedef) != Type::Vector4 &&
        !native_noise_or_fractal_is_color4(node.nodedef) && !is_contrast_vector4(node.nodedef) &&
        !is_mix(node.nodedef) && !is_vector4_norm_or_metric_math(node.nodedef) &&
        !is_vector4_math_or_clamp(node.nodedef) && !is_vector_ramp4(node.nodedef) &&
        !vector4_smoothstep_type(node.nodedef, nullptr) &&
        !is_linear_range_vector4(node.nodedef) && !is_vector4_ramp(node.nodedef) &&
        !is_vector4_split(node.nodedef) && switch_output_type(node.nodedef) != Type::Vector4)
    {
      return false;
    }
    /* Registered NodeDefs validate through the registry (the shared
     * admission checks above still apply to them); unregistered ids fall
     * through to the per-NodeDef chain below unchanged. */
    if (const NodeDefHandlers *handlers = nodedef_registry().find(node.nodedef);
        handlers && handlers->validate)
    {
      if (!handlers->validate(node, validate_ctx)) {
        return false;
      }
      continue;
    }
    if (is_vector4_math_or_clamp(node.nodedef)) {
      if (vector4_unary_math_type(node.nodedef, nullptr)) {
        const auto literal = node.vector4_inputs.find("in");
        const auto link = node.links.find("in");
        if ((literal == node.vector4_inputs.end()) == (link == node.links.end()) ||
            (literal != node.vector4_inputs.end() && !finite_value(literal->second)) ||
            (link != node.links.end() &&
             !validate_link(link->second, Type::Vector4, *nodes_by_name)) ||
            node.vector4_inputs.size() != size_t(literal != node.vector4_inputs.end()) ||
            node.links.size() != size_t(link != node.links.end()) || node.outputs.size() != 1 ||
            node.outputs.find("out") == node.outputs.end() ||
            node.outputs.at("out") != Type::Vector4 || !node.inputs.empty() ||
            !node.int_inputs.empty() || !node.color3_inputs.empty() ||
            !node.float4_inputs.empty() || !node.vector2_inputs.empty() ||
            !node.vector3_inputs.empty() || !node.matrix33_inputs.empty() ||
            !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
            !node.asset_inputs.empty())
        {
          return false;
        }
        continue;
      }

      const bool atan2_math = vector4_atan2_type(node.nodedef, nullptr);
      bool scalar_amount = false;
      const bool invert_math = vector4_invert_type(node.nodedef, &scalar_amount);
      const bool safepower_math = is_safepower_vector4(node.nodedef);
      const bool scalar_second = vector4_math_uses_scalar_second(node.nodedef) ||
                                 safepower_vector4_uses_scalar_second(node.nodedef);
      const bool full_clamp = node.nodedef == clamp_vector4_id;
      const bool scalar_clamp = node.nodedef == clamp_vector4fa_id;
      const bool clamp = full_clamp || scalar_clamp;
      const auto valid_vector4_operand = [&](const char *name, const float4 default_value) {
        const auto literal = node.vector4_inputs.find(name);
        const auto link = node.links.find(name);
        if (literal == node.vector4_inputs.end() && link == node.links.end()) {
          return finite_value(default_value);
        }
        return (literal != node.vector4_inputs.end()) != (link != node.links.end()) &&
               (literal != node.vector4_inputs.end() ?
                    finite_value(literal->second) :
                    validate_link(link->second, Type::Vector4, *nodes_by_name));
      };
      const auto valid_float_operand = [&](const char *name, const float default_value) {
        const auto literal = node.inputs.find(name);
        const auto link = node.links.find(name);
        if (literal == node.inputs.end() && link == node.links.end()) {
          return std::isfinite(default_value);
        }
        return (literal != node.inputs.end()) != (link != node.links.end()) &&
               (literal != node.inputs.end() ?
                    std::isfinite(literal->second) :
                    validate_link(link->second, Type::Float, *nodes_by_name));
      };
      const float4 zero = zero_float4();
      const float4 one = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
      const bool valid_full_clamp =
          full_clamp && valid_vector4_operand("in", zero) && valid_vector4_operand("low", zero) &&
          valid_vector4_operand("high", one) &&
          node.vector4_inputs.size() + node.inputs.size() + node.links.size() <= 3 &&
          (!node.vector4_inputs.contains("low") || !node.vector4_inputs.contains("high") ||
           (node.vector4_inputs.at("low").x <= node.vector4_inputs.at("high").x &&
            node.vector4_inputs.at("low").y <= node.vector4_inputs.at("high").y &&
            node.vector4_inputs.at("low").z <= node.vector4_inputs.at("high").z &&
            node.vector4_inputs.at("low").w <= node.vector4_inputs.at("high").w));
      const bool valid_scalar_clamp =
          scalar_clamp && valid_vector4_operand("in", zero) && valid_float_operand("low", 0.0f) &&
          valid_float_operand("high", 1.0f) &&
          node.vector4_inputs.size() + node.inputs.size() + node.links.size() <= 3 &&
          (!node.inputs.contains("low") || !node.inputs.contains("high") ||
           node.inputs.at("low") <= node.inputs.at("high"));
      const bool valid_math =
          !clamp && !atan2_math && !invert_math && !safepower_math &&
          valid_vector4_operand("in1", zero) &&
          (scalar_second ? valid_float_operand("in2",
                                               (node.nodedef == add_vector4fa_id ||
                                                node.nodedef == subtract_vector4fa_id) ?
                                                   0.0f :
                                                   1.0f) :
                           valid_vector4_operand("in2",
                                                 (node.nodedef == add_vector4_id ||
                                                  node.nodedef == subtract_vector4_id) ?
                                                     zero :
                                                     one)) &&
          node.vector4_inputs.size() + node.inputs.size() + node.links.size() <= 2;
      const bool valid_atan2_math = !clamp && atan2_math && valid_vector4_operand("iny", one) &&
                                    valid_vector4_operand("inx", zero) &&
                                    node.vector4_inputs.size() + node.links.size() == 2 &&
                                    node.inputs.empty();
      const bool valid_invert_math = !clamp && invert_math && valid_vector4_operand("in", zero) &&
                                     (scalar_amount ? valid_float_operand("amount", 1.0f) :
                                                      valid_vector4_operand("amount", one)) &&
                                     node.vector4_inputs.size() + node.inputs.size() +
                                             node.links.size() ==
                                         2;
      const bool valid_safepower_math =
          !clamp && safepower_math && valid_vector4_operand("in1", zero) &&
          (scalar_second ? valid_float_operand("in2", 1.0f) : valid_vector4_operand("in2", one)) &&
          node.vector4_inputs.size() + node.inputs.size() + node.links.size() == 2;
      if ((!valid_math && !valid_full_clamp && !valid_scalar_clamp && !valid_atan2_math &&
           !valid_invert_math && !valid_safepower_math) ||
          std::any_of(node.vector4_inputs.begin(),
                      node.vector4_inputs.end(),
                      [&](const auto &input) {
                        return clamp ? input.first != "in" && input.first != "low" &&
                                           input.first != "high" :
                               atan2_math  ? input.first != "iny" && input.first != "inx" :
                               invert_math ? input.first != "in" &&
                                                 (scalar_amount || input.first != "amount") :
                                             input.first != "in1" &&
                                                 (scalar_second || input.first != "in2");
                      }) ||
          std::any_of(node.inputs.begin(),
                      node.inputs.end(),
                      [&](const auto &input) {
                        return scalar_clamp ? input.first != "low" && input.first != "high" :
                               (scalar_second && !atan2_math) ? input.first != "in2" :
                               (invert_math && scalar_amount) ? input.first != "amount" :
                                                                true;
                      }) ||
          std::any_of(node.links.begin(),
                      node.links.end(),
                      [&](const auto &input) {
                        return clamp ? input.first != "in" && input.first != "low" &&
                                           input.first != "high" :
                               atan2_math  ? input.first != "iny" && input.first != "inx" :
                               invert_math ? input.first != "in" && input.first != "amount" :
                                             input.first != "in1" && input.first != "in2";
                      }) ||
          ((node.nodedef == modulo_vector4_id) && node.vector4_inputs.contains("in2") &&
           (node.vector4_inputs.at("in2").x == 0.0f || node.vector4_inputs.at("in2").y == 0.0f ||
            node.vector4_inputs.at("in2").z == 0.0f || node.vector4_inputs.at("in2").w == 0.0f)) ||
          ((node.nodedef == modulo_vector4fa_id) && node.inputs.contains("in2") &&
           node.inputs.at("in2") == 0.0f) ||
          node.outputs.size() != 1 || node.outputs.find("out") == node.outputs.end() ||
          node.outputs.at("out") != Type::Vector4 || !node.int_inputs.empty() ||
          !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
          !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
          !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
          !node.string_inputs.empty() || !node.asset_inputs.empty())
      {
        return false;
      }
      continue;
    }
    /* separate4_vector4 registers in lower_combine_separate.cpp with a NULL
     * validate hook: this branch STAYS because its outw admission is a
     * has_native_w neighbor check on arbitrary vector4 producers through the
     * shared vector4 predicate surface (switch_output_type, the conditional
     * output-type maps, is_vector4_math_or_clamp and their callees), which
     * spans several families and stays in this file -- the same deviation as
     * convert_vector4_color4 below. */
    if (node.nodedef == separate4_vector4_id) {
      const auto input = node.links.find("in");
      const auto literal = node.vector4_inputs.find("in");
      /* outw must resolve to a real W value; only sources with a native W
       * sidecar (constants, the scalar/vector broadcast converts, the
       * Vector4 combine family, or a link-free dot passthrough) provide one.
       * Without this gate, lowered_output()'s "<source>.W" lookup for outw
       * would throw at lower() time for e.g. a noise/fractal Vector4 source. */
      const Node &source = input == node.links.end() ?
                               node :
                               *nodes_by_name->at(input->second.source_node);
      const bool has_native_w =
          source.nodedef == constant_vector4_id || source.nodedef == image_vector4_id ||
          source.nodedef == convert_vector3_vector4_id ||
          source.nodedef == convert_color3_vector4_id ||
          source.nodedef == convert_vector2_vector4_id ||
          source.nodedef == convert_color4_vector4_id ||
          source.nodedef == triplanarprojection_vector4_id || is_vector4_ramp(source.nodedef) ||
          is_vector4_split(source.nodedef) || is_vector4_ramp4(source.nodedef) ||
          source.nodedef == convert_float_vector4_id ||
          source.nodedef == convert_boolean_vector4_id ||
          source.nodedef == convert_integer_vector4_id ||
          is_vector4_math_or_clamp(source.nodedef) || source.nodedef == normalize_vector4_id ||
          vector4_smoothstep_type(source.nodedef, nullptr) ||
          is_linear_range_vector4(source.nodedef) || is_vector4_conditional(source.nodedef) ||
          (is_boolean_predicate_conditional(source.nodedef) &&
           boolean_predicate_conditional_output_type(source.nodedef) == Type::Vector4) ||
          (is_integer_predicate_conditional(source.nodedef) &&
           integer_predicate_conditional_output_type(source.nodedef) == Type::Vector4) ||
          is_vector4_combine(source.nodedef) ||
          /* lower() builds a real .W for both of these, so
           * extracting index 3 from them is sound. mix is a
           * genuine lerp on W (background.w + (mix.w -
           * background.w) * factor), not a defaulted
           * channel. Derived from what lower() actually
           * constructs, not from names. */
          is_mix(source.nodedef) || switch_output_type(source.nodedef) == Type::Vector4 ||
          is_transformmatrix_vector4(source.nodedef) ||
          (value_dot_type(source.nodedef, nullptr) && source.links.empty()) ||
          literal != node.vector4_inputs.end();
      const bool has_link = input != node.links.end();
      const bool has_literal = literal != node.vector4_inputs.end();
      if (has_link == has_literal || !has_native_w ||
          (has_link && !validate_link(input->second, Type::Vector4, *nodes_by_name)) ||
          (has_literal && !finite_value(literal->second)) ||
          node.links.size() != size_t(has_link) || node.outputs.size() != 4 ||
          node.outputs.find("outx") == node.outputs.end() ||
          node.outputs.find("outy") == node.outputs.end() ||
          node.outputs.find("outz") == node.outputs.end() ||
          node.outputs.find("outw") == node.outputs.end() ||
          node.outputs.at("outx") != Type::Float || node.outputs.at("outy") != Type::Float ||
          node.outputs.at("outz") != Type::Float || node.outputs.at("outw") != Type::Float ||
          !node.inputs.empty() || !node.int_inputs.empty() || !node.color3_inputs.empty() ||
          !node.float4_inputs.empty() || !node.vector2_inputs.empty() ||
          !node.vector3_inputs.empty() || node.vector4_inputs.size() != size_t(has_literal) ||
          !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
          !node.string_inputs.empty() || !node.asset_inputs.empty())
      {
        return false;
      }
      continue;
    }
    /* The color4 members of this fused branch (the color4 blends and alpha
     * composites, the exact color4 burn/dodge pair and the mix_color4 pair)
     * validate through registered hooks in lower_color4_composite.cpp /
     * lower_color4_mix.cpp and never reach it; the branch stays for its
     * float, color3 and vector members. */
    if (is_mix(node.nodedef) || scalar_blend_type(node.nodedef, nullptr) ||
        is_exact_scalar_burn_dodge(node.nodedef) || color_blend_type(node.nodedef, nullptr) ||
        color4_blend_type(node.nodedef, nullptr) || is_color4_alpha_composite(node.nodedef) ||
        is_exact_color_burn_dodge(node.nodedef))
    {
      const Type value_type = is_exact_scalar_burn_dodge(node.nodedef) ?
                                  Type::Float :
                              is_exact_color_burn_dodge(node.nodedef) ?
                                  exact_color_burn_dodge_type(node.nodedef) :
                              color_blend_type(node.nodedef, nullptr) ? Type::Color3 :
                              (color4_blend_type(node.nodedef, nullptr) ||
                               is_color4_alpha_composite(node.nodedef)) ?
                                                                        Type::Color4 :
                              is_mix(node.nodedef) ? mix_value_type(node.nodedef) :
                                                     Type::Float;
      const Type factor_type = is_mix(node.nodedef) ? mix_factor_type(node.nodedef) : Type::Float;
      const auto output = node.outputs.find("out");
      const auto valid_value = [&](const char *name) {
        const bool literal = value_type == Type::Float   ? node.inputs.contains(name) :
                             value_type == Type::Color3  ? node.color3_inputs.contains(name) :
                             value_type == Type::Color4  ? node.float4_inputs.contains(name) :
                             value_type == Type::Vector2 ? node.vector2_inputs.contains(name) :
                             value_type == Type::Vector3 ? node.vector3_inputs.contains(name) :
                                                           node.vector4_inputs.contains(name);
        const auto link = node.links.find(name);
        const auto finite_color = [&](const float3 &value) {
          return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
        };
        const auto finite_four = [&](const float4 &value) {
          return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z) &&
                 std::isfinite(value.w);
        };
        const auto finite_two = [&](const float2 &value) {
          return std::isfinite(value.x) && std::isfinite(value.y);
        };
        return literal != (link != node.links.end()) &&
               (!literal ||
                (value_type == Type::Float   ? std::isfinite(node.inputs.at(name)) :
                 value_type == Type::Color3  ? finite_color(node.color3_inputs.at(name)) :
                 value_type == Type::Color4  ? finite_four(node.float4_inputs.at(name)) :
                 value_type == Type::Vector2 ? finite_two(node.vector2_inputs.at(name)) :
                 value_type == Type::Vector3 ? finite_color(node.vector3_inputs.at(name)) :
                                               finite_four(node.vector4_inputs.at(name)))) &&
               (link == node.links.end() ||
                validate_link(link->second, value_type, *nodes_by_name));
      };
      const auto valid_factor = [&]() {
        const bool literal = factor_type == Type::Float   ? node.inputs.contains("mix") :
                             factor_type == Type::Color3  ? node.color3_inputs.contains("mix") :
                             factor_type == Type::Color4  ? node.float4_inputs.contains("mix") :
                             factor_type == Type::Vector2 ? node.vector2_inputs.contains("mix") :
                             factor_type == Type::Vector3 ? node.vector3_inputs.contains("mix") :
                                                            node.vector4_inputs.contains("mix");
        const auto link = node.links.find("mix");
        const auto finite_color = [](const float3 &value) {
          return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
        };
        const auto finite_four = [](const float4 &value) {
          return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z) &&
                 std::isfinite(value.w);
        };
        const auto finite_two = [](const float2 &value) {
          return std::isfinite(value.x) && std::isfinite(value.y);
        };
        return literal != (link != node.links.end()) &&
               (!literal ||
                (factor_type == Type::Float   ? std::isfinite(node.inputs.at("mix")) :
                 factor_type == Type::Color3  ? finite_color(node.color3_inputs.at("mix")) :
                 factor_type == Type::Color4  ? finite_four(node.float4_inputs.at("mix")) :
                 factor_type == Type::Vector2 ? finite_two(node.vector2_inputs.at("mix")) :
                 factor_type == Type::Vector3 ? finite_color(node.vector3_inputs.at("mix")) :
                                                finite_four(node.vector4_inputs.at("mix")))) &&
               (link == node.links.end() ||
                validate_link(link->second, factor_type, *nodes_by_name));
      };
      if (!valid_value("bg") || !valid_value("fg") || !valid_factor() ||
          node.links.size() + node.inputs.size() + node.color3_inputs.size() +
                  node.float4_inputs.size() + node.vector2_inputs.size() +
                  node.vector3_inputs.size() + node.vector4_inputs.size() !=
              3 ||
          !node.int_inputs.empty() || !node.matrix33_inputs.empty() ||
          !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty() || output == node.outputs.end() ||
          output->second != value_type || node.outputs.size() != 1)
      {
        return false;
      }
      continue;
    }
    if (is_inside_outside(node.nodedef)) {
      const Type value_type = inside_outside_type(node.nodedef);
      const auto output = node.outputs.find("out");
      const auto valid_mask = [&]() {
        const auto literal = node.inputs.find("mask");
        const auto link = node.links.find("mask");
        return (literal != node.inputs.end()) != (link != node.links.end()) &&
               (literal != node.inputs.end() ?
                    std::isfinite(literal->second) :
                    validate_link(link->second, Type::Float, *nodes_by_name));
      };
      const auto valid_input = [&]() {
        const auto link = node.links.find("in");
        if (value_type == Type::Float) {
          const auto literal = node.inputs.find("in");
          return (literal != node.inputs.end()) != (link != node.links.end()) &&
                 (literal != node.inputs.end() ?
                      std::isfinite(literal->second) :
                      validate_link(link->second, value_type, *nodes_by_name));
        }
        if (value_type == Type::Color3) {
          const auto literal = node.color3_inputs.find("in");
          return (literal != node.color3_inputs.end()) != (link != node.links.end()) &&
                 (literal != node.color3_inputs.end() ?
                      finite_value(literal->second) :
                      validate_link(link->second, value_type, *nodes_by_name));
        }
        const auto literal = node.float4_inputs.find("in");
        return (literal != node.float4_inputs.end()) != (link != node.links.end()) &&
               (literal != node.float4_inputs.end() ?
                    finite_value(literal->second) :
                    validate_link(link->second, value_type, *nodes_by_name));
      };
      const size_t expected_float_inputs = size_t(node.inputs.contains("mask")) +
                                           size_t(value_type == Type::Float &&
                                                  node.inputs.contains("in"));
      if (!valid_mask() || !valid_input() || node.inputs.size() != expected_float_inputs ||
          node.color3_inputs.size() !=
              size_t(value_type == Type::Color3 && node.color3_inputs.contains("in")) ||
          node.float4_inputs.size() !=
              size_t(value_type == Type::Color4 && node.float4_inputs.contains("in")) ||
          node.links.size() !=
              2 - expected_float_inputs - node.color3_inputs.size() - node.float4_inputs.size() ||
          !node.int_inputs.empty() || !node.vector2_inputs.empty() ||
          !node.vector3_inputs.empty() || !node.vector4_inputs.empty() ||
          !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
          !node.string_inputs.empty() || !node.asset_inputs.empty() ||
          output == node.outputs.end() || output->second != value_type || node.outputs.size() != 1)
      {
        return false;
      }
      continue;
    }

    NodeMathType unused_math_type;
    if (scalar_math_type(node.nodedef, &unused_math_type)) {
      const bool is_unary = scalar_math_is_unary(node.nodedef);
      const bool is_invert = node.nodedef == invert_float_id;
      const bool is_atan2 = node.nodedef == atan2_float_id;
      const char *first_input = is_unary ? "in" :
                                           (is_invert ? "amount" : (is_atan2 ? "iny" : "in1"));
      const char *second_input = is_invert ? "in" : (is_atan2 ? "inx" : "in2");
      const auto output = node.outputs.find("out");
      const auto valid_operand = [&](const char *name) {
        const auto literal = node.inputs.find(name);
        const auto link = node.links.find(name);
        if ((literal != node.inputs.end()) == (link != node.links.end())) {
          return false;
        }
        return literal != node.inputs.end() ?
                   std::isfinite(literal->second) :
                   validate_link(link->second, Type::Float, *nodes_by_name);
      };
      if (!valid_operand(first_input) || (!is_unary && !valid_operand(second_input)) ||
          ((node.nodedef == modulo_float_id) &&
           (node.inputs.contains("in2") && node.inputs.at("in2") == 0.0f)) ||
          node.inputs.size() + node.links.size() != (is_unary ? 1 : 2) ||
          !node.int_inputs.empty() || !node.color3_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty() || output == node.outputs.end() ||
          output->second != Type::Float || node.outputs.size() != 1)
      {
        return false;
      }
      continue;
    }

    if (is_safepower_float(node.nodedef)) {
      const auto output = node.outputs.find("out");
      const auto valid_operand = [&](const char *name) {
        const auto literal = node.inputs.find(name);
        const auto link = node.links.find(name);
        return (literal != node.inputs.end()) != (link != node.links.end()) &&
               (literal != node.inputs.end() ?
                    std::isfinite(literal->second) :
                    validate_link(link->second, Type::Float, *nodes_by_name));
      };
      if (!valid_operand("in1") || !valid_operand("in2") ||
          node.inputs.size() + node.links.size() != 2 || !node.int_inputs.empty() ||
          !node.color3_inputs.empty() || !node.vector2_inputs.empty() ||
          !node.vector3_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty() || output == node.outputs.end() ||
          output->second != Type::Float || node.outputs.size() != 1)
      {
        return false;
      }
      continue;
    }

    if (is_trianglewave_float(node.nodedef)) {
      const auto input = node.inputs.find("in");
      const auto input_link = node.links.find("in");
      const auto output = node.outputs.find("out");
      if ((input == node.inputs.end()) == (input_link == node.links.end()) ||
          (input != node.inputs.end() && !std::isfinite(input->second)) ||
          (input_link != node.links.end() &&
           !validate_link(input_link->second, Type::Float, *nodes_by_name)) ||
          node.inputs.size() + node.links.size() != 1 || !node.int_inputs.empty() ||
          !node.color3_inputs.empty() || !node.vector2_inputs.empty() ||
          !node.vector3_inputs.empty() || !node.vector4_inputs.empty() ||
          !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
          !node.string_inputs.empty() || !node.asset_inputs.empty() ||
          output == node.outputs.end() || output->second != Type::Float ||
          node.outputs.size() != 1)
      {
        return false;
      }
      continue;
    }






    if (node.nodedef == randomcolor_float_id || node.nodedef == randomcolor_integer_id) {
      const Type input_type = node.nodedef == randomcolor_float_id ? Type::Float : Type::Integer;
      const auto input = node.inputs.find("in");
      const auto input_link = node.links.find("in");
      const auto output = node.outputs.find("out");
      const auto seed = node.int_inputs.find("seed");
      /* Each range is exactly one of a finite literal or a float link (wired
       * to MapRange To Min/To Max). */
      size_t range_links = 0;
      bool valid_ranges = true;
      for (const char *name : {"huelow",
                               "huehigh",
                               "saturationlow",
                               "saturationhigh",
                               "brightnesslow",
                               "brightnesshigh"})
      {
        const auto literal = node.inputs.find(name);
        const auto link = node.links.find(name);
        if ((literal != node.inputs.end()) == (link != node.links.end())) {
          valid_ranges = false;
        }
        else if (link != node.links.end()) {
          ++range_links;
          valid_ranges = valid_ranges && validate_link(link->second, Type::Float, *nodes_by_name);
        }
        else {
          valid_ranges = valid_ranges && std::isfinite(literal->second);
        }
      }
      if ((input == node.inputs.end()) == (input_link == node.links.end()) ||
          (input != node.inputs.end() && !std::isfinite(input->second)) ||
          (input_link != node.links.end() &&
           !validate_link(input_link->second, input_type, *nodes_by_name)) ||
          output == node.outputs.end() || output->second != Type::Color3 || !valid_ranges ||
          seed == node.int_inputs.end() ||
          node.links.size() != (input_link == node.links.end() ? 0 : 1) + range_links ||
          node.inputs.size() != (input == node.inputs.end() ? 6 : 7) - range_links ||
          node.int_inputs.size() != 1 || node.outputs.size() != 1 || !node.color3_inputs.empty() ||
          !node.float4_inputs.empty() || !node.vector2_inputs.empty() ||
          !node.vector3_inputs.empty() || !node.vector4_inputs.empty() ||
          !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
          !node.string_inputs.empty() || !node.asset_inputs.empty())
      {
        return false;
      }
      continue;
    }

    if (node.nodedef == clamp_float_id) {
      const auto output = node.outputs.find("out");
      const auto valid_operand = [&](const char *name) {
        const auto literal = node.inputs.find(name);
        const auto link = node.links.find(name);
        if ((literal != node.inputs.end()) == (link != node.links.end())) {
          return false;
        }
        return literal != node.inputs.end() ?
                   std::isfinite(literal->second) :
                   validate_link(link->second, Type::Float, *nodes_by_name);
      };
      if (!valid_operand("in") || !valid_operand("low") || !valid_operand("high") ||
          node.inputs.size() + node.links.size() != 3 || !node.int_inputs.empty() ||
          !node.color3_inputs.empty() || !node.vector3_inputs.empty() ||
          !node.string_inputs.empty() || !node.asset_inputs.empty() ||
          output == node.outputs.end() || output->second != Type::Float ||
          node.outputs.size() != 1)
      {
        return false;
      }
      continue;
    }










    if (is_randomfloat(node.nodedef)) {
      const auto input = node.inputs.find("in");
      const auto input_link = node.links.find("in");
      const auto minimum = node.inputs.find("min");
      const auto maximum = node.inputs.find("max");
      const auto seed = node.int_inputs.find("seed");
      const auto output = node.outputs.find("out");
      const Type input_type = node.nodedef == randomfloat_integer_id ? Type::Integer : Type::Float;
      /* min/max: exactly one of a finite literal or a float link. */
      const auto minimum_link = node.links.find("min");
      const auto maximum_link = node.links.find("max");
      const size_t range_links = size_t(minimum_link != node.links.end()) +
                                 size_t(maximum_link != node.links.end());
      const auto valid_range = [&](const auto &literal, const auto &link) {
        if ((literal != node.inputs.end()) == (link != node.links.end())) {
          return false;
        }
        return link != node.links.end() ?
                   validate_link(link->second, Type::Float, *nodes_by_name) :
                   std::isfinite(literal->second);
      };
      if ((input == node.inputs.end()) == (input_link == node.links.end()) ||
          (input != node.inputs.end() && !std::isfinite(input->second)) ||
          (input_link != node.links.end() &&
           !validate_link(input_link->second, input_type, *nodes_by_name)) ||
          !valid_range(minimum, minimum_link) || !valid_range(maximum, maximum_link) ||
          (minimum != node.inputs.end() && maximum != node.inputs.end() &&
           minimum->second > maximum->second) ||
          seed == node.int_inputs.end() || output == node.outputs.end() ||
          output->second != Type::Float ||
          node.inputs.size() != (input == node.inputs.end() ? 2 : 3) - range_links ||
          node.int_inputs.size() != 1 ||
          node.links.size() != (input_link == node.links.end() ? 0 : 1) + range_links ||
          node.outputs.size() != 1 || !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
          !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
          !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
          !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty())
      {
        return false;
      }
      continue;
    }












    /* The three from-color4 converts validate through registered hooks in
     * lower_color4_adapters.cpp and never reach this branch; it stays for
     * convert_vector4_color4, whose has_native_w admission is a neighbor
     * check on arbitrary vector4 producers through the shared vector4
     * predicate surface. */
    if (node.nodedef == convert_color4_vector2_id || node.nodedef == convert_color4_vector3_id ||
        node.nodedef == convert_color4_vector4_id || node.nodedef == convert_vector4_color4_id)
    {
      const auto input = node.links.find("in");
      const auto literal_color4 = node.float4_inputs.find("in");
      const auto literal_vector4 = node.vector4_inputs.find("in");
      const auto output = node.outputs.find("out");
      const bool from_color4 = node.nodedef == convert_color4_vector2_id ||
                               node.nodedef == convert_color4_vector3_id ||
                               node.nodedef == convert_color4_vector4_id;
      const Type input_type = from_color4 ? Type::Color4 : Type::Vector4;
      const Type output_type = node.nodedef == convert_color4_vector2_id ? Type::Vector2 :
                               node.nodedef == convert_color4_vector3_id ? Type::Vector3 :
                               node.nodedef == convert_color4_vector4_id ? Type::Vector4 :
                                                                           Type::Color4;
      const bool has_link = input != node.links.end();
      const bool has_literal = from_color4 ? literal_color4 != node.float4_inputs.end() :
                                             literal_vector4 != node.vector4_inputs.end();
      const Node &source = has_link ? *nodes_by_name->at(input->second.source_node) : node;
      const bool has_native_w =
          source.nodedef == constant_vector4_id || source.nodedef == image_vector4_id ||
          source.nodedef == convert_vector3_vector4_id ||
          source.nodedef == convert_color3_vector4_id ||
          source.nodedef == convert_vector2_vector4_id ||
          source.nodedef == convert_color4_vector4_id ||
          source.nodedef == convert_float_vector4_id ||
          source.nodedef == convert_boolean_vector4_id ||
          source.nodedef == convert_integer_vector4_id ||
          vector4_smoothstep_type(source.nodedef, nullptr) ||
          is_linear_range_vector4(source.nodedef) || is_contrast_vector4(source.nodedef) ||
          is_vector4_math_or_clamp(source.nodedef) || source.nodedef == normalize_vector4_id ||
          is_vector4_ramp(source.nodedef) || is_vector4_split(source.nodedef) ||
          is_vector4_ramp4(source.nodedef) || is_vector4_conditional(source.nodedef) ||
          (is_boolean_predicate_conditional(source.nodedef) &&
           boolean_predicate_conditional_output_type(source.nodedef) == Type::Vector4) ||
          (is_integer_predicate_conditional(source.nodedef) &&
           integer_predicate_conditional_output_type(source.nodedef) == Type::Vector4) ||
          is_vector4_combine(source.nodedef) ||
          /* lower() builds a real .W for both of these, so
           * extracting index 3 from them is sound. mix is a
           * genuine lerp on W (background.w + (mix.w -
           * background.w) * factor), not a defaulted
           * channel. Derived from what lower() actually
           * constructs, not from names. */
          is_mix(source.nodedef) || switch_output_type(source.nodedef) == Type::Vector4 ||
          is_transformmatrix_vector4(source.nodedef) ||
          (value_dot_type(source.nodedef, nullptr) && source.links.empty());
      if (has_link == has_literal || (!from_color4 && !has_native_w && !has_literal) ||
          (has_link && !validate_link(input->second, input_type, *nodes_by_name)) ||
          (literal_color4 != node.float4_inputs.end() && !finite_value(literal_color4->second)) ||
          (literal_vector4 != node.vector4_inputs.end() &&
           !finite_value(literal_vector4->second)) ||
          output == node.outputs.end() || output->second != output_type ||
          node.links.size() != size_t(has_link) || node.outputs.size() != 1 ||
          !node.inputs.empty() || !node.int_inputs.empty() || !node.color3_inputs.empty() ||
          node.float4_inputs.size() != size_t(from_color4 && has_literal) ||
          !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
          node.vector4_inputs.size() != size_t(!from_color4 && has_literal) ||
          !node.string_inputs.empty() || !node.asset_inputs.empty())
      {
        return false;
      }
      continue;
    }
    /* ND_extract_vector4 registers in lower_extract.cpp with a NULL validate
     * hook: this branch STAYS because its index-3 admission is a has_native_w
     * neighbor check on arbitrary vector4 producers through the shared vector4
     * predicate surface (switch_output_type, the conditional output-type maps,
     * is_vector4_math_or_clamp and their callees), which spans several families
     * and stays in this file -- the same deviation as separate4_vector4 and
     * convert_vector4_color4. Create/connect/resolve dispatch through the
     * registry. */
    if (node.nodedef == extract_vector4_id) {
      const auto index = node.int_inputs.find("index");
      const auto input_link = node.links.find("in");
      const auto input = node.vector4_inputs.find("in");
      const auto output = node.outputs.find("out");
      const Node &source = input_link == node.links.end() ?
                               node :
                               *nodes_by_name->at(input_link->second.source_node);
      const bool has_native_w =
          source.nodedef == constant_vector4_id || input != node.vector4_inputs.end() ||
          source.nodedef == image_vector4_id || source.nodedef == convert_vector3_vector4_id ||
          source.nodedef == convert_color3_vector4_id ||
          source.nodedef == convert_vector2_vector4_id ||
          source.nodedef == convert_color4_vector4_id ||
          source.nodedef == convert_float_vector4_id ||
          source.nodedef == convert_boolean_vector4_id ||
          source.nodedef == convert_integer_vector4_id ||
          vector4_smoothstep_type(source.nodedef, nullptr) ||
          is_linear_range_vector4(source.nodedef) || is_contrast_vector4(source.nodedef) ||
          is_vector4_math_or_clamp(source.nodedef) || source.nodedef == normalize_vector4_id ||
          source.nodedef == blur_vector4_id ||
          /* Both lower to an AttributeNode, and
           * lowered_vector4_w_output() already returns its
           * real "Alpha" output for them -- so index 3 is a
           * genuine channel here, not a defaulted one. Only
           * validate() was missing them, which rejected the
           * oracle's own component pass and left the two
           * nodes unmeasurable. Verified against what lower()
           * constructs, per the rule this list is built on. */
          source.nodedef == geompropvalue_vector4_id ||
          source.nodedef == usd_primvar_reader_vector4_id ||
          /* Same shape as the two above, and verified the
           * same way. lower() builds a real ".W" companion
           * for EVERY vector4 noise and fractal: the
           * is_color4 || is_vector4 branch emplaces
           * `<name>.W` either as the fractal's
           * ".W.amplitude" MathNode or, for plain noise, as
           * a ".W" pivot add. lowered_vector4_w_output()
           * already returns it for
           * native_noise_or_fractal_output_type() ==
           * Vector4. Only validate() was missing them.
           *
           * What that cost: ND_convert_vector4_surfaceshader
           * builds an internal ND_extract_vector4 for its
           * opacity, so the terminal itself was refused --
           * "MaterialX node '_det_surface.opacity'
           * (ND_extract_vector4) was rejected by validate()".
           * All 8 vector4 noise/fractal nodes were therefore
           * unreachable by the value oracle, while the SAME
           * nodes lowered fine with any node in between,
           * because then the extract's source was that node
           * instead. Measured 2026-09-16 by the consumption
           * sweep, which flagged exactly those 8 as ODD. */
          native_noise_or_fractal_output_type(source.nodedef) == Type::Vector4 ||
          is_vector4_ramp(source.nodedef) || is_vector4_split(source.nodedef) ||
          is_vector4_ramp4(source.nodedef) || is_vector4_conditional(source.nodedef) ||
          (is_boolean_predicate_conditional(source.nodedef) &&
           boolean_predicate_conditional_output_type(source.nodedef) == Type::Vector4) ||
          (is_integer_predicate_conditional(source.nodedef) &&
           integer_predicate_conditional_output_type(source.nodedef) == Type::Vector4) ||
          is_vector4_combine(source.nodedef) ||
          /* lower() builds a real .W for both of these, so
           * extracting index 3 from them is sound. mix is a
           * genuine lerp on W (background.w + (mix.w -
           * background.w) * factor), not a defaulted
           * channel. Derived from what lower() actually
           * constructs, not from names. */
          is_mix(source.nodedef) || switch_output_type(source.nodedef) == Type::Vector4 ||
          is_transformmatrix_vector4(source.nodedef) ||
          (value_dot_type(source.nodedef, nullptr) && source.links.empty());
      if (index == node.int_inputs.end() || index->second < 0 || index->second > 3 ||
          (index != node.int_inputs.end() && index->second == 3 && !has_native_w) ||
          (input == node.vector4_inputs.end()) == (input_link == node.links.end()) ||
          (input != node.vector4_inputs.end() && !finite_value(input->second)) ||
          (input_link != node.links.end() &&
           !validate_link(input_link->second, Type::Vector4, *nodes_by_name)) ||
          output == node.outputs.end() || output->second != Type::Float ||
          node.int_inputs.size() != 1 ||
          node.links.size() != size_t(input_link != node.links.end()) ||
          node.vector4_inputs.size() != size_t(input != node.vector4_inputs.end()) ||
          node.outputs.size() != 1 || !node.inputs.empty() || !node.color3_inputs.empty() ||
          !node.float4_inputs.empty() || !node.vector2_inputs.empty() ||
          !node.vector3_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty())
      {
        return false;
      }
      continue;
    }

    NodeMix unused_mix_type;
    if (NodeMathType unused; color_binary_component_math_type(node.nodedef, &unused)) {
      const bool scalar_second = color_binary_component_math_uses_scalar_second(node.nodedef);
      const bool invert = node.nodedef == invert_color3_id;
      const char *first_name = invert ? "amount" : "in1";
      const char *second_name = invert ? "in" : "in2";
      const bool first_literal = node.color3_inputs.contains(first_name);
      const bool first_link = node.links.contains(first_name);
      const bool second_literal = scalar_second ? node.inputs.contains(second_name) :
                                                  node.color3_inputs.contains(second_name);
      const bool second_link = node.links.contains(second_name);
      if (first_literal == first_link || second_literal == second_link ||
          (first_literal && !finite_value(node.color3_inputs.at(first_name))) ||
          (first_link &&
           !validate_link(node.links.at(first_name), Type::Color3, *nodes_by_name)) ||
          (second_literal &&
           (scalar_second ? !std::isfinite(node.inputs.at(second_name)) :
                            !finite_value(node.color3_inputs.at(second_name)))) ||
          (second_link &&
           !(scalar_second ?
                 validate_finite_float_link(node.links.at(second_name), *nodes_by_name) :
                 validate_link(node.links.at(second_name), Type::Color3, *nodes_by_name))) ||
          node.links.size() + node.inputs.size() + node.color3_inputs.size() != 2 ||
          node.outputs.size() != 1 || node.outputs.at("out") != Type::Color3 ||
          !node.int_inputs.empty() || !node.vector2_inputs.empty() ||
          !node.vector3_inputs.empty() || !node.float4_inputs.empty() ||
          !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
          !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty())
        return false;
      continue;
    }
    if (node.nodedef == clamp_color3_id || node.nodedef == clamp_color3fa_id) {
      const bool scalar_bounds = node.nodedef == clamp_color3fa_id;
      const auto finite = [](const float3 &value) {
        return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
      };
      for (const char *name : {"in", "low", "high"}) {
        const bool scalar = scalar_bounds && string(name) != "in";
        const bool literal = scalar ? node.inputs.contains(name) :
                                      node.color3_inputs.contains(name);
        const bool linked = node.links.contains(name);
        if (literal == linked ||
            (literal && !(scalar ? std::isfinite(node.inputs.at(name)) :
                                   finite(node.color3_inputs.at(name)))) ||
            (linked &&
             !(scalar ? validate_finite_float_link(node.links.at(name), *nodes_by_name) :
                        validate_link(node.links.at(name), Type::Color3, *nodes_by_name))))
        {
          return false;
        }
      }
      if (node.inputs.size() + node.color3_inputs.size() + node.links.size() != 3 ||
          node.outputs.size() != 1 || !node.outputs.contains("out") ||
          node.outputs.at("out") != Type::Color3 || !node.int_inputs.empty() ||
          !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
          !node.float4_inputs.empty() || !node.vector4_inputs.empty() ||
          !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
          !node.string_inputs.empty() || !node.asset_inputs.empty())
        return false;
      /* MaterialX clamp requires ordered bounds. Literal ordering is decidable here;
       * linked ordering belongs to the authored defined domain, never guessed. */
      if (!node.links.contains("low") && !node.links.contains("high")) {
        const float3 low = scalar_bounds ? make_float3(node.inputs.at("low")) :
                                           node.color3_inputs.at("low");
        const float3 high = scalar_bounds ? make_float3(node.inputs.at("high")) :
                                            node.color3_inputs.at("high");
        if (low.x > high.x || low.y > high.y || low.z > high.z)
          return false;
      }
      continue;
    }
    if (is_safepower_color3(node.nodedef)) {
      const bool scalar_exponent = safepower_color3_uses_scalar_exponent(node.nodedef);
      const auto finite_color = [](const float3 &value) {
        return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
      };
      const bool first_literal = node.color3_inputs.contains("in1");
      const bool first_link = node.links.contains("in1");
      const bool second_literal = scalar_exponent ? node.inputs.contains("in2") :
                                                    node.color3_inputs.contains("in2");
      const bool second_link = node.links.contains("in2");
      if (first_literal == first_link || second_literal == second_link ||
          (first_literal && !finite_color(node.color3_inputs.at("in1"))) ||
          (first_link && !validate_link(node.links.at("in1"), Type::Color3, *nodes_by_name)) ||
          (second_literal && (scalar_exponent ? !std::isfinite(node.inputs.at("in2")) :
                                                !finite_color(node.color3_inputs.at("in2")))) ||
          (second_link &&
           !(scalar_exponent ?
                 validate_finite_float_link(node.links.at("in2"), *nodes_by_name) :
                 validate_link(node.links.at("in2"), Type::Color3, *nodes_by_name))) ||
          node.links.size() + node.inputs.size() + node.color3_inputs.size() != 2 ||
          node.outputs.size() != 1 || node.outputs.at("out") != Type::Color3)
      {
        return false;
      }
      continue;
    }
    if (color_scalar_mix_type(node.nodedef, &unused_mix_type)) {
      const bool color_literal = node.color3_inputs.contains("in1");
      const bool color_link = node.links.contains("in1");
      const bool scalar_literal = node.inputs.contains("in2");
      const bool scalar_link = node.links.contains("in2");
      const auto output = node.outputs.find("out");
      if (color_literal == color_link || scalar_literal == scalar_link ||
          (color_literal && !finite_value(node.color3_inputs.at("in1"))) ||
          (color_link && !validate_link(node.links.at("in1"), Type::Color3, *nodes_by_name)) ||
          (scalar_literal && !std::isfinite(node.inputs.at("in2"))) ||
          (scalar_link && !validate_finite_float_link(node.links.at("in2"), *nodes_by_name)) ||
          output == node.outputs.end() || output->second != Type::Color3 ||
          node.links.size() + node.inputs.size() + node.color3_inputs.size() != 2 ||
          !node.int_inputs.empty() || !node.vector2_inputs.empty() ||
          !node.vector3_inputs.empty() || !node.float4_inputs.empty() ||
          !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
          !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty())
      {
        return false;
      }
      continue;
    }
    if (node.nodedef == invert_color3fa_id) {
      const auto finite_color = [](const float3 &value) {
        return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
      };
      const bool amount_literal = node.inputs.contains("amount");
      const bool amount_link = node.links.contains("amount");
      const bool input_literal = node.color3_inputs.contains("in");
      const bool input_link = node.links.contains("in");
      if (amount_literal == amount_link || input_literal == input_link ||
          (amount_literal && !std::isfinite(node.inputs.at("amount"))) ||
          (amount_link && !validate_finite_float_link(node.links.at("amount"), *nodes_by_name)) ||
          (input_literal && !finite_color(node.color3_inputs.at("in"))) ||
          (input_link && !validate_link(node.links.at("in"), Type::Color3, *nodes_by_name)) ||
          node.links.size() + node.inputs.size() + node.color3_inputs.size() != 2 ||
          node.outputs.size() != 1 || node.outputs.at("out") != Type::Color3)
      {
        return false;
      }
      continue;
    }
    if (color_mix_type(node.nodedef, &unused_mix_type)) {
      const bool is_invert = node.nodedef == invert_color3_id;
      const char *first_name = is_invert ? "amount" : "in1";
      const char *second_name = is_invert ? "in" : "in2";
      const auto output = node.outputs.find("out");
      /* An operand may be a LITERAL or a connection. Requiring a link for both
       * made ND_divide_color3 / ND_multiply_color3 unlowerable whenever their
       * operands were authored as plain values, while the vector3 equivalents
       * lowered and round-tripped exactly on identical values. */
      const auto operand_ok = [&](const char *name) {
        if (const auto link = node.links.find(name); link != node.links.end()) {
          return validate_link(link->second, Type::Color3, *nodes_by_name);
        }
        /* finite_float3 matters now that literals are admitted at all: every
         * sibling literal read in this function checks it, and without it a USD
         * author can put inf/nan straight into a MixNode colour socket. That
         * was unreachable while a literal in1 was rejected outright. */
        const auto value = node.color3_inputs.find(name);
        return value != node.color3_inputs.end() && finite_float3(value->second);
      };
      if (!operand_ok(first_name) || !operand_ok(second_name) || output == node.outputs.end() ||
          output->second != Type::Color3)
      {
        return false;
      }
      continue;
    }


    if (NodeMathType unused; color_unary_math_type(node.nodedef, &unused)) {
      const auto input = node.color3_inputs.find("in");
      const auto input_link = node.links.find("in");
      if ((input == node.color3_inputs.end()) == (input_link == node.links.end()) ||
          (input != node.color3_inputs.end() && !finite_float3(input->second)) ||
          (input_link != node.links.end() &&
           !validate_link(input_link->second, Type::Color3, *nodes_by_name)) ||
          node.links.size() != size_t(input_link != node.links.end()) ||
          node.color3_inputs.size() != size_t(input != node.color3_inputs.end()) ||
          node.outputs.size() != 1 || node.outputs.at("out") != Type::Color3 ||
          !node.inputs.empty() || !node.int_inputs.empty() || !node.float4_inputs.empty() ||
          !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
          !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
          !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty())
      {
        return false;
      }
      continue;
    }



    if (node.nodedef == clamp_vector2_id || node.nodedef == clamp_vector2fa_id ||
        node.nodedef == clamp_vector3_id || node.nodedef == clamp_vector3fa_id)
    {
      const bool vector2 = node.nodedef == clamp_vector2_id || node.nodedef == clamp_vector2fa_id;
      const bool scalar_bounds = node.nodedef == clamp_vector2fa_id ||
                                 node.nodedef == clamp_vector3fa_id;
      const Type vector_type = vector2 ? Type::Vector2 : Type::Vector3;
      const auto finite2 = [](const float2 &v) {
        return std::isfinite(v.x) && std::isfinite(v.y);
      };
      const auto finite3 = [](const float3 &v) {
        return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
      };
      for (const char *name : {"in", "low", "high"}) {
        const bool scalar = scalar_bounds && string(name) != "in";
        const bool literal = scalar ? node.inputs.contains(name) :
                                      (vector2 ? node.vector2_inputs.contains(name) :
                                                 node.vector3_inputs.contains(name));
        const bool linked = node.links.contains(name);
        const bool finite_literal = !literal ||
                                    (scalar ? std::isfinite(node.inputs.at(name)) :
                                              (vector2 ? finite2(node.vector2_inputs.at(name)) :
                                                         finite3(node.vector3_inputs.at(name))));
        const bool valid_link =
            !linked || (scalar ? validate_finite_float_link(node.links.at(name), *nodes_by_name) :
                                 validate_link(node.links.at(name), vector_type, *nodes_by_name));
        if (literal == linked || !finite_literal || !valid_link)
          return false;
      }
      const size_t vector_count = node.vector2_inputs.size() + node.vector3_inputs.size();
      if (node.inputs.size() + vector_count + node.links.size() != 3 || node.outputs.size() != 1 ||
          !node.outputs.contains("out") || node.outputs.at("out") != vector_type ||
          !node.int_inputs.empty() || !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
          !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
          !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty() || (vector2 && !node.vector3_inputs.empty()) ||
          (!vector2 && !node.vector2_inputs.empty()))
        return false;
      if (!node.links.contains("low") && !node.links.contains("high")) {
        if (scalar_bounds) {
          if (node.inputs.at("low") > node.inputs.at("high"))
            return false;
        }
        else if (vector2) {
          const float2 &lo = node.vector2_inputs.at("low"), &hi = node.vector2_inputs.at("high");
          if (lo.x > hi.x || lo.y > hi.y)
            return false;
        }
        else {
          const float3 &lo = node.vector3_inputs.at("low"), &hi = node.vector3_inputs.at("high");
          if (lo.x > hi.x || lo.y > hi.y || lo.z > hi.z)
            return false;
        }
      }
      continue;
    }
    if (node.nodedef == roughness_anisotropy_id || node.nodedef == glossiness_anisotropy_id) {
      /* See roughness_anisotropy_id's declaration comment above for the real
       * nodedefs/reference implementations this validates against. */
      const char *first_name = node.nodedef == glossiness_anisotropy_id ? "glossiness" :
                                                                          "roughness";
      bool ok = true;
      for (const char *name : {first_name, "anisotropy"}) {
        const bool has_value = node.inputs.find(name) != node.inputs.end();
        const bool has_link = node.links.find(name) != node.links.end();
        if (has_value == has_link || (has_value && !std::isfinite(node.inputs.at(name))) ||
            (has_link && !validate_link(node.links.at(name), Type::Float, *nodes_by_name)))
        {
          ok = false;
          break;
        }
      }
      if (!ok || node.outputs.size() != 1 || node.outputs.at("out") != Type::Vector2 ||
          node.links.size() + node.inputs.size() != 2 || !node.int_inputs.empty() ||
          !node.color3_inputs.empty() || !node.vector2_inputs.empty() ||
          !node.vector3_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty())
        return false;
      continue;
    }
    if (node.nodedef == open_pbr_anisotropy_id) {
      const auto valid_float_input = [&](const char *name) {
        const bool has_value = node.inputs.find(name) != node.inputs.end();
        const bool has_link = node.links.find(name) != node.links.end();
        return has_value != has_link &&
               (has_value ? std::isfinite(node.inputs.at(name)) :
                            validate_link(node.links.at(name), Type::Float, *nodes_by_name));
      };
      if (!valid_float_input("roughness") || !valid_float_input("anisotropy") ||
          node.outputs.size() != 1 || node.outputs.at("out") != Type::Vector2 ||
          node.links.size() + node.inputs.size() != 2 || !node.int_inputs.empty() ||
          !node.color3_inputs.empty() || !node.vector2_inputs.empty() ||
          !node.vector3_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty())
      {
        return false;
      }
      continue;
    }
    if (node.nodedef == blackbody_id) {
      const bool has_value = node.inputs.find("temperature") != node.inputs.end();
      const bool has_link = node.links.find("temperature") != node.links.end();
      if (has_value == has_link || (has_value && !std::isfinite(node.inputs.at("temperature"))) ||
          (has_link &&
           !validate_link(node.links.at("temperature"), Type::Float, *nodes_by_name)) ||
          node.outputs.size() != 1 || node.outputs.at("out") != Type::Color3 ||
          node.links.size() + node.inputs.size() != 1 || !node.int_inputs.empty() ||
          !node.color3_inputs.empty() || !node.vector2_inputs.empty() ||
          !node.vector3_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty())
      {
        return false;
      }
      continue;
    }
    if (node.nodedef == roughness_dual_id) {
      /* See roughness_dual_id's declaration comment above for the real
       * nodedef/reference implementation this validates against. */
      const bool has_value = node.vector2_inputs.find("roughness") != node.vector2_inputs.end();
      const bool has_link = node.links.find("roughness") != node.links.end();
      if (has_value == has_link ||
          (has_value && (!std::isfinite(node.vector2_inputs.at("roughness").x) ||
                         !std::isfinite(node.vector2_inputs.at("roughness").y))) ||
          (has_link && !validate_link(node.links.at("roughness"), Type::Vector2, *nodes_by_name)))
      {
        return false;
      }
      if (node.outputs.size() != 1 || node.outputs.at("out") != Type::Vector2 ||
          node.links.size() + node.vector2_inputs.size() != 1 || !node.inputs.empty() ||
          !node.int_inputs.empty() || !node.color3_inputs.empty() ||
          !node.vector3_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty())
        return false;
      continue;
    }
    if (node.nodedef == chiang_hair_absorption_from_color_id) {
      const bool color_value = node.color3_inputs.contains("color");
      const bool color_link = node.links.contains("color");
      const bool beta_value = node.inputs.contains("azimuthal_roughness");
      const bool beta_link = node.links.contains("azimuthal_roughness");
      if (color_value == color_link || beta_value == beta_link ||
          (color_value && !finite_value(node.color3_inputs.at("color"))) ||
          (beta_value && !std::isfinite(node.inputs.at("azimuthal_roughness"))) ||
          (color_link && !validate_link(node.links.at("color"), Type::Color3, *nodes_by_name)) ||
          (beta_link &&
           !validate_link(node.links.at("azimuthal_roughness"), Type::Float, *nodes_by_name)) ||
          node.outputs.size() != 1 || !node.outputs.contains("absorption") ||
          node.outputs.at("absorption") != Type::Vector3 ||
          node.links.size() + node.color3_inputs.size() + node.inputs.size() != 2 ||
          !node.int_inputs.empty() || !node.float4_inputs.empty() ||
          !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
          !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
          !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty())
      {
        return false;
      }
      continue;
    }
    if (node.nodedef == artistic_ior_id) {
      const bool reflectivity_value = node.color3_inputs.contains("reflectivity");
      const bool reflectivity_link = node.links.contains("reflectivity");
      const bool edge_value = node.color3_inputs.contains("edge_color");
      const bool edge_link = node.links.contains("edge_color");
      if (reflectivity_value == reflectivity_link || edge_value == edge_link ||
          (reflectivity_value && !finite_value(node.color3_inputs.at("reflectivity"))) ||
          (edge_value && !finite_value(node.color3_inputs.at("edge_color"))) ||
          (reflectivity_link &&
           !validate_link(node.links.at("reflectivity"), Type::Color3, *nodes_by_name)) ||
          (edge_link &&
           !validate_link(node.links.at("edge_color"), Type::Color3, *nodes_by_name)) ||
          node.outputs.size() != 2 || !node.outputs.contains("ior") ||
          !node.outputs.contains("extinction") || node.outputs.at("ior") != Type::Color3 ||
          node.outputs.at("extinction") != Type::Color3 ||
          node.links.size() + node.color3_inputs.size() != 2 || !node.inputs.empty() ||
          !node.int_inputs.empty() || !node.float4_inputs.empty() ||
          !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
          !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
          !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty())
      {
        return false;
      }
      continue;
    }
    if (node.nodedef == deon_hair_absorption_from_melanin_id) {
      const auto valid_float = [&](const char *name) {
        const bool has_value = node.inputs.contains(name);
        const bool has_link = node.links.contains(name);
        return has_value != has_link &&
               (has_value ? std::isfinite(node.inputs.at(name)) :
                            validate_link(node.links.at(name), Type::Float, *nodes_by_name));
      };
      const auto valid_color = [&](const char *name) {
        const bool has_value = node.color3_inputs.contains(name);
        const bool has_link = node.links.contains(name);
        return has_value != has_link &&
               (has_value ? finite_value(node.color3_inputs.at(name)) :
                            validate_link(node.links.at(name), Type::Color3, *nodes_by_name));
      };
      if (!valid_float("melanin_concentration") || !valid_float("melanin_redness") ||
          !valid_color("eumelanin_color") || !valid_color("pheomelanin_color") ||
          node.outputs.size() != 1 || !node.outputs.contains("absorption") ||
          node.outputs.at("absorption") != Type::Vector3 ||
          node.links.size() + node.inputs.size() + node.color3_inputs.size() != 4 ||
          !node.int_inputs.empty() || !node.float4_inputs.empty() ||
          !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
          !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
          !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty())
      {
        return false;
      }
      continue;
    }
    if (node.nodedef == chiang_hair_roughness_id) {
      const auto valid_float = [&](const char *name) {
        const bool has_value = node.inputs.contains(name);
        const bool has_link = node.links.contains(name);
        return has_value != has_link &&
               (has_value ? std::isfinite(node.inputs.at(name)) :
                            validate_link(node.links.at(name), Type::Float, *nodes_by_name));
      };
      if (!valid_float("longitudinal") || !valid_float("azimuthal") || !valid_float("scale_TT") ||
          !valid_float("scale_TRT") || node.outputs.size() != 3 ||
          !node.outputs.contains("roughness_R") || !node.outputs.contains("roughness_TT") ||
          !node.outputs.contains("roughness_TRT") ||
          node.outputs.at("roughness_R") != Type::Vector2 ||
          node.outputs.at("roughness_TT") != Type::Vector2 ||
          node.outputs.at("roughness_TRT") != Type::Vector2 ||
          node.links.size() + node.inputs.size() != 4 || !node.int_inputs.empty() ||
          !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
          !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
          !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
          !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty())
      {
        return false;
      }
      continue;
    }
    if (NodeMathType unused; vector2_binary_component_math_type(node.nodedef, &unused) ||
                             is_safepower_vector2(node.nodedef))
    {
      const bool scalar_second = vector2_binary_component_math_uses_scalar_second(node.nodedef) ||
                                 safepower_vector2_uses_scalar_second(node.nodedef);
      const bool first_value = node.vector2_inputs.find("in1") != node.vector2_inputs.end();
      const bool first_link = node.links.find("in1") != node.links.end();
      const bool second_value = scalar_second ?
                                    node.inputs.find("in2") != node.inputs.end() :
                                    node.vector2_inputs.find("in2") != node.vector2_inputs.end();
      const bool second_link = node.links.find("in2") != node.links.end();
      const auto finite_vector2 = [&](const char *name) {
        const auto value = node.vector2_inputs.find(name);
        return value == node.vector2_inputs.end() ||
               (std::isfinite(value->second.x) && std::isfinite(value->second.y));
      };
      if (first_value == first_link || second_value == second_link || !finite_vector2("in1") ||
          (!scalar_second && !finite_vector2("in2")) ||
          (scalar_second && second_value && !std::isfinite(node.inputs.at("in2"))) ||
          (first_link && !validate_link(node.links.at("in1"), Type::Vector2, *nodes_by_name)) ||
          (second_link && !validate_link(node.links.at("in2"),
                                         scalar_second ? Type::Float : Type::Vector2,
                                         *nodes_by_name)) ||
          node.outputs.size() != 1 || node.outputs.at("out") != Type::Vector2 ||
          node.links.size() + node.vector2_inputs.size() + node.inputs.size() != 2 ||
          !node.int_inputs.empty() || !node.color3_inputs.empty() ||
          !node.vector3_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty())
        return false;
      continue;
    }
    if (NodeMathType unused; vector3_binary_component_math_type(node.nodedef, &unused) ||
                             is_safepower_vector3(node.nodedef))
    {
      const bool scalar_second = vector3_binary_component_math_uses_scalar_second(node.nodedef) ||
                                 safepower_vector3_uses_scalar_second(node.nodedef);
      const bool first_value = node.vector3_inputs.find("in1") != node.vector3_inputs.end();
      const bool first_link = node.links.find("in1") != node.links.end();
      const bool second_value = scalar_second ?
                                    node.inputs.find("in2") != node.inputs.end() :
                                    node.vector3_inputs.find("in2") != node.vector3_inputs.end();
      const bool second_link = node.links.find("in2") != node.links.end();
      const auto finite_vector3 = [&](const char *name) {
        const auto value = node.vector3_inputs.find(name);
        return value == node.vector3_inputs.end() ||
               (std::isfinite(value->second.x) && std::isfinite(value->second.y) &&
                std::isfinite(value->second.z));
      };
      if (first_value == first_link || second_value == second_link || !finite_vector3("in1") ||
          (!scalar_second && !finite_vector3("in2")) ||
          (scalar_second && second_value && !std::isfinite(node.inputs.at("in2"))) ||
          (first_link && !validate_link(node.links.at("in1"), Type::Vector3, *nodes_by_name)) ||
          (second_link && !validate_link(node.links.at("in2"),
                                         scalar_second ? Type::Float : Type::Vector3,
                                         *nodes_by_name)) ||
          node.outputs.size() != 1 || node.outputs.at("out") != Type::Vector3 ||
          node.links.size() + node.vector3_inputs.size() + node.inputs.size() != 2 ||
          !node.int_inputs.empty() || !node.color3_inputs.empty() ||
          !node.vector2_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty())
        return false;
      continue;
    }
    if (bool scalar_amount; vector2_invert_type(node.nodedef, &scalar_amount)) {
      const bool input_value = node.vector2_inputs.find("in") != node.vector2_inputs.end();
      const bool input_link = node.links.find("in") != node.links.end();
      const bool amount_value = scalar_amount ? node.inputs.find("amount") != node.inputs.end() :
                                                node.vector2_inputs.find("amount") !=
                                                    node.vector2_inputs.end();
      const bool amount_link = node.links.find("amount") != node.links.end();
      if (input_value == input_link || amount_value == amount_link ||
          (input_link && !validate_link(node.links.at("in"), Type::Vector2, *nodes_by_name)) ||
          (amount_link && !validate_link(node.links.at("amount"),
                                         scalar_amount ? Type::Float : Type::Vector2,
                                         *nodes_by_name)) ||
          node.outputs.size() != 1 || node.outputs.at("out") != Type::Vector2 ||
          node.links.size() + node.vector2_inputs.size() + node.inputs.size() != 2 ||
          !node.int_inputs.empty() || !node.color3_inputs.empty() ||
          !node.vector3_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty())
        return false;
      continue;
    }
    if (bool scalar_amount; vector3_invert_type(node.nodedef, &scalar_amount)) {
      const bool input_value = node.vector3_inputs.find("in") != node.vector3_inputs.end();
      const bool input_link = node.links.find("in") != node.links.end();
      const bool amount_value = scalar_amount ? node.inputs.find("amount") != node.inputs.end() :
                                                node.vector3_inputs.find("amount") !=
                                                    node.vector3_inputs.end();
      const bool amount_link = node.links.find("amount") != node.links.end();
      if (input_value == input_link || amount_value == amount_link ||
          (input_link && !validate_link(node.links.at("in"), Type::Vector3, *nodes_by_name)) ||
          (amount_link && !validate_link(node.links.at("amount"),
                                         scalar_amount ? Type::Float : Type::Vector3,
                                         *nodes_by_name)) ||
          node.outputs.size() != 1 || node.outputs.at("out") != Type::Vector3 ||
          node.links.size() + node.vector3_inputs.size() + node.inputs.size() != 2 ||
          !node.int_inputs.empty() || !node.color3_inputs.empty() ||
          !node.vector2_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty())
        return false;
      continue;
    }
    if (bool scalar_edges; vector2_smoothstep_type(node.nodedef, &scalar_edges)) {
      const bool input_value = node.vector2_inputs.find("in") != node.vector2_inputs.end();
      const bool input_link = node.links.find("in") != node.links.end();
      bool valid_edges = false;
      if (scalar_edges) {
        const auto low = node.inputs.find("low"), high = node.inputs.find("high");
        valid_edges = low != node.inputs.end() && high != node.inputs.end() &&
                      std::isfinite(low->second) && std::isfinite(high->second) &&
                      low->second < high->second;
      }
      else {
        const auto low = node.vector2_inputs.find("low"), high = node.vector2_inputs.find("high");
        valid_edges = low != node.vector2_inputs.end() && high != node.vector2_inputs.end() &&
                      std::isfinite(low->second.x) && std::isfinite(low->second.y) &&
                      std::isfinite(high->second.x) && std::isfinite(high->second.y) &&
                      low->second.x < high->second.x && low->second.y < high->second.y;
      }
      if (input_value == input_link || !valid_edges ||
          (input_link && !validate_link(node.links.at("in"), Type::Vector2, *nodes_by_name)) ||
          node.outputs.size() != 1 || node.outputs.at("out") != Type::Vector2 ||
          node.links.size() + node.vector2_inputs.size() + node.inputs.size() != 3 ||
          !node.int_inputs.empty() || !node.color3_inputs.empty() ||
          !node.vector3_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty())
        return false;
      continue;
    }
    if (bool scalar_edges; vector3_smoothstep_type(node.nodedef, &scalar_edges)) {
      const bool input_value = node.vector3_inputs.find("in") != node.vector3_inputs.end();
      const bool input_link = node.links.find("in") != node.links.end();
      bool valid_edges = false;
      if (scalar_edges) {
        const auto low = node.inputs.find("low"), high = node.inputs.find("high");
        valid_edges = low != node.inputs.end() && high != node.inputs.end() &&
                      std::isfinite(low->second) && std::isfinite(high->second) &&
                      low->second < high->second;
      }
      else {
        const auto low = node.vector3_inputs.find("low"), high = node.vector3_inputs.find("high");
        valid_edges = low != node.vector3_inputs.end() && high != node.vector3_inputs.end() &&
                      std::isfinite(low->second.x) && std::isfinite(low->second.y) &&
                      std::isfinite(low->second.z) && std::isfinite(high->second.x) &&
                      std::isfinite(high->second.y) && std::isfinite(high->second.z) &&
                      low->second.x < high->second.x && low->second.y < high->second.y &&
                      low->second.z < high->second.z;
      }
      if (input_value == input_link || !valid_edges ||
          (input_link && !validate_link(node.links.at("in"), Type::Vector3, *nodes_by_name)) ||
          node.outputs.size() != 1 || node.outputs.at("out") != Type::Vector3 ||
          node.links.size() + node.vector3_inputs.size() + node.inputs.size() != 3 ||
          !node.int_inputs.empty() || !node.color3_inputs.empty() ||
          !node.vector2_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty())
        return false;
      continue;
    }
    if (NodeMathType unused; vector2_domain_math_type(node.nodedef, &unused)) {
      const bool has_value = node.vector2_inputs.find("in") != node.vector2_inputs.end();
      const bool has_link = node.links.find("in") != node.links.end();
      if (has_value == has_link ||
          (has_link && !validate_link(node.links.at("in"), Type::Vector2, *nodes_by_name)) ||
          node.outputs.size() != 1 || node.outputs.at("out") != Type::Vector2 ||
          node.links.size() + node.vector2_inputs.size() != 1 || !node.inputs.empty() ||
          !node.int_inputs.empty() || !node.color3_inputs.empty() ||
          !node.vector3_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty())
        return false;
      continue;
    }
    if (NodeMathType unused; vector3_domain_math_type(node.nodedef, &unused)) {
      const bool has_value = node.vector3_inputs.find("in") != node.vector3_inputs.end();
      const bool has_link = node.links.find("in") != node.links.end();
      if (has_value == has_link ||
          (has_link && !validate_link(node.links.at("in"), Type::Vector3, *nodes_by_name)) ||
          node.outputs.size() != 1 || node.outputs.at("out") != Type::Vector3 ||
          node.links.size() + node.vector3_inputs.size() != 1 || !node.inputs.empty() ||
          !node.int_inputs.empty() || !node.color3_inputs.empty() ||
          !node.vector2_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty())
        return false;
      continue;
    }
    if (NodeMathType unused; vector2_atan2_type(node.nodedef, &unused)) {
      for (const char *name : {"iny", "inx"}) {
        const bool has_value = node.vector2_inputs.find(name) != node.vector2_inputs.end();
        const bool has_link = node.links.find(name) != node.links.end();
        if (has_value == has_link ||
            (has_link && !validate_link(node.links.at(name), Type::Vector2, *nodes_by_name)))
          return false;
      }
      if (node.outputs.size() != 1 || node.outputs.at("out") != Type::Vector2 ||
          node.links.size() + node.vector2_inputs.size() != 2 || !node.inputs.empty() ||
          !node.int_inputs.empty() || !node.color3_inputs.empty() ||
          !node.vector3_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty())
        return false;
      continue;
    }
    if (NodeMathType unused; vector3_atan2_type(node.nodedef, &unused)) {
      for (const char *name : {"iny", "inx"}) {
        const bool has_value = node.vector3_inputs.find(name) != node.vector3_inputs.end();
        const bool has_link = node.links.find(name) != node.links.end();
        if (has_value == has_link ||
            (has_link && !validate_link(node.links.at(name), Type::Vector3, *nodes_by_name)))
          return false;
      }
      if (node.outputs.size() != 1 || node.outputs.at("out") != Type::Vector3 ||
          node.links.size() + node.vector3_inputs.size() != 2 || !node.inputs.empty() ||
          !node.int_inputs.empty() || !node.color3_inputs.empty() ||
          !node.vector2_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty())
        return false;
      continue;
    }
    NodeVectorMathType vector2_type;
    if (vector2_math_type(node.nodedef, &vector2_type)) {
      const bool unary = vector2_math_is_unary(node.nodedef);
      const bool scalar_second = vector2_math_uses_scalar_second(node.nodedef);
      const char *first_name = unary ? "in" : "in1";
      for (const char *input_name : {first_name, unary ? nullptr : "in2"}) {
        if (input_name == nullptr) {
          continue;
        }
        const bool has_value = scalar_second && string(input_name) == "in2" ?
                                   node.inputs.find(input_name) != node.inputs.end() :
                                   node.vector2_inputs.find(input_name) !=
                                       node.vector2_inputs.end();
        const bool has_link = node.links.find(input_name) != node.links.end();
        if (has_value == has_link ||
            (has_link &&
             !validate_link(node.links.at(input_name),
                            scalar_second && string(input_name) == "in2" ? Type::Float :
                                                                           Type::Vector2,
                            *nodes_by_name)))
          return false;
      }
      const size_t input_count = unary ? 1 : 2;
      const Type output_type = vector2_math_returns_float(node.nodedef) ? Type::Float :
                                                                          Type::Vector2;
      if (node.outputs.size() != 1 || node.outputs.at("out") != output_type ||
          node.links.size() + node.vector2_inputs.size() + node.inputs.size() != input_count ||
          (!scalar_second && !node.inputs.empty()) || (scalar_second && node.inputs.size() > 1) ||
          (node.nodedef == "ND_divide_vector2" &&
           node.vector2_inputs.find("in2") != node.vector2_inputs.end() &&
           (!std::isfinite(node.vector2_inputs.at("in2").x) ||
            !std::isfinite(node.vector2_inputs.at("in2").y))) ||
          !node.int_inputs.empty() || !node.color3_inputs.empty() ||
          !node.vector3_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty())
        return false;
      continue;
    }

    if (node.nodedef == facingratio_float_id) {
      const auto output = node.outputs.find("out");
      const auto view = node.links.find("viewdirection");
      const auto normal = node.links.find("normal");
      const auto view_value = node.vector3_inputs.find("viewdirection");
      const auto normal_value = node.vector3_inputs.find("normal");
      const auto faceforward = node.int_inputs.find("faceforward");
      const auto invert = node.int_inputs.find("invert");
      const auto faceforward_link = node.links.find("faceforward");
      const auto invert_link = node.links.find("invert");
      /* faceforward/invert: exact 0/1 literal XOR Boolean link (batch 10). */
      const auto boolean_ok = [&](const auto literal, const auto link) {
        return (literal == node.int_inputs.end()) != (link == node.links.end()) &&
               (literal == node.int_inputs.end() || literal->second == 0 ||
                literal->second == 1) &&
               (link == node.links.end() ||
                validate_link(link->second, Type::Boolean, *nodes_by_name));
      };
      if (output == node.outputs.end() || output->second != Type::Float ||
          (view == node.links.end()) == (view_value == node.vector3_inputs.end()) ||
          (normal == node.links.end()) == (normal_value == node.vector3_inputs.end()) ||
          (view != node.links.end() &&
           !validate_link(view->second, Type::Vector3, *nodes_by_name)) ||
          (normal != node.links.end() &&
           !validate_link(normal->second, Type::Vector3, *nodes_by_name)) ||
          !boolean_ok(faceforward, faceforward_link) || !boolean_ok(invert, invert_link) ||
          node.vector3_inputs.size() != size_t(view_value != node.vector3_inputs.end()) +
                                            size_t(normal_value != node.vector3_inputs.end()) ||
          node.links.size() != size_t(view != node.links.end()) +
                                   size_t(normal != node.links.end()) +
                                   size_t(faceforward_link != node.links.end()) +
                                   size_t(invert_link != node.links.end()) ||
          node.int_inputs.size() != size_t(faceforward != node.int_inputs.end()) +
                                        size_t(invert != node.int_inputs.end()) ||
          node.outputs.size() != 1 || !node.inputs.empty() || !node.color3_inputs.empty() ||
          !node.float4_inputs.empty() || !node.vector2_inputs.empty() ||
          !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
          !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty())
      {
        return false;
      }
      continue;
    }

    if (node.nodedef == gooch_shade_id) {
      const auto output = node.outputs.find("out");
      size_t colors = 0, vectors = 0, floats = 0, links = 0;
      for (const char *name :
           {"warm_color", "cool_color", "specular_intensity", "shininess", "light_direction"})
      {
        const string port(name);
        const bool color = port == "warm_color" || port == "cool_color";
        const bool vector = port == "light_direction";
        const bool linked = node.links.contains(name);
        const bool literal = color  ? node.color3_inputs.contains(name) :
                             vector ? node.vector3_inputs.contains(name) :
                                      node.inputs.contains(name);
        if (literal == linked)
          return false;
        if (linked) {
          if (!validate_link(node.links.at(name),
                             color  ? Type::Color3 :
                             vector ? Type::Vector3 :
                                      Type::Float,
                             *nodes_by_name))
            return false;
          links++;
        }
        else if (color) {
          if (!finite_float3(node.color3_inputs.at(name)))
            return false;
          colors++;
        }
        else if (vector) {
          if (!finite_value(node.vector3_inputs.at(name)))
            return false;
          vectors++;
        }
        else {
          if (!std::isfinite(node.inputs.at(name)))
            return false;
          floats++;
        }
      }
      if (output == node.outputs.end() || output->second != Type::Color3 ||
          node.outputs.size() != 1 || node.color3_inputs.size() != colors ||
          node.vector3_inputs.size() != vectors || node.inputs.size() != floats ||
          node.links.size() != links || !node.int_inputs.empty() || !node.float4_inputs.empty() ||
          !node.vector2_inputs.empty() || !node.vector4_inputs.empty() ||
          !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
          !node.string_inputs.empty() || !node.asset_inputs.empty())
        return false;
      continue;
    }






    if (node.nodedef == latlongimage_id) {
      const auto file = node.asset_inputs.find("file");
      const auto viewdir = node.links.find("viewdir");
      const bool viewdir_literal = node.vector3_inputs.contains("viewdir");
      const auto rotation = node.inputs.find("rotation");
      /* Batch 15: rotation is a finite literal XOR a float link. */
      const auto rotation_link = node.links.find("rotation");
      const bool rotation_linked = rotation_link != node.links.end();
      const auto default_color = node.color3_inputs.find("default");
      const auto output = node.outputs.find("out");
      if (file == node.asset_inputs.end() || file->second.empty() ||
          path_is_relative(file->second) || !path_is_file(file->second) ||
          path_file_size(file->second) == 0 || (viewdir != node.links.end()) == viewdir_literal ||
          (viewdir != node.links.end() &&
           !validate_link(viewdir->second, Type::Vector3, *nodes_by_name)) ||
          (rotation == node.inputs.end()) == !rotation_linked ||
          (rotation != node.inputs.end() && !std::isfinite(rotation->second)) ||
          (rotation_linked &&
           !validate_link(rotation_link->second, Type::Float, *nodes_by_name)) ||
          default_color == node.color3_inputs.end() || !finite_value(default_color->second) ||
          output == node.outputs.end() || output->second != Type::Color3 ||
          node.asset_inputs.size() != 1 || node.inputs.size() != size_t(!rotation_linked) ||
          node.color3_inputs.size() != 1 ||
          node.vector3_inputs.size() != size_t(viewdir_literal) ||
          node.links.size() != size_t(viewdir != node.links.end()) + size_t(rotation_linked) ||
          node.outputs.size() != 1 || !node.int_inputs.empty() || !node.float4_inputs.empty() ||
          !node.vector2_inputs.empty() || !node.vector4_inputs.empty() ||
          !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
          node.string_inputs.size() > 1)
      {
        return false;
      }
      /* Optional authored file colorspace (batch 17); nothing else. */
      if (const auto colorspace = node.string_inputs.find("colorspace");
          node.string_inputs.size() == 1 &&
          (colorspace == node.string_inputs.end() ||
           (colorspace->second != "raw" && colorspace->second != "srgb_texture" &&
            colorspace->second != "lin_rec709")))
      {
        return false;
      }
      continue;
    }






    /* The color4 members of this fused branch validate through registered
     * hooks in lower_color4_adapters.cpp and never reach it; the branch
     * stays for the three vector4 scalar converts. */





    if (node.nodedef == normalmap_float_id || node.nodedef == normalmap_vector2_id) {
      const auto scale = node.inputs.find("scale");
      const auto scale_vector = node.vector2_inputs.find("scale");
      const auto input_value = node.vector3_inputs.find("in");
      const auto input_link = node.links.find("in");
      /* Batch 43: a runtime float 'scale' (ND_normalmap_float only, e.g. a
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
          /* Batch 16: a non-uniform vector2 scale pre-scales a literal sample;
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
           !is_contrast_vector3(linked_source->second->nodedef) &&
           !is_linear_range_vector3(linked_source->second->nodedef) &&
           !is_vector_conditional(linked_source->second->nodedef) &&
           !is_vector3_ramp4(linked_source->second->nodedef) &&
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
      continue;
    }

    if (node.nodedef == heighttonormal_vector3_id) {
      const auto height = node.inputs.find("in");
      const auto height_link = node.links.find("in");
      const auto scale = node.inputs.find("scale");
      const auto scale_link = node.links.find("scale");
      const auto texcoord = node.vector2_inputs.find("texcoord");
      const auto texcoord_link = node.links.find("texcoord");
      const auto output = node.outputs.find("out");
      const bool connected = height_link != node.links.end();
      const auto linked_node = [&](const Link &link) -> const Node * {
        const auto found = nodes_by_name->find(link.source_node);
        return found == nodes_by_name->end() ? nullptr : found->second;
      };
      /* Batch 13 (b11x K2): a genuine literal ND_constant_float height has
       * zero spatial derivatives; lower() emits the exact flat result
       * (certified heighttonormal-linkedconstant-v1 candidate). */
      const Node *constant_height = connected ? linked_node(height_link->second) : nullptr;
      bool supported_connected_height =
          connected && constant_height && constant_height->nodedef == constant_float_id &&
          constant_height->links.empty() && constant_height->inputs.size() == 1 &&
          constant_height->inputs.contains("value") &&
          std::isfinite(constant_height->inputs.at("value")) &&
          validate_link(height_link->second, Type::Float, *nodes_by_name) &&
          texcoord_link != node.links.end() &&
          validate_link(texcoord_link->second, Type::Vector2, *nodes_by_name);
      if (connected && texcoord_link != node.links.end() &&
          validate_link(height_link->second, Type::Float, *nodes_by_name) &&
          validate_link(texcoord_link->second, Type::Vector2, *nodes_by_name))
      {
        const Node *fractal = linked_node(height_link->second);
        const auto is_uv0 = [&](const Node *uv) {
          return uv &&
                 ((uv->nodedef == texcoord_vector2_id && uv->int_inputs.size() == 1 &&
                   uv->int_inputs.contains("index") && uv->int_inputs.at("index") == 0) ||
                  (uv->nodedef == geompropvalue_vector2_id && uv->string_inputs.size() == 1 &&
                   uv->string_inputs.contains("geomprop") &&
                   uv->string_inputs.at("geomprop").empty() && uv->int_inputs.empty())) &&
                 uv->links.empty() && uv->inputs.empty() && uv->color3_inputs.empty() &&
                 uv->vector2_inputs.empty() && uv->vector3_inputs.empty() &&
                 fallback_maps_are_empty(*uv);
        };
        const bool uv0 = is_uv0(linked_node(texcoord_link->second));
        /* Batch 10 (heighttonormal-dynamic observer): height = one UV0
         * component through ND_extract_vector2. UVMap and SeparateXYZ both
         * have SVM derivative variants, so the kernel receives the exact
         * dual of the component. */
        if (fractal && fractal->nodedef == extract_vector2_id && uv0 &&
            fractal->links.size() == 1 && fractal->links.contains("in") &&
            fractal->int_inputs.size() == 1 && fractal->int_inputs.contains("index") &&
            (fractal->int_inputs.at("index") == 0 || fractal->int_inputs.at("index") == 1) &&
            fractal->inputs.empty() && fractal->vector2_inputs.empty() &&
            is_uv0(linked_node(fractal->links.at("in"))))
        {
          supported_connected_height = true;
        }
        if (fractal && fractal->nodedef == fractal3d_float_id &&
            fractal->links.contains("position") && fractal->links.size() == 1 &&
            fractal->inputs.contains("amplitude") && fractal->inputs.contains("lacunarity") &&
            fractal->inputs.contains("diminish") && fractal->int_inputs.contains("octaves") &&
            fractal->int_inputs.at("octaves") == 7 && uv0)
        {
          const Node *multiply = linked_node(fractal->links.at("position"));
          if (multiply && multiply->nodedef == "ND_multiply_vector3" &&
              multiply->links.contains("in1") && multiply->links.size() == 1 &&
              multiply->vector3_inputs.contains("in2") &&
              multiply->vector3_inputs.at("in2") == make_float3(18.0f))
          {
            const Node *position = linked_node(multiply->links.at("in1"));
            supported_connected_height = position && position->nodedef == position_vector3_id &&
                                         position->string_inputs.contains("space") &&
                                         position->string_inputs.at("space") == "object";
          }
        }
        if (fractal && fractal->nodedef == "ND_add_float" && fractal->links.size() == 2 &&
            fractal->links.contains("in1") && fractal->links.contains("in2") && uv0)
        {
          /* Amber's two connected scalar noise terms have a derivative-capable
           * native path through normalized 3D fBM, linear range, multiply, and
           * add. Keep all other connected heights fail-closed. */
          const auto supported_noise_term = [&](const Link &term_link) {
            const Node *multiply = linked_node(term_link);
            if (!multiply || multiply->nodedef != "ND_multiply_float" ||
                multiply->links.size() != 1 || !multiply->links.contains("in1") ||
                multiply->inputs.size() != 1 || !multiply->inputs.contains("in2") ||
                !std::isfinite(multiply->inputs.at("in2")))
            {
              return false;
            }
            const Node *noise = linked_node(multiply->links.at("in1"));
            if (!noise || noise->nodedef != unifiednoise3d_float_id ||
                !noise->int_inputs.contains("type") ||
                !noise->int_inputs.contains("clampoutput") || noise->int_inputs.at("type") != 3 ||
                noise->int_inputs.at("clampoutput") != 0 || noise->links.size() != 1 ||
                !noise->links.contains("position"))
            {
              return false;
            }
            const Node *position = linked_node(noise->links.at("position"));
            return position && position->nodedef == geompropvalue_vector3_id &&
                   position->string_inputs.contains("geomprop") &&
                   position->string_inputs.at("geomprop") == "rest" &&
                   has_typed_fallback(*position, Type::Vector3);
          };
          supported_connected_height = supported_noise_term(fractal->links.at("in1")) &&
                                       supported_noise_term(fractal->links.at("in2"));
        }
      }
      if ((height == node.inputs.end()) == !connected ||
          (height != node.inputs.end() && !std::isfinite(height->second)) ||
          (connected && !supported_connected_height) ||
          /* scale: finite literal XOR float link (batch 10). */
          (scale == node.inputs.end()) == (scale_link == node.links.end()) ||
          (scale != node.inputs.end() && !std::isfinite(scale->second)) ||
          (scale_link != node.links.end() &&
           !validate_link(scale_link->second, Type::Float, *nodes_by_name)) ||
          (texcoord == node.vector2_inputs.end()) == (texcoord_link == node.links.end()) ||
          (texcoord != node.vector2_inputs.end() && !finite_float2(texcoord->second)) ||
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
      continue;
    }



    NodeVectorMathType vector_type;
    if (vector_math_type(node.nodedef, &vector_type)) {
      if (node.nodedef == "ND_refract_vector3") {
        const auto valid_vector = [&](const char *name) {
          const bool has_link = node.links.find(name) != node.links.end();
          const bool has_value = node.vector3_inputs.find(name) != node.vector3_inputs.end();
          return has_link != has_value &&
                 (!has_link || validate_link(node.links.at(name), Type::Vector3, *nodes_by_name));
        };
        const bool has_scale_link = node.links.find("scale") != node.links.end();
        const auto scale = node.inputs.find("scale");
        const bool has_scale_value = scale != node.inputs.end();
        if (!valid_vector("in1") || !valid_vector("in2") || has_scale_link == has_scale_value ||
            (has_scale_link &&
             !validate_link(node.links.at("scale"), Type::Float, *nodes_by_name)) ||
            (has_scale_value && !std::isfinite(scale->second)) ||
            node.links.size() != size_t(node.links.contains("in1")) +
                                     size_t(node.links.contains("in2")) + size_t(has_scale_link) ||
            node.vector3_inputs.size() != size_t(node.vector3_inputs.contains("in1")) +
                                              size_t(node.vector3_inputs.contains("in2")) ||
            node.inputs.size() != size_t(has_scale_value) || node.outputs.size() != 1 ||
            node.outputs.at("out") != Type::Vector3 || !node.int_inputs.empty() ||
            !node.color3_inputs.empty() || !node.string_inputs.empty() ||
            !node.asset_inputs.empty())
        {
          return false;
        }
        continue;
      }
      const bool unary = vector_math_is_unary(node.nodedef);
      const bool scalar_second = vector_math_uses_scalar_second(node.nodedef);
      const char *first = unary ? "in" : "in1";
      const Type output_type = vector_math_returns_float(node.nodedef) ? Type::Float :
                                                                         Type::Vector3;
      const bool has_first_link = node.links.find(first) != node.links.end();
      const bool has_first_value = node.vector3_inputs.find(first) != node.vector3_inputs.end();
      const bool needs_second = !unary;
      const bool has_second_link = node.links.find("in2") != node.links.end();
      const bool has_second_value = scalar_second ? node.inputs.find("in2") != node.inputs.end() :
                                                    node.vector3_inputs.find("in2") !=
                                                        node.vector3_inputs.end();
      if (node.outputs.size() != 1 || node.outputs.at("out") != output_type ||
          has_first_link == has_first_value ||
          (needs_second && has_second_link == has_second_value) ||
          (!needs_second && (has_second_link || has_second_value)) ||
          (has_first_link &&
           !validate_link(node.links.at(first), Type::Vector3, *nodes_by_name)) ||
          (has_second_link && !validate_link(node.links.at("in2"),
                                             scalar_second ? Type::Float : Type::Vector3,
                                             *nodes_by_name)) ||
          node.links.size() != size_t(has_first_link) + size_t(has_second_link) ||
          node.vector3_inputs.size() !=
              size_t(has_first_value) + size_t(!scalar_second && has_second_value) ||
          node.inputs.size() != size_t(scalar_second && has_second_value) ||
          !node.int_inputs.empty() || !node.color3_inputs.empty() ||
          (node.nodedef == "ND_divide_vector3" && has_second_value &&
           (!std::isfinite(node.vector3_inputs.at("in2").x) ||
            !std::isfinite(node.vector3_inputs.at("in2").y) ||
            !std::isfinite(node.vector3_inputs.at("in2").z))) ||
          !node.string_inputs.empty() || !node.asset_inputs.empty())
        return false;
      continue;
    }

    if (node.nodedef == open_pbr_surface_id) {
      const auto output = node.outputs.find("out");
      const auto base_color = node.links.find("base_color");
      const auto base_weight = node.links.find("base_weight");
      const auto diffuse_roughness = node.links.find("base_diffuse_roughness");
      const auto metalness = node.links.find("base_metalness");
      const auto roughness = node.links.find("specular_roughness");
      const auto ior = node.links.find("specular_ior");
      const auto opacity = node.links.find("geometry_opacity");
      const auto emission_color = node.links.find("emission_color");
      const auto emission_luminance = node.links.find("emission_luminance");
      const auto normal = node.links.find("geometry_normal");
      const auto coat_normal = node.links.find("geometry_coat_normal");
      const auto coat_weight = node.links.find("coat_weight");
      const auto coat_color = node.links.find("coat_color");
      const auto coat_roughness = node.links.find("coat_roughness");
      const auto coat_ior = node.links.find("coat_ior");
      const auto fuzz_weight = node.links.find("fuzz_weight");
      const auto fuzz_color = node.links.find("fuzz_color");
      const auto fuzz_roughness = node.links.find("fuzz_roughness");
      if (output == node.outputs.end() || output->second != Type::SurfaceShader) {
        return false;
      }

      const bool has_base_color_value = node.color3_inputs.find("base_color") !=
                                        node.color3_inputs.end();
      const bool has_base_weight_value = node.inputs.find("base_weight") != node.inputs.end();
      const bool has_diffuse_roughness_value = node.inputs.find("base_diffuse_roughness") !=
                                               node.inputs.end();
      const bool has_metalness_value = node.inputs.find("base_metalness") != node.inputs.end();
      const bool has_roughness_value = node.inputs.find("specular_roughness") != node.inputs.end();
      const bool has_ior_value = node.inputs.find("specular_ior") != node.inputs.end();
      const bool has_opacity_value = node.inputs.find("geometry_opacity") != node.inputs.end();
      const bool has_emission_color_value = node.color3_inputs.find("emission_color") !=
                                            node.color3_inputs.end();
      const bool has_emission_luminance_value = node.inputs.find("emission_luminance") !=
                                                node.inputs.end();
      const bool has_coat_weight_value = node.inputs.find("coat_weight") != node.inputs.end();
      const bool has_coat_color_value = node.color3_inputs.find("coat_color") !=
                                        node.color3_inputs.end();
      const bool has_coat_roughness_value = node.inputs.find("coat_roughness") !=
                                            node.inputs.end();
      const bool has_coat_ior_value = node.inputs.find("coat_ior") != node.inputs.end();
      const bool has_fuzz_weight_value = node.inputs.find("fuzz_weight") != node.inputs.end();
      const bool has_fuzz_color_value = node.color3_inputs.find("fuzz_color") !=
                                        node.color3_inputs.end();
      const bool has_fuzz_roughness_value = node.inputs.find("fuzz_roughness") !=
                                            node.inputs.end();
      if (base_color == node.links.end() && base_weight == node.links.end() &&
          diffuse_roughness == node.links.end() && metalness == node.links.end() &&
          roughness == node.links.end() && ior == node.links.end() &&
          opacity == node.links.end() && emission_color == node.links.end() &&
          emission_luminance == node.links.end() && normal == node.links.end() &&
          coat_normal == node.links.end() && !has_base_color_value && !has_base_weight_value &&
          !has_diffuse_roughness_value && !has_metalness_value && !has_roughness_value &&
          !has_ior_value && !has_opacity_value && !has_emission_color_value &&
          !has_emission_luminance_value && !has_coat_weight_value && !has_coat_color_value &&
          !has_coat_roughness_value && !has_coat_ior_value && !has_fuzz_weight_value &&
          !has_fuzz_color_value && !has_fuzz_roughness_value)
      {
        return false;
      }

      for (const auto link :
           {base_color == node.links.end() ? nullptr : &base_color->second,
            base_weight == node.links.end() ? nullptr : &base_weight->second,
            diffuse_roughness == node.links.end() ? nullptr : &diffuse_roughness->second,
            metalness == node.links.end() ? nullptr : &metalness->second,
            roughness == node.links.end() ? nullptr : &roughness->second,
            ior == node.links.end() ? nullptr : &ior->second,
            opacity == node.links.end() ? nullptr : &opacity->second,
            emission_color == node.links.end() ? nullptr : &emission_color->second,
            emission_luminance == node.links.end() ? nullptr : &emission_luminance->second,
            normal == node.links.end() ? nullptr : &normal->second,
            coat_normal == node.links.end() ? nullptr : &coat_normal->second,
            coat_weight == node.links.end() ? nullptr : &coat_weight->second,
            coat_color == node.links.end() ? nullptr : &coat_color->second,
            coat_roughness == node.links.end() ? nullptr : &coat_roughness->second,
            coat_ior == node.links.end() ? nullptr : &coat_ior->second,
            fuzz_weight == node.links.end() ? nullptr : &fuzz_weight->second,
            fuzz_color == node.links.end() ? nullptr : &fuzz_color->second,
            fuzz_roughness == node.links.end() ? nullptr : &fuzz_roughness->second})
      {
        if (link == nullptr) {
          continue;
        }
        if (!validate_link(*link, link->type, *nodes_by_name)) {
          return false;
        }
      }
      if ((base_color != node.links.end() && base_color->second.type != Type::Color3) ||
          (base_weight != node.links.end() && base_weight->second.type != Type::Float) ||
          (diffuse_roughness != node.links.end() &&
           diffuse_roughness->second.type != Type::Float) ||
          (metalness != node.links.end() && metalness->second.type != Type::Float) ||
          (roughness != node.links.end() && roughness->second.type != Type::Float) ||
          (ior != node.links.end() && ior->second.type != Type::Float) ||
          (opacity != node.links.end() && opacity->second.type != Type::Float) ||
          (emission_color != node.links.end() && emission_color->second.type != Type::Color3) ||
          (emission_luminance != node.links.end() &&
           emission_luminance->second.type != Type::Float) ||
          (normal != node.links.end() && normal->second.type != Type::Vector3) ||
          (coat_normal != node.links.end() && coat_normal->second.type != Type::Vector3) ||
          (coat_weight != node.links.end() && coat_weight->second.type != Type::Float) ||
          (coat_color != node.links.end() && coat_color->second.type != Type::Color3) ||
          (coat_roughness != node.links.end() && coat_roughness->second.type != Type::Float) ||
          (coat_ior != node.links.end() && coat_ior->second.type != Type::Float) ||
          (fuzz_weight != node.links.end() && fuzz_weight->second.type != Type::Float) ||
          (fuzz_color != node.links.end() && fuzz_color->second.type != Type::Color3) ||
          (fuzz_roughness != node.links.end() && fuzz_roughness->second.type != Type::Float) ||
          (base_color != node.links.end() && has_base_color_value) ||
          (base_weight != node.links.end() && has_base_weight_value) ||
          (diffuse_roughness != node.links.end() && has_diffuse_roughness_value) ||
          (metalness != node.links.end() && has_metalness_value) ||
          (roughness != node.links.end() && has_roughness_value) ||
          (ior != node.links.end() && has_ior_value) ||
          (opacity != node.links.end() && has_opacity_value) ||
          (emission_color != node.links.end() && has_emission_color_value) ||
          (emission_luminance != node.links.end() && has_emission_luminance_value) ||
          (coat_weight != node.links.end() && has_coat_weight_value) ||
          (coat_color != node.links.end() && has_coat_color_value) ||
          (coat_roughness != node.links.end() && has_coat_roughness_value) ||
          (coat_ior != node.links.end() && has_coat_ior_value) ||
          (fuzz_weight != node.links.end() && has_fuzz_weight_value) ||
          (fuzz_color != node.links.end() && has_fuzz_color_value) ||
          (fuzz_roughness != node.links.end() && has_fuzz_roughness_value) ||
          node.links.size() !=
              size_t(base_color != node.links.end()) + size_t(base_weight != node.links.end()) +
                  size_t(diffuse_roughness != node.links.end()) +
                  size_t(metalness != node.links.end()) + size_t(roughness != node.links.end()) +
                  size_t(ior != node.links.end()) + size_t(opacity != node.links.end()) +
                  size_t(emission_color != node.links.end()) +
                  size_t(emission_luminance != node.links.end()) +
                  size_t(normal != node.links.end()) + size_t(coat_normal != node.links.end()) +
                  size_t(coat_weight != node.links.end()) +
                  size_t(coat_color != node.links.end()) +
                  size_t(coat_roughness != node.links.end()) +
                  size_t(coat_ior != node.links.end()) + size_t(fuzz_weight != node.links.end()) +
                  size_t(fuzz_color != node.links.end()) +
                  size_t(fuzz_roughness != node.links.end()) ||
          node.inputs.size() !=
              size_t(has_base_weight_value) + size_t(has_diffuse_roughness_value) +
                  size_t(has_metalness_value) + size_t(has_roughness_value) +
                  size_t(has_ior_value) + size_t(has_opacity_value) +
                  size_t(has_emission_luminance_value) + size_t(has_coat_weight_value) +
                  size_t(has_coat_roughness_value) + size_t(has_coat_ior_value) +
                  size_t(has_fuzz_weight_value) + size_t(has_fuzz_roughness_value) ||
          node.color3_inputs.size() !=
              size_t(has_base_color_value) + size_t(has_emission_color_value) +
                  size_t(has_coat_color_value) + size_t(has_fuzz_color_value) ||
          !node.int_inputs.empty() || !node.vector3_inputs.empty() ||
          !node.string_inputs.empty() || !node.asset_inputs.empty() || node.outputs.size() != 1)
      {
        return false;
      }
      continue;
    }

    /* Real ND_UsdPreviewSurface_surfaceshader validation. usdshade_reader.cpp
     * only ever stores the seven fields listed here (diffuseColor, metallic,
     * roughness, clearcoat, clearcoatRoughness, ior, emissiveColor) into a
     * node of this nodedef -- every other real input on the nodedef
     * (useSpecularWorkflow, specularColor, opacity, opacityMode,
     * opacityThreshold, normal, displacement, occlusion) is checked at
     * admission time to be absent or at its inert default value and is
     * never stored, so this validator does not need to special-case them. */
    if (node.nodedef == usd_preview_surface_id) {
      const auto output = node.outputs.find("out");
      /* useSpecularWorkflow is stored only when 1, always together with a
       * literal finite nonnegative specularColor (see lower()). */
      const bool specular_workflow = node.int_inputs.contains("useSpecularWorkflow");
      if (specular_workflow &&
          (node.int_inputs.size() != 1 || node.int_inputs.at("useSpecularWorkflow") != 1 ||
           !node.color3_inputs.contains("specularColor") ||
           !finite_float3(node.color3_inputs.at("specularColor")) ||
           node.color3_inputs.at("specularColor").x < 0.0f ||
           node.color3_inputs.at("specularColor").y < 0.0f ||
           node.color3_inputs.at("specularColor").z < 0.0f ||
           node.links.contains("specularColor")))
      {
        return false;
      }
      if (output == node.outputs.end() || output->second != Type::SurfaceShader ||
          node.outputs.size() != 1 || (!specular_workflow && !node.int_inputs.empty()) ||
          !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
          !node.vector4_inputs.empty() || !node.float4_inputs.empty() ||
          !node.string_inputs.empty() || !node.asset_inputs.empty() ||
          !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty())
      {
        return false;
      }
      static const char *const color_fields[] = {"diffuseColor", "emissiveColor"};
      static const char *const float_fields[] = {
          "metallic", "roughness", "clearcoat", "clearcoatRoughness", "ior"};
      size_t link_count = 0, color_val_count = 0, float_val_count = 0;
      for (const char *field : color_fields) {
        const auto link = node.links.find(field);
        const auto val = node.color3_inputs.find(field);
        const bool has_link = link != node.links.end();
        const bool has_val = val != node.color3_inputs.end();
        if (has_link && has_val)
          return false;
        if (has_link) {
          if (!validate_link(link->second, Type::Color3, *nodes_by_name))
            return false;
          link_count++;
        }
        else if (has_val) {
          color_val_count++;
        }
      }
      for (const char *field : float_fields) {
        const auto link = node.links.find(field);
        const auto val = node.inputs.find(field);
        const bool has_link = link != node.links.end();
        const bool has_val = val != node.inputs.end();
        if (has_link && has_val)
          return false;
        if (has_link) {
          if (!validate_link(link->second, Type::Float, *nodes_by_name))
            return false;
          link_count++;
        }
        else if (has_val) {
          float_val_count++;
        }
      }
      if (node.links.size() != link_count ||
          node.color3_inputs.size() != color_val_count + size_t(specular_workflow) ||
          node.inputs.size() != float_val_count)
      {
        return false;
      }
      continue;
    }

    /* Real ND_gltf_pbr_surfaceshader validation. Same delivery-phase
     * rationale as ND_UsdPreviewSurface_surfaceshader above:
     * usdshade_reader.cpp only ever stores the ten fields listed here
     * into a node of this nodedef; every other real input on the 28-input
     * gltf_pbr nodedef is checked at admission time to be absent or inert
     * and is never stored. Active sheen with an active clearcoat (layer
     * order) is refused; active sheen with active emission is admitted as a
     * measured approximation (batch 55, ruling 20261122c Q6); see
     * gltf_pbr_sheen_active(). */
    if (node.nodedef == gltf_pbr_id) {
      const auto output = node.outputs.find("out");
      /* Batch 54: literal world-space `normal` / `clearcoat_normal` (finite, unit length;
       * see usdshade_reader.cpp read_gltf_pbr_literal_normal) are the only vector3
       * inputs; they are seeded onto Principled Normal / Coat Normal in the connect
       * pass. Links stay refused. */
      const bool vector3_inputs_ok = std::all_of(
          node.vector3_inputs.begin(), node.vector3_inputs.end(), [](const auto &input) {
            return (input.first == "normal" || input.first == "clearcoat_normal") &&
                   gltf_pbr_literal_normal_ok(input.second);
          });
      if (output == node.outputs.end() || output->second != Type::SurfaceShader ||
          node.outputs.size() != 1 || !node.int_inputs.empty() || !node.vector2_inputs.empty() ||
          !vector3_inputs_ok || node.links.contains("normal") ||
          node.links.contains("clearcoat_normal") || node.links.contains("tangent") ||
          !node.vector4_inputs.empty() || !node.float4_inputs.empty() ||
          !node.string_inputs.empty() || !node.asset_inputs.empty() ||
          !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty())
      {
        return false;
      }
      static const char *const color_fields[] = {"base_color", "emissive", "sheen_color"};
      static const char *const float_fields[] = {"metallic",
                                                 "roughness",
                                                 "clearcoat",
                                                 "clearcoat_roughness",
                                                 "ior",
                                                 "emissive_strength",
                                                 "sheen_roughness"};
      size_t link_count = 0, color_val_count = 0, float_val_count = 0;
      for (const char *field : color_fields) {
        const auto link = node.links.find(field);
        const auto val = node.color3_inputs.find(field);
        const bool has_link = link != node.links.end();
        const bool has_val = val != node.color3_inputs.end();
        if (has_link && has_val)
          return false;
        if (has_link) {
          if (!validate_link(link->second, Type::Color3, *nodes_by_name))
            return false;
          link_count++;
        }
        else if (has_val) {
          color_val_count++;
        }
      }
      for (const char *field : float_fields) {
        const auto link = node.links.find(field);
        const auto val = node.inputs.find(field);
        const bool has_link = link != node.links.end();
        const bool has_val = val != node.inputs.end();
        if (has_link && has_val)
          return false;
        if (has_link) {
          if (!validate_link(link->second, Type::Float, *nodes_by_name))
            return false;
          link_count++;
        }
        else if (has_val) {
          float_val_count++;
        }
      }
      if (node.links.size() != link_count || node.color3_inputs.size() != color_val_count ||
          node.inputs.size() != float_val_count)
      {
        return false;
      }
      if (gltf_pbr_sheen_active(node) && gltf_pbr_clearcoat_active(node)) {
        return false;
      }
      continue;
    }

    /* Real ND_disney_principled validation. Same delivery-phase rationale
     * as ND_UsdPreviewSurface_surfaceshader/ND_gltf_pbr_surfaceshader above:
     * usdshade_reader.cpp only ever stores the fourteen real
     * ND_disney_principled inputs (see disney_principled_id's comment
     * below for the field-by-field Cycles mapping) into a node of this
     * nodedef -- there is no admitted-but-inert field for this nodedef, so
     * every stored input must be one of the two color3 or twelve float
     * fields. */
    if (node.nodedef == disney_principled_id) {
      const auto output = node.outputs.find("out");
      if (output == node.outputs.end() || output->second != Type::SurfaceShader ||
          node.outputs.size() != 1 || !node.int_inputs.empty() || !node.vector2_inputs.empty() ||
          !node.vector3_inputs.empty() || !node.vector4_inputs.empty() ||
          !node.float4_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty() || !node.matrix33_inputs.empty() ||
          !node.matrix44_inputs.empty())
      {
        return false;
      }
      static const char *const color_fields[] = {"baseColor", "subsurfaceDistance"};
      static const char *const float_fields[] = {"metallic",
                                                 "roughness",
                                                 "anisotropic",
                                                 "specular",
                                                 "specularTint",
                                                 "sheen",
                                                 "sheenTint",
                                                 "clearcoat",
                                                 "clearcoatGloss",
                                                 "specTrans",
                                                 "ior",
                                                 "subsurface"};
      size_t link_count = 0, color_val_count = 0, float_val_count = 0;
      for (const char *field : color_fields) {
        const auto link = node.links.find(field);
        const auto val = node.color3_inputs.find(field);
        const bool has_link = link != node.links.end();
        const bool has_val = val != node.color3_inputs.end();
        if (has_link && has_val)
          return false;
        if (has_link) {
          if (!validate_link(link->second, Type::Color3, *nodes_by_name))
            return false;
          link_count++;
        }
        else if (has_val) {
          color_val_count++;
        }
      }
      for (const char *field : float_fields) {
        const auto link = node.links.find(field);
        const auto val = node.inputs.find(field);
        const bool has_link = link != node.links.end();
        const bool has_val = val != node.inputs.end();
        if (has_link && has_val)
          return false;
        if (has_link) {
          if (!validate_link(link->second, Type::Float, *nodes_by_name))
            return false;
          link_count++;
        }
        else if (has_val) {
          float_val_count++;
        }
      }
      if (node.links.size() != link_count || node.color3_inputs.size() != color_val_count ||
          node.inputs.size() != float_val_count)
      {
        return false;
      }
      continue;
    }

    if (node.nodedef == standard_surface_id) {
      const auto output = node.outputs.find("out");
      if (output == node.outputs.end() || output->second != Type::SurfaceShader ||
          node.outputs.size() != 1 || !node.float4_inputs.empty() ||
          !node.vector2_inputs.empty() || !node.vector4_inputs.empty() ||
          !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
          !node.string_inputs.empty() || !node.asset_inputs.empty())
      {
        return false;
      }
      const auto coat_affect_color = node.inputs.find("coat_affect_color");
      if (node.links.contains("coat_affect_color") ||
          (coat_affect_color != node.inputs.end() && coat_affect_color->second != 0.0f &&
           (node.links.contains("coat") || node.links.contains("metalness") ||
            node.links.contains("subsurface") ||
            (node.inputs.contains("metalness") && node.inputs.at("metalness") != 0.0f) ||
            (node.inputs.contains("subsurface") && node.inputs.at("subsurface") != 0.0f) ||
            1.0f + std::clamp(
                       node.inputs.contains("coat") ? node.inputs.at("coat") : 0.0f, 0.0f, 1.0f) *
                        coat_affect_color->second <=
                0.0f)))
      {
        return false;
      }
      if (const auto depth = node.inputs.find("transmission_depth"); depth != node.inputs.end()) {
        const bool positive = depth->second > 0.0f;
        if (depth->second < 0.0f || node.links.contains("transmission_depth") ||
            (positive &&
             (source.has_volume ||
              surface_shader_node_has_surface_shader_consumer(source, node.name) ||
              unconsumed_surface_shader_output_count(source) != 1 ||
              node.int_inputs.contains("thin_walled") && node.int_inputs.at("thin_walled") != 0 ||
              !(node.links.contains("transmission") ||
                node.inputs.contains("transmission") && node.inputs.at("transmission") > 0.0f))))
        {
          return false;
        }
        if (positive && node.color3_inputs.contains("transmission_color")) {
          const float3 color = node.color3_inputs.at("transmission_color");
          if (color.x < 0.0f || color.y < 0.0f || color.z < 0.0f || color.x > 1.0f ||
              color.y > 1.0f || color.z > 1.0f)
          {
            return false;
          }
        }
      }
      bool has_supported_input = false;
      for (const auto &[name, value] : node.inputs) {
        if (!is_supported_standard_surface_float_input(name) || !std::isfinite(value)) {
          return false;
        }
        has_supported_input = true;
      }
      for (const auto &[name, value] : node.color3_inputs) {
        if (!is_supported_standard_surface_color_input(name) || !std::isfinite(value.x) ||
            !std::isfinite(value.y) || !std::isfinite(value.z))
        {
          return false;
        }
        has_supported_input = true;
      }
      for (const auto &[name, value] : node.vector3_inputs) {
        if (!is_supported_standard_surface_vector_input(name) || !std::isfinite(value.x) ||
            !std::isfinite(value.y) || !std::isfinite(value.z))
        {
          return false;
        }
        has_supported_input = true;
      }
      for (const auto &[name, value] : node.int_inputs) {
        if (!is_supported_standard_surface_bool_input(name) || (value != 0 && value != 1)) {
          return false;
        }
        has_supported_input = true;
      }
      for (const auto &[name, link] : node.links) {
        if (is_supported_standard_surface_float_input(name)) {
          if (link.type != Type::Float || node.inputs.contains(name))
            return false;
        }
        else if (is_supported_standard_surface_color_input(name)) {
          if (link.type != Type::Color3 || node.color3_inputs.contains(name))
            return false;
        }
        else if (is_supported_standard_surface_vector_input(name)) {
          if (link.type != Type::Vector3 || node.vector3_inputs.contains(name))
            return false;
        }
        else {
          return false;
        }
        if (!validate_link(link, link.type, *nodes_by_name)) {
          return false;
        }
        has_supported_input = true;
      }
      if (!has_supported_input) {
        return false;
      }
      continue;
    }

    /* Real ND_surface_unlit semantic lowerer validation.
     * Field names/defaults are the five real ND_surface_unlit inputs from
     * the bundled libraries/stdlib/stdlib_defs.mtlx nodedef -- distinct
     * from, and not reused from, the open_pbr_surface_id block above. */
    if (node.nodedef == surface_unlit_id) {
      const auto output = node.outputs.find("out");
      const auto emission = node.links.find("emission");
      const auto emission_color = node.links.find("emission_color");
      const auto transmission = node.links.find("transmission");
      const auto transmission_color = node.links.find("transmission_color");
      const auto opacity = node.links.find("opacity");
      if (output == node.outputs.end() || output->second != Type::SurfaceShader) {
        return false;
      }

      const bool has_emission_value = node.inputs.find("emission") != node.inputs.end();
      const bool has_emission_color_value = node.color3_inputs.find("emission_color") !=
                                            node.color3_inputs.end();
      const bool has_transmission_value = node.inputs.find("transmission") != node.inputs.end();
      const bool has_transmission_color_value = node.color3_inputs.find("transmission_color") !=
                                                node.color3_inputs.end();
      const bool has_opacity_value = node.inputs.find("opacity") != node.inputs.end();
      if (emission == node.links.end() && emission_color == node.links.end() &&
          transmission == node.links.end() && transmission_color == node.links.end() &&
          opacity == node.links.end() && !has_emission_value && !has_emission_color_value &&
          !has_transmission_value && !has_transmission_color_value && !has_opacity_value)
      {
        return false;
      }

      for (const auto link :
           {emission == node.links.end() ? nullptr : &emission->second,
            emission_color == node.links.end() ? nullptr : &emission_color->second,
            transmission == node.links.end() ? nullptr : &transmission->second,
            transmission_color == node.links.end() ? nullptr : &transmission_color->second,
            opacity == node.links.end() ? nullptr : &opacity->second})
      {
        if (link == nullptr) {
          continue;
        }
        if (!validate_link(*link, link->type, *nodes_by_name)) {
          return false;
        }
      }
      if ((emission != node.links.end() && emission->second.type != Type::Float) ||
          (emission_color != node.links.end() && emission_color->second.type != Type::Color3) ||
          (transmission != node.links.end() && transmission->second.type != Type::Float) ||
          (transmission_color != node.links.end() &&
           transmission_color->second.type != Type::Color3) ||
          (opacity != node.links.end() && opacity->second.type != Type::Float) ||
          (emission != node.links.end() && has_emission_value) ||
          (emission_color != node.links.end() && has_emission_color_value) ||
          (transmission != node.links.end() && has_transmission_value) ||
          (transmission_color != node.links.end() && has_transmission_color_value) ||
          (opacity != node.links.end() && has_opacity_value) ||
          node.links.size() != size_t(emission != node.links.end()) +
                                   size_t(emission_color != node.links.end()) +
                                   size_t(transmission != node.links.end()) +
                                   size_t(transmission_color != node.links.end()) +
                                   size_t(opacity != node.links.end()) ||
          node.inputs.size() != size_t(has_emission_value) + size_t(has_transmission_value) +
                                    size_t(has_opacity_value) ||
          node.color3_inputs.size() !=
              size_t(has_emission_color_value) + size_t(has_transmission_color_value) ||
          !node.int_inputs.empty() || !node.vector3_inputs.empty() ||
          !node.string_inputs.empty() || !node.asset_inputs.empty() || node.outputs.size() != 1)
      {
        return false;
      }
      continue;
    }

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
      const auto in_unit = [](const float3 &c) {
        return finite_float3(c) && c.x >= 0.0f && c.y >= 0.0f && c.z >= 0.0f && c.x <= 1.0f &&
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
      const float weight = node.inputs.contains("weight") ? node.inputs.at("weight") : 1.0f;
      const auto color90 = node.color3_inputs.find("color90");
      bool ok = output != node.outputs.end() && output->second == Type::SurfaceShader &&
                node.outputs.size() == 1 && color_ok("color0") && color_ok("color82") &&
                (color90 == node.color3_inputs.end() || is_default_white(color90->second)) &&
                float_is("exponent", 5.0f) && float_is("thinfilm_thickness", 0.0f) &&
                std::isfinite(weight) && weight >= 0.0f && weight <= 1.0f &&
                (!node.inputs.contains("thinfilm_ior") ||
                 std::isfinite(node.inputs.at("thinfilm_ior"))) &&
                string_is("scatter_mode", "R") && string_is("distribution", "ggx") &&
                (roughness == node.vector2_inputs.end() ||
                 conductor_alpha_controls(roughness->second)) &&
                (normal == node.links.end() ||
                 (normal->second.type == Type::Vector3 &&
                  validate_link(normal->second, Type::Vector3, *nodes_by_name))) &&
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
        ok = ok && (name == "normal" || name == "tangent") && finite_float3(value);
      }
      for (const auto &[name, value] : node.string_inputs) {
        ok = ok && (name == "scatter_mode" || name == "distribution");
      }
      if (!ok) {
        return false;
      }
      continue;
    }

    if (node.nodedef == chiang_hair_bsdf_id && node.outputs.count("out") &&
        node.outputs.at("out") == Type::SurfaceShader)
    {
      const auto output = node.outputs.find("out");
      const bool has_ior = node.inputs.contains("ior");
      const bool has_cuticle = node.inputs.contains("cuticle_angle");
      const bool has_absorption = node.vector3_inputs.contains("absorption_coefficient");
      /* A literal normal is admitted and unused (Cycles' hair frame comes from the
       * curve). A LINKED normal is refused: PrincipledHairBsdfNode has no Normal socket
       * (scene/shader_nodes.cpp), so there is nothing to connect it to. */
      const bool has_normal = node.vector3_inputs.contains("normal");
      const float3 tint_r = node.color3_inputs.contains("tint_R") ?
                                node.color3_inputs.at("tint_R") :
                                make_float3(1.0f, 1.0f, 1.0f);
      const float3 tint_tt = node.color3_inputs.contains("tint_TT") ?
                                 node.color3_inputs.at("tint_TT") :
                                 make_float3(1.0f, 1.0f, 1.0f);
      const float3 tint_trt = node.color3_inputs.contains("tint_TRT") ?
                                  node.color3_inputs.at("tint_TRT") :
                                  make_float3(1.0f, 1.0f, 1.0f);
      const auto absorption = node.links.find("absorption_coefficient");
      const bool ok =
          output != node.outputs.end() && output->second == Type::SurfaceShader &&
          node.outputs.size() == 1 && (!has_ior || std::isfinite(node.inputs.at("ior"))) &&
          (!has_cuticle || std::isfinite(node.inputs.at("cuticle_angle"))) &&
          (!has_absorption || finite_float3(node.vector3_inputs.at("absorption_coefficient"))) &&
          !node.links.contains("normal") &&
          (absorption == node.links.end() ||
           (absorption->second.type == Type::Vector3 &&
            validate_link(absorption->second, Type::Vector3, *nodes_by_name))) &&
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
      continue;
    }

    /* oren_nayar_diffuse_bsdf_id and the directly lowered LAMA leaf BSDFs
     * are dual-purpose: plain Type::BSDF closure-producer leaves when used
     * standalone, versus this Type::SurfaceShader-typed flavor when
     * read_connected_surface_closure() constructs them as upstream closures
     * for a generic <surface>'s bsdf socket. */
    if (is_direct_bsdf_producer(node.nodedef) && node.outputs.count("out") &&
        node.outputs.at("out") == Type::SurfaceShader && node.nodedef != burley_diffuse_bsdf_id)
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
      const bool has_color_value = node.color3_inputs.find("color") != node.color3_inputs.end();
      const bool has_roughness_value = node.inputs.find("roughness") != node.inputs.end();
      const bool has_weight_value = node.inputs.find("weight") != node.inputs.end();
      const bool has_energy_compensation_value = node.int_inputs.find("energy_compensation") !=
                                                 node.int_inputs.end();
      const bool has_lama_energy_value = node.inputs.find("energyCompensation") !=
                                         node.inputs.end();
      const bool has_radius_value = node.color3_inputs.find("radius") != node.color3_inputs.end();
      const bool has_ior_color_value = node.color3_inputs.find("ior") != node.color3_inputs.end();
      const bool has_extinction_value = node.color3_inputs.find("extinction") !=
                                        node.color3_inputs.end();
      const bool has_tint_value = node.color3_inputs.find("tint") != node.color3_inputs.end();
      const bool has_sss_radius_value = node.color3_inputs.find("sssRadius") !=
                                        node.color3_inputs.end();
      const bool has_sss_scale_value = node.inputs.find("sssScale") != node.inputs.end();
      const bool has_sss_unit_length_value = node.inputs.find("sssUnitLength") !=
                                             node.inputs.end();
      const bool has_sss_anisotropy_value = node.inputs.find("sssAnisotropy") != node.inputs.end();
      const bool has_anisotropy_value = node.inputs.find("anisotropy") != node.inputs.end();
      const bool has_ior_float_value = node.inputs.find("ior") != node.inputs.end();
      const bool has_thinfilm_thickness_value = node.inputs.find("thinfilm_thickness") !=
                                                node.inputs.end();
      const bool has_thinfilm_ior_value = node.inputs.find("thinfilm_ior") != node.inputs.end();
      const bool has_mode_value = node.string_inputs.find("mode") != node.string_inputs.end();
      const bool has_distribution_value = node.string_inputs.find("distribution") !=
                                          node.string_inputs.end();
      const bool has_scatter_mode_value = node.string_inputs.find("scatter_mode") !=
                                          node.string_inputs.end();
      if (output == node.outputs.end() || output->second != Type::SurfaceShader ||
          (color != node.links.end() &&
           (has_color_value || color->second.type != Type::Color3 ||
            !validate_link(color->second, Type::Color3, *nodes_by_name))) ||
          (roughness != node.links.end() &&
           (has_roughness_value || roughness->second.type != Type::Float ||
            !validate_link(roughness->second, Type::Float, *nodes_by_name))) ||
          (sss_radius != node.links.end() &&
           (has_sss_radius_value || sss_radius->second.type != Type::Color3 ||
            !validate_link(sss_radius->second, Type::Color3, *nodes_by_name))) ||
          (radius != node.links.end() &&
           (has_radius_value || radius->second.type != Type::Color3 ||
            !validate_link(radius->second, Type::Color3, *nodes_by_name))) ||
          (ior != node.links.end() &&
           (has_ior_float_value || has_ior_color_value ||
            (node.nodedef == conductor_bsdf_id ? ior->second.type != Type::Color3 :
                                                 ior->second.type != Type::Float) ||
            !validate_link(ior->second,
                           node.nodedef == conductor_bsdf_id ? Type::Color3 : Type::Float,
                           *nodes_by_name))) ||
          (extinction != node.links.end() &&
           (has_extinction_value || extinction->second.type != Type::Color3 ||
            !validate_link(extinction->second, Type::Color3, *nodes_by_name))) ||
          (tint != node.links.end() &&
           (has_tint_value || tint->second.type != Type::Color3 ||
            !validate_link(tint->second, Type::Color3, *nodes_by_name))) ||
          (thinfilm_thickness != node.links.end() &&
           (has_thinfilm_thickness_value || thinfilm_thickness->second.type != Type::Float ||
            !validate_link(thinfilm_thickness->second, Type::Float, *nodes_by_name))) ||
          (thinfilm_ior != node.links.end() &&
           (has_thinfilm_ior_value || thinfilm_ior->second.type != Type::Float ||
            !validate_link(thinfilm_ior->second, Type::Float, *nodes_by_name))) ||
          (sss_scale != node.links.end() &&
           (has_sss_scale_value || sss_scale->second.type != Type::Float ||
            !validate_link(sss_scale->second, Type::Float, *nodes_by_name))) ||
          (sss_unit_length != node.links.end() &&
           (has_sss_unit_length_value || sss_unit_length->second.type != Type::Float ||
            !validate_link(sss_unit_length->second, Type::Float, *nodes_by_name))) ||
          (sss_anisotropy != node.links.end() &&
           (has_sss_anisotropy_value || sss_anisotropy->second.type != Type::Float ||
            !validate_link(sss_anisotropy->second, Type::Float, *nodes_by_name))) ||
          (weight != node.links.end() &&
           (has_weight_value || weight->second.type != Type::Float ||
            !validate_link(weight->second, Type::Float, *nodes_by_name))) ||
          (normal != node.links.end() &&
           (normal->second.type != Type::Vector3 ||
            !validate_link(normal->second, Type::Vector3, *nodes_by_name))) ||
          (tangent != node.links.end() &&
           (tangent->second.type != Type::Vector3 ||
            !validate_link(tangent->second, Type::Vector3, *nodes_by_name))) ||
          (has_color_value && !finite_float3(node.color3_inputs.at("color"))) ||
          (has_radius_value && !finite_float3(node.color3_inputs.at("radius"))) ||
          (has_ior_color_value && !finite_float3(node.color3_inputs.at("ior"))) ||
          (has_extinction_value && !finite_float3(node.color3_inputs.at("extinction"))) ||
          (has_tint_value && !finite_float3(node.color3_inputs.at("tint"))) ||
          (has_roughness_value && !std::isfinite(node.inputs.at("roughness"))) ||
          (has_weight_value && !std::isfinite(node.inputs.at("weight"))) ||
          (has_anisotropy_value && !std::isfinite(node.inputs.at("anisotropy"))) ||
          (has_ior_float_value && !std::isfinite(node.inputs.at("ior"))) ||
          (has_thinfilm_thickness_value && !std::isfinite(node.inputs.at("thinfilm_thickness"))) ||
          (has_thinfilm_ior_value && !std::isfinite(node.inputs.at("thinfilm_ior"))) ||
          (has_mode_value && !sheen_mode_supported(node.string_inputs.at("mode"))) ||
          (has_distribution_value && node.string_inputs.at("distribution") != "ggx") ||
          (node.nodedef == dielectric_bsdf_id &&
           (!has_scatter_mode_value || node.string_inputs.at("scatter_mode") != "RT")) ||
          (node.nodedef == conductor_bsdf_id &&
           (has_tint_value || tint != node.links.end() || weight != node.links.end() ||
            (has_weight_value &&
             (node.inputs.at("weight") < 0.0f || node.inputs.at("weight") > 1.0f)))) ||
          (node.nodedef == lama_diffuse_id && roughness != node.links.end()) ||
          (has_lama_energy_value &&
           (node.nodedef != lama_diffuse_id ||
            !lama_diffuse_energy_compensation_ok(node.inputs.at("energyCompensation")) ||
            !lama_diffuse_energy_compensation_zero_ok(node))) ||
          (node.nodedef == lama_sss_id &&
           (sss_radius != node.links.end() || sss_scale != node.links.end() ||
            sss_unit_length != node.links.end())) ||
          (has_sss_radius_value && !finite_float3(node.color3_inputs.at("sssRadius"))) ||
          (has_sss_scale_value && !std::isfinite(node.inputs.at("sssScale"))) ||
          (has_sss_unit_length_value && !std::isfinite(node.inputs.at("sssUnitLength"))) ||
          (has_sss_anisotropy_value && !std::isfinite(node.inputs.at("sssAnisotropy"))) ||
          (has_energy_compensation_value && (node.nodedef != oren_nayar_diffuse_bsdf_id ||
                                             (node.int_inputs.at("energy_compensation") != 0 &&
                                              node.int_inputs.at("energy_compensation") != 1))) ||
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
          (node.vector2_inputs.contains("roughness") &&
           (node.nodedef == conductor_bsdf_id ?
                !conductor_alpha_controls(node.vector2_inputs.at("roughness")) :
                !glass_alpha_subset_ok(node.vector2_inputs.at("roughness")))) ||
          /* Batch 15: a finite literal `normal` (world space, exclusive of a
           * normal link) is admitted for every closure in this flavor and
           * seeded in the connect pass; a literal tangent stays limited to
           * conductor/dielectric. */
          std::any_of(node.vector3_inputs.begin(),
                      node.vector3_inputs.end(),
                      [&](const auto &input) {
                        if (input.first == "normal") {
                          return normal != node.links.end() || !finite_float3(input.second);
                        }
                        return !(input.first == "tangent" &&
                                 (node.nodedef == conductor_bsdf_id ||
                                  node.nodedef == dielectric_bsdf_id) &&
                                 finite_float3(input.second));
                      }) ||
          !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
          !node.matrix44_inputs.empty() ||
          node.string_inputs.size() != size_t(has_mode_value) + size_t(has_distribution_value) +
                                           size_t(has_scatter_mode_value) ||
          !node.asset_inputs.empty() || node.outputs.size() != 1)
      {
        return false;
      }
      continue;
    }

    if (is_lama_microfacet_surface_bsdf(node.nodedef) && node.outputs.count("out") &&
        node.outputs.at("out") == Type::SurfaceShader)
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
                              validate_link(normal->second, Type::Vector3, *nodes_by_name));
      const auto tangent = node.links.find("anisotropyDirection");
      const bool tangent_ok = tangent == node.links.end() ||
                              ((conductor || glass_like) &&
                               tangent->second.type == Type::Vector3 &&
                               validate_link(tangent->second, Type::Vector3, *nodes_by_name));
      bool ok = output != node.outputs.end() && output->second == Type::SurfaceShader &&
                node.outputs.size() == 1 && roughness_ok && normal_ok && tangent_ok &&
                node.links.size() ==
                    size_t(normal != node.links.end()) + size_t(node.links.contains("ior")) +
                        size_t(node.links.contains("extinction")) +
                        size_t(tangent != node.links.end()) +
                        /* Batch 11: LamaIridescence film links. */
                        size_t(glass_like && node.links.contains("thinfilm_thickness")) +
                        size_t(glass_like && node.links.contains("thinfilm_ior")) &&
                (!node.links.contains("ior") ||
                 validate_link(node.links.at("ior"), Type::Color3, *nodes_by_name)) &&
                (!node.links.contains("extinction") ||
                 validate_link(node.links.at("extinction"), Type::Color3, *nodes_by_name)) &&
                node.vector2_inputs.size() == size_t(roughness != node.vector2_inputs.end()) &&
                (node.vector3_inputs.empty() ||
                 ((conductor || glass_like) && node.vector3_inputs.size() == 1 &&
                  node.vector3_inputs.contains("anisotropyDirection") &&
                  finite_float3(node.vector3_inputs.at("anisotropyDirection")))) &&
                node.int_inputs.empty() && node.float4_inputs.empty() &&
                node.vector4_inputs.empty() && node.matrix33_inputs.empty() &&
                node.matrix44_inputs.empty() && node.string_inputs.empty() &&
                node.asset_inputs.empty();
      if (conductor) {
        const auto tint = node.color3_inputs.find("tint");
        const auto rotation = node.inputs.find("anisotropyRotation");
        ok = ok &&
             finite_float3(ior == node.color3_inputs.end() ?
                               make_float3(0.180000007153f, 0.419999986887f, 1.37000000477f) :
                               ior->second) &&
             finite_float3(extinction == node.color3_inputs.end() ?
                               make_float3(3.42000007629f, 2.34999990463f, 1.76999998093f) :
                               extinction->second) &&
             (tint == node.color3_inputs.end() ||
              (finite_float3(tint->second) && tint->second.x >= 0.0f && tint->second.y >= 0.0f &&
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
        ok = ok && (rotation == node.inputs.end() || std::isfinite(rotation->second)) &&
             (thinfilm_thickness == node.inputs.end() ||
              std::isfinite(thinfilm_thickness->second)) &&
             (thinfilm_ior == node.inputs.end() || std::isfinite(thinfilm_ior->second)) &&
             (!node.links.contains("thinfilm_thickness") ||
              (thinfilm_thickness == node.inputs.end() &&
               validate_link(node.links.at("thinfilm_thickness"), Type::Float, *nodes_by_name))) &&
             (!node.links.contains("thinfilm_ior") ||
              (thinfilm_ior == node.inputs.end() &&
               validate_link(node.links.at("thinfilm_ior"), Type::Float, *nodes_by_name))) &&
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
      continue;
    }

    if (node.nodedef == uniform_edf_id || node.nodedef == lama_emission_id) {
      const auto output = node.outputs.find("out");
      const auto color = node.links.find("color");
      const bool has_color_value = node.color3_inputs.find("color") != node.color3_inputs.end();
      if (output == node.outputs.end() || output->second != Type::SurfaceShader ||
          (color != node.links.end() &&
           (has_color_value || color->second.type != Type::Color3 ||
            !validate_link(color->second, Type::Color3, *nodes_by_name))) ||
          (has_color_value && !finite_float3(node.color3_inputs.at("color"))) ||
          node.links.size() != size_t(color != node.links.end()) ||
          node.color3_inputs.size() != size_t(has_color_value) || !node.inputs.empty() ||
          !node.int_inputs.empty() || !node.float4_inputs.empty() ||
          !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
          !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
          !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty() || node.outputs.size() != 1)
      {
        return false;
      }
      continue;
    }

    if (node.nodedef == generic_surface_id) {
      const auto output = node.outputs.find("out");
      const auto bsdf = node.links.find("bsdf");
      const auto edf = node.links.find("edf");
      const auto opacity = node.links.find("opacity");
      const bool has_opacity_value = node.inputs.find("opacity") != node.inputs.end();
      const bool has_thin_walled_value = node.int_inputs.find("thin_walled") !=
                                         node.int_inputs.end();
      if (output == node.outputs.end() || output->second != Type::SurfaceShader ||
          (bsdf == node.links.end() && edf == node.links.end()) ||
          (bsdf != node.links.end() &&
           (bsdf->second.type != Type::SurfaceShader ||
            !validate_link(bsdf->second, Type::SurfaceShader, *nodes_by_name) ||
            !supported_generic_surface_closure(
                nodes_by_name->at(bsdf->second.source_node)->nodedef) ||
            generic_surface_closure_type(nodes_by_name->at(bsdf->second.source_node)->nodedef) !=
                Type::SurfaceShader)) ||
          (edf != node.links.end() &&
           (edf->second.type != Type::SurfaceShader ||
            !validate_link(edf->second, Type::SurfaceShader, *nodes_by_name) ||
            !supported_generic_surface_closure(
                nodes_by_name->at(edf->second.source_node)->nodedef) ||
            generic_surface_closure_type(nodes_by_name->at(edf->second.source_node)->nodedef) !=
                Type::LightShader)) ||
          (opacity != node.links.end() &&
           (has_opacity_value || opacity->second.type != Type::Float ||
            !validate_link(opacity->second, Type::Float, *nodes_by_name))) ||
          (has_opacity_value && !std::isfinite(node.inputs.at("opacity"))) ||
          (has_thin_walled_value && node.int_inputs.at("thin_walled") != 0 &&
           (node.int_inputs.at("thin_walled") != 1 ||
            (bsdf != node.links.end() &&
             !thin_walled_invariant_closure(*nodes_by_name, bsdf->second.source_node)))) ||
          node.links.size() != size_t(bsdf != node.links.end()) + size_t(edf != node.links.end()) +
                                   size_t(opacity != node.links.end()) ||
          node.inputs.size() != size_t(has_opacity_value) ||
          node.int_inputs.size() != size_t(has_thin_walled_value) || !node.color3_inputs.empty() ||
          !node.float4_inputs.empty() || !node.vector2_inputs.empty() ||
          !node.vector3_inputs.empty() || !node.vector4_inputs.empty() ||
          !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
          !node.string_inputs.empty() || !node.asset_inputs.empty() || node.outputs.size() != 1)
      {
        return false;
      }
      continue;
    }

    if (node.nodedef == mix_surfaceshader_id) {
      const auto output = node.outputs.find("out");
      const auto fg = node.links.find("fg");
      const auto bg = node.links.find("bg");
      const auto mix = node.links.find("mix");
      const bool has_mix_value = node.inputs.find("mix") != node.inputs.end();
      if (output == node.outputs.end() || output->second != Type::SurfaceShader ||
          fg == node.links.end() || bg == node.links.end() ||
          !validate_link(fg->second, Type::SurfaceShader, *nodes_by_name) ||
          !validate_link(bg->second, Type::SurfaceShader, *nodes_by_name) ||
          !surface_shader_mix_has_unit_opacity(*nodes_by_name->at(fg->second.source_node),
                                               *nodes_by_name) ||
          !surface_shader_mix_has_unit_opacity(*nodes_by_name->at(bg->second.source_node),
                                               *nodes_by_name) ||
          (mix != node.links.end() &&
           (has_mix_value || mix->second.type != Type::Float ||
            !validate_link(mix->second, Type::Float, *nodes_by_name))) ||
          (has_mix_value && !std::isfinite(node.inputs.at("mix"))) ||
          node.links.size() != size_t(2 + (mix != node.links.end())) ||
          node.inputs.size() != size_t(has_mix_value) || !node.int_inputs.empty() ||
          !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
          !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
          !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
          !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty() || node.outputs.size() != 1)
      {
        return false;
      }
      continue;
    }

    if (node.nodedef == surface_material_id) {
      const auto output = node.outputs.find("out");
      const auto front = node.links.find("surfaceshader");
      const auto back = node.links.find("backsurfaceshader");
      if (output == node.outputs.end() || output->second != Type::SurfaceShader ||
          front == node.links.end() || back == node.links.end() ||
          !validate_link(front->second, Type::SurfaceShader, *nodes_by_name) ||
          !validate_link(back->second, Type::SurfaceShader, *nodes_by_name) ||
          !surface_shader_mix_has_unit_opacity(*nodes_by_name->at(front->second.source_node),
                                               *nodes_by_name) ||
          !surface_shader_mix_has_unit_opacity(*nodes_by_name->at(back->second.source_node),
                                               *nodes_by_name) ||
          node.links.size() != 2 || !node.inputs.empty() || !node.int_inputs.empty() ||
          !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
          !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
          !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
          !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty() || node.outputs.size() != 1)
      {
        return false;
      }
      continue;
    }

    if (node.nodedef == dot_surfaceshader_id) {
      const auto output = node.outputs.find("out");
      const auto input = node.links.find("in");
      const bool has_note = node.string_inputs.find("note") != node.string_inputs.end();
      if (output == node.outputs.end() || output->second != Type::SurfaceShader ||
          input == node.links.end() ||
          !validate_link(input->second, Type::SurfaceShader, *nodes_by_name) ||
          node.links.size() != 1 || node.string_inputs.size() != size_t(has_note) ||
          !node.inputs.empty() || !node.int_inputs.empty() || !node.color3_inputs.empty() ||
          !node.float4_inputs.empty() || !node.vector2_inputs.empty() ||
          !node.vector3_inputs.empty() || !node.vector4_inputs.empty() ||
          !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
          !node.asset_inputs.empty() || node.outputs.size() != 1)
      {
        return false;
      }
      continue;
    }

    if (node.nodedef == lama_surface_id) {
      const auto output = node.outputs.find("out");
      const auto front = node.links.find("materialFront");
      const auto back = node.links.find("materialBack");
      const auto presence = node.links.find("presence");
      const bool has_presence_value = node.inputs.find("presence") != node.inputs.end();
      if (output == node.outputs.end() || output->second != Type::SurfaceShader ||
          front == node.links.end() ||
          !validate_link(front->second, Type::SurfaceShader, *nodes_by_name) ||
          generic_surface_closure_type(nodes_by_name->at(front->second.source_node)->nodedef) !=
              Type::SurfaceShader ||
          !supported_generic_surface_closure(
              nodes_by_name->at(front->second.source_node)->nodedef) ||
          (back != node.links.end() &&
           (!validate_link(back->second, Type::SurfaceShader, *nodes_by_name) ||
            generic_surface_closure_type(nodes_by_name->at(back->second.source_node)->nodedef) !=
                Type::SurfaceShader ||
            !supported_generic_surface_closure(
                nodes_by_name->at(back->second.source_node)->nodedef))) ||
          (presence != node.links.end() &&
           (has_presence_value || presence->second.type != Type::Float ||
            !validate_link(presence->second, Type::Float, *nodes_by_name))) ||
          (has_presence_value && !std::isfinite(node.inputs.at("presence"))) ||
          node.links.size() !=
              size_t(1 + (back != node.links.end()) + (presence != node.links.end())) ||
          node.inputs.size() != size_t(has_presence_value) || !node.int_inputs.empty() ||
          !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
          !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
          !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
          !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty() || node.outputs.size() != 1)
      {
        return false;
      }
      continue;
    }

    /* mix_bsdf_id/lama_mix_bsdf_id are likewise dual-purpose (see the
     * closure-producer comment above) -- mix_edf_id/lama_mix_edf_id have no
     * other flavor and are always SurfaceShader-typed. */
    if (((node.nodedef == mix_bsdf_id || node.nodedef == lama_mix_bsdf_id) &&
         node.outputs.count("out") && node.outputs.at("out") == Type::SurfaceShader) ||
        node.nodedef == mix_edf_id || node.nodedef == lama_mix_edf_id)
    {
      const auto output = node.outputs.find("out");
      const auto fg = node.links.find("fg");
      const auto bg = node.links.find("bg");
      const auto mix = node.links.find("mix");
      const bool has_mix_value = node.inputs.find("mix") != node.inputs.end();
      const Type closure_type = generic_surface_closure_type(node.nodedef);
      if (output == node.outputs.end() || output->second != Type::SurfaceShader ||
          fg == node.links.end() || bg == node.links.end() ||
          !validate_link(fg->second, Type::SurfaceShader, *nodes_by_name) ||
          !validate_link(bg->second, Type::SurfaceShader, *nodes_by_name) ||
          generic_surface_closure_type(nodes_by_name->at(fg->second.source_node)->nodedef) !=
              closure_type ||
          generic_surface_closure_type(nodes_by_name->at(bg->second.source_node)->nodedef) !=
              closure_type ||
          !supported_generic_surface_closure(nodes_by_name->at(fg->second.source_node)->nodedef) ||
          !supported_generic_surface_closure(nodes_by_name->at(bg->second.source_node)->nodedef) ||
          (mix != node.links.end() &&
           (has_mix_value || mix->second.type != Type::Float ||
            !validate_link(mix->second, Type::Float, *nodes_by_name))) ||
          (has_mix_value && !std::isfinite(node.inputs.at("mix"))) ||
          node.links.size() != size_t(2 + (mix != node.links.end())) ||
          node.inputs.size() != size_t(has_mix_value) || !node.int_inputs.empty() ||
          !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
          !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
          !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
          !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty() || node.outputs.size() != 1)
      {
        return false;
      }
      continue;
    }

    if (node.nodedef == generalized_schlick_edf_id) {
      const auto output = node.outputs.find("out");
      const auto base = node.links.find("base");
      const Type closure_type = generic_surface_closure_type(node.nodedef);
      const auto color0 = node.color3_inputs.find("color0");
      const auto color90 = node.color3_inputs.find("color90");
      const auto exponent = node.inputs.find("exponent");
      const float3 color0_value = color0 != node.color3_inputs.end() ? color0->second :
                                                                       make_float3(1.0f);
      const float3 color90_value = color90 != node.color3_inputs.end() ? color90->second :
                                                                         make_float3(1.0f);
      const bool same_color = color0_value == color90_value;
      const bool uniform_color = same_color && std::isfinite(color0_value.x) &&
                                 std::isfinite(color0_value.y) && std::isfinite(color0_value.z) &&
                                 color0_value.x == color0_value.y &&
                                 color0_value.y == color0_value.z;
      if (output == node.outputs.end() || output->second != Type::SurfaceShader ||
          base == node.links.end() ||
          !validate_link(base->second, Type::SurfaceShader, *nodes_by_name) ||
          generic_surface_closure_type(nodes_by_name->at(base->second.source_node)->nodedef) !=
              closure_type ||
          !supported_generic_surface_closure(
              nodes_by_name->at(base->second.source_node)->nodedef) ||
          /* Batch 11: directional/chromatic factors fold into a base
           * ND_uniform_edf emission color. */
          (!uniform_color &&
           (nodes_by_name->at(base->second.source_node)->nodedef != uniform_edf_id ||
            !finite_value(color0_value) || !finite_value(color90_value))) ||
          (exponent != node.inputs.end() && !std::isfinite(exponent->second)) ||
          /* Batch 11: color0/color90 may be Color3 links (non-scalar route
           * over ND_uniform_edf only). */
          (node.links.contains("color0") &&
           (color0 != node.color3_inputs.end() ||
            nodes_by_name->at(base->second.source_node)->nodedef != uniform_edf_id ||
            !validate_link(node.links.at("color0"), Type::Color3, *nodes_by_name))) ||
          (node.links.contains("color90") &&
           (color90 != node.color3_inputs.end() ||
            nodes_by_name->at(base->second.source_node)->nodedef != uniform_edf_id ||
            !validate_link(node.links.at("color90"), Type::Color3, *nodes_by_name))) ||
          (node.links.contains("exponent") &&
           (exponent != node.inputs.end() ||
            nodes_by_name->at(base->second.source_node)->nodedef != uniform_edf_id ||
            !validate_link(node.links.at("exponent"), Type::Float, *nodes_by_name))) ||
          node.links.size() != 1 + size_t(node.links.contains("color0")) +
                                   size_t(node.links.contains("color90")) +
                                   size_t(node.links.contains("exponent")) ||
          node.color3_inputs.size() != size_t(color0 != node.color3_inputs.end()) +
                                           size_t(color90 != node.color3_inputs.end()) ||
          node.inputs.size() != size_t(exponent != node.inputs.end()) ||
          !node.int_inputs.empty() || !node.float4_inputs.empty() ||
          !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
          !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
          !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty() || node.outputs.size() != 1)
      {
        return false;
      }
      continue;
    }

    /* add_bsdf_id/lama_add_bsdf_id are likewise dual-purpose (see the
     * closure-producer comment above) -- add_edf_id/lama_add_edf_id have no
     * other flavor and are always SurfaceShader-typed. */
    if (((node.nodedef == add_bsdf_id || node.nodedef == lama_add_bsdf_id) &&
         node.outputs.count("out") && node.outputs.at("out") == Type::SurfaceShader) ||
        node.nodedef == add_edf_id || node.nodedef == lama_add_edf_id)
    {
      const auto output = node.outputs.find("out");
      const auto in1 = node.links.find("in1");
      const auto in2 = node.links.find("in2");
      const Type closure_type = generic_surface_closure_type(node.nodedef);
      const bool lama_add = node.nodedef == lama_add_bsdf_id || node.nodedef == lama_add_edf_id;
      const auto weight1 = node.inputs.find("weight1");
      const auto weight2 = node.inputs.find("weight2");
      /* Batch 11: each LAMA weight is a finite literal XOR a float link. */
      const auto weight_ok = [&](const char *name) {
        const auto literal = node.inputs.find(name);
        const auto link = node.links.find(name);
        if ((literal != node.inputs.end()) == (link != node.links.end())) {
          return false;
        }
        return literal != node.inputs.end() ?
                   std::isfinite(literal->second) :
                   validate_link(link->second, Type::Float, *nodes_by_name);
      };
      const size_t weight_links = size_t(node.links.contains("weight1")) +
                                  size_t(node.links.contains("weight2"));
      if (output == node.outputs.end() || output->second != Type::SurfaceShader ||
          in1 == node.links.end() || in2 == node.links.end() ||
          !validate_link(in1->second, Type::SurfaceShader, *nodes_by_name) ||
          !validate_link(in2->second, Type::SurfaceShader, *nodes_by_name) ||
          generic_surface_closure_type(nodes_by_name->at(in1->second.source_node)->nodedef) !=
              closure_type ||
          generic_surface_closure_type(nodes_by_name->at(in2->second.source_node)->nodedef) !=
              closure_type ||
          !supported_generic_surface_closure(
              nodes_by_name->at(in1->second.source_node)->nodedef) ||
          !supported_generic_surface_closure(
              nodes_by_name->at(in2->second.source_node)->nodedef) ||
          node.links.size() != 2 + (lama_add ? weight_links : 0) ||
          (lama_add ? (!weight_ok("weight1") || !weight_ok("weight2") ||
                       node.inputs.size() + weight_links != 2) :
                      !node.inputs.empty()) ||
          !node.int_inputs.empty() || !node.color3_inputs.empty() || !node.float4_inputs.empty() ||
          !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
          !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
          !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty() || node.outputs.size() != 1)
      {
        return false;
      }
      continue;
    }

    /* ND_multiply_edfF/ND_multiply_edfC -- see the constant declarations
     * above. Unlike multiply_bsdff_id/multiply_bsdfc_id just below, these
     * have no BSDF-typed flavor (mirrors mix_edf_id/add_edf_id further
     * above), so there is no Type::SurfaceShader dual-purpose gate: any node
     * with this nodedef is admitted here directly. */
    if (node.nodedef == multiply_edff_id || node.nodedef == multiply_edfc_id) {
      const auto output = node.outputs.find("out");
      const auto in1 = node.links.find("in1");
      const Type closure_type = generic_surface_closure_type(node.nodedef);
      bool ok = false;
      if (node.nodedef == multiply_edff_id) {
        const auto in2_literal = node.inputs.find("in2");
        ok = in2_literal != node.inputs.end() && !node.links.contains("in2") &&
             std::isfinite(in2_literal->second) && node.inputs.size() == 1 &&
             node.color3_inputs.empty();
      }
      else {
        /* Only a literal, uniform-channel (R==G==B) tint is admitted here --
         * same genuine Cycles limitation (MixClosureNode.fac is a single
         * scalar) as multiply_bsdfc_id below. */
        const auto in2_literal = node.color3_inputs.find("in2");
        ok = in2_literal != node.color3_inputs.end() && !node.links.contains("in2") &&
             std::isfinite(in2_literal->second.x) && std::isfinite(in2_literal->second.y) &&
             std::isfinite(in2_literal->second.z) &&
             in2_literal->second.x == in2_literal->second.y &&
             in2_literal->second.y == in2_literal->second.z && node.color3_inputs.size() == 1 &&
             node.inputs.empty();
      }
      if (!ok || output == node.outputs.end() || output->second != Type::SurfaceShader ||
          in1 == node.links.end() ||
          !validate_link(in1->second, Type::SurfaceShader, *nodes_by_name) ||
          generic_surface_closure_type(nodes_by_name->at(in1->second.source_node)->nodedef) !=
              closure_type ||
          !supported_generic_surface_closure(
              nodes_by_name->at(in1->second.source_node)->nodedef) ||
          node.links.size() != 1 || !node.int_inputs.empty() || !node.float4_inputs.empty() ||
          !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
          !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
          !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty() || node.outputs.size() != 1)
      {
        return false;
      }
      continue;
    }

    /* multiply_bsdff_id/multiply_bsdfc_id are dual-purpose like
     * add_bsdf_id/mix_bsdf_id above -- when SurfaceShader-typed (generic
     * <surface> closure-graph flavor, produced by
     * read_connected_surface_closure()'s multiply_bsdfF/C branch in
     * usdshade_reader.cpp) they need this dedicated admission; when
     * BSDF-typed they fall through to the generic is_bsdf_combinator
     * dispatch further below unchanged. Unlike add_bsdf_id/mix_bsdf_id
     * there is no edf flavor (ND_multiply_edfF/C are distinct nodedefs,
     * validated in the dedicated block just above), so this is gated on
     * multiply_bsdff_id/multiply_bsdfc_id specifically. */
    if ((node.nodedef == multiply_bsdff_id || node.nodedef == multiply_bsdfc_id) &&
        node.outputs.count("out") && node.outputs.at("out") == Type::SurfaceShader)
    {
      const auto output = node.outputs.find("out");
      const auto in1 = node.links.find("in1");
      const Type closure_type = generic_surface_closure_type(node.nodedef);
      bool ok = false;
      if (node.nodedef == multiply_bsdff_id) {
        const auto in2_literal = node.inputs.find("in2");
        ok = in2_literal != node.inputs.end() && !node.links.contains("in2") &&
             std::isfinite(in2_literal->second) && node.inputs.size() == 1 &&
             node.color3_inputs.empty();
      }
      else {
        /* Only a literal, uniform-channel (R==G==B) tint is admitted here --
         * see the matching BSDF-typed multiply_bsdfc_id comment further
         * below (is_bsdf_combinator's validate case) for why. */
        const auto in2_literal = node.color3_inputs.find("in2");
        ok = multiply_bsdfc_is_per_channel(node) ?
                 multiply_bsdfc_per_channel_valid(node, *nodes_by_name) &&
                     node.color3_inputs.size() + node.links.size() == 2 && node.inputs.empty() :
                 (in2_literal != node.color3_inputs.end() && !node.links.contains("in2") &&
                  std::isfinite(in2_literal->second.x) && std::isfinite(in2_literal->second.y) &&
                  std::isfinite(in2_literal->second.z) &&
                  in2_literal->second.x == in2_literal->second.y &&
                  in2_literal->second.y == in2_literal->second.z &&
                  node.color3_inputs.size() == 1 && node.inputs.empty());
      }
      if (!ok || output == node.outputs.end() || output->second != Type::SurfaceShader ||
          in1 == node.links.end() ||
          !validate_link(in1->second, Type::SurfaceShader, *nodes_by_name) ||
          generic_surface_closure_type(nodes_by_name->at(in1->second.source_node)->nodedef) !=
              closure_type ||
          !supported_generic_surface_closure(
              nodes_by_name->at(in1->second.source_node)->nodedef) ||
          node.links.size() != (node.links.contains("in2") ? 2u : 1u) ||
          !node.int_inputs.empty() || !node.float4_inputs.empty() ||
          !node.vector2_inputs.empty() || !node.vector3_inputs.empty() ||
          !node.vector4_inputs.empty() || !node.matrix33_inputs.empty() ||
          !node.matrix44_inputs.empty() || !node.string_inputs.empty() ||
          !node.asset_inputs.empty() || node.outputs.size() != 1)
      {
        return false;
      }
      continue;
    }












    if (is_matrix_literal_arithmetic(node.nodedef)) {
      const bool matrix44 = is_matrix44_literal_arithmetic(node.nodedef);
      const bool unary = matrix_arithmetic_is_unary(node.nodedef);
      const bool scalar_second = matrix_arithmetic_uses_scalar_second(node.nodedef);
      const auto output = node.outputs.find("out");
      if (matrix44 && scalar_second && node.inputs.contains("in2") &&
          node.inputs.at("in2") != 0.0f)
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
       * node is checked as a runtime Matrix33 source (batch 41). */
      Link self33;
      self33.source_node = node.name;
      self33.source_output = "out";
      self33.type = Type::Matrix33;
      const bool runtime33 = matrix33_node_is_runtime(node, *nodes_by_name) &&
                             (node.nodedef == divide_matrix33_id ?
                                  matrix33_runtime_source_valid(self33, *nodes_by_name) :
                                  has_in1_link && matrix33_runtime_source_valid(in1_link->second,
                                                                                *nodes_by_name));
      const bool valid_in1 =
          matrix44 ?
              ((node.matrix44_inputs.contains("in1") != has_in1_link) &&
               (has_in1_link ? validate_link(in1_link->second, Type::Matrix44, *nodes_by_name) :
                               finite_matrix44_value(node.matrix44_inputs.at("in1")))) :
              ((node.matrix33_inputs.contains("in1") != has_in1_link) &&
               (has_in1_link ? validate_link(in1_link->second, Type::Matrix33, *nodes_by_name) :
                               finite_matrix33_value(node.matrix33_inputs.at("in1"))));
      const bool valid_matrix_in2 =
          unary || scalar_second ||
          (matrix44 ? ((node.matrix44_inputs.contains("in2") != node.links.contains("in2")) &&
                       (node.links.contains("in2") ?
                            validate_link(node.links.at("in2"), Type::Matrix44, *nodes_by_name) :
                            finite_matrix44_arithmetic_operand(
                                node.nodedef, "in2", node.matrix44_inputs.at("in2")))) :
                      ((node.matrix33_inputs.contains("in2") != node.links.contains("in2")) &&
                       (node.links.contains("in2") ?
                            validate_link(node.links.at("in2"), Type::Matrix33, *nodes_by_name) :
                            finite_matrix33_value(node.matrix33_inputs.at("in2")))));
      const bool valid_scalar = !scalar_second || (node.inputs.contains("in2") &&
                                                   std::isfinite(node.inputs.at("in2")));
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
      continue;
    }

    if (is_creatematrix_matrix33(node.nodedef) || is_creatematrix_matrix44(node.nodedef)) {
      const bool matrix44 = is_creatematrix_matrix44(node.nodedef);
      const bool vector4_inputs = node.nodedef == creatematrix_vector4_matrix44_id;
      const auto output = node.outputs.find("out");
      const auto valid_vector3 = [&](const char *name) {
        const auto value = node.vector3_inputs.find(name);
        const auto link = node.links.find(name);
        if (link != node.links.end()) {
          /* ND_creatematrix_vector3_matrix44 rows may be connected vector3s (lineage:
           * creatematrix44-full16 lanes accepted by the private hosts, graph 4c932406). The
           * matrix is then a runtime value with the vector4 form's consumer boundary. */
          /* Batch 9: ND_creatematrix_vector3_matrix33 rows may be connected too; the
           * matrix is then a runtime Matrix33 (matrix33_runtime_source_valid()). */
          return value == node.vector3_inputs.end() &&
                 validate_link(link->second, Type::Vector3, *nodes_by_name);
        }
        return value != node.vector3_inputs.end() && finite_value(value->second);
      };
      /* A static projective (non-affine) Matrix44 has no Transform carrier. It is admitted only
       * when every consumer folds all sixteen cells at lower() time: the 'mat' input of
       * ND_transformmatrix_vector4 / ND_transformmatrix_vector3M4 (lineage: graph 4c932406). */
      const auto only_full_matrix_consumers = [&]() {
        for (const Node &consumer : source.nodes) {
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
      continue;
    }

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
        const auto in_link = node.links.find("in");
        const bool has_in_link = in_link != node.links.end();
        const bool valid_in = has_in_link ?
                                  (!node.vector2_inputs.contains("in") &&
                                   !node.vector3_inputs.contains("in") &&
                                   validate_link(in_link->second,
                                                 vector2 ? Type::Vector2 : Type::Vector3,
                                                 *nodes_by_name)) :
                                  (vector2 ? (node.vector2_inputs.contains("in") &&
                                              finite_value(node.vector2_inputs.at("in"))) :
                                             (node.vector3_inputs.contains("in") &&
                                              finite_value(node.vector3_inputs.at("in"))));
        const auto mat_link = node.links.find("mat");
        const bool has_mat_link = mat_link != node.links.end();
        const bool valid_mat = has_mat_link ?
                                   (!node.matrix33_inputs.contains("mat") &&
                                    matrix33_runtime_source_valid(mat_link->second,
                                                                  *nodes_by_name)) :
                                   (node.matrix33_inputs.contains("mat") &&
                                    finite_matrix33_value(node.matrix33_inputs.at("mat")));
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
        continue;
      }
      if (transformmatrix_vector3m4_is_runtime(node, *nodes_by_name)) {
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
                                  (node.vector3_inputs.contains("in") &&
                                   finite_value(node.vector3_inputs.at("in")));
        const auto mat_link = node.links.find("mat");
        const bool has_mat_link = mat_link != node.links.end();
        const bool valid_mat = has_mat_link ?
                                   (!node.matrix44_inputs.contains("mat") &&
                                    matrix44_runtime_source_valid(mat_link->second,
                                                                  *nodes_by_name)) :
                                   (node.matrix44_inputs.contains("mat") &&
                                    finite_matrix44_components(node.matrix44_inputs.at("mat")));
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
        continue;
      }
      if (output_type == Type::Vector4 && transformmatrix_vector4_is_runtime(node, *nodes_by_name))
      {
        /* Runtime lowering (see matrix44_runtime_source_valid()): 'in' is a
         * finite literal XOR a vector4 link, 'mat' a static literal/link or a
         * runtime Matrix44 source. */
        const auto in_link = node.links.find("in");
        const bool has_in_link = in_link != node.links.end();
        const bool valid_in = has_in_link ?
                                  (!node.vector4_inputs.contains("in") &&
                                   validate_link(in_link->second, Type::Vector4, *nodes_by_name)) :
                                  (node.vector4_inputs.contains("in") &&
                                   finite_value(node.vector4_inputs.at("in")));
        const auto mat_link = node.links.find("mat");
        const bool has_mat_link = mat_link != node.links.end();
        const bool valid_mat = has_mat_link ?
                                   (!node.matrix44_inputs.contains("mat") &&
                                    matrix44_runtime_source_valid(mat_link->second,
                                                                  *nodes_by_name)) :
                                   (node.matrix44_inputs.contains("mat") &&
                                    finite_matrix44_components(node.matrix44_inputs.at("mat")));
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
        continue;
      }
      const bool valid_vector =
          output_type == Type::Vector2 ?
              (node.vector2_inputs.contains("in") && finite_value(node.vector2_inputs.at("in"))) :
          output_type == Type::Vector3 ?
              (node.vector3_inputs.contains("in") && finite_value(node.vector3_inputs.at("in"))) :
              (node.vector4_inputs.contains("in") && finite_value(node.vector4_inputs.at("in")));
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
      continue;
    }

    if (is_determinant_matrix(node.nodedef)) {
      const bool matrix44 = node.nodedef == determinant_matrix44_id;
      const auto output = node.outputs.find("out");
      if (matrix33_consumer_is_runtime(node, *nodes_by_name)) {
        /* Connected Matrix33 (static or runtime): evaluated by the runtime
         * Matrix33 pass, which folds a static source to a constant. */
        if (output == node.outputs.end() || output->second != Type::Float ||
            node.outputs.size() != 1 || node.links.size() != 1 ||
            !matrix33_runtime_source_valid(node.links.at("in"), *nodes_by_name) ||
            !node.inputs.empty() || !node.int_inputs.empty() || !node.color3_inputs.empty() ||
            !node.float4_inputs.empty() || !node.vector2_inputs.empty() ||
            !node.vector3_inputs.empty() || !node.vector4_inputs.empty() ||
            !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
            !node.string_inputs.empty() || !node.asset_inputs.empty())
        {
          return false;
        }
        continue;
      }
      if (matrix44_consumer_is_runtime(node)) {
        /* Connected Matrix44 (static or runtime): evaluated by the runtime
         * Matrix44 pass, which folds a static source to a constant. Exactly
         * one source: a link and no literal. */
        if (output == node.outputs.end() || output->second != Type::Float ||
            node.outputs.size() != 1 || node.links.size() != 1 ||
            !matrix44_runtime_source_valid(node.links.at("in"), *nodes_by_name) ||
            !node.inputs.empty() || !node.int_inputs.empty() || !node.color3_inputs.empty() ||
            !node.float4_inputs.empty() || !node.vector2_inputs.empty() ||
            !node.vector3_inputs.empty() || !node.vector4_inputs.empty() ||
            !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
            !node.string_inputs.empty() || !node.asset_inputs.empty())
        {
          return false;
        }
        continue;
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
      continue;
    }

    /* Task 6: matrix boundary. Both share the general shape/finiteness
     * pattern established for constant_color4/constant_vector4, plus a
     * matrix-specific structural constraint: matrix44's stored last column
     * must be exactly {0, 0, 0, 1} (a genuinely affine 4x4), the exact
     * subset for which Cycles' native `Transform` device representation
     * (see lower()) is a zero-loss encoding, not a lossy truncation. */



    if (is_translation_passthrough(node.nodedef)) {
      if (!validate_translation_passthrough_node(node, *nodes_by_name)) {
        return false;
      }
      continue;
    }

    if (Type output_type; blur_type(node.nodedef, &output_type)) {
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
      const bool literal_finite = !has_literal ? true :
                                  output_type == Type::Float ?
                                                 std::isfinite(node.inputs.at("in")) :
                                  output_type == Type::Color3 ?
                                                 finite_value(node.color3_inputs.at("in")) :
                                  output_type == Type::Color4 ?
                                                 finite_value(node.float4_inputs.at("in")) :
                                  output_type == Type::Vector2 ?
                                                 finite_value(node.vector2_inputs.at("in")) :
                                  output_type == Type::Vector3 ?
                                                 finite_value(node.vector3_inputs.at("in")) :
                                                 finite_value(node.vector4_inputs.at("in"));
      const bool valid_filter = filtertype != node.string_inputs.end() &&
                                (filtertype->second == "box" || filtertype->second == "gaussian");
      if (size == node.inputs.end() || size->second != 0.0f || !valid_filter ||
          has_link == has_literal ||
          (has_link && !validate_link(input->second, output_type, *nodes_by_name)) ||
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
      continue;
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
       * the same Cycles closure, see the lower() comment below. */
      const bool int_inputs_ok = node.int_inputs.empty() ||
                                 (node.nodedef == oren_nayar_diffuse_bsdf_id &&
                                  node.int_inputs.size() == 1 &&
                                  node.int_inputs.contains("energy_compensation") &&
                                  (node.int_inputs.at("energy_compensation") == 0 ||
                                   node.int_inputs.at("energy_compensation") == 1));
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
               (literal != node.inputs.end() ?
                    std::isfinite(literal->second) :
                    validate_link(link->second, Type::Float, *nodes_by_name));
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
                    validate_link(link->second, Type::Color3, *nodes_by_name));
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
                    validate_link(link->second, Type::Vector3, *nodes_by_name));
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
         * materialx_oren_nayar_reference.compensated_lobe_vs_materialx_1_39_4, batch 51):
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
         * Batch 54: 0 is admitted only at roughness 0, where both lobes are Lambert
         * (lama_diffuse_energy_compensation_zero_ok); 0 at roughness > 0 would render
         * the compensated lobe and is refused. A fractional blend and a linked value
         * stay refused. */
        ok = weight_literal_ok(1.0f) && valid_float("roughness", 0.0f) &&
             valid_color3("color", make_float3(0.18f, 0.18f, 0.18f)) &&
             valid_vector3_opt("normal") &&
             (node.nodedef != lama_diffuse_id ||
              ((!node.inputs.contains("energyCompensation") ||
                (lama_diffuse_energy_compensation_ok(node.inputs.at("energyCompensation")) &&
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
         * sheen_conty_kulla_microfiber_roughness() -- an APPROXIMATION, not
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
        const float weight_value = node.inputs.contains("weight") ? node.inputs.at("weight") :
                                                                    1.0f;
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
        const float3 tint_r = node.color3_inputs.contains("tint_R") ?
                                  node.color3_inputs.at("tint_R") :
                                  make_float3(1.0f, 1.0f, 1.0f);
        const float3 tint_tt = node.color3_inputs.contains("tint_TT") ?
                                   node.color3_inputs.at("tint_TT") :
                                   make_float3(1.0f, 1.0f, 1.0f);
        const float3 tint_trt = node.color3_inputs.contains("tint_TRT") ?
                                    node.color3_inputs.at("tint_TRT") :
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
      continue;
    }

    /* Real BSDF closure combinators: ND_add_bsdf, ND_mix_bsdf,
     * ND_multiply_bsdfF, ND_multiply_bsdfC. `in1`/`in2` (or `fg`/`bg` for
     * mix_bsdf) must themselves resolve to a lowerable Type::BSDF subgraph
     * -- validate_link() checks the link's own type/shape, and the
     * surrounding per-node loop over source.nodes already validates every
     * other node in the graph (including that link's source node) against
     * this same dispatch, so a source node that is neither a bsdf-producer
     * leaf nor another combinator is rejected there, not here. */
    if (is_bsdf_combinator(node.nodedef)) {
      const auto output = node.outputs.find("out");
      if (output == node.outputs.end() || output->second != Type::BSDF ||
          node.outputs.size() != 1 || !node.int_inputs.empty() || !node.vector2_inputs.empty() ||
          !node.vector3_inputs.empty() || !node.vector4_inputs.empty() ||
          !node.float4_inputs.empty() || !node.string_inputs.empty() ||
          !node.matrix33_inputs.empty() || !node.matrix44_inputs.empty() ||
          !node.asset_inputs.empty())
      {
        return false;
      }

      bool ok = false;
      if (node.nodedef == add_bsdf_id || node.nodedef == lama_add_bsdf_id) {
        const auto in1 = node.links.find("in1");
        const auto in2 = node.links.find("in2");
        const auto weight1 = node.inputs.find("weight1");
        const auto weight2 = node.inputs.find("weight2");
        const bool lama_add = node.nodedef == lama_add_bsdf_id;
        /* Batch 11: each LAMA weight is a finite literal XOR a float link. */
        const auto weight_ok = [&](const char *name) {
          const auto literal = node.inputs.find(name);
          const auto link = node.links.find(name);
          if ((literal != node.inputs.end()) == (link != node.links.end())) {
            return false;
          }
          return literal != node.inputs.end() ?
                     std::isfinite(literal->second) :
                     validate_link(link->second, Type::Float, *nodes_by_name);
        };
        const size_t weight_links = size_t(node.links.contains("weight1")) +
                                    size_t(node.links.contains("weight2"));
        (void)weight1;
        (void)weight2;
        ok = in1 != node.links.end() && in2 != node.links.end() &&
             validate_link(in1->second, Type::BSDF, *nodes_by_name) &&
             validate_link(in2->second, Type::BSDF, *nodes_by_name) &&
             node.links.size() == 2 + (lama_add ? weight_links : 0) &&
             (lama_add ? (weight_ok("weight1") && weight_ok("weight2") &&
                          node.inputs.size() + weight_links == 2) :
                         node.inputs.empty()) &&
             node.color3_inputs.empty();
      }
      else if (node.nodedef == multiply_bsdff_id) {
        /* Scale a BSDF by a literal float weight. `in2` must be literal --
         * it is lowered as MixClosureNode.fac, see the mix_bsdf comment
         * below for why a linked float is real capability there; here it is
         * kept literal-only to match multiply_bsdfC's genuine literal-only
         * limitation (see that branch's comment) rather than diverging
         * without reason between the two multiply_bsdf* siblings. */
        const auto in1 = node.links.find("in1");
        const auto in2_literal = node.inputs.find("in2");
        ok = in1 != node.links.end() && validate_link(in1->second, Type::BSDF, *nodes_by_name) &&
             in2_literal != node.inputs.end() && !node.links.contains("in2") &&
             std::isfinite(in2_literal->second) && node.links.size() == 1 &&
             node.inputs.size() == 1 && node.color3_inputs.empty();
      }
      else if (node.nodedef == multiply_bsdfc_id) {
        /* Scale a BSDF by a color3 tint. Cycles has no per-channel closure
         * weighting primitive (MixClosureNode.fac is a single scalar, and
         * there is no other closure-combining node in shader_nodes.h/.cpp)
         * -- so only a literal, uniform-channel (R==G==B) tint is admitted,
         * since that degenerates exactly to a scalar MixClosureNode.fac
         * with no loss. A non-uniform tint, or one fed by a link, is
         * rejected here rather than approximated.
         *
         * Rejected alternative: recursively folding a non-uniform literal
         * tint into the underlying bsdf-producer leaf's own literal
         * color-role socket (mirroring the VDF coefficient folding in
         * usdshade_reader.cpp's read_vdf_coefficients()). That was not
         * implemented: `in1`'s source node can be referenced by more than
         * one downstream link (this file's Node graph shares nodes by
         * name), so mutating its stored literal color in place to bake in
         * the tint would silently corrupt any other consumer of that same
         * bsdf-producer node -- correctly doing so would require detecting
         * single-use and/or cloning the producer node, which is
         * disproportionate complexity for representing content that could
         * already just author the tint directly into the producer's own
         * color-role literal. */
        const auto in1 = node.links.find("in1");
        const auto in2_literal = node.color3_inputs.find("in2");
        const bool uniform = in2_literal != node.color3_inputs.end() &&
                             std::isfinite(in2_literal->second.x) &&
                             std::isfinite(in2_literal->second.y) &&
                             std::isfinite(in2_literal->second.z) &&
                             in2_literal->second.x == in2_literal->second.y &&
                             in2_literal->second.y == in2_literal->second.z;
        ok = in1 != node.links.end() && validate_link(in1->second, Type::BSDF, *nodes_by_name) &&
             node.inputs.empty() &&
             (multiply_bsdfc_is_per_channel(node) ?
                  multiply_bsdfc_per_channel_valid(node, *nodes_by_name) &&
                      node.color3_inputs.size() + node.links.size() == 2 :
                  uniform && !node.links.contains("in2") && node.links.size() == 1 &&
                      node.color3_inputs.size() == 1);
      }
      else if (node.nodedef == mix_bsdf_id || node.nodedef == lama_mix_bsdf_id) {
        /* `mix` may be literal or linked: this file's own ND_mix_float/
         * ND_mix_color3 lowering already connects a linked "mix" factor
         * straight into a Mix*Node's Fac-equivalent socket (see is_mix()
         * handling above and its `mix_link`/`connect_if_linked("mix", ...)`
         * connect-phase counterpart) -- MixClosureNode.fac is the same kind
         * of plain SVM float socket, so there is no genuine capability gap
         * here; restricting it to literal-only would be arbitrary caution,
         * not a real limitation. */
        const auto fg = node.links.find("fg");
        const auto bg = node.links.find("bg");
        const auto mix_literal = node.inputs.find("mix");
        const auto mix_link = node.links.find("mix");
        ok = fg != node.links.end() && bg != node.links.end() &&
             validate_link(fg->second, Type::BSDF, *nodes_by_name) &&
             validate_link(bg->second, Type::BSDF, *nodes_by_name) &&
             ((mix_literal != node.inputs.end()) != (mix_link != node.links.end())) &&
             (mix_literal == node.inputs.end() || std::isfinite(mix_literal->second)) &&
             (mix_link == node.links.end() ||
              validate_link(mix_link->second, Type::Float, *nodes_by_name)) &&
             node.links.size() == size_t(2 + (mix_link != node.links.end())) &&
             node.inputs.size() == size_t(mix_literal != node.inputs.end()) &&
             node.color3_inputs.empty();
      }

      if (!ok) {
        return false;
      }
      continue;
    }

    return false;
  }

  visit_states.clear();
  for (const Node &node : source.nodes) {
    considering(node);
    if (!validate_acyclic(node, *nodes_by_name, &visit_states)) {
      return false;
    }
  }
  /* Past the per-node loops: anything that fails below is a graph-level
   * rejection (terminal wiring), not attributable to one node. */
  if (failed_node)
    *failed_node = nullptr;
  if (source.has_displacement &&
      ((!source.displacement_is_vector3 && source.displacement.is_linked &&
        (source.displacement.link.type != Type::Float ||
         !validate_link(source.displacement.link, Type::Float, *nodes_by_name))) ||
       (source.displacement_is_vector3 && source.displacement_vector3.is_linked &&
        (source.displacement_vector3.link.type != Type::Vector3 ||
         !validate_link(source.displacement_vector3.link, Type::Vector3, *nodes_by_name))) ||
       (source.displacement_scale.is_linked &&
        (source.displacement_scale.link.type != Type::Float ||
         !validate_link(source.displacement_scale.link, Type::Float, *nodes_by_name)))))
  {
    return false;
  }

  /* Task 3: volume terminal is preserved atomically with any co-authored
   * surface/displacement terminals -- validate its links exactly like
   * displacement's, so a malformed volume link fails the whole material
   * before any terminal (surface, volume, or displacement) is committed.
   *
   * 'absorption'/'scattering' are MaterialX vector3 (Type::Vector3), not
   * color3 -- see read_volume_color_input()'s comment in
   * usdshade_reader.cpp for why. */
  if (source.has_volume &&
      ((source.volume_absorption.is_linked &&
        (source.volume_absorption.link.type != Type::Vector3 ||
         !validate_link(source.volume_absorption.link, Type::Vector3, *nodes_by_name))) ||
       (source.volume_scattering.is_linked &&
        (source.volume_scattering.link.type != Type::Vector3 ||
         !validate_link(source.volume_scattering.link, Type::Vector3, *nodes_by_name))) ||
       (source.volume_anisotropy.is_linked &&
        (source.volume_anisotropy.link.type != Type::Float ||
         !validate_link(source.volume_anisotropy.link, Type::Float, *nodes_by_name))) ||
       (source.volume_emission.is_linked &&
        (source.volume_emission.link.type != Type::Color3 ||
         !validate_link(source.volume_emission.link, Type::Color3, *nodes_by_name)))))
  {
    return false;
  }

  return true;
}

/**
 * Color4 sources whose alpha is an output socket ON THE LOWERED NODE ITSELF,
 * rather than a separate "<name>.Alpha" companion node registered in
 * lowered_nodes.
 *
 * Two places resolve a color4's alpha and they MUST agree on this set:
 * lowered_color4_alpha_output() below, and lower()'s ND_extract_color4
 * index-3 branch. They did not. lower() treated ND_image_color4 as the only
 * same-node source and looked up "<name>.Alpha" for everything else, so
 * extract(index 3) off ND_geompropvalue_color4 -- which lowers to a single
 * AttributeNode with no companion -- hit an unguarded .at() and threw
 * std::out_of_range during Cycles sync. Measured 2026-09-15: the renderer
 * died with exit 127 before ANY shader reached ShaderGraph::finalize, which
 * is why it read as a crash inside Cycles rather than a lowering fault.
 * ND_tiledimage_color4 had the identical latent bug.
 */
bool color4_alpha_is_on_lowered_node(const string &nodedef)
{
  return nodedef == image_color4_id || nodedef == tiledimage_color4_id ||
         nodedef == geompropvalue_color4_id;
}

ShaderOutput *lowered_color4_alpha_output(
    const Link &link,
    const unordered_map<string, const Node *> &nodes_by_name,
    const unordered_map<string, ShaderNode *> &lowered_nodes);

ShaderOutput *lowered_vector4_w_output(const Link &link,
                                       const unordered_map<string, const Node *> &nodes_by_name,
                                       const unordered_map<string, ShaderNode *> &lowered_nodes);

ShaderOutput *lowered_output(const Link &link,
                             const unordered_map<string, const Node *> &nodes_by_name,
                             const unordered_map<string, ShaderNode *> &lowered_nodes)
{
  /* Checked prologue: either lookup missing was an unguarded `.at()` throw
   * out of the dispatch path into the renderer (the C-13 crash class). Both
   * states are unreachable past validate()/lower_nodes() for conforming
   * graphs and now fail closed through the chains' trailing-nullptr
   * convention instead. */
  const Node *const *source_entry = ResolveContext::find(nodes_by_name, link.source_node);
  if (source_entry == nullptr) {
    return nullptr;
  }
  const Node &source = **source_entry;
  /* Registered NodeDefs resolve their outputs through the registry BEFORE
   * the lowered_nodes lookup below, so a family's lower_create owes no bare
   * `node.name` emplace unless its own resolver relies on one; unregistered
   * ids fall through to the chains below unchanged. */
  if (const NodeDefHandlers *handlers = nodedef_registry().find(source.nodedef);
      handlers && handlers->resolve_output)
  {
    return handlers->resolve_output(link, source, ResolveContext{nodes_by_name, lowered_nodes});
  }
  ShaderNode *const *lowered_entry = ResolveContext::find(lowered_nodes, link.source_node);
  if (lowered_entry == nullptr) {
    return nullptr;
  }
  ShaderNode *lowered = *lowered_entry;
  if (source.nodedef == dot_surfaceshader_id) {
    return lowered_output(source.links.at("in"), nodes_by_name, lowered_nodes);
  }
  if (is_translation_passthrough(source.nodedef)) {
    const TranslationPassthroughSpec *spec = translation_passthrough_spec(source.nodedef,
                                                                          link.source_output);
    if (!spec) {
      return nullptr;
    }
    const auto input = source.links.find(spec->input_name);
    if (input != source.links.end()) {
      return lowered_output(input->second, nodes_by_name, lowered_nodes);
    }
    if (spec->type == Type::Float) {
      return lowered->output("Value");
    }
    if (spec->type == Type::Color3) {
      return lowered->output("Color");
    }
    if (spec->type == Type::Vector3) {
      return lowered->output("Vector");
    }
    if (spec->type == Type::Boolean) {
      return lowered_nodes.at(link.source_node + ".float")->output("Value");
    }
    return nullptr;
  }
  if (blur_type(source.nodedef, nullptr)) {
    if (const auto input = source.links.find("in"); input != source.links.end()) {
      return lowered_output(input->second, nodes_by_name, lowered_nodes);
    }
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
  if (scalar_blend_type(source.nodedef, nullptr) ||
      (color_blend_type(source.nodedef, nullptr) && !is_exact_color_burn_dodge(source.nodedef)))
  {
    return lowered->output("Result");
  }
  if (link.type == Type::Color3) {
    if (source.nodedef == artistic_ior_id) {
      if (link.source_output != "ior" && link.source_output != "extinction") {
        return nullptr;
      }
      return lowered_nodes.at(link.source_node + "." + link.source_output)->output("Color");
    }
    return lowered->output("Color");
  }
  if (link.type == Type::Float) {
    if (is_randomfloat(source.nodedef)) {
      return lowered->output("Result");
    }
    if (is_determinant_matrix(source.nodedef)) {
      return lowered->output("Value");
    }
    if (source.nodedef == clamp_float_id || is_randomfloat(source.nodedef)) {
      return lowered->output("Result");
    }
    if (source.nodedef == facingratio_float_id) {
      return lowered->output("Value");
    }
    return lowered->output("Value");
  }
  if (link.type == Type::Vector2) {
    if (source.nodedef == chiang_hair_roughness_id) {
      if (!is_chiang_hair_roughness_output(link.source_output)) {
        return nullptr;
      }
      return lowered_nodes.at(link.source_node + "." + link.source_output)->output("Vector");
    }
    if (source.nodedef == clamp_vector2fa_id) {
      return lowered->output("Vector");
    }
    if (is_transformmatrix_vector2(source.nodedef)) {
      return lowered->output("Vector");
    }
    if (vector2_invert_type(source.nodedef, nullptr)) {
      return lowered->output("Vector");
    }
    return lowered->output("Vector");
  }
  if (link.type == Type::Vector3) {
    if (source.nodedef == deon_hair_absorption_from_melanin_id) {
      return lowered->output("Vector");
    }
    if (source.nodedef == chiang_hair_absorption_from_color_id) {
      return lowered->output("Vector");
    }
    if (source.nodedef == normalmap_float_id || source.nodedef == normalmap_vector2_id) {
      return lowered->output("Normal");
    }
    if (source.nodedef == heighttonormal_vector3_id) {
      return lowered->output("Vector");
    }
    if (source.nodedef == mix_vector3_id ||
        source.nodedef == mix_vector3_vector3_id || vector_math_type(source.nodedef, nullptr) ||
        vector3_binary_component_math_type(source.nodedef, nullptr) ||
        is_safepower_vector3(source.nodedef) ||
        vector3_domain_math_type(source.nodedef, nullptr) ||
        vector3_atan2_type(source.nodedef, nullptr) ||
        vector3_invert_type(source.nodedef, nullptr) ||
        source.nodedef == clamp_vector3_id || source.nodedef == clamp_vector3fa_id ||
        is_transformmatrix_vector3(source.nodedef))
    {
      return lowered->output("Vector");
    }
  }
  if (source.nodedef == randomcolor_float_id || source.nodedef == randomcolor_integer_id) {
    return lowered->output("Color");
  }
  if (link.type == Type::Vector4) {
    /* NOT a procedural-noise family term (those resolve through the
     * registry hook above): native_noise_or_fractal_output_type() falls back
     * to a "vector4" substring test, so this branch is the section's generic
     * catch-all for vector4-named producers the membership list below does
     * not spell out. Measured when the noise family moved: removing it broke
     * no listed producer, but it is kept for exact behavior parity with the
     * substring fallback. */
    if (native_noise_or_fractal_output_type(source.nodedef) == Type::Vector4) {
      return lowered->output("Vector");
    }
    if (is_vector4_math_or_clamp(source.nodedef) || is_mix(source.nodedef) ||
        is_transformmatrix_vector4(source.nodedef))
    {
      return lowered->output("Vector");
    }
  }
  if (link.type == Type::Matrix33 || link.type == Type::Matrix44) {
    return lowered->output("Object");
  }
  if (link.type == Type::BSDF) {
    /* AddClosureNode/MixClosureNode's output socket is "Closure", not
     * "BSDF"/"BSSRDF" like the bsdf-producer leaves' BsdfNode subclasses. */
    if (is_bsdf_combinator(source.nodedef)) {
      return lowered->output("Closure");
    }
    /* MaterialXSubsurfaceScatteringNode's closure output socket is "BSSRDF", not
     * "BSDF" like every other BsdfNode subclass. */
    return lowered->output(source.nodedef == subsurface_bsdf_id ? "BSSRDF" : "BSDF");
  }
  if (link.type == Type::SurfaceShader) {
    if (const char *output_name = generic_surface_closure_output_name(source)) {
      return lowered->output(output_name);
    }
  }
  return nullptr;
}

ShaderOutput *lowered_color4_alpha_output(const Link &link,
                                          const unordered_map<string, const Node *> &nodes_by_name,
                                          const unordered_map<string, ShaderNode *> &lowered_nodes)
{
  const Node &source = *nodes_by_name.at(link.source_node);
  /* Registered NodeDefs with the sidecar hook resolve their alpha through
   * the registry; every other id falls through to the chain below
   * unchanged. A registering family must verify that no branch above its
   * old position in this chain can match its ids (verified for triplanar,
   * the geometric, textures, color, conditionals/switch and color4-sidecar
   * families: every earlier branch gates on explicit ids or predicates
   * outside the registering family). */
  if (const NodeDefHandlers *handlers = nodedef_registry().find(source.nodedef);
      handlers && handlers->lowered_color4_alpha)
  {
    return handlers->lowered_color4_alpha(
        link, source, ResolveContext{nodes_by_name, lowered_nodes});
  }
  if (source.nodedef == blur_color4_id) {
    if (const auto input = source.links.find("in"); input != source.links.end()) {
      return lowered_color4_alpha_output(input->second, nodes_by_name, lowered_nodes);
    }
    return lowered_nodes.at(link.source_node + ".Alpha")->output("Value");
  }
  return nullptr;
}

ShaderOutput *lowered_vector4_w_output(const Link &link,
                                       const unordered_map<string, const Node *> &nodes_by_name,
                                       const unordered_map<string, ShaderNode *> &lowered_nodes)
{
  const Node &source = *nodes_by_name.at(link.source_node);
  /* Registered NodeDefs with the sidecar hook resolve their W through the
   * registry; every other id falls through to the chain below unchanged.
   * A registering family must verify that no branch above its old position
 * in this chain can match its ids (verified for triplanar, the geometric,
 * textures, color, conditionals/switch and color4-sidecar families: every
 * earlier branch gates on explicit ids or predicates outside the
 * registering family; the
 * registering family (also verified for the vector and combine/separate
 * families); the
 * trailing noise-named "vector4" substring catch-all below can also name the
 * REGISTERED image/tiledimage vector4 ids and the vector4-named conditional
 * and switch ids, which resolve through the hook above and never reach it). */
  if (const NodeDefHandlers *handlers = nodedef_registry().find(source.nodedef);
      handlers && handlers->lowered_vector4_w)
  {
    return handlers->lowered_vector4_w(link, source, ResolveContext{nodes_by_name, lowered_nodes});
  }
  if (source.nodedef == blur_vector4_id) {
    if (const auto input = source.links.find("in"); input != source.links.end()) {
      return lowered_vector4_w_output(input->second, nodes_by_name, lowered_nodes);
    }
    return lowered_nodes.at(link.source_node + ".W")->output("Value");
  }
  if (is_vector4_math_or_clamp(source.nodedef) ||
      /* NOT a procedural-noise family term (the family's W resolves through
       * the registry hook above): native_noise_or_fractal_output_type()
       * falls back to a "vector4" substring test, so this term is the
       * chain's generic catch-all for vector4-named producers that build a
       * ".W" companion but are not spelled out in this list. A literal
       * ND_dot_vector4 used to resolve its W only through this term, until
       * the value/dot family registered its own W hooks
       * (lower_logic.cpp). */
      native_noise_or_fractal_output_type(source.nodedef) == Type::Vector4 ||
      is_mix(source.nodedef) || is_transformmatrix_vector4(source.nodedef))
  {
    return lowered_nodes.at(link.source_node + ".W")->output("Value");
  }
  return nullptr;
}

/* STAY for the vector4-math arms still in this file; lower_math_range.cpp
 * carries its own copies. */
float color4_channel_value(const float4 &value, const char *channel)
{
  if (channel[0] == 'R') {
    return value.x;
  }
  if (channel[0] == 'G') {
    return value.y;
  }
  if (channel[0] == 'B') {
    return value.z;
  }
  return value.w;
}


float vector4_channel_value(const float4 &value, const char *channel)
{
  if (channel[0] == 'X') {
    return value.x;
  }
  if (channel[0] == 'Y') {
    return value.y;
  }
  if (channel[0] == 'Z') {
    return value.z;
  }
  return value.w;
}

}  // namespace

/* Shared-service members of the registry contexts (nodedef_registry.h).
 * They forward to this file's internal helpers; when a lower_core.cpp is
 * carved out, the helpers move there and these forwarders follow. */

ShaderOutput *ResolveContext::resolve(const Link &link) const
{
  return lowered_output(link, nodes_by_name, lowered_nodes);
}

ShaderOutput *ResolveContext::resolve_color4_alpha(const Link &link) const
{
  return lowered_color4_alpha_output(link, nodes_by_name, lowered_nodes);
}

ShaderOutput *ResolveContext::resolve_vector4_w(const Link &link) const
{
  return lowered_vector4_w_output(link, nodes_by_name, lowered_nodes);
}

bool ValidateContext::valid_link(const Link &link, const Type expected_type) const
{
  return validate_link(link, expected_type, nodes_by_name);
}

bool ValidateContext::valid_finite_float_link(const Link &link) const
{
  return validate_finite_float_link(link, nodes_by_name);
}

bool ValidateContext::finite(const float2 &value) const
{
  return finite_value(value);
}

bool ValidateContext::finite(const float3 &value) const
{
  return finite_value(value);
}

bool ValidateContext::finite(const float4 &value) const
{
  return finite_value(value);
}

bool ValidateContext::valid_non_color_colorspace(const string &colorspace) const
{
  return non_color_image_colorspace_valid(colorspace);
}

string ValidateContext::image_controls_error(const Node &node) const
{
  return image_color3_controls_error(node);
}

ShaderOutput *LowerContext::resolve_output(const Link &link) const
{
  return lowered_output(link, nodes_by_name, lowered_nodes);
}

ShaderOutput *LowerContext::resolve_color4_alpha(const Link &link) const
{
  return lowered_color4_alpha_output(link, nodes_by_name, lowered_nodes);
}

ShaderOutput *LowerContext::resolve_vector4_w(const Link &link) const
{
  return lowered_vector4_w_output(link, nodes_by_name, lowered_nodes);
}

ustring LowerContext::non_color_colorspace(const Node &node, const string &key) const
{
  return non_color_image_colorspace(node, key);
}

InterpolationType LowerContext::image_interpolation(const string &filtertype) const
{
  return image_filter(filtertype);
}

ustring LowerContext::image_colorspace(const string &colorspace) const
{
  return image_color3_colorspace(colorspace);
}

bool validate(const Graph &source)
{
  unordered_map<string, const Node *> nodes_by_name;
  const Node *failed_node = nullptr;
  return validate(source, &nodes_by_name, &failed_node);
}

/* Build one channel of a MaterialX `range`, gamma stage included.
 *
 * MaterialX NG_range_float (stdlib_ng.mtlx) defines it as
 *     t   = remap(in, inlow, inhigh, 0, 1)
 *     g   = sign(t) * pow(abs(t), 1/gamma)
 *     out = remap(g, 0, 1, outlow, outhigh), clamped when doclamp
 * Cycles' MapRange has no gamma stage, which is why this family was previously
 * pinned to gamma == 1 and named is_linear_range_*.
 *
 * The FINAL node is named `prefix` so every caller's existing exit wiring
 * (prefix -> combine) is unchanged; the entry is `prefix + ".normalize"` and
 * exists only when there is a gamma stage, so callers wire their input to
 * `.normalize` when present and to `prefix` otherwise.
 *
 * gamma == 1 keeps the original single-node lowering: sign(t) * pow(|t|, 1) is
 * identically t, so the chain would add five nodes and change nothing. */



static bool lower_nodes(const Graph &source, ShaderGraph *graph, string *error_message)
{
  const auto fail = [&](const string &reason) {
    if (error_message)
      *error_message = reason;
    return false;
  };
  if (graph == nullptr) {
    return fail("Destination Cycles shader graph is required");
  }

  const size_t original_node_count = graph->nodes.size();
  const auto rollback = [&]() {
    graph->nodes.resize(original_node_count);
    return false;
  };

  unordered_map<string, const Node *> nodes_by_name;
  const Node *rejected = nullptr;
  if (!validate(source, &nodes_by_name, &rejected)) {
    rollback();
    if (rejected && rejected->nodedef == image_color3_id) {
      const string controls_error = image_color3_controls_error(*rejected);
      if (!controls_error.empty()) {
        return fail("MaterialX node '" + rejected->name + "' (" + rejected->nodedef +
                    ") was rejected by validate(): " + controls_error);
      }
    }
    return fail(rejected ? "MaterialX node '" + rejected->name + "' (" + rejected->nodedef +
                               ") was rejected by validate()" :
                           "MaterialX graph was rejected by validate() at the terminal wiring");
  }

  /* Color4 values are represented internally as RGB plus a parallel alpha scalar. */

  unordered_map<string, ShaderNode *> lowered_nodes;

  unordered_map<string, PrincipledBsdfNode *> standard_surface_bases;
  struct NormalMapScaleNodes {
    VectorMathNode *scaled;
    VectorMathNode *presence;
    MathNode *nonblack;
    MixNode *guard;
    /* Batch 43: runtime float scale only (null for a literal scale):
     * centered = sample - 0.5, axis = (scale, scale, 1). */
    VectorMathNode *centered = nullptr;
    CombineXYZNode *axis = nullptr;
  };
  unordered_map<string, NormalMapScaleNodes> normalmap_scale_nodes;
  const LowerContext lower_ctx{graph, nodes_by_name, lowered_nodes, error_message};
  for (const Node &node : source.nodes) {
    /* Registered NodeDefs create their Cycles nodes through the registry;
     * unregistered ids fall through to the chain below unchanged. A false
     * return has already routed its reason through the context. */
    if (const NodeDefHandlers *handlers = nodedef_registry().find(node.nodedef);
        handlers && handlers->lower_create)
    {
      if (!handlers->lower_create(node, lower_ctx)) {
        return rollback();
      }
      continue;
    }
    ShaderNode *lowered = nullptr;
    bool preserve_lowered_name = false;
    /* These Vector4/Color4 adapter branches are hoisted out of the main
     * else-if chain below (each `continue`s immediately after the shared
     * name/registration tail that the chain's fallthrough performs at the
     * bottom of the loop) purely to keep the chain's nesting depth under
     * MSVC's internal block-nesting limit (C1061); they are otherwise
     * ordinary members of that dispatch and must stay mutually exclusive
     * with every nodedef checked below. */
    if (matrix33_node_is_runtime(node, nodes_by_name)) {
      /* Runtime Matrix33: identity metadata carrier only; its consumers'
       * runtime Matrix33 pass reads the source rows directly. */
      TextureCoordinateNode *matrix = graph->create_node<TextureCoordinateNode>();
      matrix->name = node.name;
      matrix->set_ob_tfm(transform_identity());
      lowered_nodes.emplace(node.name, matrix);
      continue;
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
      continue;
    }
    if (matrix44_consumer_is_runtime(node)) {
      /* Value1 is driven (or set, for a static source) by the runtime
       * Matrix44 pass after all producers are lowered. */
      MathNode *value = graph->create_node<MathNode>();
      value->name = node.name;
      value->set_math_type(NODE_MATH_ADD);
      value->set_value2(0.0f);
      lowered_nodes.emplace(node.name, value);
      continue;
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
      continue;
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
      continue;
    }
    if (transformmatrix_vector3m4_is_runtime(node, nodes_by_name)) {
      /* Driven by the per-element [x, y, z, 1] * M expression built in the
       * runtime Matrix44 pass after all producers are lowered. */
      CombineXYZNode *vector = graph->create_node<CombineXYZNode>();
      vector->name = node.name;
      lowered_nodes.emplace(node.name, vector);
      continue;
    }
    if (node.nodedef == modulo_float_id && node.inputs.contains("in1") &&
        node.inputs.contains("in2"))
    {
      const float lhs = node.inputs.at("in1");
      const float rhs = node.inputs.at("in2");
      const float value = rhs != 0.0f ? lhs - std::floor(lhs / rhs) * rhs : 0.0f;
      ValueNode *result = graph->create_node<ValueNode>();
      result->name = node.name;
      result->set_value(value);
      lowered_nodes.emplace(node.name, result);
      continue;
    }
    /* Hoisted out of the main else-if chain (like the branches above) purely
     * to keep that chain's nesting depth under MSVC's internal block-nesting
     * limit (C1061). */
    if (is_trianglewave_float(node.nodedef)) {
      const std::pair<const char *, NodeMathType> stages[] = {{"abs", NODE_MATH_ABSOLUTE},
                                                              {"modulo", NODE_MATH_MODULO},
                                                              {"center", NODE_MATH_SUBTRACT},
                                                              {"center_abs", NODE_MATH_ABSOLUTE},
                                                              {"result", NODE_MATH_SUBTRACT}};
      for (const auto &[suffix, type] : stages) {
        MathNode *math = graph->create_node<MathNode>();
        math->name = node.name + "." + suffix;
        math->set_math_type(type);
        lowered_nodes.emplace(math->name, math);
      }
      if (const auto input = node.inputs.find("in"); input != node.inputs.end()) {
        static_cast<MathNode *>(lowered_nodes.at(node.name + ".abs"))->set_value1(input->second);
      }
      static_cast<MathNode *>(lowered_nodes.at(node.name + ".modulo"))->set_value2(1.0f);
      static_cast<MathNode *>(lowered_nodes.at(node.name + ".center"))->set_value2(0.5f);
      static_cast<MathNode *>(lowered_nodes.at(node.name + ".result"))->set_value1(0.5f);
      lowered_nodes.emplace(node.name, lowered_nodes.at(node.name + ".result"));
      continue;
    }
    /* Hoisted out of the is_bsdf_producer else-if chain (like the branches
     * above) purely to keep that chain's nesting depth under MSVC's internal
     * block-nesting limit (C1061). */
    if (node.nodedef == burley_diffuse_bsdf_id) {
      MaterialXDiffuseBsdfNode *diffuse = graph->create_node<MaterialXDiffuseBsdfNode>();
      diffuse->name = node.name;
      diffuse->set_method(CLOSURE_BSDF_BURLEY_ID);
      if (!node.links.contains("color")) {
        diffuse->set_color(node.color3_inputs.contains("color") ?
                               node.color3_inputs.at("color") :
                               make_float3(0.18f, 0.18f, 0.18f));
      }
      if (!node.links.contains("weight")) {
        diffuse->set_closure_weight(node.inputs.contains("weight") ? node.inputs.at("weight") :
                                                                     1.0f);
      }
      if (!node.links.contains("roughness")) {
        diffuse->set_roughness(node.inputs.contains("roughness") ? node.inputs.at("roughness") :
                                                                   0.0f);
      }
      if (node.vector3_inputs.contains("normal") && !is_zero(node.vector3_inputs.at("normal"))) {
        VectorMathNode *normal = graph->create_node<VectorMathNode>();
        normal->name = node.name + ".normal";
        normal->set_math_type(NODE_VECTOR_MATH_ADD);
        normal->set_vector1(node.vector3_inputs.at("normal"));
        normal->set_vector2(zero_float3());
        graph->connect(normal->output("Vector"), diffuse->input("Normal"));
      }
      lowered_nodes.emplace(node.name, diffuse);
      continue;
    }
    if (node.nodedef == subsurface_bsdf_id || node.nodedef == lama_sss_id) {
      const float weight = node.inputs.contains("weight") ? node.inputs.at("weight") : 1.0f;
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
        const float3 color = node.color3_inputs.contains("color") ?
                                 node.color3_inputs.at("color") :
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
          const float3 radius = node.color3_inputs.contains("sssRadius") ?
                                    node.color3_inputs.at("sssRadius") :
                                    make_float3(0.0f, 0.0f, 0.0f);
          const float scale = node.inputs.contains("sssScale") ? node.inputs.at("sssScale") : 1.0f;
          const float unit_length = node.inputs.contains("sssUnitLength") ?
                                        node.inputs.at("sssUnitLength") :
                                        0.00328f;
          sss->set_radius(radius * scale * unit_length);
        }
        if (!node.links.contains("sssAnisotropy")) {
          sss->set_subsurface_anisotropy(
              node.inputs.contains("sssAnisotropy") ? node.inputs.at("sssAnisotropy") : 0.0f);
        }
      }
      else {
        if (!node.links.contains("radius")) {
          sss->set_radius(node.color3_inputs.contains("radius") ? node.color3_inputs.at("radius") :
                                                                  make_float3(1.0f, 1.0f, 1.0f));
        }
        if (!node.links.contains("anisotropy")) {
          sss->set_subsurface_anisotropy(
              node.inputs.contains("anisotropy") ? node.inputs.at("anisotropy") : 0.0f);
        }
      }
      sss->name = node.name;
      lowered_nodes.emplace(node.name, sss);
      continue;
    }
    /* Hoisted out of the is_bsdf_producer else-if chain (like the branches
     * above) purely to keep that chain's nesting depth under MSVC's internal
     * block-nesting limit (C1061). */
    if (node.nodedef == dielectric_bsdf_id) {
      const float weight = node.inputs.contains("weight") ? node.inputs.at("weight") : 1.0f;
      MaterialXGlassBsdfNode *glass = graph->create_node<MaterialXGlassBsdfNode>();
      glass->set_distribution(CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID);
      if (!node.links.contains("tint")) {
        const float3 tint = node.color3_inputs.contains("tint") ? node.color3_inputs.at("tint") :
                                                                  make_float3(1.0f, 1.0f, 1.0f);
        glass->set_color(tint * weight);
      }
      if (!node.links.contains("ior")) {
        glass->set_IOR(node.inputs.contains("ior") ? node.inputs.at("ior") : 1.5f);
      }
      const float2 alpha = node.vector2_inputs.contains("roughness") ?
                               node.vector2_inputs.at("roughness") :
                               make_float2(0.05f, 0.05f);
      configure_materialx_glass(
          graph, glass, node, alpha, materialx_shadergen_float_eps, "tangent", 0.0f);
      if (!node.links.contains("thinfilm_thickness")) {
        glass->set_thin_film_thickness(node.inputs.contains("thinfilm_thickness") ?
                                           node.inputs.at("thinfilm_thickness") :
                                           0.0f);
      }
      if (!node.links.contains("thinfilm_ior")) {
        glass->set_thin_film_ior(
            node.inputs.contains("thinfilm_ior") ? node.inputs.at("thinfilm_ior") : 1.5f);
      }
      glass->name = node.name;
      lowered_nodes.emplace(node.name, glass);
      continue;
    }
    /* Hoisted out of the is_bsdf_combinator else-if chain (like the branches
     * above) purely to keep that chain's nesting depth under MSVC's internal
     * block-nesting limit (C1061). */
    if (node.nodedef == mix_bsdf_id || node.nodedef == lama_mix_bsdf_id) {
      /* mix(bg, fg, mixValue) per libraries/pbrlib/genglsl/mx_mix_bsdf.glsl:
       * result = mix(bg, fg, mixValue) = bg*(1-mixValue) + fg*mixValue.
       * Cycles' svm_node_mix_closure() weights Closure1 by (1-fac) and
       * Closure2 by fac -- so Closure1=bg, Closure2=fg, Fac=mix (wired in
       * the connect phase below). */
      MixClosureNode *mix = graph->create_node<MixClosureNode>();
      if (!node.links.contains("mix")) {
        mix->set_fac(node.inputs.at("mix"));
      }
      mix->name = node.name;
      lowered_nodes.emplace(node.name, mix);
      continue;
    }
    if (node.nodedef == randomcolor_float_id || node.nodedef == randomcolor_integer_id) {
      MathNode *scale_input = graph->create_node<MathNode>();
      scale_input->name = node.name + ".input.scale";
      scale_input->set_math_type(NODE_MATH_MULTIPLY);
      if (const auto input = node.inputs.find("in"); input != node.inputs.end()) {
        scale_input->set_value1(input->second);
      }
      scale_input->set_value2(4096.0f);
      lowered_nodes.emplace(scale_input->name, scale_input);

      const int seed = node.int_inputs.at("seed");
      for (const auto &[lane, offset, low, high] :
           {std::tuple{"hue", 413.3f, "huelow", "huehigh"},
            std::tuple{"saturation", 1522.4f, "saturationlow", "saturationhigh"},
            std::tuple{"brightness", 1813.8f, "brightnesslow", "brightnesshigh"}})
      {
        MathNode *ceil_seed = graph->create_node<MathNode>();
        ceil_seed->name = node.name + "." + lane + ".seed";
        ceil_seed->set_math_type(NODE_MATH_CEIL);
        ceil_seed->set_value1(float(seed) + offset);
        CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
        combine->name = node.name + "." + lane + ".cell_position";
        combine->set_z(0.0f);
        VectorMathNode *floor = graph->create_node<VectorMathNode>();
        floor->name = node.name + "." + lane + ".floor";
        floor->set_math_type(NODE_VECTOR_MATH_FLOOR);
        MaterialXCellNoiseNode *noise = graph->create_node<MaterialXCellNoiseNode>();
        noise->name = node.name + "." + lane + ".noise";
        noise->set_dimensions(2);
        MapRangeNode *range = graph->create_node<MapRangeNode>();
        range->name = node.name + "." + lane;
        range->set_range_type(NODE_MAP_RANGE_LINEAR);
        range->set_clamp(true);
        range->set_from_min(0.0f);
        range->set_from_max(1.0f);
        if (const auto value = node.inputs.find(low); value != node.inputs.end()) {
          range->set_to_min(value->second);
        }
        if (const auto value = node.inputs.find(high); value != node.inputs.end()) {
          range->set_to_max(value->second);
        }
        lowered_nodes.emplace(ceil_seed->name, ceil_seed);
        lowered_nodes.emplace(combine->name, combine);
        lowered_nodes.emplace(floor->name, floor);
        lowered_nodes.emplace(noise->name, noise);
        lowered_nodes.emplace(range->name, range);
      }

      CombineColorNode *rgb = graph->create_node<CombineColorNode>();
      rgb->set_color_type(NODE_COMBSEP_COLOR_HSV);
      lowered = rgb;
      lowered->name = node.name;
      lowered_nodes.emplace(node.name, lowered);
      continue;
    }
    if (is_translation_passthrough(node.nodedef)) {
      const TranslationPassthroughSpec *spec = translation_passthrough_spec(
          node.nodedef, node.outputs.begin()->first);
      if (spec && node.links.contains(spec->input_name)) {
        lowered = lowered_nodes.at(node.links.at(spec->input_name).source_node);
        preserve_lowered_name = true;
      }
      else if (spec && spec->type == Type::Float) {
        ValueNode *value = graph->create_node<ValueNode>();
        value->set_value(node.inputs.at(spec->input_name));
        lowered = value;
      }
      else if (spec && spec->type == Type::Color3) {
        ColorNode *color = graph->create_node<ColorNode>();
        color->set_value(node.color3_inputs.at(spec->input_name));
        lowered = color;
      }
      else if (spec && spec->type == Type::Boolean) {
        MixNode *boolean = graph->create_node<MixNode>();
        boolean->set_use_clamp(node.int_inputs.at(spec->input_name) != 0);
        ValueNode *as_float = graph->create_node<ValueNode>();
        as_float->name = node.name + ".float";
        as_float->set_value(node.int_inputs.at(spec->input_name) != 0 ? 1.0f : 0.0f);
        lowered_nodes.emplace(as_float->name, as_float);
        lowered = boolean;
      }
      if (!preserve_lowered_name) {
        lowered->name = node.name;
      }
      lowered_nodes.emplace(node.name, lowered);
      continue;
    }

    if (is_inside_outside(node.nodedef)) {
      const Type value_type = inside_outside_type(node.nodedef);
      const bool outside = is_outside(node.nodedef);
      MathNode *one_minus_mask = nullptr;
      if (outside) {
        one_minus_mask = graph->create_node<MathNode>();
        one_minus_mask->name = node.name + ".mask";
        one_minus_mask->set_math_type(NODE_MATH_SUBTRACT);
        one_minus_mask->set_value1(1.0f);
        if (const auto mask = node.inputs.find("mask"); mask != node.inputs.end()) {
          one_minus_mask->set_value2(mask->second);
        }
        lowered_nodes.emplace(one_minus_mask->name, one_minus_mask);
      }
      if (value_type == Type::Float) {
        MathNode *multiply = graph->create_node<MathNode>();
        multiply->set_math_type(NODE_MATH_MULTIPLY);
        if (const auto input = node.inputs.find("in"); input != node.inputs.end()) {
          multiply->set_value1(input->second);
        }
        if (!outside) {
          if (const auto mask = node.inputs.find("mask"); mask != node.inputs.end()) {
            multiply->set_value2(mask->second);
          }
        }
        lowered = multiply;
      }
      else if (value_type == Type::Color3) {
        CombineColorNode *mask = graph->create_node<CombineColorNode>();
        mask->name = node.name + ".mask_color";
        mask->set_color_type(NODE_COMBSEP_COLOR_RGB);
        if (!outside) {
          if (const auto mask_value = node.inputs.find("mask"); mask_value != node.inputs.end()) {
            mask->set_r(mask_value->second);
            mask->set_g(mask_value->second);
            mask->set_b(mask_value->second);
          }
        }
        MixNode *multiply = graph->create_node<MixNode>();
        multiply->set_mix_type(NODE_MIX_MUL);
        multiply->set_fac(1.0f);
        if (const auto input = node.color3_inputs.find("in"); input != node.color3_inputs.end()) {
          multiply->set_color1(input->second);
        }
        lowered_nodes.emplace(mask->name, mask);
        lowered = multiply;
      }
      else {
        CombineColorNode *mask = graph->create_node<CombineColorNode>();
        mask->name = node.name + ".mask_color";
        mask->set_color_type(NODE_COMBSEP_COLOR_RGB);
        if (!outside) {
          if (const auto mask_value = node.inputs.find("mask"); mask_value != node.inputs.end()) {
            mask->set_r(mask_value->second);
            mask->set_g(mask_value->second);
            mask->set_b(mask_value->second);
          }
        }
        MixNode *multiply = graph->create_node<MixNode>();
        multiply->set_mix_type(NODE_MIX_MUL);
        multiply->set_fac(1.0f);
        const float4 value = node.float4_inputs.contains("in") ? node.float4_inputs.at("in") :
                                                                 zero_float4();
        multiply->set_color1(make_float3(value.x, value.y, value.z));
        MathNode *alpha = graph->create_node<MathNode>();
        alpha->name = node.name + ".Alpha";
        alpha->set_math_type(NODE_MATH_MULTIPLY);
        alpha->set_value1(value.w);
        if (!outside) {
          if (const auto mask_value = node.inputs.find("mask"); mask_value != node.inputs.end()) {
            alpha->set_value2(mask_value->second);
          }
        }
        lowered_nodes.emplace(mask->name, mask);
        lowered_nodes.emplace(alpha->name, alpha);
        lowered = multiply;
      }
      lowered->name = node.name;
      lowered_nodes.emplace(node.name, lowered);
      continue;
    }


    if (is_randomfloat(node.nodedef)) {
      CombineXYZNode *coordinate = graph->create_node<CombineXYZNode>();
      coordinate->name = node.name + ".coordinate";
      MathNode *scale = nullptr;
      if (node.nodedef == randomfloat_float_id) {
        scale = graph->create_node<MathNode>();
        scale->name = node.name + ".scale_input";
        scale->set_math_type(NODE_MATH_MULTIPLY);
        scale->set_value2(4096.0f);
        if (const auto input = node.inputs.find("in"); input != node.inputs.end()) {
          scale->set_value1(input->second);
        }
      }
      else if (const auto input = node.inputs.find("in"); input != node.inputs.end()) {
        coordinate->set_x(input->second);
      }
      coordinate->set_y(float(node.int_inputs.at("seed")));
      coordinate->set_z(0.0f);
      VectorMathNode *floor = graph->create_node<VectorMathNode>();
      floor->name = node.name + ".floor";
      floor->set_math_type(NODE_VECTOR_MATH_FLOOR);
      MaterialXCellNoiseNode *noise = graph->create_node<MaterialXCellNoiseNode>();
      noise->name = node.name + ".cellnoise";
      noise->set_dimensions(2);
      /* NG_randomfloat_*: cellnoise2d = exact mx_cell_noise_float. */
      MapRangeNode *range = graph->create_node<MapRangeNode>();
      range->name = node.name;
      range->set_range_type(NODE_MAP_RANGE_LINEAR);
      range->set_clamp(true);
      range->set_from_min(0.0f);
      range->set_from_max(1.0f);
      if (const auto value = node.inputs.find("min"); value != node.inputs.end()) {
        range->set_to_min(value->second);
      }
      if (const auto value = node.inputs.find("max"); value != node.inputs.end()) {
        range->set_to_max(value->second);
      }
      lowered_nodes.emplace(coordinate->name, coordinate);
      if (scale) {
        lowered_nodes.emplace(scale->name, scale);
      }
      lowered_nodes.emplace(floor->name, floor);
      lowered_nodes.emplace(noise->name, noise);
      lowered_nodes.emplace(node.name, range);
      continue;
    }

    if (node.nodedef == facingratio_float_id) {
      VectorMathNode *dot = graph->create_node<VectorMathNode>();
      dot->name = node.name + ".dot";
      dot->set_math_type(NODE_VECTOR_MATH_DOT_PRODUCT);
      if (const auto value = node.vector3_inputs.find("viewdirection");
          value != node.vector3_inputs.end())
      {
        dot->set_vector1(value->second);
      }
      if (const auto value = node.vector3_inputs.find("normal");
          value != node.vector3_inputs.end())
      {
        dot->set_vector2(value->second);
      }
      lowered_nodes.emplace(dot->name, dot);

      ShaderNode *facing = dot;
      /* Exact boolean select for a linked flag b in {0, 1}:
       * a * b + c * (1 - b) (the unselected term is finite and scaled by 0). */
      const auto boolean_select = [&](const string &prefix, const float one_value) {
        MathNode *selected = graph->create_node<MathNode>();
        selected->name = prefix + ".sel_true";
        selected->set_math_type(NODE_MATH_MULTIPLY);
        MathNode *not_b = graph->create_node<MathNode>();
        not_b->name = prefix + ".not_b";
        not_b->set_math_type(NODE_MATH_SUBTRACT);
        not_b->set_value1(one_value);
        MathNode *other = graph->create_node<MathNode>();
        other->name = prefix + ".sel_false";
        other->set_math_type(NODE_MATH_MULTIPLY);
        for (MathNode *created : {selected, not_b, other}) {
          lowered_nodes.emplace(created->name, created);
        }
        MathNode *sum = graph->create_node<MathNode>();
        sum->set_math_type(NODE_MATH_ADD);
        return sum;
      };
      if (node.links.contains("faceforward")) {
        MathNode *absolute = graph->create_node<MathNode>();
        absolute->name = node.name + ".faceforward.abs";
        absolute->set_math_type(NODE_MATH_ABSOLUTE);
        MathNode *scale = graph->create_node<MathNode>();
        scale->name = node.name + ".faceforward.neg";
        scale->set_math_type(NODE_MATH_MULTIPLY);
        scale->set_value2(-1.0f);
        lowered_nodes.emplace(absolute->name, absolute);
        lowered_nodes.emplace(scale->name, scale);
        MathNode *sum = boolean_select(node.name + ".faceforward", 1.0f);
        sum->name = node.name + ".faceforward";
        lowered_nodes.emplace(sum->name, sum);
        facing = sum;
      }
      else if (node.int_inputs.at("faceforward") != 0) {
        MathNode *absolute = graph->create_node<MathNode>();
        absolute->name = node.name + ".faceforward";
        absolute->set_math_type(NODE_MATH_ABSOLUTE);
        lowered_nodes.emplace(absolute->name, absolute);
        facing = absolute;
      }
      else {
        MathNode *scale = graph->create_node<MathNode>();
        scale->name = node.name + ".faceforward";
        scale->set_math_type(NODE_MATH_MULTIPLY);
        scale->set_value2(-1.0f);
        lowered_nodes.emplace(scale->name, scale);
        facing = scale;
      }
      if (node.links.contains("invert")) {
        MathNode *invert = graph->create_node<MathNode>();
        invert->name = node.name + ".invert.value";
        invert->set_math_type(NODE_MATH_SUBTRACT);
        invert->set_value1(1.0f);
        lowered_nodes.emplace(invert->name, invert);
        lowered = boolean_select(node.name + ".invert", 1.0f);
      }
      else if (node.int_inputs.at("invert") != 0) {
        MathNode *invert = graph->create_node<MathNode>();
        invert->set_math_type(NODE_MATH_SUBTRACT);
        invert->set_value1(1.0f);
        lowered = invert;
      }
      else {
        lowered = facing;
        preserve_lowered_name = true;
      }
      lowered->name = node.name;
      lowered_nodes.emplace(node.name, lowered);
      continue;
    }

    if (node.nodedef == gooch_shade_id) {
      GeometryNode *geometry = graph->create_node<GeometryNode>();
      geometry->name = node.name + ".geometry";
      VectorMathNode *unit_normal = graph->create_node<VectorMathNode>();
      unit_normal->name = node.name + ".unit_normal";
      unit_normal->set_math_type(NODE_VECTOR_MATH_NORMALIZE);
      /* NG_gooch_shade reads <viewdirection space="world">, which points FROM
       * the camera TO the shading point. GeometryNode "Incoming" is sd->wi and
       * points the other way, so V = -Incoming, exactly as the
       * ND_viewdirection_vector3 lowering (batch 12). Without the negation
       * reflect(V, N) mirrors the wrong way and the specular term is lost. */
      VectorMathNode *view = graph->create_node<VectorMathNode>();
      view->name = node.name + ".viewdir";
      view->set_math_type(NODE_VECTOR_MATH_SCALE);
      view->set_scale(-1.0f);
      VectorMathNode *unit_view = graph->create_node<VectorMathNode>();
      unit_view->name = node.name + ".unit_viewdir";
      unit_view->set_math_type(NODE_VECTOR_MATH_NORMALIZE);
      VectorMathNode *unit_light = graph->create_node<VectorMathNode>();
      unit_light->name = node.name + ".unit_lightdir";
      unit_light->set_math_type(NODE_VECTOR_MATH_NORMALIZE);
      if (node.vector3_inputs.contains("light_direction"))
        unit_light->set_vector1(node.vector3_inputs.at("light_direction"));
      VectorMathNode *ndotl = graph->create_node<VectorMathNode>();
      ndotl->name = node.name + ".NdotL";
      ndotl->set_math_type(NODE_VECTOR_MATH_DOT_PRODUCT);
      MathNode *one_plus_ndotl = graph->create_node<MathNode>();
      one_plus_ndotl->name = node.name + ".one_plus_NdotL";
      one_plus_ndotl->set_math_type(NODE_MATH_ADD);
      one_plus_ndotl->set_value1(1.0f);
      MathNode *cool_intensity = graph->create_node<MathNode>();
      cool_intensity->name = node.name + ".cool_intensity";
      cool_intensity->set_math_type(NODE_MATH_DIVIDE);
      cool_intensity->set_value2(2.0f);
      MixNode *diffuse = graph->create_node<MixNode>();
      diffuse->name = node.name + ".diffuse";
      diffuse->set_mix_type(NODE_MIX_BLEND);
      if (node.color3_inputs.contains("warm_color"))
        diffuse->set_color1(node.color3_inputs.at("warm_color"));
      if (node.color3_inputs.contains("cool_color"))
        diffuse->set_color2(node.color3_inputs.at("cool_color"));
      VectorMathNode *reflect = graph->create_node<VectorMathNode>();
      reflect->name = node.name + ".view_reflect";
      reflect->set_math_type(NODE_VECTOR_MATH_REFLECT);
      VectorMathNode *invert_light = graph->create_node<VectorMathNode>();
      invert_light->name = node.name + ".invert_lightdir";
      invert_light->set_math_type(NODE_VECTOR_MATH_SCALE);
      invert_light->set_scale(-1.0f);
      VectorMathNode *vdotr = graph->create_node<VectorMathNode>();
      vdotr->name = node.name + ".VdotR";
      vdotr->set_math_type(NODE_VECTOR_MATH_DOT_PRODUCT);
      MathNode *vdotr_nonnegative = graph->create_node<MathNode>();
      vdotr_nonnegative->name = node.name + ".VdotR_nonnegative";
      vdotr_nonnegative->set_math_type(NODE_MATH_MAXIMUM);
      vdotr_nonnegative->set_value2(0.0f);
      MathNode *specular_highlight = graph->create_node<MathNode>();
      specular_highlight->name = node.name + ".specular_highlight";
      specular_highlight->set_math_type(NODE_MATH_POWER);
      if (node.inputs.contains("shininess"))
        specular_highlight->set_value2(node.inputs.at("shininess"));
      MathNode *specular = graph->create_node<MathNode>();
      specular->name = node.name + ".specular";
      specular->set_math_type(NODE_MATH_MULTIPLY);
      if (node.inputs.contains("specular_intensity"))
        specular->set_value2(node.inputs.at("specular_intensity"));
      CombineColorNode *specular_color = graph->create_node<CombineColorNode>();
      specular_color->name = node.name + ".specular_color";
      specular_color->set_color_type(NODE_COMBSEP_COLOR_RGB);
      MixNode *sum = graph->create_node<MixNode>();
      sum->set_mix_type(NODE_MIX_ADD);
      sum->set_fac(1.0f);
      for (ShaderNode *created : {static_cast<ShaderNode *>(geometry),
                                  static_cast<ShaderNode *>(unit_normal),
                                  static_cast<ShaderNode *>(view),
                                  static_cast<ShaderNode *>(unit_view),
                                  static_cast<ShaderNode *>(unit_light),
                                  static_cast<ShaderNode *>(ndotl),
                                  static_cast<ShaderNode *>(one_plus_ndotl),
                                  static_cast<ShaderNode *>(cool_intensity),
                                  static_cast<ShaderNode *>(diffuse),
                                  static_cast<ShaderNode *>(reflect),
                                  static_cast<ShaderNode *>(invert_light),
                                  static_cast<ShaderNode *>(vdotr),
                                  static_cast<ShaderNode *>(vdotr_nonnegative),
                                  static_cast<ShaderNode *>(specular_highlight),
                                  static_cast<ShaderNode *>(specular),
                                  static_cast<ShaderNode *>(specular_color)})
      {
        lowered_nodes.emplace(created->name, created);
      }
      lowered = sum;
      lowered->name = node.name;
      lowered_nodes.emplace(node.name, lowered);
      continue;
    }

    if (node.nodedef == chiang_hair_absorption_from_color_id) {
      SeparateColorNode *color = graph->create_node<SeparateColorNode>();
      color->name = node.name + ".color";
      color->set_color_type(NODE_COMBSEP_COLOR_RGB);

      const auto create_math = [&](const string &name, const NodeMathType math_type) {
        MathNode *math = graph->create_node<MathNode>();
        math->name = name;
        math->set_math_type(math_type);
        lowered_nodes.emplace(math->name, math);
        return math;
      };

      MathNode *beta_sq = create_math(node.name + ".beta_sq", NODE_MATH_MULTIPLY);
      create_math(node.name + ".beta_fourth", NODE_MATH_MULTIPLY);
      MathNode *term_linear = create_math(node.name + ".term_linear", NODE_MATH_MULTIPLY);
      term_linear->set_value2(0.215f);
      MathNode *term_quadratic = create_math(node.name + ".term_quadratic", NODE_MATH_MULTIPLY);
      term_quadratic->set_value2(2.532f);
      MathNode *term_cubic = create_math(node.name + ".term_cubic", NODE_MATH_MULTIPLY);
      term_cubic->set_value2(10.73f);
      MathNode *term_cubic_beta = create_math(node.name + ".term_cubic_beta", NODE_MATH_MULTIPLY);
      MathNode *term_fourth = create_math(node.name + ".term_fourth", NODE_MATH_MULTIPLY);
      term_fourth->set_value2(5.574f);
      MathNode *term_fifth = create_math(node.name + ".term_fifth", NODE_MATH_MULTIPLY);
      term_fifth->set_value2(0.245f);
      MathNode *term_fifth_beta = create_math(node.name + ".term_fifth_beta", NODE_MATH_MULTIPLY);
      MathNode *sum_a = create_math(node.name + ".sum_a", NODE_MATH_SUBTRACT);
      sum_a->set_value1(5.969f);
      create_math(node.name + ".sum_b", NODE_MATH_ADD);
      create_math(node.name + ".sum_c", NODE_MATH_SUBTRACT);
      create_math(node.name + ".sum_d", NODE_MATH_ADD);
      MathNode *b_fac = create_math(node.name + ".b_fac", NODE_MATH_ADD);

      if (const auto beta = node.inputs.find("azimuthal_roughness"); beta != node.inputs.end()) {
        beta_sq->set_value1(beta->second);
        beta_sq->set_value2(beta->second);
        term_linear->set_value1(beta->second);
        term_cubic_beta->set_value2(beta->second);
        term_fifth_beta->set_value2(beta->second);
      }

      lowered_nodes.emplace(color->name, color);
      CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
      for (const char *channel : {"Red", "Green", "Blue"}) {
        const auto component = [channel](const float3 &value) {
          return channel[0] == 'R' ? value.x : channel[0] == 'G' ? value.y : value.z;
        };
        MathNode *maximum = create_math(node.name + "." + channel + ".maximum", NODE_MATH_MAXIMUM);
        maximum->set_value2(0.001f);
        MathNode *minimum = create_math(node.name + "." + channel + ".minimum", NODE_MATH_MINIMUM);
        minimum->set_value2(1.0f);
        MathNode *log = create_math(node.name + "." + channel + ".log", NODE_MATH_LOGARITHM);
        /* Batch 16: MaterialX log() is natural; Cycles LOGARITHM is
         * log(Value1) / log(Value2) with a 0.5 default base, which scaled
         * every non-white absorption by 1 / ln(0.5)^2 (b15x packet n: all
         * non-default tiles failed, only the white D0 passed). */
        log->set_value2(M_E);
        MathNode *divide = create_math(node.name + "." + channel + ".divide", NODE_MATH_DIVIDE);
        MathNode *square = create_math(node.name + "." + channel + ".square", NODE_MATH_MULTIPLY);
        if (const auto color_input = node.color3_inputs.find("color");
            color_input != node.color3_inputs.end())
        {
          maximum->set_value1(component(color_input->second));
        }
        graph->connect(maximum->output("Value"), minimum->input("Value1"));
        graph->connect(minimum->output("Value"), log->input("Value1"));
        graph->connect(log->output("Value"), divide->input("Value1"));
        graph->connect(b_fac->output("Value"), divide->input("Value2"));
        graph->connect(divide->output("Value"), square->input("Value1"));
        graph->connect(divide->output("Value"), square->input("Value2"));
        graph->connect(square->output("Value"),
                       combine->input(channel[0] == 'R' ? "X" :
                                      channel[0] == 'G' ? "Y" :
                                                          "Z"));
      }
      lowered = combine;
      lowered->name = node.name;
      lowered_nodes.emplace(node.name, lowered);
      continue;
    }
    if (node.nodedef == artistic_ior_id) {
      SeparateColorNode *reflectivity = graph->create_node<SeparateColorNode>();
      reflectivity->name = node.name + ".reflectivity";
      reflectivity->set_color_type(NODE_COMBSEP_COLOR_RGB);
      SeparateColorNode *edge_color = graph->create_node<SeparateColorNode>();
      edge_color->name = node.name + ".edge_color";
      edge_color->set_color_type(NODE_COMBSEP_COLOR_RGB);
      CombineColorNode *ior = graph->create_node<CombineColorNode>();
      ior->name = node.name + ".ior";
      ior->set_color_type(NODE_COMBSEP_COLOR_RGB);
      CombineColorNode *extinction = graph->create_node<CombineColorNode>();
      extinction->name = node.name + ".extinction";
      extinction->set_color_type(NODE_COMBSEP_COLOR_RGB);
      lowered_nodes.emplace(reflectivity->name, reflectivity);
      lowered_nodes.emplace(edge_color->name, edge_color);
      lowered_nodes.emplace(ior->name, ior);
      lowered_nodes.emplace(extinction->name, extinction);
      const auto create_math = [&](const string &name, const NodeMathType math_type) {
        MathNode *math = graph->create_node<MathNode>();
        math->name = name;
        math->set_math_type(math_type);
        lowered_nodes.emplace(math->name, math);
        return math;
      };
      const auto component = [](const float3 &value, const char *channel) {
        return channel[0] == 'R' ? value.x : channel[0] == 'G' ? value.y : value.z;
      };
      for (const char *channel : {"Red", "Green", "Blue"}) {
        const string prefix = node.name + "." + channel;
        ClampNode *r = graph->create_node<ClampNode>();
        r->name = prefix + ".reflectivity_clamp";
        r->set_clamp_type(NODE_CLAMP_MINMAX);
        r->set_min(0.0f);
        r->set_max(0.99f);
        if (node.color3_inputs.contains("reflectivity")) {
          r->set_value(component(node.color3_inputs.at("reflectivity"), channel));
        }
        MathNode *r_sqrt = create_math(prefix + ".reflectivity_sqrt", NODE_MATH_SQRT);
        MathNode *one_minus_r = create_math(prefix + ".one_minus_reflectivity",
                                            NODE_MATH_SUBTRACT);
        one_minus_r->set_value1(1.0f);
        MathNode *one_plus_r = create_math(prefix + ".one_plus_reflectivity", NODE_MATH_ADD);
        one_plus_r->set_value1(1.0f);
        MathNode *n_min = create_math(prefix + ".n_min", NODE_MATH_DIVIDE);
        MathNode *one_plus_sqrt = create_math(prefix + ".one_plus_sqrt", NODE_MATH_ADD);
        one_plus_sqrt->set_value1(1.0f);
        MathNode *one_minus_sqrt = create_math(prefix + ".one_minus_sqrt", NODE_MATH_SUBTRACT);
        one_minus_sqrt->set_value1(1.0f);
        MathNode *n_max = create_math(prefix + ".n_max", NODE_MATH_DIVIDE);
        MathNode *ior_delta = create_math(prefix + ".ior_delta", NODE_MATH_SUBTRACT);
        MathNode *ior_product = create_math(prefix + ".ior_product", NODE_MATH_MULTIPLY);
        if (node.color3_inputs.contains("edge_color")) {
          ior_product->set_value2(component(node.color3_inputs.at("edge_color"), channel));
        }
        MathNode *ior_sum = create_math(prefix + ".ior", NODE_MATH_ADD);
        MathNode *ior_plus_one = create_math(prefix + ".ior_plus_one", NODE_MATH_ADD);
        ior_plus_one->set_value2(1.0f);
        MathNode *ior_plus_one_sq = create_math(prefix + ".ior_plus_one_sq", NODE_MATH_MULTIPLY);
        MathNode *ior_plus_one_sq_r = create_math(prefix + ".ior_plus_one_sq_reflectivity",
                                                  NODE_MATH_MULTIPLY);
        MathNode *ior_minus_one = create_math(prefix + ".ior_minus_one", NODE_MATH_SUBTRACT);
        ior_minus_one->set_value2(1.0f);
        MathNode *ior_minus_one_sq = create_math(prefix + ".ior_minus_one_sq", NODE_MATH_MULTIPLY);
        MathNode *k2_numerator = create_math(prefix + ".k2_numerator", NODE_MATH_SUBTRACT);
        MathNode *k2 = create_math(prefix + ".k2", NODE_MATH_DIVIDE);
        MathNode *k2_max = create_math(prefix + ".k2_max", NODE_MATH_MAXIMUM);
        k2_max->set_value2(0.0f);
        MathNode *extinction_sqrt = create_math(prefix + ".extinction", NODE_MATH_SQRT);
        lowered_nodes.emplace(r->name, r);

        graph->connect(r->output("Result"), r_sqrt->input("Value1"));
        graph->connect(r->output("Result"), one_minus_r->input("Value2"));
        graph->connect(r->output("Result"), one_plus_r->input("Value2"));
        graph->connect(one_minus_r->output("Value"), n_min->input("Value1"));
        graph->connect(one_plus_r->output("Value"), n_min->input("Value2"));
        graph->connect(r_sqrt->output("Value"), one_plus_sqrt->input("Value2"));
        graph->connect(r_sqrt->output("Value"), one_minus_sqrt->input("Value2"));
        graph->connect(one_plus_sqrt->output("Value"), n_max->input("Value1"));
        graph->connect(one_minus_sqrt->output("Value"), n_max->input("Value2"));
        graph->connect(n_min->output("Value"), ior_delta->input("Value1"));
        graph->connect(n_max->output("Value"), ior_delta->input("Value2"));
        graph->connect(ior_delta->output("Value"), ior_product->input("Value1"));
        graph->connect(n_max->output("Value"), ior_sum->input("Value1"));
        graph->connect(ior_product->output("Value"), ior_sum->input("Value2"));
        graph->connect(ior_sum->output("Value"), ior->input(channel));
        graph->connect(ior_sum->output("Value"), ior_plus_one->input("Value1"));
        graph->connect(ior_plus_one->output("Value"), ior_plus_one_sq->input("Value1"));
        graph->connect(ior_plus_one->output("Value"), ior_plus_one_sq->input("Value2"));
        graph->connect(ior_plus_one_sq->output("Value"), ior_plus_one_sq_r->input("Value1"));
        graph->connect(r->output("Result"), ior_plus_one_sq_r->input("Value2"));
        graph->connect(ior_sum->output("Value"), ior_minus_one->input("Value1"));
        graph->connect(ior_minus_one->output("Value"), ior_minus_one_sq->input("Value1"));
        graph->connect(ior_minus_one->output("Value"), ior_minus_one_sq->input("Value2"));
        graph->connect(ior_plus_one_sq_r->output("Value"), k2_numerator->input("Value1"));
        graph->connect(ior_minus_one_sq->output("Value"), k2_numerator->input("Value2"));
        graph->connect(k2_numerator->output("Value"), k2->input("Value1"));
        graph->connect(one_minus_r->output("Value"), k2->input("Value2"));
        graph->connect(k2->output("Value"), k2_max->input("Value1"));
        graph->connect(k2_max->output("Value"), extinction_sqrt->input("Value1"));
        graph->connect(extinction_sqrt->output("Value"), extinction->input(channel));
      }
      lowered = ior;
      preserve_lowered_name = true;
      lowered_nodes.emplace(node.name, lowered);
      continue;
    }
    if (node.nodedef == deon_hair_absorption_from_melanin_id) {
      const auto create_math = [&](const string &name, const NodeMathType math_type) {
        MathNode *math = graph->create_node<MathNode>();
        math->name = name;
        math->set_math_type(math_type);
        if (math_type == NODE_MATH_LOGARITHM) {
          math->set_value2(M_E);
        }
        lowered_nodes.emplace(math->name, math);
        return math;
      };
      MathNode *one_minus_melanin = create_math(node.name + ".one_minus_melanin",
                                                NODE_MATH_SUBTRACT);
      one_minus_melanin->set_value1(1.0f);
      if (node.inputs.contains("melanin_concentration")) {
        one_minus_melanin->set_value2(node.inputs.at("melanin_concentration"));
      }
      MathNode *melanin_max = create_math(node.name + ".melanin_max", NODE_MATH_MAXIMUM);
      melanin_max->set_value2(0.0001f);
      MathNode *melanin_log = create_math(node.name + ".melanin_log", NODE_MATH_LOGARITHM);
      MathNode *melanin = create_math(node.name + ".melanin", NODE_MATH_MULTIPLY);
      melanin->set_value2(-1.0f);
      MathNode *one_minus_redness = create_math(node.name + ".one_minus_redness",
                                                NODE_MATH_SUBTRACT);
      one_minus_redness->set_value1(1.0f);
      if (node.inputs.contains("melanin_redness")) {
        one_minus_redness->set_value2(node.inputs.at("melanin_redness"));
      }
      MathNode *eumelanin = create_math(node.name + ".eumelanin", NODE_MATH_MULTIPLY);
      MathNode *pheomelanin = create_math(node.name + ".pheomelanin", NODE_MATH_MULTIPLY);
      if (node.inputs.contains("melanin_redness")) {
        pheomelanin->set_value2(node.inputs.at("melanin_redness"));
      }
      SeparateColorNode *eumelanin_color = graph->create_node<SeparateColorNode>();
      eumelanin_color->name = node.name + ".eumelanin_color";
      eumelanin_color->set_color_type(NODE_COMBSEP_COLOR_RGB);
      SeparateColorNode *pheomelanin_color = graph->create_node<SeparateColorNode>();
      pheomelanin_color->name = node.name + ".pheomelanin_color";
      pheomelanin_color->set_color_type(NODE_COMBSEP_COLOR_RGB);
      lowered_nodes.emplace(eumelanin_color->name, eumelanin_color);
      lowered_nodes.emplace(pheomelanin_color->name, pheomelanin_color);
      CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
      const auto component = [](const float3 &value, const char *channel) {
        return channel[0] == 'R' ? value.x : channel[0] == 'G' ? value.y : value.z;
      };
      for (const char *channel : {"Red", "Green", "Blue"}) {
        const string prefix = node.name + "." + channel;
        MathNode *e_log = create_math(prefix + ".eumelanin_log", NODE_MATH_LOGARITHM);
        MathNode *e_abs = create_math(prefix + ".eumelanin_absorption", NODE_MATH_MULTIPLY);
        e_abs->set_value2(-1.0f);
        MathNode *e_term = create_math(prefix + ".eumelanin_term", NODE_MATH_MULTIPLY);
        MathNode *p_log = create_math(prefix + ".pheomelanin_log", NODE_MATH_LOGARITHM);
        MathNode *p_abs = create_math(prefix + ".pheomelanin_absorption", NODE_MATH_MULTIPLY);
        p_abs->set_value2(-1.0f);
        MathNode *p_term = create_math(prefix + ".pheomelanin_term", NODE_MATH_MULTIPLY);
        MathNode *sum = create_math(prefix + ".sum", NODE_MATH_ADD);
        MathNode *maximum = create_math(prefix + ".maximum", NODE_MATH_MAXIMUM);
        maximum->set_value2(0.0f);
        if (node.color3_inputs.contains("eumelanin_color")) {
          e_log->set_value1(component(node.color3_inputs.at("eumelanin_color"), channel));
        }
        if (node.color3_inputs.contains("pheomelanin_color")) {
          p_log->set_value1(component(node.color3_inputs.at("pheomelanin_color"), channel));
        }
        graph->connect(e_log->output("Value"), e_abs->input("Value1"));
        graph->connect(eumelanin->output("Value"), e_term->input("Value1"));
        graph->connect(e_abs->output("Value"), e_term->input("Value2"));
        graph->connect(p_log->output("Value"), p_abs->input("Value1"));
        graph->connect(pheomelanin->output("Value"), p_term->input("Value1"));
        graph->connect(p_abs->output("Value"), p_term->input("Value2"));
        graph->connect(e_term->output("Value"), sum->input("Value1"));
        graph->connect(p_term->output("Value"), sum->input("Value2"));
        graph->connect(sum->output("Value"), maximum->input("Value1"));
        graph->connect(maximum->output("Value"),
                       combine->input(channel[0] == 'R' ? "X" :
                                      channel[0] == 'G' ? "Y" :
                                                          "Z"));
      }
      graph->connect(one_minus_melanin->output("Value"), melanin_max->input("Value1"));
      graph->connect(melanin_max->output("Value"), melanin_log->input("Value1"));
      graph->connect(melanin_log->output("Value"), melanin->input("Value1"));
      graph->connect(melanin->output("Value"), eumelanin->input("Value1"));
      graph->connect(one_minus_redness->output("Value"), eumelanin->input("Value2"));
      graph->connect(melanin->output("Value"), pheomelanin->input("Value1"));
      lowered = combine;
      lowered->name = node.name;
      lowered_nodes.emplace(node.name, lowered);
      continue;
    }
    else if (node.nodedef == chiang_hair_roughness_id) {
      const auto create_math = [&](const string &name, const NodeMathType math_type) {
        MathNode *math = graph->create_node<MathNode>();
        math->name = name;
        math->set_math_type(math_type);
        lowered_nodes.emplace(math->name, math);
        return math;
      };

      ClampNode *longitudinal = graph->create_node<ClampNode>();
      longitudinal->name = node.name + ".longitudinal";
      longitudinal->set_clamp_type(NODE_CLAMP_MINMAX);
      longitudinal->set_min(0.001f);
      longitudinal->set_max(1.0f);
      if (node.inputs.contains("longitudinal")) {
        longitudinal->set_value(node.inputs.at("longitudinal"));
      }
      ClampNode *azimuthal = graph->create_node<ClampNode>();
      azimuthal->name = node.name + ".azimuthal";
      azimuthal->set_clamp_type(NODE_CLAMP_MINMAX);
      azimuthal->set_min(0.001f);
      azimuthal->set_max(1.0f);
      if (node.inputs.contains("azimuthal")) {
        azimuthal->set_value(node.inputs.at("azimuthal"));
      }
      lowered_nodes.emplace(longitudinal->name, longitudinal);
      lowered_nodes.emplace(azimuthal->name, azimuthal);

      create_math(node.name + ".lr_sq", NODE_MATH_MULTIPLY);
      MathNode *lr_pow = create_math(node.name + ".lr_pow20", NODE_MATH_POWER);
      lr_pow->set_value2(20.0f);
      MathNode *lr_linear = create_math(node.name + ".lr_linear", NODE_MATH_MULTIPLY);
      lr_linear->set_value2(0.726f);
      MathNode *lr_quadratic = create_math(node.name + ".lr_quadratic", NODE_MATH_MULTIPLY);
      lr_quadratic->set_value2(0.812f);
      MathNode *lr_high = create_math(node.name + ".lr_high", NODE_MATH_MULTIPLY);
      lr_high->set_value2(3.7f);
      create_math(node.name + ".lr_sum_a", NODE_MATH_ADD);
      create_math(node.name + ".lr_sum_b", NODE_MATH_ADD);
      create_math(node.name + ".v", NODE_MATH_MULTIPLY);

      create_math(node.name + ".ar_sq", NODE_MATH_MULTIPLY);
      MathNode *ar_pow = create_math(node.name + ".ar_pow22", NODE_MATH_POWER);
      ar_pow->set_value2(22.0f);
      MathNode *ar_linear = create_math(node.name + ".ar_linear", NODE_MATH_MULTIPLY);
      ar_linear->set_value2(0.265f);
      MathNode *ar_quadratic = create_math(node.name + ".ar_quadratic", NODE_MATH_MULTIPLY);
      ar_quadratic->set_value2(1.194f);
      MathNode *ar_high = create_math(node.name + ".ar_high", NODE_MATH_MULTIPLY);
      ar_high->set_value2(5.372f);
      create_math(node.name + ".ar_sum_a", NODE_MATH_ADD);
      create_math(node.name + ".s", NODE_MATH_ADD);

      for (const char *output : {"roughness_R", "roughness_TT", "roughness_TRT"}) {
        const float scale = chiang_hair_roughness_scale_for_output(output, node);
        MathNode *scale_sq = create_math(node.name + "." + output + ".scale_sq",
                                         NODE_MATH_MULTIPLY);
        scale_sq->set_value1(scale);
        scale_sq->set_value2(scale);
        create_math(node.name + "." + output + ".x", NODE_MATH_MULTIPLY);
        CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
        combine->name = node.name + "." + output;
        combine->set_z(0.0f);
        lowered_nodes.emplace(combine->name, combine);
      }
      lowered = lowered_nodes.at(node.name + ".roughness_R");
      preserve_lowered_name = true;
      lowered_nodes.emplace(node.name, lowered);
      continue;
    }
    if (is_vector4_math_or_clamp(node.nodedef)) {
      if (NodeMathType unary_type; vector4_unary_math_type(node.nodedef, &unary_type)) {
        SeparateXYZNode *input = graph->create_node<SeparateXYZNode>();
        input->name = node.name + ".input";
        CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
        for (const char *channel : {"X", "Y", "Z", "W"}) {
          MathNode *math = graph->create_node<MathNode>();
          math->name = node.name + (channel[0] == 'W' ? ".W" : "." + string(channel));
          math->set_math_type(unary_type);
          if (node.nodedef == ln_vector4_id) {
            math->set_value2(M_E);
          }
          if (const auto value = node.vector4_inputs.find("in");
              value != node.vector4_inputs.end())
          {
            math->set_value1(vector4_channel_value(value->second, channel));
          }
          lowered_nodes.emplace(math->name, math);
        }
        lowered_nodes.emplace(input->name, input);
        lowered = combine;
        lowered->name = node.name;
        lowered_nodes.emplace(node.name, lowered);
        continue;
      }

      const bool clamp = node.nodedef == clamp_vector4_id || node.nodedef == clamp_vector4fa_id;
      const bool atan2_math = vector4_atan2_type(node.nodedef, nullptr);
      bool scalar_amount = false;
      const bool invert_math = vector4_invert_type(node.nodedef, &scalar_amount);
      const bool safepower_math = is_safepower_vector4(node.nodedef);
      const bool scalar_second = vector4_math_uses_scalar_second(node.nodedef) ||
                                 safepower_vector4_uses_scalar_second(node.nodedef) ||
                                 node.nodedef == clamp_vector4fa_id;
      auto vector3_from_vector4 = [](const float4 value) {
        return make_float3(value.x, value.y, value.z);
      };
      if (clamp) {
        const bool scalar_bounds = node.nodedef == clamp_vector4fa_id;
        const float4 low = scalar_bounds ?
                               make_float4(node.inputs.contains("low") ? node.inputs.at("low") :
                                                                         0.0f) :
                               (node.vector4_inputs.contains("low") ?
                                    node.vector4_inputs.at("low") :
                                    zero_float4());
        const float4 high = scalar_bounds ?
                                make_float4(node.inputs.contains("high") ? node.inputs.at("high") :
                                                                           1.0f) :
                                (node.vector4_inputs.contains("high") ?
                                     node.vector4_inputs.at("high") :
                                     make_float4(1.0f, 1.0f, 1.0f, 1.0f));
        VectorMathNode *minimum = graph->create_node<VectorMathNode>();
        minimum->name = node.name + ".minimum";
        minimum->set_math_type(NODE_VECTOR_MATH_MINIMUM);
        minimum->set_vector2(vector3_from_vector4(high));
        if (const auto input = node.vector4_inputs.find("in"); input != node.vector4_inputs.end())
        {
          minimum->set_vector1(vector3_from_vector4(input->second));
        }
        VectorMathNode *maximum = graph->create_node<VectorMathNode>();
        maximum->set_math_type(NODE_VECTOR_MATH_MAXIMUM);
        maximum->set_vector2(vector3_from_vector4(low));
        MathNode *w_minimum = graph->create_node<MathNode>();
        w_minimum->name = node.name + ".W.minimum";
        w_minimum->set_math_type(NODE_MATH_MINIMUM);
        if (const auto input = node.vector4_inputs.find("in"); input != node.vector4_inputs.end())
        {
          w_minimum->set_value1(input->second.w);
        }
        w_minimum->set_value2(high.w);
        MathNode *w_maximum = graph->create_node<MathNode>();
        w_maximum->name = node.name + ".W";
        w_maximum->set_math_type(NODE_MATH_MAXIMUM);
        w_maximum->set_value2(low.w);
        if (scalar_bounds) {
          for (const char *bound : {"low", "high"}) {
            if (node.links.contains(bound)) {
              CombineXYZNode *broadcast = graph->create_node<CombineXYZNode>();
              broadcast->name = node.name + "." + bound + ".broadcast";
              lowered_nodes.emplace(broadcast->name, broadcast);
            }
          }
        }
        lowered_nodes.emplace(minimum->name, minimum);
        lowered_nodes.emplace(w_minimum->name, w_minimum);
        lowered_nodes.emplace(w_maximum->name, w_maximum);
        lowered = maximum;
      }
      else if (atan2_math) {
        SeparateXYZNode *separate_y = graph->create_node<SeparateXYZNode>();
        separate_y->name = node.name + ".iny.separate";
        SeparateXYZNode *separate_x = graph->create_node<SeparateXYZNode>();
        separate_x->name = node.name + ".inx.separate";
        CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
        lowered_nodes.emplace(separate_y->name, separate_y);
        lowered_nodes.emplace(separate_x->name, separate_x);
        for (const char *channel : {"X", "Y", "Z", "W"}) {
          MathNode *math = graph->create_node<MathNode>();
          math->name = node.name + (channel[0] == 'W' ? ".W" : "." + string(channel));
          math->set_math_type(NODE_MATH_ARCTAN2);
          if (const auto input = node.vector4_inputs.find("iny");
              input != node.vector4_inputs.end())
          {
            math->set_value1(vector4_channel_value(input->second, channel));
          }
          if (const auto input = node.vector4_inputs.find("inx");
              input != node.vector4_inputs.end())
          {
            math->set_value2(vector4_channel_value(input->second, channel));
          }
          lowered_nodes.emplace(math->name, math);
        }
        lowered = combine;
      }
      else if (invert_math) {
        SeparateXYZNode *separate_input = graph->create_node<SeparateXYZNode>();
        separate_input->name = node.name + ".input";
        SeparateXYZNode *separate_amount = scalar_amount ? nullptr :
                                                           graph->create_node<SeparateXYZNode>();
        if (separate_amount) {
          separate_amount->name = node.name + ".amount";
          lowered_nodes.emplace(separate_amount->name, separate_amount);
        }
        CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
        lowered_nodes.emplace(separate_input->name, separate_input);
        for (const char *channel : {"X", "Y", "Z", "W"}) {
          MathNode *math = graph->create_node<MathNode>();
          math->name = node.name + (channel[0] == 'W' ? ".W" : "." + string(channel));
          math->set_math_type(NODE_MATH_SUBTRACT);
          const float amount = scalar_amount ?
                                   (node.inputs.contains("amount") ? node.inputs.at("amount") :
                                                                     1.0f) :
                                   (node.vector4_inputs.contains("amount") ?
                                        vector4_channel_value(node.vector4_inputs.at("amount"),
                                                              channel) :
                                        1.0f);
          math->set_value1(amount);
          if (const auto input = node.vector4_inputs.find("in");
              input != node.vector4_inputs.end())
          {
            math->set_value2(vector4_channel_value(input->second, channel));
          }
          lowered_nodes.emplace(math->name, math);
        }
        lowered = combine;
      }
      else if (safepower_math) {
        SeparateXYZNode *separate_input = graph->create_node<SeparateXYZNode>();
        separate_input->name = node.name + ".input";
        SeparateXYZNode *separate_exponent = scalar_second ? nullptr :
                                                             graph->create_node<SeparateXYZNode>();
        if (separate_exponent) {
          separate_exponent->name = node.name + ".exponent";
          lowered_nodes.emplace(separate_exponent->name, separate_exponent);
        }
        CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
        lowered_nodes.emplace(separate_input->name, separate_input);
        for (const char *channel : {"X", "Y", "Z", "W"}) {
          const string output_suffix = channel[0] == 'W' ? ".W" : "." + string(channel);
          MathNode *absolute = graph->create_node<MathNode>();
          absolute->name = node.name + output_suffix + ".absolute";
          absolute->set_math_type(NODE_MATH_ABSOLUTE);
          MathNode *power = graph->create_node<MathNode>();
          power->name = node.name + output_suffix + ".power";
          power->set_math_type(NODE_MATH_POWER);
          const float exponent = scalar_second ?
                                     (node.inputs.contains("in2") ? node.inputs.at("in2") : 1.0f) :
                                     (node.vector4_inputs.contains("in2") ?
                                          vector4_channel_value(node.vector4_inputs.at("in2"),
                                                                channel) :
                                          1.0f);
          power->set_value2(exponent);
          MathNode *sign = graph->create_node<MathNode>();
          sign->name = node.name + output_suffix + ".sign";
          sign->set_math_type(NODE_MATH_SIGN);
          MathNode *result = graph->create_node<MathNode>();
          result->name = node.name + output_suffix;
          result->set_math_type(NODE_MATH_MULTIPLY);
          if (const auto input = node.vector4_inputs.find("in1");
              input != node.vector4_inputs.end())
          {
            const float value = vector4_channel_value(input->second, channel);
            absolute->set_value1(value);
            sign->set_value1(value);
          }
          lowered_nodes.emplace(absolute->name, absolute);
          lowered_nodes.emplace(power->name, power);
          lowered_nodes.emplace(sign->name, sign);
          lowered_nodes.emplace(result->name, result);
        }
        lowered = combine;
      }
      else if (node.nodedef == modulo_vector4_id || node.nodedef == modulo_vector4fa_id) {
        SeparateXYZNode *first = graph->create_node<SeparateXYZNode>();
        first->name = node.name + ".first";
        SeparateXYZNode *second = scalar_second ? nullptr : graph->create_node<SeparateXYZNode>();
        if (second) {
          second->name = node.name + ".second";
          lowered_nodes.emplace(second->name, second);
        }
        CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
        lowered_nodes.emplace(first->name, first);
        const float4 second_value = scalar_second ? make_float4(node.inputs.contains("in2") ?
                                                                    node.inputs.at("in2") :
                                                                    1.0f) :
                                                    (node.vector4_inputs.contains("in2") ?
                                                         node.vector4_inputs.at("in2") :
                                                         make_float4(1.0f, 1.0f, 1.0f, 1.0f));
        for (const char *channel : {"X", "Y", "Z", "W"}) {
          MathNode *math = graph->create_node<MathNode>();
          math->name = node.name + (channel[0] == 'W' ? ".W" : "." + string(channel));
          math->set_math_type(NODE_MATH_FLOORED_MODULO);
          if (const auto input = node.vector4_inputs.find("in1");
              input != node.vector4_inputs.end())
          {
            math->set_value1(vector4_channel_value(input->second, channel));
          }
          math->set_value2(vector4_channel_value(second_value, channel));
          lowered_nodes.emplace(math->name, math);
        }
        lowered = combine;
      }
      else {
        NodeVectorMathType vector_type;
        NodeMathType w_type;
        vector4_math_type(node.nodedef, &vector_type, &w_type);
        VectorMathNode *math = graph->create_node<VectorMathNode>();
        math->set_math_type(vector_type);
        if (const auto input = node.vector4_inputs.find("in1"); input != node.vector4_inputs.end())
        {
          math->set_vector1(vector3_from_vector4(input->second));
        }
        const float4 second = scalar_second ?
                                  make_float4(node.inputs.contains("in2") ?
                                                  node.inputs.at("in2") :
                                                  ((node.nodedef == add_vector4fa_id ||
                                                    node.nodedef == subtract_vector4fa_id) ?
                                                       0.0f :
                                                       1.0f)) :
                                  (node.vector4_inputs.contains("in2") ?
                                       node.vector4_inputs.at("in2") :
                                       ((node.nodedef == add_vector4_id ||
                                         node.nodedef == subtract_vector4_id) ?
                                            zero_float4() :
                                            make_float4(1.0f, 1.0f, 1.0f, 1.0f)));
        math->set_vector2(vector3_from_vector4(second));
        MathNode *w = graph->create_node<MathNode>();
        w->name = node.name + ".W";
        w->set_math_type(w_type);
        if (const auto input = node.vector4_inputs.find("in1"); input != node.vector4_inputs.end())
        {
          w->set_value1(input->second.w);
        }
        w->set_value2(second.w);
        lowered_nodes.emplace(w->name, w);
        lowered = math;
      }
      lowered->name = node.name;
      lowered_nodes.emplace(node.name, lowered);
      continue;
    }


    if (node.nodedef == dot_surfaceshader_id) {
      lowered = lowered_nodes.at(node.links.at("in").source_node);
      preserve_lowered_name = true;
      lowered_nodes.emplace(node.name, lowered);
      continue;
    }
    if (is_exact_scalar_burn_dodge(node.nodedef)) {
      const bool burn = node.nodedef == burn_float_id;
      const auto create_math = [&](const char *suffix, const NodeMathType type) {
        MathNode *math = graph->create_node<MathNode>();
        math->name = node.name + "." + suffix;
        math->set_math_type(type);
        lowered_nodes.emplace(math->name, math);
        return math;
      };
      MathNode *foreground_term = create_math(burn ? "foreground_abs" : "denominator",
                                              burn ? NODE_MATH_ABSOLUTE : NODE_MATH_SUBTRACT);
      MathNode *denominator_abs = burn ? nullptr :
                                         create_math("denominator_abs", NODE_MATH_ABSOLUTE);
      MathNode *condition = create_math("condition", NODE_MATH_LESS_THAN);
      condition->set_value2(1.0e-8f);
      MathNode *safe_denominator = create_math("safe_denominator", NODE_MATH_ADD);
      MathNode *one_minus_background = burn ? create_math("one_minus_background",
                                                          NODE_MATH_SUBTRACT) :
                                              nullptr;
      if (one_minus_background) {
        one_minus_background->set_value1(1.0f);
      }
      if (!burn) {
        foreground_term->set_value1(1.0f);
      }
      MathNode *divide = create_math("divide", NODE_MATH_DIVIDE);
      MathNode *blend = burn ? create_math("blend", NODE_MATH_SUBTRACT) : divide;
      if (burn) {
        blend->set_value1(1.0f);
      }
      MathNode *mix_product = create_math("mix_product", NODE_MATH_MULTIPLY);
      MathNode *one_minus_mix = create_math("one_minus_mix", NODE_MATH_SUBTRACT);
      one_minus_mix->set_value1(1.0f);
      MathNode *background_product = create_math("background_product", NODE_MATH_MULTIPLY);
      MathNode *sum = create_math("sum", NODE_MATH_ADD);
      MathNode *inverse_condition = create_math("inverse_condition", NODE_MATH_SUBTRACT);
      inverse_condition->set_value1(1.0f);
      MathNode *result = create_math("result", NODE_MATH_MULTIPLY);

      if (const auto fg = node.inputs.find("fg"); fg != node.inputs.end()) {
        foreground_term->set_value2(fg->second);
        if (burn) {
          foreground_term->set_value1(fg->second);
          safe_denominator->set_value1(fg->second);
        }
      }
      if (const auto bg = node.inputs.find("bg"); bg != node.inputs.end()) {
        if (burn) {
          one_minus_background->set_value2(bg->second);
        }
        else {
          divide->set_value1(bg->second);
        }
        background_product->set_value2(bg->second);
      }
      if (const auto mix = node.inputs.find("mix"); mix != node.inputs.end()) {
        mix_product->set_value2(mix->second);
        one_minus_mix->set_value2(mix->second);
      }
      (void)denominator_abs;
      (void)safe_denominator;
      (void)sum;
      lowered = result;
    }
    else if (is_exact_color_burn_dodge(node.nodedef)) {
      const bool burn = node.nodedef == burn_color3_id || node.nodedef == burn_color4_id;
      const bool color4 = exact_color_burn_dodge_type(node.nodedef) == Type::Color4;
      SeparateColorNode *foreground = graph->create_node<SeparateColorNode>();
      foreground->name = node.name + ".foreground";
      foreground->set_color_type(NODE_COMBSEP_COLOR_RGB);
      SeparateColorNode *background = graph->create_node<SeparateColorNode>();
      background->name = node.name + ".background";
      background->set_color_type(NODE_COMBSEP_COLOR_RGB);
      CombineColorNode *combine = graph->create_node<CombineColorNode>();
      combine->set_color_type(NODE_COMBSEP_COLOR_RGB);
      lowered_nodes.emplace(foreground->name, foreground);
      lowered_nodes.emplace(background->name, background);
      const auto component = [](const float3 &value, const char *channel) {
        return channel[0] == 'R' ? value.x : channel[0] == 'G' ? value.y : value.z;
      };
      const auto component4 = [](const float4 &value, const char *channel) {
        return channel[0] == 'R' ? value.x :
               channel[0] == 'G' ? value.y :
               channel[0] == 'B' ? value.z :
                                   value.w;
      };
      for (const char *channel : {"Red", "Green", "Blue", "Alpha"}) {
        if (!color4 && channel[0] == 'A') {
          continue;
        }
        const string prefix = node.name + "." + channel + ".";
        const auto create_math = [&](const char *suffix, const NodeMathType type) {
          MathNode *math = graph->create_node<MathNode>();
          math->name = prefix + suffix;
          math->set_math_type(type);
          lowered_nodes.emplace(math->name, math);
          return math;
        };
        MathNode *foreground_term = create_math(burn ? "foreground_abs" : "denominator",
                                                burn ? NODE_MATH_ABSOLUTE : NODE_MATH_SUBTRACT);
        MathNode *denominator_abs = burn ? nullptr :
                                           create_math("denominator_abs", NODE_MATH_ABSOLUTE);
        MathNode *condition = create_math("condition", NODE_MATH_LESS_THAN);
        condition->set_value2(1.0e-8f);
        MathNode *safe_denominator = create_math("safe_denominator", NODE_MATH_ADD);
        MathNode *one_minus_background = burn ? create_math("one_minus_background",
                                                            NODE_MATH_SUBTRACT) :
                                                nullptr;
        if (one_minus_background) {
          one_minus_background->set_value1(1.0f);
        }
        if (!burn) {
          foreground_term->set_value1(1.0f);
        }
        MathNode *divide = create_math("divide", NODE_MATH_DIVIDE);
        MathNode *blend = burn ? create_math("blend", NODE_MATH_SUBTRACT) : divide;
        if (burn) {
          blend->set_value1(1.0f);
        }
        MathNode *mix_product = create_math("mix_product", NODE_MATH_MULTIPLY);
        MathNode *one_minus_mix = create_math("one_minus_mix", NODE_MATH_SUBTRACT);
        one_minus_mix->set_value1(1.0f);
        MathNode *background_product = create_math("background_product", NODE_MATH_MULTIPLY);
        MathNode *sum = create_math("sum", NODE_MATH_ADD);
        MathNode *inverse_condition = create_math("inverse_condition", NODE_MATH_SUBTRACT);
        inverse_condition->set_value1(1.0f);
        create_math("result", NODE_MATH_MULTIPLY);

        if (const auto fg = node.color3_inputs.find("fg"); fg != node.color3_inputs.end()) {
          const float value = component(fg->second, channel);
          foreground_term->set_value2(value);
          if (burn) {
            foreground_term->set_value1(value);
            safe_denominator->set_value1(value);
          }
        }
        if (const auto fg = node.float4_inputs.find("fg"); fg != node.float4_inputs.end()) {
          const float value = component4(fg->second, channel);
          foreground_term->set_value2(value);
          if (burn) {
            foreground_term->set_value1(value);
            safe_denominator->set_value1(value);
          }
        }
        if (const auto bg = node.color3_inputs.find("bg"); bg != node.color3_inputs.end()) {
          const float value = component(bg->second, channel);
          if (burn) {
            one_minus_background->set_value2(value);
          }
          else {
            divide->set_value1(value);
          }
          background_product->set_value2(value);
        }
        if (const auto bg = node.float4_inputs.find("bg"); bg != node.float4_inputs.end()) {
          const float value = component4(bg->second, channel);
          if (burn) {
            one_minus_background->set_value2(value);
          }
          else {
            divide->set_value1(value);
          }
          background_product->set_value2(value);
        }
        if (const auto mix = node.inputs.find("mix"); mix != node.inputs.end()) {
          mix_product->set_value2(mix->second);
          one_minus_mix->set_value2(mix->second);
        }
        (void)denominator_abs;
        (void)safe_denominator;
        (void)sum;
      }
      if (color4) {
        lowered_nodes.emplace(node.name + ".Alpha", lowered_nodes.at(node.name + ".Alpha.result"));
      }
      lowered = combine;
    }
    else if (NodeMix blend_type; scalar_blend_type(node.nodedef, &blend_type) ||
                                 color_blend_type(node.nodedef, &blend_type) ||
                                 color4_blend_type(node.nodedef, &blend_type))
    {
      const bool color4 = color4_blend_type(node.nodedef, nullptr);
      MixColorNode *blend = graph->create_node<MixColorNode>();
      blend->set_blend_type(blend_type);
      blend->set_use_clamp(false);
      blend->set_use_clamp_result(false);
      if (const auto background = node.inputs.find("bg"); background != node.inputs.end()) {
        blend->set_a(make_float3(background->second, background->second, background->second));
      }
      if (const auto foreground = node.inputs.find("fg"); foreground != node.inputs.end()) {
        blend->set_b(make_float3(foreground->second, foreground->second, foreground->second));
      }
      if (const auto background = node.color3_inputs.find("bg");
          background != node.color3_inputs.end())
      {
        blend->set_a(background->second);
      }
      if (const auto foreground = node.color3_inputs.find("fg");
          foreground != node.color3_inputs.end())
      {
        blend->set_b(foreground->second);
      }
      if (const auto background = node.float4_inputs.find("bg");
          background != node.float4_inputs.end())
      {
        blend->set_a(
            make_float3(background->second.x, background->second.y, background->second.z));
      }
      if (const auto foreground = node.float4_inputs.find("fg");
          foreground != node.float4_inputs.end())
      {
        blend->set_b(
            make_float3(foreground->second.x, foreground->second.y, foreground->second.z));
      }
      if (const auto mix = node.inputs.find("mix"); mix != node.inputs.end()) {
        blend->set_fac(mix->second);
      }
      if (color4) {
        const float4 background = node.float4_inputs.contains("bg") ? node.float4_inputs.at("bg") :
                                                                      zero_float4();
        const float4 foreground = node.float4_inputs.contains("fg") ? node.float4_inputs.at("fg") :
                                                                      zero_float4();
        MathNode *alpha_delta = graph->create_node<MathNode>();
        alpha_delta->name = node.name + ".Alpha.delta";
        alpha_delta->set_math_type(blend_type == NODE_MIX_ADD     ? NODE_MATH_ADD :
                                   blend_type == NODE_MIX_SUB     ? NODE_MATH_SUBTRACT :
                                   blend_type == NODE_MIX_DIFF    ? NODE_MATH_SUBTRACT :
                                   blend_type == NODE_MIX_SCREEN  ? NODE_MATH_MULTIPLY :
                                   blend_type == NODE_MIX_OVERLAY ? NODE_MATH_GREATER_THAN :
                                                                    NODE_MATH_MULTIPLY);
        alpha_delta->set_value1(blend_type == NODE_MIX_SCREEN  ? 1.0f - foreground.w :
                                blend_type == NODE_MIX_SUB     ? background.w :
                                blend_type == NODE_MIX_OVERLAY ? background.w :
                                                                 foreground.w);
        alpha_delta->set_value2(blend_type == NODE_MIX_SCREEN  ? 1.0f - background.w :
                                blend_type == NODE_MIX_SUB     ? foreground.w :
                                blend_type == NODE_MIX_OVERLAY ? 0.5f :
                                                                 background.w);
        if (blend_type == NODE_MIX_DIFF) {
          MathNode *alpha_abs = graph->create_node<MathNode>();
          alpha_abs->name = node.name + ".Alpha.abs";
          alpha_abs->set_math_type(NODE_MATH_ABSOLUTE);
          lowered_nodes.emplace(alpha_abs->name, alpha_abs);
        }
        if (blend_type == NODE_MIX_SCREEN) {
          MathNode *alpha_screen = graph->create_node<MathNode>();
          alpha_screen->name = node.name + ".Alpha.screen";
          alpha_screen->set_math_type(NODE_MATH_SUBTRACT);
          alpha_screen->set_value1(1.0f);
          lowered_nodes.emplace(alpha_screen->name, alpha_screen);
        }
        if (blend_type == NODE_MIX_OVERLAY) {
          MathNode *upper_product = graph->create_node<MathNode>();
          upper_product->name = node.name + ".Alpha.overlay_upper_product";
          upper_product->set_math_type(NODE_MATH_MULTIPLY);
          upper_product->set_value1(foreground.w);
          upper_product->set_value2(background.w);
          MathNode *upper = graph->create_node<MathNode>();
          upper->name = node.name + ".Alpha.overlay_upper";
          upper->set_math_type(NODE_MATH_MULTIPLY);
          upper->set_value2(2.0f);
          MathNode *one_minus_background = graph->create_node<MathNode>();
          one_minus_background->name = node.name + ".Alpha.overlay_one_minus_background";
          one_minus_background->set_math_type(NODE_MATH_SUBTRACT);
          one_minus_background->set_value1(1.0f);
          one_minus_background->set_value2(background.w);
          MathNode *one_minus_foreground = graph->create_node<MathNode>();
          one_minus_foreground->name = node.name + ".Alpha.overlay_one_minus_foreground";
          one_minus_foreground->set_math_type(NODE_MATH_SUBTRACT);
          one_minus_foreground->set_value1(1.0f);
          one_minus_foreground->set_value2(foreground.w);
          MathNode *lower_product = graph->create_node<MathNode>();
          lower_product->name = node.name + ".Alpha.overlay_lower_product";
          lower_product->set_math_type(NODE_MATH_MULTIPLY);
          MathNode *lower_double = graph->create_node<MathNode>();
          lower_double->name = node.name + ".Alpha.overlay_lower_double";
          lower_double->set_math_type(NODE_MATH_MULTIPLY);
          lower_double->set_value2(2.0f);
          MathNode *lower = graph->create_node<MathNode>();
          lower->name = node.name + ".Alpha.overlay_lower";
          lower->set_math_type(NODE_MATH_SUBTRACT);
          lower->set_value1(1.0f);
          MathNode *lower_delta = graph->create_node<MathNode>();
          lower_delta->name = node.name + ".Alpha.overlay_delta";
          lower_delta->set_math_type(NODE_MATH_SUBTRACT);
          MathNode *lower_product_selected = graph->create_node<MathNode>();
          lower_product_selected->name = node.name + ".Alpha.overlay_selected_product";
          lower_product_selected->set_math_type(NODE_MATH_MULTIPLY);
          MathNode *overlay = graph->create_node<MathNode>();
          overlay->name = node.name + ".Alpha.overlay";
          overlay->set_math_type(NODE_MATH_ADD);
          lowered_nodes.emplace(upper_product->name, upper_product);
          lowered_nodes.emplace(upper->name, upper);
          lowered_nodes.emplace(one_minus_background->name, one_minus_background);
          lowered_nodes.emplace(one_minus_foreground->name, one_minus_foreground);
          lowered_nodes.emplace(lower_product->name, lower_product);
          lowered_nodes.emplace(lower_double->name, lower_double);
          lowered_nodes.emplace(lower->name, lower);
          lowered_nodes.emplace(lower_delta->name, lower_delta);
          lowered_nodes.emplace(lower_product_selected->name, lower_product_selected);
          lowered_nodes.emplace(overlay->name, overlay);
        }
        MathNode *alpha_product = graph->create_node<MathNode>();
        alpha_product->name = node.name + ".Alpha.product";
        alpha_product->set_math_type(NODE_MATH_MULTIPLY);
        if (const auto mix = node.inputs.find("mix"); mix != node.inputs.end()) {
          alpha_product->set_value2(mix->second);
        }
        MathNode *alpha_one_minus_mix = graph->create_node<MathNode>();
        alpha_one_minus_mix->name = node.name + ".Alpha.one_minus_mix";
        alpha_one_minus_mix->set_math_type(NODE_MATH_SUBTRACT);
        alpha_one_minus_mix->set_value1(1.0f);
        if (const auto mix = node.inputs.find("mix"); mix != node.inputs.end()) {
          alpha_one_minus_mix->set_value2(mix->second);
        }
        MathNode *alpha_background_product = graph->create_node<MathNode>();
        alpha_background_product->name = node.name + ".Alpha.background_product";
        alpha_background_product->set_math_type(NODE_MATH_MULTIPLY);
        alpha_background_product->set_value2(background.w);
        MathNode *alpha_result = graph->create_node<MathNode>();
        alpha_result->name = node.name + ".Alpha";
        alpha_result->set_math_type(NODE_MATH_ADD);
        alpha_result->set_value2(0.0f);
        lowered_nodes.emplace(alpha_delta->name, alpha_delta);
        lowered_nodes.emplace(alpha_product->name, alpha_product);
        lowered_nodes.emplace(alpha_one_minus_mix->name, alpha_one_minus_mix);
        lowered_nodes.emplace(alpha_background_product->name, alpha_background_product);
        lowered_nodes.emplace(alpha_result->name, alpha_result);
        /* Keep the historic sidecar nodes for structural compatibility with
         * existing tests, but route Color4 alpha through the exact scalar
         * result above. */
        CombineColorNode *alpha_background = graph->create_node<CombineColorNode>();
        alpha_background->name = node.name + ".Alpha.background";
        alpha_background->set_color_type(NODE_COMBSEP_COLOR_RGB);
        alpha_background->set_r(background.w);
        alpha_background->set_g(background.w);
        alpha_background->set_b(background.w);
        CombineColorNode *alpha_foreground = graph->create_node<CombineColorNode>();
        alpha_foreground->name = node.name + ".Alpha.foreground";
        alpha_foreground->set_color_type(NODE_COMBSEP_COLOR_RGB);
        alpha_foreground->set_r(foreground.w);
        alpha_foreground->set_g(foreground.w);
        alpha_foreground->set_b(foreground.w);
        MixColorNode *alpha_blend = graph->create_node<MixColorNode>();
        alpha_blend->name = node.name + ".Alpha.blend";
        alpha_blend->set_blend_type(blend_type);
        alpha_blend->set_use_clamp(false);
        alpha_blend->set_use_clamp_result(false);
        if (const auto mix = node.inputs.find("mix"); mix != node.inputs.end()) {
          alpha_blend->set_fac(mix->second);
        }
        SeparateColorNode *alpha = graph->create_node<SeparateColorNode>();
        alpha->name = node.name + ".Alpha.legacy_rgb";
        alpha->set_color_type(NODE_COMBSEP_COLOR_RGB);
        lowered_nodes.emplace(alpha_background->name, alpha_background);
        lowered_nodes.emplace(alpha_foreground->name, alpha_foreground);
        lowered_nodes.emplace(alpha_blend->name, alpha_blend);
        lowered_nodes.emplace(alpha->name, alpha);
      }
      lowered = blend;
    }
    else if (is_mix(node.nodedef)) {
      const Type value_type = mix_value_type(node.nodedef);
      if (value_type == Type::Float) {
        MathNode *delta = graph->create_node<MathNode>();
        delta->name = node.name + ".delta";
        delta->set_math_type(NODE_MATH_SUBTRACT);
        if (const auto foreground = node.inputs.find("fg"); foreground != node.inputs.end())
          delta->set_value1(foreground->second);
        if (const auto background = node.inputs.find("bg"); background != node.inputs.end())
          delta->set_value2(background->second);
        MathNode *product = graph->create_node<MathNode>();
        product->name = node.name + ".product";
        product->set_math_type(NODE_MATH_MULTIPLY);
        if (const auto factor = node.inputs.find("mix"); factor != node.inputs.end()) {
          product->set_value2(factor->second);
        }
        MathNode *sum = graph->create_node<MathNode>();
        sum->set_math_type(NODE_MATH_ADD);
        if (const auto background = node.inputs.find("bg"); background != node.inputs.end())
          sum->set_value1(background->second);
        lowered_nodes.emplace(delta->name, delta);
        lowered_nodes.emplace(product->name, product);
        lowered = sum;
      }
      else if (value_type == Type::Color3 || value_type == Type::Color4) {
        const bool color4 = value_type == Type::Color4;
        MixNode *delta = graph->create_node<MixNode>();
        delta->name = node.name + ".delta";
        delta->set_mix_type(NODE_MIX_SUB);
        delta->set_fac(1.0f);
        if (const auto foreground = node.color3_inputs.find("fg");
            foreground != node.color3_inputs.end())
        {
          delta->set_color1(foreground->second);
        }
        if (const auto background = node.color3_inputs.find("bg");
            background != node.color3_inputs.end())
        {
          delta->set_color2(background->second);
        }
        if (const auto foreground = node.float4_inputs.find("fg");
            foreground != node.float4_inputs.end())
        {
          delta->set_color1(
              make_float3(foreground->second.x, foreground->second.y, foreground->second.z));
        }
        if (const auto background = node.float4_inputs.find("bg");
            background != node.float4_inputs.end())
        {
          delta->set_color2(
              make_float3(background->second.x, background->second.y, background->second.z));
        }
        CombineColorNode *factor = nullptr;
        if (mix_factor_type(node.nodedef) == Type::Float) {
          factor = graph->create_node<CombineColorNode>();
          factor->name = node.name + ".factor";
          factor->set_color_type(NODE_COMBSEP_COLOR_RGB);
          if (const auto mix = node.inputs.find("mix"); mix != node.inputs.end()) {
            factor->set_r(mix->second);
            factor->set_g(mix->second);
            factor->set_b(mix->second);
          }
        }
        MixNode *product = graph->create_node<MixNode>();
        product->name = node.name + ".product";
        product->set_mix_type(NODE_MIX_MUL);
        product->set_fac(1.0f);
        if (const auto mix = node.color3_inputs.find("mix"); mix != node.color3_inputs.end()) {
          product->set_color2(mix->second);
        }
        if (const auto mix = node.float4_inputs.find("mix"); mix != node.float4_inputs.end()) {
          product->set_color2(make_float3(mix->second.x, mix->second.y, mix->second.z));
        }
        MixNode *sum = graph->create_node<MixNode>();
        sum->set_mix_type(NODE_MIX_ADD);
        sum->set_fac(1.0f);
        if (const auto background = node.color3_inputs.find("bg");
            background != node.color3_inputs.end())
        {
          sum->set_color1(background->second);
        }
        if (const auto background = node.float4_inputs.find("bg");
            background != node.float4_inputs.end())
        {
          sum->set_color1(
              make_float3(background->second.x, background->second.y, background->second.z));
        }
        lowered_nodes.emplace(delta->name, delta);
        if (factor) {
          lowered_nodes.emplace(factor->name, factor);
        }
        lowered_nodes.emplace(product->name, product);
        if (color4) {
          const float4 foreground = node.float4_inputs.contains("fg") ?
                                        node.float4_inputs.at("fg") :
                                        zero_float4();
          const float4 background = node.float4_inputs.contains("bg") ?
                                        node.float4_inputs.at("bg") :
                                        zero_float4();
          MathNode *alpha_delta = graph->create_node<MathNode>();
          alpha_delta->name = node.name + ".Alpha.delta";
          alpha_delta->set_math_type(NODE_MATH_SUBTRACT);
          alpha_delta->set_value1(foreground.w);
          alpha_delta->set_value2(background.w);
          MathNode *alpha_product = graph->create_node<MathNode>();
          alpha_product->name = node.name + ".Alpha.product";
          alpha_product->set_math_type(NODE_MATH_MULTIPLY);
          if (const auto mix = node.inputs.find("mix"); mix != node.inputs.end()) {
            alpha_product->set_value2(mix->second);
          }
          else if (const auto mix = node.float4_inputs.find("mix");
                   mix != node.float4_inputs.end())
          {
            alpha_product->set_value2(mix->second.w);
          }
          MathNode *alpha_sum = graph->create_node<MathNode>();
          alpha_sum->name = node.name + ".Alpha";
          alpha_sum->set_math_type(NODE_MATH_ADD);
          alpha_sum->set_value1(background.w);
          alpha_sum->set_value2(0.0f);
          lowered_nodes.emplace(alpha_delta->name, alpha_delta);
          lowered_nodes.emplace(alpha_product->name, alpha_product);
          lowered_nodes.emplace(alpha_sum->name, alpha_sum);
        }
        lowered = sum;
      }
      else {
        const bool vector2 = value_type == Type::Vector2;
        const bool vector4 = value_type == Type::Vector4;
        VectorMathNode *delta = graph->create_node<VectorMathNode>();
        delta->name = node.name + ".delta";
        delta->set_math_type(NODE_VECTOR_MATH_SUBTRACT);
        if (const auto foreground = node.vector3_inputs.find("fg");
            foreground != node.vector3_inputs.end())
        {
          delta->set_vector1(foreground->second);
        }
        if (const auto background = node.vector3_inputs.find("bg");
            background != node.vector3_inputs.end())
        {
          delta->set_vector2(background->second);
        }
        if (const auto foreground = node.vector2_inputs.find("fg");
            foreground != node.vector2_inputs.end())
        {
          delta->set_vector1(make_float3(foreground->second.x, foreground->second.y, 0.0f));
        }
        if (const auto background = node.vector2_inputs.find("bg");
            background != node.vector2_inputs.end())
        {
          delta->set_vector2(make_float3(background->second.x, background->second.y, 0.0f));
        }
        if (const auto foreground = node.vector4_inputs.find("fg");
            foreground != node.vector4_inputs.end())
        {
          delta->set_vector1(
              make_float3(foreground->second.x, foreground->second.y, foreground->second.z));
        }
        if (const auto background = node.vector4_inputs.find("bg");
            background != node.vector4_inputs.end())
        {
          delta->set_vector2(
              make_float3(background->second.x, background->second.y, background->second.z));
        }
        CombineXYZNode *factor = nullptr;
        if (mix_factor_type(node.nodedef) == Type::Float) {
          factor = graph->create_node<CombineXYZNode>();
          factor->name = node.name + ".factor";
          if (const auto mix = node.inputs.find("mix"); mix != node.inputs.end()) {
            factor->set_x(mix->second);
            factor->set_y(mix->second);
            factor->set_z(vector2 ? 0.0f : mix->second);
          }
        }
        VectorMathNode *product = graph->create_node<VectorMathNode>();
        product->name = node.name + ".product";
        product->set_math_type(NODE_VECTOR_MATH_MULTIPLY);
        if (const auto mix = node.vector2_inputs.find("mix"); mix != node.vector2_inputs.end()) {
          product->set_vector2(make_float3(mix->second.x, mix->second.y, 0.0f));
        }
        if (const auto mix = node.vector3_inputs.find("mix"); mix != node.vector3_inputs.end()) {
          product->set_vector2(mix->second);
        }
        if (const auto mix = node.vector4_inputs.find("mix"); mix != node.vector4_inputs.end()) {
          product->set_vector2(make_float3(mix->second.x, mix->second.y, mix->second.z));
        }
        VectorMathNode *sum = graph->create_node<VectorMathNode>();
        sum->set_math_type(NODE_VECTOR_MATH_ADD);
        if (const auto background = node.vector3_inputs.find("bg");
            background != node.vector3_inputs.end())
        {
          sum->set_vector1(background->second);
        }
        if (const auto background = node.vector2_inputs.find("bg");
            background != node.vector2_inputs.end())
        {
          sum->set_vector1(make_float3(background->second.x, background->second.y, 0.0f));
        }
        if (const auto background = node.vector4_inputs.find("bg");
            background != node.vector4_inputs.end())
        {
          sum->set_vector1(
              make_float3(background->second.x, background->second.y, background->second.z));
        }
        lowered_nodes.emplace(delta->name, delta);
        if (factor) {
          lowered_nodes.emplace(factor->name, factor);
        }
        lowered_nodes.emplace(product->name, product);
        if (vector4) {
          const float4 foreground = node.vector4_inputs.contains("fg") ?
                                        node.vector4_inputs.at("fg") :
                                        zero_float4();
          const float4 background = node.vector4_inputs.contains("bg") ?
                                        node.vector4_inputs.at("bg") :
                                        zero_float4();
          MathNode *w_delta = graph->create_node<MathNode>();
          w_delta->name = node.name + ".W.delta";
          w_delta->set_math_type(NODE_MATH_SUBTRACT);
          w_delta->set_value1(foreground.w);
          w_delta->set_value2(background.w);
          MathNode *w_product = graph->create_node<MathNode>();
          w_product->name = node.name + ".W.product";
          w_product->set_math_type(NODE_MATH_MULTIPLY);
          if (const auto mix = node.inputs.find("mix"); mix != node.inputs.end()) {
            w_product->set_value2(mix->second);
          }
          else if (const auto mix = node.vector4_inputs.find("mix");
                   mix != node.vector4_inputs.end())
          {
            w_product->set_value2(mix->second.w);
          }
          MathNode *w_sum = graph->create_node<MathNode>();
          w_sum->name = node.name + ".W";
          w_sum->set_math_type(NODE_MATH_ADD);
          w_sum->set_value1(background.w);
          w_sum->set_value2(0.0f);
          lowered_nodes.emplace(w_delta->name, w_delta);
          lowered_nodes.emplace(w_product->name, w_product);
          lowered_nodes.emplace(w_sum->name, w_sum);
        }
        lowered = sum;
      }
    }
    else if (is_safepower_float(node.nodedef)) {
      for (const auto &[suffix, type] : {std::pair{"abs", NODE_MATH_ABSOLUTE},
                                         std::pair{"sign", NODE_MATH_SIGN},
                                         std::pair{"power", NODE_MATH_POWER},
                                         std::pair{"multiply", NODE_MATH_MULTIPLY}})
      {
        MathNode *math = graph->create_node<MathNode>();
        math->name = node.name + "." + suffix;
        math->set_math_type(type);
        lowered_nodes.emplace(math->name, math);
      }
      if (const auto input = node.inputs.find("in1"); input != node.inputs.end()) {
        static_cast<MathNode *>(lowered_nodes.at(node.name + ".abs"))->set_value1(input->second);
        static_cast<MathNode *>(lowered_nodes.at(node.name + ".sign"))->set_value1(input->second);
      }
      if (const auto input = node.inputs.find("in2"); input != node.inputs.end()) {
        static_cast<MathNode *>(lowered_nodes.at(node.name + ".power"))->set_value2(input->second);
      }
      lowered = lowered_nodes.at(node.name + ".multiply");
      preserve_lowered_name = true;
    }
    else if (NodeMathType math_type; scalar_math_type(node.nodedef, &math_type)) {
      MathNode *math = graph->create_node<MathNode>();
      math->set_math_type(math_type);
      const bool is_unary = scalar_math_is_unary(node.nodedef);
      const bool is_atan2 = node.nodedef == atan2_float_id;
      if (node.nodedef == ln_float_id) {
        math->set_value2(M_E);
      }
      if (const auto input = node.inputs.find(
              is_unary ?
                  "in" :
                  (node.nodedef == invert_float_id ? "amount" : (is_atan2 ? "iny" : "in1")));
          input != node.inputs.end())
      {
        math->set_value1(input->second);
      }
      if (!is_unary) {
        if (const auto input = node.inputs.find(
                node.nodedef == invert_float_id ? "in" : (is_atan2 ? "inx" : "in2"));
            input != node.inputs.end())
        {
          math->set_value2(input->second);
        }
      }
      lowered = math;
    }
    else if (NodeMathType math_type; color_unary_math_type(node.nodedef, &math_type)) {
      SeparateColorNode *separate = graph->create_node<SeparateColorNode>();
      separate->name = node.name + ".separate";
      separate->set_color_type(NODE_COMBSEP_COLOR_RGB);
      if (const auto value = node.color3_inputs.find("in"); value != node.color3_inputs.end()) {
        separate->set_color(value->second);
      }
      CombineColorNode *combine = graph->create_node<CombineColorNode>();
      combine->set_color_type(NODE_COMBSEP_COLOR_RGB);
      lowered_nodes.emplace(separate->name, separate);
      for (const char *channel : {"Red", "Green", "Blue"}) {
        MathNode *math = graph->create_node<MathNode>();
        math->name = node.name + "." + channel;
        math->set_math_type(math_type);
        lowered_nodes.emplace(math->name, math);
      }
      lowered = combine;
    }
    else if (NodeMathType math_type; color_binary_component_math_type(node.nodedef, &math_type)) {
      const bool scalar_second = color_binary_component_math_uses_scalar_second(node.nodedef);
      const bool invert = node.nodedef == invert_color3_id;
      const char *first_name = invert ? "amount" : "in1";
      const char *second_name = invert ? "in" : "in2";
      SeparateColorNode *first = graph->create_node<SeparateColorNode>();
      first->name = node.name + ".first";
      first->set_color_type(NODE_COMBSEP_COLOR_RGB);
      SeparateColorNode *second = scalar_second ? nullptr :
                                                  graph->create_node<SeparateColorNode>();
      if (second) {
        second->name = node.name + ".second";
        second->set_color_type(NODE_COMBSEP_COLOR_RGB);
      }
      CombineColorNode *combine = graph->create_node<CombineColorNode>();
      combine->set_color_type(NODE_COMBSEP_COLOR_RGB);
      lowered_nodes.emplace(first->name, first);
      if (second)
        lowered_nodes.emplace(second->name, second);
      for (const char *channel : {"Red", "Green", "Blue"}) {
        const auto component = [channel](const float3 &value) {
          return channel[0] == 'R' ? value.x : channel[0] == 'G' ? value.y : value.z;
        };
        MathNode *math = graph->create_node<MathNode>();
        math->name = node.name + "." + channel;
        math->set_math_type(math_type);
        if (const auto value = node.color3_inputs.find(first_name);
            value != node.color3_inputs.end())
        {
          math->set_value1(component(value->second));
        }
        if (scalar_second) {
          if (const auto value = node.inputs.find(second_name); value != node.inputs.end()) {
            math->set_value2(value->second);
          }
        }
        else if (const auto value = node.color3_inputs.find(second_name);
                 value != node.color3_inputs.end())
        {
          math->set_value2(component(value->second));
        }
        lowered_nodes.emplace(math->name, math);
      }
      lowered = combine;
    }
    else if (node.nodedef == clamp_color3_id || node.nodedef == clamp_color3fa_id) {
      const bool scalar_bounds = node.nodedef == clamp_color3fa_id;
      const float3 low = node.links.contains("low") ?
                             make_float3(0.0f) :
                             (scalar_bounds ? make_float3(node.inputs.at("low")) :
                                              node.color3_inputs.at("low"));
      const float3 high = node.links.contains("high") ?
                              make_float3(0.0f) :
                              (scalar_bounds ? make_float3(node.inputs.at("high")) :
                                               node.color3_inputs.at("high"));
      if (!scalar_bounds) {
        for (const char *name : {"low", "high"}) {
          if (node.links.contains(name)) {
            SeparateColorNode *bound = graph->create_node<SeparateColorNode>();
            bound->name = node.name + "." + name;
            bound->set_color_type(NODE_COMBSEP_COLOR_RGB);
            lowered_nodes.emplace(bound->name, bound);
          }
        }
      }
      SeparateColorNode *input = graph->create_node<SeparateColorNode>();
      input->name = node.name + ".input";
      input->set_color_type(NODE_COMBSEP_COLOR_RGB);
      if (const auto value = node.color3_inputs.find("in"); value != node.color3_inputs.end()) {
        input->set_color(value->second);
      }
      CombineColorNode *combine = graph->create_node<CombineColorNode>();
      combine->set_color_type(NODE_COMBSEP_COLOR_RGB);
      lowered_nodes.emplace(input->name, input);
      for (const char *channel : {"Red", "Green", "Blue"}) {
        const float lo = channel[0] == 'R' ? low.x : channel[0] == 'G' ? low.y : low.z;
        const float hi = channel[0] == 'R' ? high.x : channel[0] == 'G' ? high.y : high.z;
        MathNode *minimum = graph->create_node<MathNode>();
        minimum->name = node.name + "." + channel + ".minimum";
        minimum->set_math_type(NODE_MATH_MINIMUM);
        minimum->set_value2(hi);
        MathNode *maximum = graph->create_node<MathNode>();
        maximum->name = node.name + "." + channel + ".maximum";
        maximum->set_math_type(NODE_MATH_MAXIMUM);
        maximum->set_value2(lo);
        lowered_nodes.emplace(minimum->name, minimum);
        lowered_nodes.emplace(maximum->name, maximum);
      }
      lowered = combine;
    }
    else if (is_safepower_color3(node.nodedef)) {
      const bool scalar_exponent = safepower_color3_uses_scalar_exponent(node.nodedef);
      SeparateColorNode *first = graph->create_node<SeparateColorNode>();
      first->name = node.name + ".first";
      first->set_color_type(NODE_COMBSEP_COLOR_RGB);
      SeparateColorNode *second = scalar_exponent ? nullptr :
                                                    graph->create_node<SeparateColorNode>();
      if (second) {
        second->name = node.name + ".second";
        second->set_color_type(NODE_COMBSEP_COLOR_RGB);
      }
      CombineColorNode *combine = graph->create_node<CombineColorNode>();
      combine->set_color_type(NODE_COMBSEP_COLOR_RGB);
      lowered_nodes.emplace(first->name, first);
      if (second)
        lowered_nodes.emplace(second->name, second);
      for (const char *c : {"Red", "Green", "Blue"}) {
        for (const auto &[suffix, type] : {std::pair{"abs", NODE_MATH_ABSOLUTE},
                                           std::pair{"sign", NODE_MATH_SIGN},
                                           std::pair{"power", NODE_MATH_POWER},
                                           std::pair{"multiply", NODE_MATH_MULTIPLY}})
        {
          MathNode *m = graph->create_node<MathNode>();
          m->name = node.name + "." + c + "." + suffix;
          m->set_math_type(type);
          lowered_nodes.emplace(m->name, m);
        }
        const auto component = [c](const float3 &v) {
          return c[0] == 'R' ? v.x : c[0] == 'G' ? v.y : v.z;
        };
        if (const auto value = node.color3_inputs.find("in1"); value != node.color3_inputs.end()) {
          static_cast<MathNode *>(lowered_nodes.at(node.name + "." + c + ".abs"))
              ->set_value1(component(value->second));
          static_cast<MathNode *>(lowered_nodes.at(node.name + "." + c + ".sign"))
              ->set_value1(component(value->second));
        }
        if (scalar_exponent) {
          if (const auto value = node.inputs.find("in2"); value != node.inputs.end())
            static_cast<MathNode *>(lowered_nodes.at(node.name + "." + c + ".power"))
                ->set_value2(value->second);
        }
        else if (const auto value = node.color3_inputs.find("in2");
                 value != node.color3_inputs.end())
        {
          static_cast<MathNode *>(lowered_nodes.at(node.name + "." + c + ".power"))
              ->set_value2(component(value->second));
        }
      }
      lowered = combine;
    }
    else if (node.nodedef == clamp_vector2_id) {
      VectorMathNode *maximum = graph->create_node<VectorMathNode>();
      maximum->name = node.name + ".maximum";
      maximum->set_math_type(NODE_VECTOR_MATH_MAXIMUM);
      if (const auto low = node.vector2_inputs.find("low"); low != node.vector2_inputs.end()) {
        maximum->set_vector2(make_float3(low->second.x, low->second.y, 0.0f));
      }
      if (const auto input = node.vector2_inputs.find("in"); input != node.vector2_inputs.end()) {
        maximum->set_vector1(make_float3(input->second.x, input->second.y, 0.0f));
      }
      VectorMathNode *minimum = graph->create_node<VectorMathNode>();
      minimum->name = node.name + ".minimum";
      minimum->set_math_type(NODE_VECTOR_MATH_MINIMUM);
      if (const auto high = node.vector2_inputs.find("high"); high != node.vector2_inputs.end()) {
        minimum->set_vector2(make_float3(high->second.x, high->second.y, 0.0f));
      }
      lowered_nodes.emplace(maximum->name, maximum);
      lowered = minimum;
    }
    else if (node.nodedef == clamp_vector2fa_id) {
      VectorMathNode *maximum = graph->create_node<VectorMathNode>();
      maximum->name = node.name + ".maximum";
      maximum->set_math_type(NODE_VECTOR_MATH_MAXIMUM);
      if (const auto low = node.inputs.find("low"); low != node.inputs.end()) {
        maximum->set_vector2(make_float3(low->second));
      }
      if (const auto input = node.vector2_inputs.find("in"); input != node.vector2_inputs.end()) {
        maximum->set_vector1(make_float3(input->second.x, input->second.y, 0.0f));
      }
      VectorMathNode *minimum = graph->create_node<VectorMathNode>();
      minimum->name = node.name + ".minimum";
      minimum->set_math_type(NODE_VECTOR_MATH_MINIMUM);
      if (const auto high = node.inputs.find("high"); high != node.inputs.end()) {
        minimum->set_vector2(make_float3(high->second));
      }
      lowered_nodes.emplace(maximum->name, maximum);
      lowered = minimum;
    }
    else if (node.nodedef == clamp_vector3_id || node.nodedef == clamp_vector3fa_id) {
      const bool scalar_bounds = node.nodedef == clamp_vector3fa_id;
      VectorMathNode *maximum = graph->create_node<VectorMathNode>();
      maximum->name = node.name + ".maximum";
      maximum->set_math_type(NODE_VECTOR_MATH_MAXIMUM);
      if (scalar_bounds) {
        if (const auto low = node.inputs.find("low"); low != node.inputs.end()) {
          maximum->set_vector2(make_float3(low->second));
        }
      }
      else if (const auto low = node.vector3_inputs.find("low"); low != node.vector3_inputs.end())
      {
        maximum->set_vector2(low->second);
      }
      if (const auto input = node.vector3_inputs.find("in"); input != node.vector3_inputs.end()) {
        maximum->set_vector1(input->second);
      }
      VectorMathNode *minimum = graph->create_node<VectorMathNode>();
      minimum->name = node.name + ".minimum";
      minimum->set_math_type(NODE_VECTOR_MATH_MINIMUM);
      if (scalar_bounds) {
        if (const auto high = node.inputs.find("high"); high != node.inputs.end()) {
          minimum->set_vector2(make_float3(high->second));
        }
      }
      else if (const auto high = node.vector3_inputs.find("high");
               high != node.vector3_inputs.end())
      {
        minimum->set_vector2(high->second);
      }
      lowered_nodes.emplace(maximum->name, maximum);
      lowered = minimum;
    }
    else if (node.nodedef == clamp_float_id) {
      ClampNode *clamp = graph->create_node<ClampNode>();
      clamp->set_clamp_type(NODE_CLAMP_MINMAX);
      if (const auto input = node.inputs.find("in"); input != node.inputs.end()) {
        clamp->set_value(input->second);
      }
      if (const auto input = node.inputs.find("low"); input != node.inputs.end()) {
        clamp->set_min(input->second);
      }
      if (const auto input = node.inputs.find("high"); input != node.inputs.end()) {
        clamp->set_max(input->second);
      }
      lowered = clamp;
    }
    else if (Type blur_output_type; blur_type(node.nodedef, &blur_output_type)) {
      if (const auto link = node.links.find("in"); link != node.links.end()) {
        lowered = lowered_nodes.at(link->second.source_node);
        preserve_lowered_name = true;
      }
      else if (blur_output_type == Type::Float) {
        ValueNode *value = graph->create_node<ValueNode>();
        value->set_value(node.inputs.at("in"));
        lowered = value;
      }
      else if (blur_output_type == Type::Color3) {
        ColorNode *color = graph->create_node<ColorNode>();
        color->set_value(node.color3_inputs.at("in"));
        lowered = color;
      }
      else if (blur_output_type == Type::Color4) {
        const float4 value = node.float4_inputs.at("in");
        CombineColorNode *color = graph->create_node<CombineColorNode>();
        color->set_color_type(NODE_COMBSEP_COLOR_RGB);
        color->set_r(value.x);
        color->set_g(value.y);
        color->set_b(value.z);
        ValueNode *alpha = graph->create_node<ValueNode>();
        alpha->name = node.name + ".Alpha";
        alpha->set_value(value.w);
        lowered_nodes.emplace(alpha->name, alpha);
        lowered = color;
      }
      else {
        const float3 value = blur_output_type == Type::Vector2 ?
                                 make_float3(node.vector2_inputs.at("in").x,
                                             node.vector2_inputs.at("in").y,
                                             0.0f) :
                             blur_output_type == Type::Vector3 ?
                                 node.vector3_inputs.at("in") :
                                 make_float3(node.vector4_inputs.at("in").x,
                                             node.vector4_inputs.at("in").y,
                                             node.vector4_inputs.at("in").z);
        CombineXYZNode *vector = graph->create_node<CombineXYZNode>();
        vector->set_x(value.x);
        vector->set_y(value.y);
        vector->set_z(value.z);
        if (blur_output_type == Type::Vector4) {
          ValueNode *w = graph->create_node<ValueNode>();
          w->name = node.name + ".W";
          w->set_value(node.vector4_inputs.at("in").w);
          lowered_nodes.emplace(w->name, w);
        }
        lowered = vector;
      }
    }
    else if (is_matrix_literal_arithmetic(node.nodedef)) {
      TextureCoordinateNode *matrix = graph->create_node<TextureCoordinateNode>();
      if (is_matrix44_literal_arithmetic(node.nodedef)) {
        std::array<float, 16> value{};
        if (!matrix44_arithmetic_value(node, nodes_by_name, &value)) {
          return rollback();
        }
        matrix->set_ob_tfm(transform_from_matrix44(value));
      }
      else {
        std::array<float, 9> value{};
        if (!matrix33_arithmetic_value(node, nodes_by_name, &value)) {
          return rollback();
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
      value->set_value(node.nodedef == determinant_matrix33_id ?
                           determinant_matrix33_value(node.matrix33_inputs.at("in")) :
                           determinant_matrix44_value(node.matrix44_inputs.at("in")));
      lowered = value;
    }
    /* MSVC C1061: this chain is one statement-nesting level per
     * `else if`, and it exceeded the 128 limit. Split here rather than
     * hoisted: every branch above either assigns `lowered` or
     * `continue`s, so guarding on a still-null `lowered` dispatches
     * identically while the terminal `else` below (a ~1000-line nested
     * dispatch of its own) stays put instead of being duplicated. */
    if (lowered == nullptr) {
      if (NodeMix mix_type; color_mix_type(node.nodedef, &mix_type)) {
        MixNode *mix = graph->create_node<MixNode>();
        mix->set_mix_type(mix_type);
        mix->set_fac(1.0f);
        if (node.nodedef == invert_color3fa_id) {
          CombineColorNode *broadcast = graph->create_node<CombineColorNode>();
          broadcast->name = node.name + ".scalar";
          broadcast->set_color_type(NODE_COMBSEP_COLOR_RGB);
          if (const auto amount = node.inputs.find("amount"); amount != node.inputs.end()) {
            broadcast->set_r(amount->second);
            broadcast->set_g(amount->second);
            broadcast->set_b(amount->second);
          }
          if (const auto input = node.color3_inputs.find("in"); input != node.color3_inputs.end())
            mix->set_color2(input->second);
          lowered_nodes.emplace(broadcast->name, broadcast);
        }
        else {
          /* Literal operands are folded straight into the MixNode colour sockets;
           * connected ones are wired by the connect pass, which skips whichever
           * operand has no link. */
          const bool is_invert = node.nodedef == invert_color3_id;
          if (const auto a = node.color3_inputs.find(is_invert ? "amount" : "in1");
              a != node.color3_inputs.end())
          {
            mix->set_color1(a->second);
          }
          if (const auto b = node.color3_inputs.find(is_invert ? "in" : "in2");
              b != node.color3_inputs.end())
          {
            mix->set_color2(b->second);
          }
        }
        lowered = mix;
      }
      else if (NodeMix mix_type; color_scalar_mix_type(node.nodedef, &mix_type)) {
        MixNode *mix = graph->create_node<MixNode>();
        mix->set_mix_type(mix_type);
        mix->set_fac(1.0f);
        if (const auto value = node.color3_inputs.find("in1"); value != node.color3_inputs.end()) {
          mix->set_color1(value->second);
        }
        CombineColorNode *broadcast = graph->create_node<CombineColorNode>();
        broadcast->name = node.name + ".scalar";
        broadcast->set_color_type(NODE_COMBSEP_COLOR_RGB);
        if (const auto value = node.inputs.find("in2"); value != node.inputs.end()) {
          broadcast->set_r(value->second);
          broadcast->set_g(value->second);
          broadcast->set_b(value->second);
        }
        lowered_nodes.emplace(broadcast->name, broadcast);
        lowered = mix;
      }
      else if (node.nodedef == latlongimage_id) {
        ImageTextureNode *image = graph->create_node<ImageTextureNode>();
        image->set_filename(ustring(node.asset_inputs.at("file")));
        if (node.nodedef == latlongimage_id) {
          SeparateXYZNode *viewdir = graph->create_node<SeparateXYZNode>();
          viewdir->name = node.name + ".viewdir";
          if (const auto literal = node.vector3_inputs.find("viewdir");
              literal != node.vector3_inputs.end())
          {
            viewdir->set_vector(literal->second);
          }
          MathNode *angle_xz = graph->create_node<MathNode>();
          angle_xz->name = node.name + ".angle_xz";
          angle_xz->set_math_type(NODE_MATH_ARCTAN2);
          MathNode *scale_xz = graph->create_node<MathNode>();
          scale_xz->name = node.name + ".scale_xz";
          scale_xz->set_math_type(NODE_MATH_MULTIPLY);
          scale_xz->set_value2(-0.15915494f);
          MathNode *longitude = graph->create_node<MathNode>();
          longitude->name = node.name + ".longitude";
          longitude->set_math_type(NODE_MATH_ADD);
          longitude->set_value2(0.5f);
          MathNode *rotation = graph->create_node<MathNode>();
          rotation->name = node.name + ".rotation";
          rotation->set_math_type(NODE_MATH_MULTIPLY);
          /* The literal seed; a linked rotation is wired in the connect pass. */
          if (const auto literal = node.inputs.find("rotation"); literal != node.inputs.end()) {
            rotation->set_value1(literal->second);
          }
          rotation->set_value2(0.00277778f);
          MathNode *offset_longitude = graph->create_node<MathNode>();
          offset_longitude->name = node.name + ".offset_longitude";
          offset_longitude->set_math_type(NODE_MATH_ADD);
          MathNode *angle_y = graph->create_node<MathNode>();
          angle_y->name = node.name + ".angle_y";
          angle_y->set_math_type(NODE_MATH_ARCSINE);
          MathNode *scale_y = graph->create_node<MathNode>();
          scale_y->name = node.name + ".scale_y";
          scale_y->set_math_type(NODE_MATH_MULTIPLY);
          scale_y->set_value2(0.31830989f);
          MathNode *latitude = graph->create_node<MathNode>();
          latitude->name = node.name + ".latitude";
          latitude->set_math_type(NODE_MATH_ADD);
          latitude->set_value2(0.5f);
          CombineXYZNode *map_uvs = graph->create_node<CombineXYZNode>();
          map_uvs->name = node.name + ".map_uvs";
          map_uvs->set_z(0.0f);
          image->set_extension(EXTENSION_REPEAT);
          /* MaterialX applies no color transform to a filename input without a
           * colorspace (NG_latlongimage's envImage authors none). Cycles' default
           * "auto" treats 8-bit files as sRGB and decodes AFTER bilinear filtering,
           * so a texel-corner sample of 0/1 texels read srgb_to_linear(0.5) instead
           * of 0.5 (b15x packet i D0). Unauthored is therefore data/raw. */
          const auto colorspace = node.string_inputs.find("colorspace");
          image->set_colorspace(colorspace == node.string_inputs.end() ?
                                    u_colorspace_data :
                                    image_color3_colorspace(colorspace->second));
          for (ShaderNode *created : {static_cast<ShaderNode *>(viewdir),
                                      static_cast<ShaderNode *>(angle_xz),
                                      static_cast<ShaderNode *>(scale_xz),
                                      static_cast<ShaderNode *>(longitude),
                                      static_cast<ShaderNode *>(rotation),
                                      static_cast<ShaderNode *>(offset_longitude),
                                      static_cast<ShaderNode *>(angle_y),
                                      static_cast<ShaderNode *>(scale_y),
                                      static_cast<ShaderNode *>(latitude),
                                      static_cast<ShaderNode *>(map_uvs)})
          {
            lowered_nodes.emplace(created->name, created);
          }
        }
        lowered = image;
      }
      else if (node.nodedef == normalmap_float_id || node.nodedef == normalmap_vector2_id) {
        /* Batch 43 (b49x n V0/V1, g3 T:V0): normalmap_float fed by
         * heighttonormal (NG_bump_vector3) also takes the stock UV-tangent path.
         * Its former MaterialX-only frame built T/B from sd->dPdu/dPdv, which
         * for Cycles triangles are barycentric edge vectors (triangle_dPdudv:
         * dPdu = p1 - p0, dPdv = p2 - p0), not the UV tangent frame
         * Tworld/Bworld that the nodedef defaults to (the defect batch 16 fixed
         * for normalmap_vector2): a UV-ramp bump was right on one triangle of
         * a quad and wrong on the other. heighttonormal encodes its normal in
         * UV axes (x along +u, y along +v), so T/B must be the UV tangent
         * frame. */
        NormalMapNode *stock_normalmap = graph->create_node<NormalMapNode>();
        stock_normalmap->set_space(NODE_NORMAL_MAP_TANGENT);
        stock_normalmap->set_convention(NODE_NORMAL_MAP_CONVENTION_OPENGL);
        stock_normalmap->set_base(NODE_NORMAL_MAP_BASE_DISPLACED);
        ShaderNode *normalmap = stock_normalmap;
        /* Batch 16: ND_normalmap_vector2 no longer uses the MaterialX-frame
         * kernel path. That path builds T/B from sd->dPdu/dPdv, which for
         * Cycles meshes are the per-triangle barycentric derivatives, not the
         * UV tangent frame MaterialX's Tworld/Bworld denote, so a constant
         * normal map rendered differently on the two triangles of a quad
         * (b15x packets n and i: "half right" tiles, normalmap_vector2 and
         * gltf_normalmap). Like normalmap_float, the decoded X/Y scale is now
         * pre-applied to the encoded sample and the standard UV-tangent path
         * runs at unit strength, where it is exactly
         * normalize(x*T + y*B + z*N). */
        /* Batch 16: an unequal vector2 scale is applied by pre-scaling the
         * encoded sample per axis (decoded' = (sx*dx, sy*dy, dz)) with unit
         * strength; equal components keep the uniform strength path. */
        const bool prescale_vector2 = node.nodedef == normalmap_vector2_id;
        const float2 vector2_scale = node.vector2_inputs.contains("scale") ?
                                         node.vector2_inputs.at("scale") :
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
          const float s = node.inputs.contains("scale") ? node.inputs.at("scale") : 1.0f;
          const float2 axis_scale = prescale_vector2 ? vector2_scale : make_float2(s, s);
          /* Batch 43: a runtime scale (validate() admits it only for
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
            normalmap_scale_nodes.emplace(node.name, helpers);
          }
        }
        lowered = normalmap;
      }
      else if (node.nodedef == heighttonormal_vector3_id) {
        const auto height_link = node.links.find("in");
        const bool linked_constant_height =
            height_link != node.links.end() &&
            nodes_by_name.at(height_link->second.source_node)->nodedef == constant_float_id;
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
      }
      else if (node.nodedef == roughness_anisotropy_id || node.nodedef == glossiness_anisotropy_id)
      {
        /* See roughness_anisotropy_id's declaration comment above for the real
         * formula (mx_roughness_anisotropy.osl) this builds, and why the
         * "if (anisotropy > 0.0)" branch collapses into one unconditional
         * expression via clamp(anisotropy, 0.0, 0.98). glossiness_anisotropy
         * (pbrlib_ng.mtlx IMP_glossiness_anisotropy) prepends invert(glossiness)
         * = 1.0 - glossiness feeding the identical roughness_anisotropy chain. */
        const bool is_glossiness = node.nodedef == glossiness_anisotropy_id;
        const char *first_name = is_glossiness ? "glossiness" : "roughness";
        if (is_glossiness) {
          MathNode *invert = graph->create_node<MathNode>();
          invert->name = node.name + ".invert1";
          invert->set_math_type(NODE_MATH_SUBTRACT);
          invert->set_value1(1.0f);
          if (const auto v = node.inputs.find(first_name); v != node.inputs.end())
            invert->set_value2(v->second);
          lowered_nodes.emplace(invert->name, invert);
        }
        MathNode *roughness_sqr_mul = graph->create_node<MathNode>();
        roughness_sqr_mul->name = node.name + ".roughness_sqr.multiply";
        roughness_sqr_mul->set_math_type(NODE_MATH_MULTIPLY);
        if (!is_glossiness) {
          if (const auto v = node.inputs.find(first_name); v != node.inputs.end()) {
            roughness_sqr_mul->set_value1(v->second);
            roughness_sqr_mul->set_value2(v->second);
          }
        }
        lowered_nodes.emplace(roughness_sqr_mul->name, roughness_sqr_mul);

        ClampNode *roughness_sqr = graph->create_node<ClampNode>();
        roughness_sqr->name = node.name + ".roughness_sqr";
        roughness_sqr->set_clamp_type(NODE_CLAMP_MINMAX);
        roughness_sqr->set_min(1e-8f); /* MaterialX shadergen's M_FLOAT_EPS. */
        roughness_sqr->set_max(1.0f);
        lowered_nodes.emplace(roughness_sqr->name, roughness_sqr);

        ClampNode *anisotropy_clamped = graph->create_node<ClampNode>();
        anisotropy_clamped->name = node.name + ".anisotropy_clamped";
        anisotropy_clamped->set_clamp_type(NODE_CLAMP_MINMAX);
        anisotropy_clamped->set_min(0.0f);
        anisotropy_clamped->set_max(0.98f);
        if (const auto v = node.inputs.find("anisotropy"); v != node.inputs.end()) {
          anisotropy_clamped->set_value(v->second);
        }
        lowered_nodes.emplace(anisotropy_clamped->name, anisotropy_clamped);

        MathNode *one_minus_anisotropy = graph->create_node<MathNode>();
        one_minus_anisotropy->name = node.name + ".one_minus_anisotropy";
        one_minus_anisotropy->set_math_type(NODE_MATH_SUBTRACT);
        one_minus_anisotropy->set_value1(1.0f);
        lowered_nodes.emplace(one_minus_anisotropy->name, one_minus_anisotropy);

        MathNode *aspect = graph->create_node<MathNode>();
        aspect->name = node.name + ".aspect";
        aspect->set_math_type(NODE_MATH_SQRT);
        lowered_nodes.emplace(aspect->name, aspect);

        MathNode *x_divide = graph->create_node<MathNode>();
        x_divide->name = node.name + ".x.divide";
        x_divide->set_math_type(NODE_MATH_DIVIDE);
        lowered_nodes.emplace(x_divide->name, x_divide);

        MathNode *x_min = graph->create_node<MathNode>();
        x_min->name = node.name + ".x";
        x_min->set_math_type(NODE_MATH_MINIMUM);
        x_min->set_value2(1.0f);
        lowered_nodes.emplace(x_min->name, x_min);

        MathNode *y_multiply = graph->create_node<MathNode>();
        y_multiply->name = node.name + ".y";
        y_multiply->set_math_type(NODE_MATH_MULTIPLY);
        lowered_nodes.emplace(y_multiply->name, y_multiply);

        CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
        combine->set_z(0.0f);
        lowered = combine;
      }
      else if (node.nodedef == open_pbr_anisotropy_id) {
        MathNode *aniso_invert = graph->create_node<MathNode>();
        aniso_invert->name = node.name + ".aniso_invert";
        aniso_invert->set_math_type(NODE_MATH_SUBTRACT);
        aniso_invert->set_value1(1.0f);
        if (const auto v = node.inputs.find("anisotropy"); v != node.inputs.end()) {
          aniso_invert->set_value2(v->second);
        }
        lowered_nodes.emplace(aniso_invert->name, aniso_invert);

        MathNode *aniso_invert_sq = graph->create_node<MathNode>();
        aniso_invert_sq->name = node.name + ".aniso_invert_sq";
        aniso_invert_sq->set_math_type(NODE_MATH_MULTIPLY);
        lowered_nodes.emplace(aniso_invert_sq->name, aniso_invert_sq);

        MathNode *denom = graph->create_node<MathNode>();
        denom->name = node.name + ".denom";
        denom->set_math_type(NODE_MATH_ADD);
        denom->set_value2(1.0f);
        lowered_nodes.emplace(denom->name, denom);

        MathNode *fraction = graph->create_node<MathNode>();
        fraction->name = node.name + ".fraction";
        fraction->set_math_type(NODE_MATH_DIVIDE);
        fraction->set_value1(2.0f);
        lowered_nodes.emplace(fraction->name, fraction);

        MathNode *sqrt = graph->create_node<MathNode>();
        sqrt->name = node.name + ".sqrt";
        sqrt->set_math_type(NODE_MATH_SQRT);
        lowered_nodes.emplace(sqrt->name, sqrt);

        MathNode *rough_sq = graph->create_node<MathNode>();
        rough_sq->name = node.name + ".rough_sq";
        rough_sq->set_math_type(NODE_MATH_MULTIPLY);
        if (const auto v = node.inputs.find("roughness"); v != node.inputs.end()) {
          rough_sq->set_value1(v->second);
          rough_sq->set_value2(v->second);
        }
        lowered_nodes.emplace(rough_sq->name, rough_sq);

        MathNode *alpha_x = graph->create_node<MathNode>();
        alpha_x->name = node.name + ".alpha_x";
        alpha_x->set_math_type(NODE_MATH_MULTIPLY);
        lowered_nodes.emplace(alpha_x->name, alpha_x);

        MathNode *alpha_y = graph->create_node<MathNode>();
        alpha_y->name = node.name + ".alpha_y";
        alpha_y->set_math_type(NODE_MATH_MULTIPLY);
        lowered_nodes.emplace(alpha_y->name, alpha_y);

        lowered = graph->create_node<CombineXYZNode>();
        static_cast<CombineXYZNode *>(lowered)->set_z(0.0f);
      }
      else if (node.nodedef == blackbody_id) {
        /* MaterialX's mx_blackbody spline, not Blender's. */
        MaterialXBlackbodyNode *blackbody = graph->create_node<MaterialXBlackbodyNode>();
        if (const auto temperature = node.inputs.find("temperature");
            temperature != node.inputs.end())
        {
          blackbody->set_temperature(temperature->second);
        }
        lowered = blackbody;
      }
      else if (node.nodedef == roughness_dual_id) {
        /* See roughness_dual_id's declaration comment above for the real
         * formula/citation and why the select needs a real runtime compare,
         * unlike roughness_anisotropy's collapsible branch. */
        SeparateXYZNode *separate = graph->create_node<SeparateXYZNode>();
        separate->name = node.name + ".separate";
        lowered_nodes.emplace(separate->name, separate);

        const auto default_it = node.vector2_inputs.find("roughness");
        const float2 default_roughness = default_it != node.vector2_inputs.end() ?
                                             default_it->second :
                                             make_float2(0.0f, 0.0f);

        MathNode *x_sqr = graph->create_node<MathNode>();
        x_sqr->name = node.name + ".x.multiply";
        x_sqr->set_math_type(NODE_MATH_MULTIPLY);
        x_sqr->set_value1(default_roughness.x);
        x_sqr->set_value2(default_roughness.x);
        lowered_nodes.emplace(x_sqr->name, x_sqr);

        ClampNode *x_clamp = graph->create_node<ClampNode>();
        x_clamp->name = node.name + ".x";
        x_clamp->set_clamp_type(NODE_CLAMP_MINMAX);
        x_clamp->set_min(1e-8f); /* MaterialX shadergen's M_FLOAT_EPS. */
        x_clamp->set_max(1.0f);
        lowered_nodes.emplace(x_clamp->name, x_clamp);

        MathNode *y_sqr = graph->create_node<MathNode>();
        y_sqr->name = node.name + ".y.multiply";
        y_sqr->set_math_type(NODE_MATH_MULTIPLY);
        y_sqr->set_value1(default_roughness.y);
        y_sqr->set_value2(default_roughness.y);
        lowered_nodes.emplace(y_sqr->name, y_sqr);

        ClampNode *y_clamp = graph->create_node<ClampNode>();
        y_clamp->name = node.name + ".y_clamp";
        y_clamp->set_clamp_type(NODE_CLAMP_MINMAX);
        y_clamp->set_min(1e-8f);
        y_clamp->set_max(1.0f);
        lowered_nodes.emplace(y_clamp->name, y_clamp);

        MathNode *condition = graph->create_node<MathNode>();
        condition->name = node.name + ".condition";
        condition->set_math_type(NODE_MATH_LESS_THAN);
        condition->set_value1(default_roughness.y);
        condition->set_value2(0.0f);
        lowered_nodes.emplace(condition->name, condition);

        MathNode *delta = graph->create_node<MathNode>();
        delta->name = node.name + ".y.delta";
        delta->set_math_type(NODE_MATH_SUBTRACT);
        lowered_nodes.emplace(delta->name, delta);

        MathNode *product = graph->create_node<MathNode>();
        product->name = node.name + ".y.product";
        product->set_math_type(NODE_MATH_MULTIPLY);
        lowered_nodes.emplace(product->name, product);

        MathNode *y_select = graph->create_node<MathNode>();
        y_select->name = node.name + ".y";
        y_select->set_math_type(NODE_MATH_ADD);
        lowered_nodes.emplace(y_select->name, y_select);

        CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
        combine->set_z(0.0f);
        lowered = combine;
      }
      else if (is_safepower_vector2(node.nodedef)) {
        const bool scalar_second = safepower_vector2_uses_scalar_second(node.nodedef);
        SeparateXYZNode *first = graph->create_node<SeparateXYZNode>();
        first->name = node.name + ".first";
        SeparateXYZNode *second = scalar_second ? nullptr : graph->create_node<SeparateXYZNode>();
        if (second)
          second->name = node.name + ".second";
        CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
        combine->set_z(0.0f);
        lowered_nodes.emplace(first->name, first);
        if (second)
          lowered_nodes.emplace(second->name, second);
        for (const char *channel : {"X", "Y"}) {
          for (const auto &[suffix, type] : {std::pair{"abs", NODE_MATH_ABSOLUTE},
                                             std::pair{"sign", NODE_MATH_SIGN},
                                             std::pair{"power", NODE_MATH_POWER},
                                             std::pair{"multiply", NODE_MATH_MULTIPLY}})
          {
            MathNode *math = graph->create_node<MathNode>();
            math->name = node.name + "." + channel + "." + suffix;
            math->set_math_type(type);
            lowered_nodes.emplace(math->name, math);
          }
          const auto component = [channel](const float2 &value) {
            return channel[0] == 'X' ? value.x : value.y;
          };
          if (const auto input = node.vector2_inputs.find("in1");
              input != node.vector2_inputs.end())
          {
            static_cast<MathNode *>(lowered_nodes.at(node.name + "." + channel + ".abs"))
                ->set_value1(component(input->second));
            static_cast<MathNode *>(lowered_nodes.at(node.name + "." + channel + ".sign"))
                ->set_value1(component(input->second));
          }
          if (scalar_second) {
            if (const auto input = node.inputs.find("in2"); input != node.inputs.end()) {
              static_cast<MathNode *>(lowered_nodes.at(node.name + "." + channel + ".power"))
                  ->set_value2(input->second);
            }
          }
          else if (const auto input = node.vector2_inputs.find("in2");
                   input != node.vector2_inputs.end())
          {
            static_cast<MathNode *>(lowered_nodes.at(node.name + "." + channel + ".power"))
                ->set_value2(component(input->second));
          }
        }
        lowered = combine;
      }
      else if (NodeMathType math_type;
               vector2_binary_component_math_type(node.nodedef, &math_type))
      {
        const bool scalar_second = vector2_binary_component_math_uses_scalar_second(node.nodedef);
        SeparateXYZNode *first = graph->create_node<SeparateXYZNode>();
        first->name = node.name + ".first";
        SeparateXYZNode *second = scalar_second ? nullptr : graph->create_node<SeparateXYZNode>();
        if (second)
          second->name = node.name + ".second";
        CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
        combine->set_z(0.0f);
        lowered_nodes.emplace(first->name, first);
        if (second)
          lowered_nodes.emplace(second->name, second);
        for (const char *channel : {"X", "Y"}) {
          MathNode *math = graph->create_node<MathNode>();
          math->name = node.name + "." + channel;
          math->set_math_type(math_type);
          if (const auto input = node.vector2_inputs.find("in1");
              input != node.vector2_inputs.end())
          {
            math->set_value1(channel[0] == 'X' ? input->second.x : input->second.y);
          }
          if (scalar_second) {
            if (const auto input = node.inputs.find("in2"); input != node.inputs.end())
              math->set_value2(input->second);
          }
          else if (const auto input = node.vector2_inputs.find("in2");
                   input != node.vector2_inputs.end())
          {
            math->set_value2(channel[0] == 'X' ? input->second.x : input->second.y);
          }
          lowered_nodes.emplace(math->name, math);
        }
        lowered = combine;
      }
      else if (is_safepower_vector3(node.nodedef)) {
        const bool scalar_second = safepower_vector3_uses_scalar_second(node.nodedef);
        SeparateXYZNode *first = graph->create_node<SeparateXYZNode>();
        first->name = node.name + ".first";
        SeparateXYZNode *second = scalar_second ? nullptr : graph->create_node<SeparateXYZNode>();
        if (second)
          second->name = node.name + ".second";
        CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
        lowered_nodes.emplace(first->name, first);
        if (second)
          lowered_nodes.emplace(second->name, second);
        for (const char *channel : {"X", "Y", "Z"}) {
          for (const auto &[suffix, type] : {std::pair{"abs", NODE_MATH_ABSOLUTE},
                                             std::pair{"sign", NODE_MATH_SIGN},
                                             std::pair{"power", NODE_MATH_POWER},
                                             std::pair{"multiply", NODE_MATH_MULTIPLY}})
          {
            MathNode *math = graph->create_node<MathNode>();
            math->name = node.name + "." + channel + "." + suffix;
            math->set_math_type(type);
            lowered_nodes.emplace(math->name, math);
          }
          const auto component = [channel](const float3 &value) {
            return channel[0] == 'X' ? value.x : channel[0] == 'Y' ? value.y : value.z;
          };
          if (const auto input = node.vector3_inputs.find("in1");
              input != node.vector3_inputs.end())
          {
            static_cast<MathNode *>(lowered_nodes.at(node.name + "." + channel + ".abs"))
                ->set_value1(component(input->second));
            static_cast<MathNode *>(lowered_nodes.at(node.name + "." + channel + ".sign"))
                ->set_value1(component(input->second));
          }
          if (scalar_second) {
            if (const auto input = node.inputs.find("in2"); input != node.inputs.end()) {
              static_cast<MathNode *>(lowered_nodes.at(node.name + "." + channel + ".power"))
                  ->set_value2(input->second);
            }
          }
          else if (const auto input = node.vector3_inputs.find("in2");
                   input != node.vector3_inputs.end())
          {
            static_cast<MathNode *>(lowered_nodes.at(node.name + "." + channel + ".power"))
                ->set_value2(component(input->second));
          }
        }
        lowered = combine;
      }
      else if (NodeMathType math_type;
               vector3_binary_component_math_type(node.nodedef, &math_type))
      {
        const bool scalar_second = vector3_binary_component_math_uses_scalar_second(node.nodedef);
        SeparateXYZNode *first = graph->create_node<SeparateXYZNode>();
        first->name = node.name + ".first";
        SeparateXYZNode *second = scalar_second ? nullptr : graph->create_node<SeparateXYZNode>();
        if (second)
          second->name = node.name + ".second";
        CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
        lowered_nodes.emplace(first->name, first);
        if (second)
          lowered_nodes.emplace(second->name, second);
        for (const char *channel : {"X", "Y", "Z"}) {
          MathNode *math = graph->create_node<MathNode>();
          math->name = node.name + "." + channel;
          math->set_math_type(math_type);
          const auto component = [channel](const float3 &value) {
            return channel[0] == 'X' ? value.x : channel[0] == 'Y' ? value.y : value.z;
          };
          if (const auto input = node.vector3_inputs.find("in1");
              input != node.vector3_inputs.end())
            math->set_value1(component(input->second));
          if (scalar_second) {
            if (const auto input = node.inputs.find("in2"); input != node.inputs.end())
              math->set_value2(input->second);
          }
          else if (const auto input = node.vector3_inputs.find("in2");
                   input != node.vector3_inputs.end())
            math->set_value2(component(input->second));
          lowered_nodes.emplace(math->name, math);
        }
        lowered = combine;
      }
      else if (bool scalar_amount; vector2_invert_type(node.nodedef, &scalar_amount)) {
        SeparateXYZNode *input = graph->create_node<SeparateXYZNode>();
        input->name = node.name + ".in.separate";
        SeparateXYZNode *amount = scalar_amount ? nullptr : graph->create_node<SeparateXYZNode>();
        if (amount)
          amount->name = node.name + ".amount.separate";
        CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
        combine->set_z(0.0f);
        lowered_nodes.emplace(input->name, input);
        if (amount)
          lowered_nodes.emplace(amount->name, amount);
        for (const char *channel : {"X", "Y"}) {
          MathNode *subtract = graph->create_node<MathNode>();
          subtract->name = node.name + "." + channel;
          subtract->set_math_type(NODE_MATH_SUBTRACT);
          if (scalar_amount) {
            if (const auto value = node.inputs.find("amount"); value != node.inputs.end())
              subtract->set_value1(value->second);
          }
          else if (const auto value = node.vector2_inputs.find("amount");
                   value != node.vector2_inputs.end())
          {
            subtract->set_value1(channel[0] == 'X' ? value->second.x : value->second.y);
          }
          if (const auto value = node.vector2_inputs.find("in");
              value != node.vector2_inputs.end())
          {
            subtract->set_value2(channel[0] == 'X' ? value->second.x : value->second.y);
          }
          lowered_nodes.emplace(subtract->name, subtract);
        }
        lowered = combine;
      }
      else if (bool scalar_amount; vector3_invert_type(node.nodedef, &scalar_amount)) {
        SeparateXYZNode *input = graph->create_node<SeparateXYZNode>();
        input->name = node.name + ".in.separate";
        SeparateXYZNode *amount = scalar_amount ? nullptr : graph->create_node<SeparateXYZNode>();
        if (amount)
          amount->name = node.name + ".amount.separate";
        CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
        lowered_nodes.emplace(input->name, input);
        if (amount)
          lowered_nodes.emplace(amount->name, amount);
        for (const char *channel : {"X", "Y", "Z"}) {
          MathNode *subtract = graph->create_node<MathNode>();
          subtract->name = node.name + "." + channel;
          subtract->set_math_type(NODE_MATH_SUBTRACT);
          if (scalar_amount) {
            if (const auto value = node.inputs.find("amount"); value != node.inputs.end())
              subtract->set_value1(value->second);
          }
          else if (const auto value = node.vector3_inputs.find("amount");
                   value != node.vector3_inputs.end())
          {
            subtract->set_value1(channel[0] == 'X' ? value->second.x :
                                 channel[0] == 'Y' ? value->second.y :
                                                     value->second.z);
          }
          if (const auto value = node.vector3_inputs.find("in");
              value != node.vector3_inputs.end())
          {
            subtract->set_value2(channel[0] == 'X' ? value->second.x :
                                 channel[0] == 'Y' ? value->second.y :
                                                     value->second.z);
          }
          lowered_nodes.emplace(subtract->name, subtract);
        }
        lowered = combine;
      }
      else if (NodeMathType math_type; vector2_domain_math_type(node.nodedef, &math_type)) {
        SeparateXYZNode *separate = graph->create_node<SeparateXYZNode>();
        separate->name = node.name + ".separate";
        CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
        combine->set_z(0.0f);
        lowered_nodes.emplace(separate->name, separate);
        for (const char *channel : {"X", "Y"}) {
          MathNode *math = graph->create_node<MathNode>();
          math->name = node.name + "." + channel;
          math->set_math_type(math_type);
          if (node.nodedef == "ND_ln_vector2")
            math->set_value2(M_E);
          if (const auto input = node.vector2_inputs.find("in");
              input != node.vector2_inputs.end())
          {
            math->set_value1(channel[0] == 'X' ? input->second.x : input->second.y);
          }
          lowered_nodes.emplace(math->name, math);
        }
        lowered = combine;
      }
      else if (NodeMathType math_type; vector3_domain_math_type(node.nodedef, &math_type)) {
        SeparateXYZNode *separate = graph->create_node<SeparateXYZNode>();
        separate->name = node.name + ".separate";
        CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
        lowered_nodes.emplace(separate->name, separate);
        for (const char *channel : {"X", "Y", "Z"}) {
          MathNode *math = graph->create_node<MathNode>();
          math->name = node.name + "." + channel;
          math->set_math_type(math_type);
          if (node.nodedef == "ND_ln_vector3")
            math->set_value2(M_E);
          if (const auto input = node.vector3_inputs.find("in");
              input != node.vector3_inputs.end())
          {
            const float3 value = input->second;
            math->set_value1(channel[0] == 'X' ? value.x : channel[0] == 'Y' ? value.y : value.z);
          }
          lowered_nodes.emplace(math->name, math);
        }
        lowered = combine;
      }
      else if (NodeMathType math_type; vector2_atan2_type(node.nodedef, &math_type)) {
        SeparateXYZNode *separate_y = graph->create_node<SeparateXYZNode>();
        separate_y->name = node.name + ".iny.separate";
        SeparateXYZNode *separate_x = graph->create_node<SeparateXYZNode>();
        separate_x->name = node.name + ".inx.separate";
        CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
        combine->set_z(0.0f);
        lowered_nodes.emplace(separate_y->name, separate_y);
        lowered_nodes.emplace(separate_x->name, separate_x);
        for (const char *channel : {"X", "Y"}) {
          MathNode *math = graph->create_node<MathNode>();
          math->name = node.name + "." + channel;
          math->set_math_type(math_type);
          if (const auto iny = node.vector2_inputs.find("iny"); iny != node.vector2_inputs.end()) {
            math->set_value1(channel[0] == 'X' ? iny->second.x : iny->second.y);
          }
          if (const auto inx = node.vector2_inputs.find("inx"); inx != node.vector2_inputs.end()) {
            math->set_value2(channel[0] == 'X' ? inx->second.x : inx->second.y);
          }
          lowered_nodes.emplace(math->name, math);
        }
        lowered = combine;
      }
      else if (NodeMathType math_type; vector3_atan2_type(node.nodedef, &math_type)) {
        SeparateXYZNode *separate_y = graph->create_node<SeparateXYZNode>();
        separate_y->name = node.name + ".iny.separate";
        SeparateXYZNode *separate_x = graph->create_node<SeparateXYZNode>();
        separate_x->name = node.name + ".inx.separate";
        CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
        lowered_nodes.emplace(separate_y->name, separate_y);
        lowered_nodes.emplace(separate_x->name, separate_x);
        for (const char *channel : {"X", "Y", "Z"}) {
          MathNode *math = graph->create_node<MathNode>();
          math->name = node.name + "." + channel;
          math->set_math_type(math_type);
          if (const auto iny = node.vector3_inputs.find("iny"); iny != node.vector3_inputs.end()) {
            const float3 value = iny->second;
            math->set_value1(channel[0] == 'X' ? value.x : channel[0] == 'Y' ? value.y : value.z);
          }
          if (const auto inx = node.vector3_inputs.find("inx"); inx != node.vector3_inputs.end()) {
            const float3 value = inx->second;
            math->set_value2(channel[0] == 'X' ? value.x : channel[0] == 'Y' ? value.y : value.z);
          }
          lowered_nodes.emplace(math->name, math);
        }
        lowered = combine;
      }
      else {
        NodeVectorMathType vector_type;
        if (vector_math_type(node.nodedef, &vector_type)) {
          VectorMathNode *math = graph->create_node<VectorMathNode>();
          math->set_math_type(vector_type);
          if (const auto input = node.vector3_inputs.find(
                  vector_math_is_unary(node.nodedef) ? "in" : "in1");
              input != node.vector3_inputs.end())
          {
            math->set_vector1(input->second);
          }
          if (const auto input = node.vector3_inputs.find("in2");
              input != node.vector3_inputs.end())
          {
            math->set_vector2(input->second);
          }
          if (const auto input = node.inputs.find("in2"); input != node.inputs.end()) {
            if (vector_math_uses_scalar_broadcast_second(node.nodedef)) {
              math->set_vector2(make_float3(input->second, input->second, input->second));
            }
            else {
              math->set_scale(input->second);
            }
          }
          if (node.nodedef == "ND_refract_vector3") {
            if (const auto scale = node.inputs.find("scale"); scale != node.inputs.end()) {
              math->set_scale(scale->second);
            }
          }
          if (vector_math_uses_scalar_broadcast_second(node.nodedef) &&
              node.links.find("in2") != node.links.end())
          {
            CombineXYZNode *broadcast = graph->create_node<CombineXYZNode>();
            broadcast->name = node.name + ".broadcast";
            lowered_nodes.emplace(broadcast->name, broadcast);
          }
          lowered = math;
        }
        else if (vector2_math_type(node.nodedef, &vector_type)) {
          VectorMathNode *math = graph->create_node<VectorMathNode>();
          math->set_math_type(vector_type);
          const char *first_name = vector2_math_is_unary(node.nodedef) ? "in" : "in1";
          if (node.nodedef == "ND_normalize_vector2") {
            /* Pre-scale by max(|x|, |y|) (floored at FLT_MIN) so x*x + y*y in the
             * Cycles normalize cannot overflow to inf or flush to zero. Zero input
             * stays zero and finite nonzero directions are unchanged. */
            SeparateXYZNode *source = graph->create_node<SeparateXYZNode>();
            source->name = node.name + ".normalize.source";
            if (const auto input = node.vector2_inputs.find("in");
                input != node.vector2_inputs.end())
            {
              source->set_vector(make_float3(input->second.x, input->second.y, 0.0f));
            }
            auto make_math = [&](const string &suffix, NodeMathType type) {
              MathNode *item = graph->create_node<MathNode>();
              item->name = node.name + ".normalize." + suffix;
              item->set_math_type(type);
              lowered_nodes.emplace(item->name, item);
              return item;
            };
            MathNode *abs_x = make_math("abs_x", NODE_MATH_ABSOLUTE);
            MathNode *abs_y = make_math("abs_y", NODE_MATH_ABSOLUTE);
            MathNode *maximum = make_math("maximum", NODE_MATH_MAXIMUM);
            MathNode *normal_floor = make_math("normal_floor", NODE_MATH_MAXIMUM);
            normal_floor->set_value2(1.17549435e-38f);
            MathNode *divide_x = make_math("divide_x", NODE_MATH_DIVIDE);
            MathNode *divide_y = make_math("divide_y", NODE_MATH_DIVIDE);
            CombineXYZNode *scaled = graph->create_node<CombineXYZNode>();
            scaled->name = node.name + ".normalize.scaled";
            scaled->set_z(0.0f);
            lowered_nodes.emplace(source->name, source);
            lowered_nodes.emplace(scaled->name, scaled);
            graph->connect(source->output("X"), abs_x->input("Value1"));
            graph->connect(source->output("Y"), abs_y->input("Value1"));
            graph->connect(abs_x->output("Value"), maximum->input("Value1"));
            graph->connect(abs_y->output("Value"), maximum->input("Value2"));
            graph->connect(maximum->output("Value"), normal_floor->input("Value1"));
            graph->connect(source->output("X"), divide_x->input("Value1"));
            graph->connect(source->output("Y"), divide_y->input("Value1"));
            graph->connect(normal_floor->output("Value"), divide_x->input("Value2"));
            graph->connect(normal_floor->output("Value"), divide_y->input("Value2"));
            graph->connect(divide_x->output("Value"), scaled->input("X"));
            graph->connect(divide_y->output("Value"), scaled->input("Y"));
            graph->connect(scaled->output("Vector"), math->input("Vector1"));
          }
          else if (const auto input = node.vector2_inputs.find(first_name);
                   input != node.vector2_inputs.end())
          {
            math->set_vector1(make_float3(input->second.x, input->second.y, 0.0f));
          }
          if (const auto input = node.vector2_inputs.find("in2");
              input != node.vector2_inputs.end())
          {
            math->set_vector2(make_float3(input->second.x, input->second.y, 0.0f));
          }
          if (const auto input = node.inputs.find("in2"); input != node.inputs.end()) {
            if (vector2_math_uses_scalar_broadcast_second(node.nodedef)) {
              math->set_vector2(make_float3(input->second, input->second, 0.0f));
            }
            else {
              math->set_scale(input->second);
            }
          }
          if (vector2_math_uses_scalar_broadcast_second(node.nodedef) &&
              node.links.find("in2") != node.links.end())
          {
            CombineXYZNode *broadcast = graph->create_node<CombineXYZNode>();
            broadcast->name = node.name + ".broadcast";
            broadcast->set_z(0.0f);
            lowered_nodes.emplace(broadcast->name, broadcast);
          }
          if (vector2_math_returns_float(node.nodedef)) {
            lowered = math;
          }
          else {
            math->name = node.name;
            SeparateXYZNode *separate = graph->create_node<SeparateXYZNode>();
            separate->name = node.name + ".vector2.separate";
            CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
            combine->name = node.name + ".vector2";
            combine->set_z(0.0f);
            lowered_nodes.emplace(node.name + ".vector2.math", math);
            lowered_nodes.emplace(separate->name, separate);
            lowered = combine;
            preserve_lowered_name = true;
          }
        }
        else if (node.nodedef == standard_surface_id) {
          PrincipledBsdfNode *principled = graph->create_node<PrincipledBsdfNode>();
          /* Standard Surface keeps diffuse/metal base separate from dielectric specular and SSS.
           */
          principled->set_use_independent_subsurface_color(true);
          principled->set_subsurface_color(one_float3());
          /* MaterialX Standard Surface's specular_roughness default differs from Principled. */
          principled->set_roughness(0.2f);
          principled->set_subsurface_scale(1.0f);
          principled->set_subsurface_radius(one_float3());
          principled->set_thin_film_ior(1.5f);
          if (const auto input = node.color3_inputs.find("base_color");
              input != node.color3_inputs.end())
          {
            principled->set_base_color(input->second);
          }
          if (const auto input = node.inputs.find("base"); input != node.inputs.end()) {
            principled->set_base_weight(input->second);
          }
          if (const auto input = node.inputs.find("metalness"); input != node.inputs.end()) {
            principled->set_metallic(input->second);
          }
          if (const auto input = node.inputs.find("diffuse_roughness"); input != node.inputs.end())
          {
            /* Documented APPROXIMATION:
             * Standard Surface's diffuse lobe is the UNcompensated oren_nayar_diffuse_bsdf
             * (libraries/bxdf/standard_surface.mtlx, energy_compensation false), while
             * Principled Diffuse Roughness > 0 uses Cycles' compensated Oren-Nayar
             * closure. Same gap and same measured energy envelope as
             * ND_oren_nayar_diffuse_bsdf with energy_compensation=false (see the
             * validate() comment there): directional albedo ratio [0.981, 1.595] for
             * roughness 0-1, below 2 beyond. Identical (Lambert) at 0. */
            principled->set_diffuse_roughness(input->second);
          }
          if (const auto input = node.inputs.find("specular"); input != node.inputs.end()) {
            /* Standard Surface weight 1 preserves dielectric F0 at Principled level 0.5.
             * This is a normal-incidence mapping, not exact full-lobe weight equivalence. */
            principled->set_specular_ior_level(input->second * 0.5f);
          }
          if (const auto input = node.color3_inputs.find("specular_color");
              input != node.color3_inputs.end())
          {
            principled->set_specular_tint(input->second);
          }
          if (const auto input = node.inputs.find("specular_roughness");
              input != node.inputs.end())
          {
            principled->set_roughness(input->second);
          }
          if (const auto input = node.inputs.find("specular_IOR"); input != node.inputs.end()) {
            principled->set_ior(input->second);
          }
          if (const auto input = node.inputs.find("specular_anisotropy");
              input != node.inputs.end())
          {
            principled->set_anisotropic(input->second);
          }
          if (const auto input = node.inputs.find("specular_rotation"); input != node.inputs.end())
          {
            principled->set_anisotropic_rotation(input->second);
          }
          if (const auto input = node.inputs.find("subsurface"); input != node.inputs.end()) {
            principled->set_subsurface_weight(input->second);
          }
          if (const auto input = node.color3_inputs.find("subsurface_color");
              input != node.color3_inputs.end())
          {
            principled->set_subsurface_color(input->second);
          }
          if (const auto input = node.color3_inputs.find("subsurface_radius");
              input != node.color3_inputs.end())
          {
            principled->set_subsurface_radius(input->second);
          }
          if (const auto input = node.inputs.find("subsurface_scale"); input != node.inputs.end())
          {
            principled->set_subsurface_scale(input->second);
          }
          if (const auto input = node.inputs.find("subsurface_anisotropy");
              input != node.inputs.end())
          {
            principled->set_subsurface_anisotropy(input->second);
          }
          if (const auto input = node.inputs.find("thin_film_thickness");
              input != node.inputs.end())
          {
            principled->set_thin_film_thickness(input->second);
          }
          if (const auto input = node.inputs.find("thin_film_IOR"); input != node.inputs.end()) {
            principled->set_thin_film_ior(input->second);
          }
          if (const auto input = node.inputs.find("emission"); input != node.inputs.end()) {
            principled->set_emission_strength(input->second);
          }
          if (const auto input = node.color3_inputs.find("emission_color");
              input != node.color3_inputs.end())
          {
            principled->set_emission_color(input->second);
          }
          if (const auto input = node.color3_inputs.find("opacity");
              input != node.color3_inputs.end())
          {
            principled->set_alpha(luminance(input->second));
          }
          if (const auto input = node.int_inputs.find("thin_walled");
              input != node.int_inputs.end())
          {
            principled->set_thin_wall(input->second != 0);
          }
          if (const auto input = node.vector3_inputs.find("normal");
              input != node.vector3_inputs.end())
          {
            principled->set_normal(input->second);
          }
          if (const auto input = node.vector3_inputs.find("tangent");
              input != node.vector3_inputs.end())
          {
            principled->set_tangent(input->second);
          }

          ShaderOutput *closure = principled->output("BSDF");
          string base_name = node.name + ".standard_surface_base";
          for (size_t suffix = 1; nodes_by_name.contains(base_name) ||
                                  std::any_of(graph->nodes.begin(),
                                              graph->nodes.end(),
                                              [&](const ShaderNode *existing) {
                                                return existing != principled &&
                                                       existing->name == base_name;
                                              });
               ++suffix)
          {
            base_name = node.name + ".standard_surface_base." + std::to_string(suffix);
          }
          principled->name = base_name;
          standard_surface_bases.emplace(node.name, principled);

          if (has_standard_surface_sheen(node)) {
            SheenBsdfNode *sheen = graph->create_node<SheenBsdfNode>();
            sheen->name = node.name + ".standard_surface_sheen";
            /* standard_surface.mtlx's sheen_bsdf leaf sets no mode, i.e. MaterialX's default
             * "conty_kulla": lower it as ND_sheen_bsdf does, to Cycles microfiber with the
             * energy-matched roughness of sheen_conty_kulla_microfiber_roughness() (linked
             * roughness: connect_sheen_conty_kulla_roughness in the connect phase). Passing
             * sheen_roughness through unchanged reflected far less energy than the reference
             * (microfiber at r = 0.3 vs Conty-Kulla at r = 0.3). Same APPROXIMATION as
             * ND_sheen_bsdf: energy, not lobe shape. */
            sheen->set_distribution(CLOSURE_BSDF_SHEEN_ID);
            sheen->set_color(one_float3());
            sheen->set_roughness(sheen_conty_kulla_microfiber_roughness(0.3f));
            if (const auto input = node.color3_inputs.find("sheen_color");
                input != node.color3_inputs.end())
            {
              sheen->set_color(input->second);
            }
            if (const auto input = node.inputs.find("sheen_roughness"); input != node.inputs.end())
            {
              sheen->set_roughness(sheen_conty_kulla_microfiber_roughness(input->second));
            }
            if (const auto input = node.vector3_inputs.find("normal");
                input != node.vector3_inputs.end())
            {
              sheen->set_normal(input->second);
            }
            AddClosureNode *sum = graph->create_node<AddClosureNode>();
            sum->name = node.name + ".standard_surface_sheen_sum";
            lowered_nodes.emplace(sheen->name, sheen);
            lowered_nodes.emplace(sum->name, sum);
            closure = sum->output("Closure");
          }

          if (has_standard_surface_transmission(node)) {
            MaterialXGlassBsdfNode *transmission = graph->create_node<MaterialXGlassBsdfNode>();
            transmission->name = node.name + ".standard_surface_transmission";
            transmission->set_color(one_float3());
            transmission->set_roughness(0.2f);
            transmission->set_thin_film_ior(1.5f);
            if (const auto input = node.color3_inputs.find("transmission_color");
                input != node.color3_inputs.end() &&
                !(node.inputs.contains("transmission_depth") &&
                  node.inputs.at("transmission_depth") > 0.0f))
            {
              transmission->set_color(input->second);
            }
            if (const auto input = node.inputs.find("specular_roughness");
                input != node.inputs.end())
            {
              transmission->set_roughness(input->second);
            }
            if (const auto input = node.inputs.find("specular_IOR"); input != node.inputs.end()) {
              transmission->set_IOR(input->second);
            }
            if (const auto input = node.inputs.find("thin_film_thickness");
                input != node.inputs.end())
            {
              transmission->set_thin_film_thickness(input->second);
            }
            if (const auto input = node.inputs.find("thin_film_IOR"); input != node.inputs.end()) {
              transmission->set_thin_film_ior(input->second);
            }
            if (const auto input = node.vector3_inputs.find("normal");
                input != node.vector3_inputs.end())
            {
              transmission->set_normal(input->second);
            }
            MixClosureNode *mix = graph->create_node<MixClosureNode>();
            mix->name = node.name + ".standard_surface_transmission_mix";
            mix->set_fac(0.0f);
            if (const auto input = node.inputs.find("transmission"); input != node.inputs.end()) {
              mix->set_fac(input->second);
            }
            lowered_nodes.emplace(transmission->name, transmission);
            lowered_nodes.emplace(mix->name, mix);
            closure = mix->output("Closure");
          }

          if (has_standard_surface_coat(node)) {
            /* Reference (libraries/bxdf/standard_surface.mtlx): coat_layer =
             * layer(top = dielectric_bsdf(weight = coat, tint = 1, ior = coat_IOR,
             * roughness = coat_roughness, normal = coat_normal, scatter_mode R),
             * base = everything below * mix(1, coat_color, coat)). The coat is an
             * untinted, Fresnel-weighted dielectric that attenuates the layers under it.
             *
             * Principled's native coat is that same structure (kernel/svm/closure.h:
             * GGX dielectric coat with Coat IOR Fresnel; lower layers attenuated by
             * the coat albedo via closure_layering_weight(); Coat Tint absorbs the
             * lower layers and the emission). The previous lowering added a
             * Fresnel-free GlossyBsdf (albedo ~1, wrongly tinted by coat_color) on
             * top of the unattenuated base with an AddClosure and ignored coat_IOR,
             * which created energy (white-furnace violation, vlm-review-20261124).
             *
             * Documented APPROXIMATIONS:
             * - Coat Tint is Beer-Lambert normalized to normal incidence
             *   (tint^(1/cos_t), mixed by Coat Weight) rather than the reference's
             *   view-independent mix(1, coat_color, coat); equal at normal incidence.
             * - The separate sheen lobe (AddClosure) and transmission lobe
             *   (MixClosure) below are composed outside Principled, so they are not
             *   under the coat layer: the coat covers the Principled base only. The
             *   sheen lobe also still adds to an unattenuated base (separate issue).
             * - Emission is attenuated by the coat albedo and Coat Tint, not by the
             *   reference's coat_color * (1 - F0) generalized-Schlick EDF blend.
             * - The kernel clamps Coat IOR to >= 1. */
            principled->set_coat_roughness(0.1f);
            if (const auto input = node.inputs.find("coat"); input != node.inputs.end()) {
              principled->set_coat_weight(input->second);
            }
            if (const auto input = node.color3_inputs.find("coat_color");
                input != node.color3_inputs.end())
            {
              principled->set_coat_tint(input->second);
            }
            if (const auto input = node.inputs.find("coat_roughness"); input != node.inputs.end())
            {
              principled->set_coat_roughness(input->second);
            }
            if (const auto input = node.inputs.find("coat_IOR"); input != node.inputs.end()) {
              principled->set_coat_ior(input->second);
            }
            /* coat_normal: an unauthored or unlinked Coat Normal is the shading
             * normal (ShaderGraph::default_inputs), matching the reference default
             * (Nworld) -- the coat no longer follows a linked base `normal`. A literal
             * is seeded through a constant node in the connect phase. */
          }

          if (closure == principled->output("BSDF")) {
            lowered = principled;
          }
          else {
            lowered = static_cast<ShaderNode *>(closure->parent);
          }
        }
        /* oren_nayar_diffuse_bsdf_id and direct LAMA leaf BSDFs are dual-purpose
         * -- see validate()'s matching comment. SurfaceShader-typed LAMA leaves
         * are native closures fed into ND_surface; plain Type::BSDF leaves still
         * fall through to the generic is_bsdf_producer dispatch below. */
        else if (node.nodedef == generalized_schlick_bsdf_id) {
          /* Exact F82-tint conductor subset -- see validate(). */
          MaterialXMetallicBsdfNode *metallic = graph->create_node<MaterialXMetallicBsdfNode>();
          metallic->set_fresnel_type(CLOSURE_BSDF_F82_CONDUCTOR);
          metallic->set_distribution(CLOSURE_BSDF_MICROFACET_MULTI_GGX_ID);
          metallic->set_color(node.color3_inputs.contains("color0") ?
                                  node.color3_inputs.at("color0") :
                                  one_float3());
          metallic->set_edge_tint(node.color3_inputs.contains("color82") ?
                                      node.color3_inputs.at("color82") :
                                      one_float3());
          ConductorAlphaControls alpha_controls;
          const float2 alpha = node.vector2_inputs.contains("roughness") ?
                                   node.vector2_inputs.at("roughness") :
                                   make_float2(0.05f, 0.05f);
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
          const float weight_value = node.inputs.contains("weight") ? node.inputs.at("weight") :
                                                                      1.0f;
          if (weight_value != 1.0f) {
            metallic->name = node.name + ".weighted_metallic";
            lowered_nodes.emplace(metallic->name, metallic);
            TransparentBsdfNode *zero = graph->create_node<TransparentBsdfNode>();
            zero->name = node.name + ".weight_null";
            zero->set_color(zero_float3());
            lowered_nodes.emplace(zero->name, zero);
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
        else if ((is_bsdf_producer(node.nodedef) ||
                  is_lama_microfacet_surface_bsdf(node.nodedef)) &&
                 node.outputs.count("out") && node.outputs.at("out") == Type::SurfaceShader)
        {
          if (node.nodedef == chiang_hair_bsdf_id) {
            PrincipledHairBsdfNode *hair = graph->create_node<PrincipledHairBsdfNode>();
            hair->set_model(NODE_PRINCIPLED_HAIR_CHIANG);
            hair->set_parametrization(NODE_PRINCIPLED_HAIR_DIRECT_ABSORPTION);
            const float2 roughness_r = node.vector2_inputs.contains("roughness_R") ?
                                           node.vector2_inputs.at("roughness_R") :
                                           make_float2(0.1f, 0.1f);
            const float longitudinal = invert_monotonic_roughness(
                roughness_r.x, chiang_longitudinal_variance_from_roughness);
            const float radial = invert_monotonic_roughness(roughness_r.y,
                                                            chiang_azimuthal_scale_from_roughness);
            hair->set_roughness(longitudinal);
            hair->set_radial_roughness(radial);
            hair->set_coat(0.0f);
            hair->set_tint(make_float3(1.0f, 1.0f, 1.0f));
            hair->set_absorption_coefficient(
                node.vector3_inputs.contains("absorption_coefficient") ?
                    node.vector3_inputs.at("absorption_coefficient") :
                    make_float3(0.0f, 0.0f, 0.0f));
            hair->set_offset(node.inputs.contains("cuticle_angle") ?
                                 node.inputs.at("cuticle_angle") * M_PI_F - (M_PI_F * 0.5f) :
                                 0.0f);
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
            const float2 alpha = node.vector2_inputs.contains("roughness") ?
                                     node.vector2_inputs.at("roughness") :
                                     make_float2(0.05f, 0.05f);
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
            const float weight_value = node.inputs.contains("weight") ? node.inputs.at("weight") :
                                                                        1.0f;
            if (weight_value != 1.0f) {
              metallic->name = node.name + ".weighted_metallic";
              lowered_nodes.emplace(metallic->name, metallic);
              TransparentBsdfNode *zero = graph->create_node<TransparentBsdfNode>();
              zero->name = node.name + ".weight_null";
              zero->set_color(zero_float3());
              lowered_nodes.emplace(zero->name, zero);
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
             * other links below; see sheen_microfiber_literal_roughness(). */
            if (!node.links.contains("roughness")) {
              sheen->set_roughness(sheen_microfiber_literal_roughness(node));
            }
            lowered = sheen;
          }
          else if (node.nodedef == lama_conductor_id) {
            MaterialXMetallicBsdfNode *metallic = graph->create_node<MaterialXMetallicBsdfNode>();
            metallic->set_fresnel_type(CLOSURE_BSDF_PHYSICAL_CONDUCTOR);
            metallic->set_distribution(CLOSURE_BSDF_MICROFACET_MULTI_GGX_ID);
            metallic->set_tint(node.color3_inputs.contains("tint") ?
                                   node.color3_inputs.at("tint") :
                                   one_float3());
            metallic->set_ior(node.color3_inputs.contains("ior") ?
                                  node.color3_inputs.at("ior") :
                                  make_float3(0.180000007153f, 0.419999986887f, 1.37000000477f));
            metallic->set_k(node.color3_inputs.contains("extinction") ?
                                node.color3_inputs.at("extinction") :
                                make_float3(3.42000007629f, 2.34999990463f, 1.76999998093f));
            ConductorAlphaControls alpha_controls;
            const float2 alpha = node.vector2_inputs.contains("roughness") ?
                                     node.vector2_inputs.at("roughness") :
                                     make_float2(0.01f, 0.01f);
            if (!conductor_alpha_controls(alpha, &alpha_controls)) {
              return false;
            }
            metallic->set_alpha_x(alpha.x);
            metallic->set_alpha_y(alpha.y);
            metallic->set_roughness(alpha_controls.roughness);
            metallic->set_anisotropy(alpha_controls.anisotropy);
            const float rotation = node.inputs.contains("anisotropyRotation") ?
                                       node.inputs.at("anisotropyRotation") :
                                       0.0f;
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
            const float2 alpha = node.vector2_inputs.contains("roughness") ?
                                     node.vector2_inputs.at("roughness") :
                                     make_float2(0.0001f, 0.0001f);
            const float rotation = node.inputs.contains("anisotropyRotation") ?
                                       node.inputs.at("anisotropyRotation") :
                                       0.0f;
            configure_materialx_glass(graph,
                                      glass,
                                      node,
                                      alpha,
                                      lama_iridescence_alpha_floor,
                                      "anisotropyDirection",
                                      rotation);
            glass->set_thin_film_thickness(node.inputs.contains("thinfilm_thickness") ?
                                               node.inputs.at("thinfilm_thickness") :
                                               600.0f);
            glass->set_thin_film_ior(
                node.inputs.contains("thinfilm_ior") ? node.inputs.at("thinfilm_ior") : 1.3f);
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
        else if (node.nodedef == uniform_edf_id || node.nodedef == lama_emission_id) {
          EmissionNode *emission = graph->create_node<EmissionNode>();
          if (const auto input = node.color3_inputs.find("color");
              input != node.color3_inputs.end())
          {
            emission->set_color(input->second);
          }
          emission->set_strength(1.0f);
          lowered = emission;
        }
        else if (node.nodedef == generic_surface_id) {
          ShaderNode *composed = nullptr;
          if (node.links.find("bsdf") != node.links.end() &&
              node.links.find("edf") != node.links.end())
          {
            AddClosureNode *add = graph->create_node<AddClosureNode>();
            add->name = node.name + ".add";
            lowered_nodes.emplace(add->name, add);
            composed = add;
          }
          if (node.links.find("opacity") != node.links.end() ||
              node.inputs.find("opacity") != node.inputs.end())
          {
            TransparentBsdfNode *transparent = graph->create_node<TransparentBsdfNode>();
            transparent->name = node.name + ".transparent";
            MixClosureNode *mix = graph->create_node<MixClosureNode>();
            mix->name = node.name + ".opacity";
            if (const auto opacity = node.inputs.find("opacity"); opacity != node.inputs.end()) {
              mix->set_fac(opacity->second);
            }
            lowered_nodes.emplace(transparent->name, transparent);
            lowered = mix;
          }
          else if (composed) {
            lowered = composed;
          }
          else {
            lowered = graph->create_node<AddClosureNode>();
          }
          preserve_lowered_name = true;
        }
        else if (node.nodedef == mix_surfaceshader_id) {
          MixClosureNode *mix = graph->create_node<MixClosureNode>();
          mix->name = node.name;
          preserve_lowered_name = true;
          if (const auto input = node.inputs.find("mix"); input != node.inputs.end()) {
            mix->set_fac(input->second);
          }
          lowered = mix;
        }
        else if (node.nodedef == surface_material_id) {
          /* Two-sided surfacematerial: NO Backfacing split; the front surface shades
           * both faces (see the connect-phase comment, user ruling 2026-11-22 Q9).
           * An AddClosure placeholder keeps the node name for any SurfaceShader
           * consumer; the connect phase gives it Closure1 = front. */
          AddClosureNode *placeholder = graph->create_node<AddClosureNode>();
          placeholder->name = node.name;
          lowered = placeholder;
          preserve_lowered_name = true;
        }
        else if (node.nodedef == lama_surface_id) {
          /* No Backfacing split, even for a connected materialBack: see the
           * connect-phase comment for this nodedef (user ruling 2026-11-22 Q8). */
          if (node.links.find("presence") != node.links.end() ||
              node.inputs.find("presence") != node.inputs.end())
          {
            TransparentBsdfNode *transparent = graph->create_node<TransparentBsdfNode>();
            transparent->name = node.name + ".transparent";
            MixClosureNode *presence = graph->create_node<MixClosureNode>();
            presence->name = node.name;
            if (const auto input = node.inputs.find("presence"); input != node.inputs.end()) {
              presence->set_fac(input->second);
            }
            lowered_nodes.emplace(transparent->name, transparent);
            lowered = presence;
          }
          else {
            lowered = graph->create_node<AddClosureNode>();
          }
          preserve_lowered_name = true;
        }
        /* mix_bsdf_id/add_bsdf_id are dual-purpose like oren_nayar_diffuse_bsdf_id
         * above -- when SurfaceShader-typed (generic <surface> closure-graph
         * flavor) they need this dedicated lowering; when BSDF-typed they fall
         * through to the generic is_bsdf_combinator dispatch below unchanged.
         * mix_edf_id/add_edf_id have no other flavor and are always
         * SurfaceShader-typed. */
        else if (((node.nodedef == mix_bsdf_id || node.nodedef == lama_mix_bsdf_id) &&
                  node.outputs.count("out") && node.outputs.at("out") == Type::SurfaceShader) ||
                 node.nodedef == mix_edf_id || node.nodedef == lama_mix_edf_id)
        {
          MixClosureNode *mix = graph->create_node<MixClosureNode>();
          mix->name = node.name;
          preserve_lowered_name = true;
          if (const auto input = node.inputs.find("mix"); input != node.inputs.end()) {
            mix->set_fac(input->second);
          }
          lowered = mix;
        }
        else if (((node.nodedef == add_bsdf_id || node.nodedef == lama_add_bsdf_id) &&
                  node.outputs.count("out") && node.outputs.at("out") == Type::SurfaceShader) ||
                 node.nodedef == add_edf_id || node.nodedef == lama_add_edf_id)
        {
          if (node.nodedef == lama_add_bsdf_id || node.nodedef == lama_add_edf_id) {
            MixClosureNode *mul1 = graph->create_node<MixClosureNode>();
            mul1->name = node.name + ".weight1";
            /* Batch 11: a linked weight is wired in the connect pass. */
            mul1->set_fac(node.inputs.contains("weight1") ? node.inputs.at("weight1") : 0.0f);
            TransparentBsdfNode *null1 = graph->create_node<TransparentBsdfNode>();
            null1->name = node.name + ".weight1_null";
            null1->set_color(make_float3(0.0f, 0.0f, 0.0f));
            MixClosureNode *mul2 = graph->create_node<MixClosureNode>();
            mul2->name = node.name + ".weight2";
            mul2->set_fac(node.inputs.contains("weight2") ? node.inputs.at("weight2") : 0.0f);
            TransparentBsdfNode *null2 = graph->create_node<TransparentBsdfNode>();
            null2->name = node.name + ".weight2_null";
            null2->set_color(make_float3(0.0f, 0.0f, 0.0f));
            lowered_nodes.emplace(mul1->name, mul1);
            lowered_nodes.emplace(null1->name, null1);
            lowered_nodes.emplace(mul2->name, mul2);
            lowered_nodes.emplace(null2->name, null2);
          }
          lowered = graph->create_node<AddClosureNode>();
          lowered->name = node.name;
          preserve_lowered_name = true;
        }
        /* multiply_bsdff_id/multiply_bsdfc_id are dual-purpose like
         * mix_bsdf_id/add_bsdf_id above -- see the matching validate() comment.
         * Same MixClosureNode + zero-contribution TransparentBsdfNode idiom as
         * the BSDF-typed is_bsdf_combinator flavor below (w*bsdf via
         * Closure1*(1-fac) + Closure2*fac with Closure1 a null closure and
         * fac=w). multiply_edff_id/multiply_edfc_id have no other flavor (see
         * their validate() comment) and reuse this exact lowering. */
        else if (((node.nodedef == multiply_bsdff_id || node.nodedef == multiply_bsdfc_id) &&
                  node.outputs.count("out") && node.outputs.at("out") == Type::SurfaceShader) ||
                 node.nodedef == multiply_edff_id || node.nodedef == multiply_edfc_id)
        {
          MixClosureNode *mix = graph->create_node<MixClosureNode>();
          mix->name = node.name;
          preserve_lowered_name = true;
          const bool float_weight = node.nodedef == multiply_bsdff_id ||
                                    node.nodedef == multiply_edff_id;
          /* Per-channel multiply_bsdfC: fac 1 here; the post-pass replaces
           * Closure2 with the channel-decomposed sum. */
          mix->set_fac(float_weight                        ? node.inputs.at("in2") :
                       multiply_bsdfc_is_per_channel(node) ? 1.0f :
                                                             node.color3_inputs.at("in2").x);
          TransparentBsdfNode *null_bsdf = graph->create_node<TransparentBsdfNode>();
          null_bsdf->name = node.name + ".multiply_null";
          null_bsdf->set_color(make_float3(0.0f, 0.0f, 0.0f));
          lowered_nodes.emplace(null_bsdf->name, null_bsdf);
          lowered = mix;
        }
        else if (node.nodedef == generalized_schlick_edf_id &&
                 !generalized_schlick_edf_is_scalar(node))
        {
          /* Batch 11: genglsl mx_generalized_schlick_edf over ND_uniform_edf:
           *   N = forward-facing(N, V); NdotV = clamp(dot(N, V), eps, 1)
           *   f = mix(color0, color90, pow(clamp(1 - NdotV, 0, 1), exponent))
           *   emission = base.color * f
           * V is GeometryNode Incoming (toward the observer); the forward-facing
           * flip makes NdotV = |dot(N, V)|. The base color is wired in the
           * connect pass. */
          const float3 color0 = node.color3_inputs.contains("color0") ?
                                    node.color3_inputs.at("color0") :
                                    make_float3(1.0f, 1.0f, 1.0f);
          const float3 color90 = node.color3_inputs.contains("color90") ?
                                     node.color3_inputs.at("color90") :
                                     make_float3(1.0f, 1.0f, 1.0f);
          const float exponent = node.inputs.contains("exponent") ? node.inputs.at("exponent") :
                                                                    5.0f;
          GeometryNode *geometry = graph->create_node<GeometryNode>();
          geometry->name = node.name + ".schlick_geometry";
          VectorMathNode *dot = graph->create_node<VectorMathNode>();
          dot->name = node.name + ".schlick_dot";
          dot->set_math_type(NODE_VECTOR_MATH_DOT_PRODUCT);
          graph->connect(geometry->output("Normal"), dot->input("Vector1"));
          graph->connect(geometry->output("Incoming"), dot->input("Vector2"));
          MathNode *facing = graph->create_node<MathNode>();
          facing->name = node.name + ".schlick_facing";
          facing->set_math_type(NODE_MATH_ABSOLUTE);
          graph->connect(dot->output("Value"), facing->input("Value1"));
          MathNode *low = graph->create_node<MathNode>();
          low->name = node.name + ".schlick_low";
          low->set_math_type(NODE_MATH_MAXIMUM);
          low->set_value2(1e-8f);
          graph->connect(facing->output("Value"), low->input("Value1"));
          MathNode *high = graph->create_node<MathNode>();
          high->name = node.name + ".schlick_high";
          high->set_math_type(NODE_MATH_MINIMUM);
          high->set_value2(1.0f);
          graph->connect(low->output("Value"), high->input("Value1"));
          MathNode *x = graph->create_node<MathNode>();
          x->name = node.name + ".schlick_x";
          x->set_math_type(NODE_MATH_SUBTRACT);
          x->set_use_clamp(true);
          x->set_value1(1.0f);
          graph->connect(high->output("Value"), x->input("Value2"));
          MathNode *power = graph->create_node<MathNode>();
          power->name = node.name + ".schlick_power";
          power->set_math_type(NODE_MATH_POWER);
          power->set_value2(exponent);
          graph->connect(x->output("Value"), power->input("Value1"));
          MixNode *factor = graph->create_node<MixNode>();
          factor->name = node.name + ".schlick_factor";
          factor->set_mix_type(NODE_MIX_BLEND);
          factor->set_use_clamp(false);
          factor->set_color1(color0);
          factor->set_color2(color90);
          graph->connect(power->output("Value"), factor->input("Fac"));
          VectorMathNode *tinted = graph->create_node<VectorMathNode>();
          tinted->name = node.name + ".schlick_tinted";
          tinted->set_math_type(NODE_VECTOR_MATH_MULTIPLY);
          const Node &base = *nodes_by_name.at(node.links.at("base").source_node);
          tinted->set_vector1(base.color3_inputs.contains("color") ?
                                  base.color3_inputs.at("color") :
                                  make_float3(1.0f, 1.0f, 1.0f));
          graph->connect(factor->output("Color"), tinted->input("Vector2"));
          EmissionNode *emission = graph->create_node<EmissionNode>();
          emission->name = node.name;
          preserve_lowered_name = true;
          emission->set_strength(1.0f);
          graph->connect(tinted->output("Vector"), emission->input("Color"));
          for (ShaderNode *created : {static_cast<ShaderNode *>(geometry),
                                      static_cast<ShaderNode *>(dot),
                                      static_cast<ShaderNode *>(facing),
                                      static_cast<ShaderNode *>(low),
                                      static_cast<ShaderNode *>(high),
                                      static_cast<ShaderNode *>(x),
                                      static_cast<ShaderNode *>(power),
                                      static_cast<ShaderNode *>(factor),
                                      static_cast<ShaderNode *>(tinted)})
          {
            lowered_nodes.emplace(created->name, created);
          }
          lowered = emission;
        }
        else if (node.nodedef == generalized_schlick_edf_id) {
          MixClosureNode *mix = graph->create_node<MixClosureNode>();
          mix->name = node.name;
          preserve_lowered_name = true;
          mix->set_fac(node.color3_inputs.contains("color0") ? node.color3_inputs.at("color0").x :
                                                               1.0f);
          TransparentBsdfNode *null_bsdf = graph->create_node<TransparentBsdfNode>();
          null_bsdf->name = node.name + ".directional_null";
          null_bsdf->set_color(make_float3(0.0f, 0.0f, 0.0f));
          lowered_nodes.emplace(null_bsdf->name, null_bsdf);
          lowered = mix;
        }
        else if (node.nodedef == surface_unlit_id) {
          /* Real ND_surface_unlit lowering, mirroring the reference
           * implementation in libraries/stdlib/genosl/mx_surface_unlit.osl:
           *   trans = clamp(transmission, 0, 1)
           *   bsdf = trans * transmission_color * transparent()
           *   edf  = (1 - trans) * emission * emission_color * emission()
           *   opacity = clamp(opacity, 0, 1)
           * composed as add(bsdf, edf), then mixed with a fully-weighted
           * transparent BSDF using MixClosureNode.Fac = opacity -- Cycles'
           * standard closure-tree idiom for cutout alpha (Fac=1 keeps the
           * composed closure fully; Fac=0 yields full transparency).
           * `transmission`/`opacity` are literal-only in this delivery
           * phase: a connected source for either is rejected at admission
           * (usdshade_reader.cpp's surface_unlit branch), not silently
           * mishandled here. */
          const float trans = std::min(
              1.0f,
              std::max(0.0f,
                       node.inputs.count("transmission") ? node.inputs.at("transmission") : 0.0f));
          const float opacity_value = std::min(
              1.0f,
              std::max(0.0f, node.inputs.count("opacity") ? node.inputs.at("opacity") : 1.0f));

          TransparentBsdfNode *transmission_bsdf = graph->create_node<TransparentBsdfNode>();
          transmission_bsdf->name = node.name + ".unlit_transmission";
          if (!node.links.count("transmission_color")) {
            const float3 transmission_color = node.color3_inputs.count("transmission_color") ?
                                                  node.color3_inputs.at("transmission_color") :
                                                  make_float3(1.0f, 1.0f, 1.0f);
            transmission_bsdf->set_color(transmission_color * trans);
          }
          lowered_nodes.emplace(transmission_bsdf->name, transmission_bsdf);

          EmissionNode *emission_node = graph->create_node<EmissionNode>();
          emission_node->name = node.name + ".unlit_emission";
          if (!node.links.count("emission")) {
            const float emission_weight = node.inputs.count("emission") ?
                                              node.inputs.at("emission") :
                                              1.0f;
            emission_node->set_strength(emission_weight * (1.0f - trans));
          }
          if (!node.links.count("emission_color")) {
            emission_node->set_color(node.color3_inputs.count("emission_color") ?
                                         node.color3_inputs.at("emission_color") :
                                         make_float3(1.0f, 1.0f, 1.0f));
          }
          lowered_nodes.emplace(emission_node->name, emission_node);

          AddClosureNode *sum = graph->create_node<AddClosureNode>();
          sum->name = node.name + ".unlit_sum";
          lowered_nodes.emplace(sum->name, sum);

          TransparentBsdfNode *cutout = graph->create_node<TransparentBsdfNode>();
          cutout->name = node.name + ".unlit_cutout";
          cutout->set_color(make_float3(1.0f, 1.0f, 1.0f));
          lowered_nodes.emplace(cutout->name, cutout);

          MixClosureNode *mix = graph->create_node<MixClosureNode>();
          mix->set_fac(opacity_value);
          lowered = mix;
        }
        else if (is_bsdf_producer(node.nodedef)) {
          /* `weight` is validated literal-only above and folded directly into
           * the color-role socket as a plain multiply -- only when that socket
           * itself is a literal too (a linked color/tint is wired verbatim in
           * the phase-2 connect pass below; scaling a *linked* color by a
           * literal weight would need a real multiply node, which none of
           * these nodedefs need in practice since `weight` defaults to 1). */
          const float weight = node.inputs.contains("weight") ? node.inputs.at("weight") : 1.0f;
          if (node.nodedef == chiang_hair_bsdf_id) {
            PrincipledHairBsdfNode *hair = graph->create_node<PrincipledHairBsdfNode>();
            hair->set_model(NODE_PRINCIPLED_HAIR_CHIANG);
            hair->set_parametrization(NODE_PRINCIPLED_HAIR_DIRECT_ABSORPTION);
            const float2 roughness_r = node.vector2_inputs.contains("roughness_R") ?
                                           node.vector2_inputs.at("roughness_R") :
                                           make_float2(0.1f, 0.1f);
            const float longitudinal = invert_monotonic_roughness(
                roughness_r.x, chiang_longitudinal_variance_from_roughness);
            const float radial = invert_monotonic_roughness(roughness_r.y,
                                                            chiang_azimuthal_scale_from_roughness);
            hair->set_roughness(longitudinal);
            hair->set_radial_roughness(radial);
            hair->set_coat(0.0f);
            hair->set_tint(make_float3(1.0f, 1.0f, 1.0f));
            hair->set_absorption_coefficient(
                node.vector3_inputs.contains("absorption_coefficient") ?
                    node.vector3_inputs.at("absorption_coefficient") :
                    make_float3(0.0f, 0.0f, 0.0f));
            hair->set_offset(node.inputs.contains("cuticle_angle") ?
                                 node.inputs.at("cuticle_angle") * M_PI_F - (M_PI_F * 0.5f) :
                                 0.0f);
            if (const auto input = node.inputs.find("ior"); input != node.inputs.end()) {
              hair->set_ior(input->second);
            }
            lowered = hair;
          }
          else if (node.nodedef == oren_nayar_diffuse_bsdf_id || node.nodedef == lama_diffuse_id) {
            MaterialXDiffuseBsdfNode *diffuse = graph->create_node<MaterialXDiffuseBsdfNode>();
            if (!node.links.contains("color")) {
              const float3 color = node.color3_inputs.contains("color") ?
                                       node.color3_inputs.at("color") :
                                       make_float3(0.18f, 0.18f, 0.18f);
              diffuse->set_color(color * weight);
            }
            if (!node.links.contains("roughness")) {
              const float roughness = node.inputs.contains("roughness") ?
                                          node.inputs.at("roughness") :
                                          0.0f;
              diffuse->set_roughness(
                  node.nodedef == lama_diffuse_id ? roughness * roughness * 0.5f : roughness);
            }
            lowered = diffuse;
          }
          else if (node.nodedef == translucent_bsdf_id || node.nodedef == lama_translucent_id) {
            TranslucentBsdfNode *translucent = graph->create_node<TranslucentBsdfNode>();
            if (!node.links.contains("color")) {
              const float3 color = node.color3_inputs.contains("color") ?
                                       node.color3_inputs.at("color") :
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
             * sheen_conty_kulla_microfiber_roughness() (approximated). */
            sheen->set_distribution(CLOSURE_BSDF_SHEEN_ID);
            if (!node.links.contains("color")) {
              const float3 color = node.color3_inputs.contains("color") ?
                                       node.color3_inputs.at("color") :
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
              metallic->set_ior(node.color3_inputs.contains("ior") ?
                                    node.color3_inputs.at("ior") :
                                    make_float3(0.183f, 0.421f, 1.373f));
            }
            if (!node.links.contains("extinction")) {
              metallic->set_k(node.color3_inputs.contains("extinction") ?
                                  node.color3_inputs.at("extinction") :
                                  make_float3(3.424f, 2.346f, 1.770f));
            }
            ConductorAlphaControls alpha_controls;
            const float2 alpha = node.vector2_inputs.contains("roughness") ?
                                     node.vector2_inputs.at("roughness") :
                                     make_float2(0.05f, 0.05f);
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
              metallic->set_thin_film_thickness(node.inputs.contains("thinfilm_thickness") ?
                                                    node.inputs.at("thinfilm_thickness") :
                                                    0.0f);
            }
            if (!node.links.contains("thinfilm_ior")) {
              metallic->set_thin_film_ior(
                  node.inputs.contains("thinfilm_ior") ? node.inputs.at("thinfilm_ior") : 1.5f);
            }
            const float weight_value = node.inputs.contains("weight") ? node.inputs.at("weight") :
                                                                        1.0f;
            if (weight_value != 1.0f) {
              metallic->name = node.name + ".weighted_metallic";
              lowered_nodes.emplace(metallic->name, metallic);
              TransparentBsdfNode *zero = graph->create_node<TransparentBsdfNode>();
              zero->name = node.name + ".weight_null";
              zero->set_color(zero_float3());
              lowered_nodes.emplace(zero->name, zero);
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
        else if (node.nodedef == usd_preview_surface_id) {
          /* Real ND_UsdPreviewSurface_surfaceshader lowering onto Cycles'
           * PrincipledBsdfNode. Field names are the real
           * ND_UsdPreviewSurface_surfaceshader inputs from the bundled
           * libraries/bxdf/usd_preview_surface.mtlx nodedef -- not reused
           * from open_pbr_surface_id. See usd_preview_surface_id's comment
           * above for which inputs are lowered here versus admitted only at
           * their inert default by usdshade_reader.cpp. */
          PrincipledBsdfNode *principled = graph->create_node<PrincipledBsdfNode>();
          if (const auto input = node.color3_inputs.find("diffuseColor");
              input != node.color3_inputs.end())
          {
            principled->set_base_color(input->second);
          }
          if (const auto input = node.inputs.find("metallic"); input != node.inputs.end()) {
            principled->set_metallic(input->second);
          }
          if (const auto input = node.inputs.find("roughness"); input != node.inputs.end()) {
            principled->set_roughness(input->second);
          }
          if (const auto input = node.inputs.find("clearcoat"); input != node.inputs.end()) {
            principled->set_coat_weight(input->second);
          }
          if (const auto input = node.inputs.find("clearcoatRoughness");
              input != node.inputs.end())
          {
            principled->set_coat_roughness(input->second);
          }
          if (const auto input = node.inputs.find("ior"); input != node.inputs.end()) {
            /* The reference nodegraph derives the clearcoat's own F0 from the
             * same base `ior` (via R = (1-ior)/(1+ior), R_sq) rather than a
             * second, independent coat IOR -- ND_UsdPreviewSurface_surfaceshader
             * has no separate clearcoat-IOR input, so reusing `ior` for
             * Principled's Coat IOR is the real, non-proxy correspondence. */
            principled->set_ior(input->second);
            principled->set_coat_ior(input->second);
          }
          if (const auto input = node.color3_inputs.find("emissiveColor");
              input != node.color3_inputs.end())
          {
            /* ND_UsdPreviewSurface_surfaceshader's emissiveColor is direct
             * radiance (fed straight into a uniform_edf in the reference
             * implementation), unlike Principled's separate
             * color * strength product. Emission Strength = 1 makes
             * Principled's product reduce to exactly that radiance. */
            principled->set_emission_color(input->second);
            principled->set_emission_strength(1.0f);
          }
          if (node.int_inputs.contains("useSpecularWorkflow")) {
            /* useSpecularWorkflow=1. Reference nodegraph
             * (bxdf/usd_preview_surface.mtlx): layer(top =
             * generalized_schlick_bsdf(color0 = specularColor, color90 = 1,
             * alpha = roughness^2), base = weight-1 Lambert diffuseColor);
             * metallic is ignored and ior only feeds clearcoat/transmission.
             *
             * Cycles Principled's dielectric specular layer is the same
             * structure (microfacet over diffuse, base attenuated by the
             * specular albedo) with Fresnel f0 = F0(ior) * specular_tint,
             * f90 = 1 (kernel/svm/closure.h; specular_tint is not clamped on
             * this path). Pinning ior = 1.5 (F0 = 0.04) and specular_tint =
             * specularColor / 0.04 gives exactly F(0) = specularColor and
             * F(90) = 1. APPROXIMATION: the angular falloff in between is
             * Cycles' rescaled eta=1.5 dielectric Fresnel, not Schlick's
             * (1 - cos)^5. The authored ior still drives the clearcoat. */
            principled->set_metallic(0.0f);
            principled->set_ior(1.5f);
            principled->set_specular_ior_level(0.5f);
            principled->set_specular_tint(node.color3_inputs.at("specularColor") / 0.04f);
            if (const auto input = node.inputs.find("ior"); input != node.inputs.end()) {
              principled->set_coat_ior(input->second);
            }
          }
          lowered = principled;
        }
        else if (node.nodedef == gltf_pbr_id) {
          /* Real ND_gltf_pbr_surfaceshader lowering onto Cycles'
           * PrincipledBsdfNode. Field names are the real
           * ND_gltf_pbr_surfaceshader inputs from the bundled
           * libraries/bxdf/gltf_pbr.mtlx nodedef. See gltf_pbr_id's comment
           * above for scope. */
          PrincipledBsdfNode *principled = graph->create_node<PrincipledBsdfNode>();
          /* The reader does not default-fill gltf_pbr, so unauthored inputs
           * take the gltf_pbr nodedef defaults here wherever they differ from
           * Principled's socket defaults: base_color (1,1,1) not 0.8 grey,
           * metallic 1 not 0, roughness 1 not 0.5, clearcoat_roughness 0 not
           * 0.03, emissive (0,0,0) not white. A link overrides the socket. */
          principled->set_base_color(make_float3(1.0f, 1.0f, 1.0f));
          principled->set_metallic(1.0f);
          principled->set_roughness(1.0f);
          principled->set_coat_roughness(0.0f);
          principled->set_emission_color(zero_float3());
          if (const auto input = node.color3_inputs.find("base_color");
              input != node.color3_inputs.end())
          {
            principled->set_base_color(input->second);
          }
          if (const auto input = node.inputs.find("metallic"); input != node.inputs.end()) {
            principled->set_metallic(input->second);
          }
          if (const auto input = node.inputs.find("roughness"); input != node.inputs.end()) {
            principled->set_roughness(input->second);
          }
          if (const auto input = node.inputs.find("clearcoat"); input != node.inputs.end()) {
            principled->set_coat_weight(input->second);
          }
          if (const auto input = node.inputs.find("clearcoat_roughness");
              input != node.inputs.end())
          {
            principled->set_coat_roughness(input->second);
          }
          if (const auto input = node.inputs.find("ior"); input != node.inputs.end()) {
            /* The reference nodegraph's clearcoat_bsdf uses a fixed literal
             * ior=1.5 (not the base `ior` input) for the clearcoat lobe
             * itself, but derives the base dielectric F0 from `ior`. Cycles'
             * Principled has a single shared Coat IOR; reusing the base
             * `ior` here (rather than hardcoding 1.5) keeps the base layer's
             * real IOR faithful and only diverges from the reference for the
             * coat lobe when a document authors a non-default `ior` together
             * with a non-zero `clearcoat` -- documented, not silently forced. */
            principled->set_ior(input->second);
            principled->set_coat_ior(input->second);
          }
          if (const auto input = node.color3_inputs.find("emissive");
              input != node.color3_inputs.end())
          {
            principled->set_emission_color(input->second);
            /* ND_gltf_pbr_surfaceshader's real default for emissive_strength
             * is 1.0 (not Principled's own socket default of 0.0) -- set it
             * explicitly so an authored `emissive` with an unauthored
             * `emissive_strength` still reproduces the real default product,
             * then let an authored value below override it. */
            principled->set_emission_strength(1.0f);
          }
          else if (node.links.contains("emissive")) {
            /* Same real default product for a linked emissive. */
            principled->set_emission_strength(1.0f);
          }
          if (const auto input = node.inputs.find("emissive_strength"); input != node.inputs.end())
          {
            principled->set_emission_strength(input->second);
          }
          if (gltf_pbr_sheen_active(node)) {
            /* Approximate in lobe shape; see gltf_pbr_sheen_active(). A linked
             * sheen_color / sheen_roughness is wired in the connect phase, a
             * linked roughness through the MathNode registered here that
             * squares it before the remap. */
            principled->set_sheen_weight(1.0f);
            if (const auto input = node.color3_inputs.find("sheen_color");
                input != node.color3_inputs.end())
            {
              principled->set_sheen_tint(input->second);
            }
            if (node.links.contains("sheen_roughness")) {
              MathNode *roughness_sq = graph->create_node<MathNode>();
              roughness_sq->name = node.name + ".gltf_sheen_roughness_sq";
              roughness_sq->set_math_type(NODE_MATH_MULTIPLY);
              lowered_nodes.emplace(roughness_sq->name, roughness_sq);
            }
            else {
              const auto input = node.inputs.find("sheen_roughness");
              const float roughness = input != node.inputs.end() ? input->second : 0.0f;
              principled->set_sheen_roughness(
                  sheen_conty_kulla_microfiber_roughness(roughness * roughness));
            }
          }
          lowered = principled;
        }
        else if (node.nodedef == disney_principled_id) {
          /* Real ND_disney_principled lowering onto Cycles' PrincipledBsdfNode.
           * Field names are the real ND_disney_principled inputs from the
           * bundled libraries/bxdf/disney_principled.mtlx nodedef. See
           * disney_principled_id's comment above for the field-by-field
           * correspondence. */
          PrincipledBsdfNode *principled = graph->create_node<PrincipledBsdfNode>();
          if (const auto input = node.color3_inputs.find("baseColor");
              input != node.color3_inputs.end())
          {
            principled->set_base_color(input->second);
          }
          if (const auto input = node.inputs.find("metallic"); input != node.inputs.end()) {
            principled->set_metallic(input->second);
          }
          if (const auto input = node.inputs.find("roughness"); input != node.inputs.end()) {
            principled->set_roughness(input->second);
          }
          if (const auto input = node.inputs.find("anisotropic"); input != node.inputs.end()) {
            principled->set_anisotropic(input->second);
          }
          if (const auto input = node.inputs.find("specular"); input != node.inputs.end()) {
            principled->set_specular_ior_level(input->second);
          }
          if (const auto input = node.inputs.find("ior"); input != node.inputs.end()) {
            principled->set_ior(input->second);
          }
          if (const auto input = node.inputs.find("sheen"); input != node.inputs.end()) {
            principled->set_sheen_weight(input->second);
          }
          if (const auto input = node.inputs.find("clearcoat"); input != node.inputs.end()) {
            principled->set_coat_weight(input->second);
          }
          if (const auto input = node.inputs.find("specTrans"); input != node.inputs.end()) {
            principled->set_transmission_weight(input->second);
          }
          if (const auto input = node.inputs.find("subsurface"); input != node.inputs.end()) {
            principled->set_subsurface_weight(input->second);
          }
          if (const auto input = node.color3_inputs.find("subsurfaceDistance");
              input != node.color3_inputs.end())
          {
            principled->set_subsurface_radius(input->second);
          }

          /* specularTint/sheenTint: NG_disney_principled's dielectric_tint and
           * sheen_color nodes are each a real mix(white, baseColor, tint) --
           * lowered here via a real Cycles MixNode rather than approximated
           * as a 1:1 socket value. Both auxiliary MixNodes are registered in
           * lowered_nodes under their own name so the connect phase below can
           * still wire a connected baseColor/specularTint/sheenTint source
           * into them. */
          MixNode *specular_tint = graph->create_node<MixNode>();
          specular_tint->name = node.name + ".disney_specular_tint";
          specular_tint->set_mix_type(NODE_MIX_BLEND);
          specular_tint->set_color1(make_float3(1.0f, 1.0f, 1.0f));
          if (const auto input = node.color3_inputs.find("baseColor");
              input != node.color3_inputs.end())
          {
            specular_tint->set_color2(input->second);
          }
          if (const auto input = node.inputs.find("specularTint"); input != node.inputs.end()) {
            specular_tint->set_fac(input->second);
          }
          graph->connect(specular_tint->output("Color"), principled->input("Specular Tint"));
          lowered_nodes.emplace(specular_tint->name, specular_tint);

          MixNode *sheen_tint = graph->create_node<MixNode>();
          sheen_tint->name = node.name + ".disney_sheen_tint";
          sheen_tint->set_mix_type(NODE_MIX_BLEND);
          sheen_tint->set_color1(make_float3(1.0f, 1.0f, 1.0f));
          if (const auto input = node.color3_inputs.find("baseColor");
              input != node.color3_inputs.end())
          {
            sheen_tint->set_color2(input->second);
          }
          if (const auto input = node.inputs.find("sheenTint"); input != node.inputs.end()) {
            sheen_tint->set_fac(input->second);
          }
          graph->connect(sheen_tint->output("Color"), principled->input("Sheen Tint"));
          lowered_nodes.emplace(sheen_tint->name, sheen_tint);

          /* clearcoatGloss is disney's inverse-roughness knob (0=rough,
           * 1=glossy; NG_disney_principled's coat_roughness = invert(
           * clearcoatGloss)), with no native Cycles equivalent socket --
           * lowered via a real Cycles MathNode computing 1-clearcoatGloss
           * into Coat Roughness. */
          MathNode *coat_roughness = graph->create_node<MathNode>();
          coat_roughness->name = node.name + ".disney_coat_roughness";
          coat_roughness->set_math_type(NODE_MATH_SUBTRACT);
          coat_roughness->set_value1(1.0f);
          if (const auto input = node.inputs.find("clearcoatGloss"); input != node.inputs.end()) {
            coat_roughness->set_value2(input->second);
          }
          graph->connect(coat_roughness->output("Value"), principled->input("Coat Roughness"));
          lowered_nodes.emplace(coat_roughness->name, coat_roughness);

          lowered = principled;
        }
        else if (is_bsdf_combinator(node.nodedef)) {
          if (node.nodedef == add_bsdf_id || node.nodedef == lama_add_bsdf_id) {
            if (node.nodedef == lama_add_bsdf_id) {
              MixClosureNode *mul1 = graph->create_node<MixClosureNode>();
              mul1->name = node.name + ".weight1";
              mul1->set_fac(node.inputs.contains("weight1") ? node.inputs.at("weight1") : 0.0f);
              TransparentBsdfNode *null1 = graph->create_node<TransparentBsdfNode>();
              null1->name = node.name + ".weight1_null";
              null1->set_color(make_float3(0.0f, 0.0f, 0.0f));
              MixClosureNode *mul2 = graph->create_node<MixClosureNode>();
              mul2->name = node.name + ".weight2";
              mul2->set_fac(node.inputs.contains("weight2") ? node.inputs.at("weight2") : 0.0f);
              TransparentBsdfNode *null2 = graph->create_node<TransparentBsdfNode>();
              null2->name = node.name + ".weight2_null";
              null2->set_color(make_float3(0.0f, 0.0f, 0.0f));
              lowered_nodes.emplace(mul1->name, mul1);
              lowered_nodes.emplace(null1->name, null1);
              lowered_nodes.emplace(mul2->name, mul2);
              lowered_nodes.emplace(null2->name, null2);
            }
            AddClosureNode *add = graph->create_node<AddClosureNode>();
            lowered = add;
          }
          else if (node.nodedef == multiply_bsdff_id || node.nodedef == multiply_bsdfc_id) {
            /* Scale a BSDF by a scalar weight w via
             * MixClosureNode: Closure1*(1-fac) + Closure2*fac. With Closure1
             * a physically-zero closure (a TransparentBsdfNode with color
             * (0,0,0) -- the same "zero-contribution closure" idiom already
             * used for ND_surface_unlit's transmission_bsdf above) and fac=w,
             * this is exactly 0*(1-w) + bsdf*w = w*bsdf. multiply_bsdfC's
             * literal uniform-channel tint is validated equal to a scalar
             * (R==G==B) and used the same way. */
            MixClosureNode *mix = graph->create_node<MixClosureNode>();
            mix->set_fac(node.nodedef == multiply_bsdff_id   ? node.inputs.at("in2") :
                         multiply_bsdfc_is_per_channel(node) ? 1.0f :
                                                               node.color3_inputs.at("in2").x);
            TransparentBsdfNode *null_bsdf = graph->create_node<TransparentBsdfNode>();
            null_bsdf->name = node.name + ".multiply_null";
            null_bsdf->set_color(make_float3(0.0f, 0.0f, 0.0f));
            lowered_nodes.emplace(null_bsdf->name, null_bsdf);
            lowered = mix;
          }
        }
        else {
          PrincipledBsdfNode *principled = graph->create_node<PrincipledBsdfNode>();
          if (const auto input = node.color3_inputs.find("base_color");
              input != node.color3_inputs.end())
          {
            principled->set_base_color(input->second);
          }
          if (const auto input = node.inputs.find("base_weight"); input != node.inputs.end()) {
            principled->set_base_weight(input->second);
          }
          if (const auto input = node.inputs.find("base_diffuse_roughness");
              input != node.inputs.end())
          {
            principled->set_diffuse_roughness(input->second);
          }
          if (const auto input = node.inputs.find("base_metalness"); input != node.inputs.end()) {
            principled->set_metallic(input->second);
          }
          if (const auto input = node.inputs.find("specular_roughness");
              input != node.inputs.end())
          {
            principled->set_roughness(input->second);
          }
          if (const auto input = node.inputs.find("specular_ior"); input != node.inputs.end()) {
            principled->set_ior(input->second);
          }
          if (const auto input = node.inputs.find("geometry_opacity"); input != node.inputs.end())
          {
            principled->set_alpha(input->second);
          }
          if (const auto input = node.color3_inputs.find("emission_color");
              input != node.color3_inputs.end())
          {
            principled->set_emission_color(input->second);
          }
          if (const auto input = node.inputs.find("emission_luminance");
              input != node.inputs.end())
          {
            principled->set_emission_strength(input->second);
          }
          if (const auto input = node.inputs.find("coat_weight"); input != node.inputs.end()) {
            principled->set_coat_weight(input->second);
          }
          if (const auto input = node.color3_inputs.find("coat_color");
              input != node.color3_inputs.end())
          {
            principled->set_coat_tint(input->second);
          }
          if (const auto input = node.inputs.find("coat_roughness"); input != node.inputs.end()) {
            principled->set_coat_roughness(input->second);
          }
          /* OpenPBR's coat_ior default is 1.6, not Principled's 1.5; the coat-on-base terms in
           * the connect phase (lower_open_pbr_coat_base) use the same value. Only set when the
           * coat can be active, so coat-less surfaces lower exactly as before. */
          if (open_pbr_coat_may_be_active(node)) {
            principled->set_coat_ior(open_pbr_default_coat_ior);
          }
          if (const auto input = node.inputs.find("coat_ior"); input != node.inputs.end()) {
            principled->set_coat_ior(input->second);
          }
          if (const auto input = node.inputs.find("fuzz_weight"); input != node.inputs.end()) {
            principled->set_sheen_weight(input->second);
          }
          if (const auto input = node.color3_inputs.find("fuzz_color");
              input != node.color3_inputs.end())
          {
            principled->set_sheen_tint(input->second);
          }
          if (const auto input = node.inputs.find("fuzz_roughness"); input != node.inputs.end()) {
            principled->set_sheen_roughness(input->second);
          }
          lowered = principled;
        }
      }
    }
    if (!preserve_lowered_name) {
      lowered->name = node.name;
    }
    lowered_nodes.emplace(node.name, lowered);
  }

  const auto require_lowered_link_output = [&](const string &consumer_name,
                                               const string &input_name,
                                               const Link &link) {
    const string link_name = consumer_name + "." + input_name + " <- " + link.source_node + "." +
                             link.source_output;
    const auto consumer_node = nodes_by_name.find(consumer_name);
    const bool consumer_only_needs_vector4_w = link.type == Type::Vector4 &&
                                               consumer_node != nodes_by_name.end() &&
                                               consumer_node->second->nodedef ==
                                                   extract_vector4_id &&
                                               consumer_node->second->int_inputs.at("index") == 3;
    try {
      if (!consumer_only_needs_vector4_w &&
          lowered_output(link, nodes_by_name, lowered_nodes) == nullptr)
      {
        rollback();
        return fail("MaterialX link '" + link_name + "' has no lowerable Cycles output socket");
      }
      if (link.type == Type::Color4 &&
          lowered_color4_alpha_output(link, nodes_by_name, lowered_nodes) == nullptr)
      {
        rollback();
        return fail("MaterialX link '" + link_name +
                    "' has no lowerable Cycles alpha output socket");
      }
      if (link.type == Type::Vector4 &&
          lowered_vector4_w_output(link, nodes_by_name, lowered_nodes) == nullptr)
      {
        rollback();
        return fail("MaterialX link '" + link_name + "' has no lowerable Cycles W output socket");
      }
    }
    catch (const std::exception &exception) {
      rollback();
      return fail("MaterialX link '" + link_name +
                  "' failed while resolving its Cycles output socket: " + exception.what());
    }
    return true;
  };
  for (const Node &node : source.nodes) {
    for (const auto &[input_name, link] : node.links) {
      if (!require_lowered_link_output(node.name, input_name, link)) {
        return false;
      }
    }
  }
  if (source.has_displacement) {
    if (source.displacement.is_linked &&
        !require_lowered_link_output("displacement", "height", source.displacement.link))
    {
      return false;
    }
    if (source.displacement_vector3.is_linked &&
        !require_lowered_link_output("displacement", "vector", source.displacement_vector3.link))
    {
      return false;
    }
    if (source.displacement_scale.is_linked &&
        !require_lowered_link_output("displacement", "scale", source.displacement_scale.link))
    {
      return false;
    }
  }
  if (source.has_volume) {
    if (source.volume_absorption.is_linked &&
        !require_lowered_link_output("volume", "absorption", source.volume_absorption.link))
    {
      return false;
    }
    if (source.volume_scattering.is_linked &&
        !require_lowered_link_output("volume", "scattering", source.volume_scattering.link))
    {
      return false;
    }
    if (source.volume_anisotropy.is_linked &&
        !require_lowered_link_output("volume", "anisotropy", source.volume_anisotropy.link))
    {
      return false;
    }
    if (source.volume_emission.is_linked &&
        !require_lowered_link_output("volume", "emission", source.volume_emission.link))
    {
      return false;
    }
  }

  for (const Node &node : source.nodes) {
    /* Registered NodeDefs wire their links through the registry; unregistered
     * ids fall through to the chain below unchanged. */
    if (const NodeDefHandlers *handlers = nodedef_registry().find(node.nodedef);
        handlers && handlers->lower_connect)
    {
      if (!handlers->lower_connect(node, lower_ctx)) {
        return rollback();
      }
      continue;
    }
    if (is_exact_scalar_burn_dodge(node.nodedef)) {
      const bool burn = node.nodedef == burn_float_id;
      const auto fg_link = node.links.find("fg");
      const auto bg_link = node.links.find("bg");
      const auto mix_link = node.links.find("mix");
      ShaderNode *foreground_term = lowered_nodes.at(node.name +
                                                     (burn ? ".foreground_abs" : ".denominator"));
      ShaderNode *denominator_abs = burn ? nullptr :
                                           lowered_nodes.at(node.name + ".denominator_abs");
      ShaderNode *condition = lowered_nodes.at(node.name + ".condition");
      ShaderNode *safe_denominator = lowered_nodes.at(node.name + ".safe_denominator");
      ShaderNode *one_minus_background = burn ? lowered_nodes.at(node.name +
                                                                 ".one_minus_background") :
                                                nullptr;
      ShaderNode *divide = lowered_nodes.at(node.name + ".divide");
      ShaderNode *blend = burn ? lowered_nodes.at(node.name + ".blend") : divide;
      ShaderNode *mix_product = lowered_nodes.at(node.name + ".mix_product");
      ShaderNode *one_minus_mix = lowered_nodes.at(node.name + ".one_minus_mix");
      ShaderNode *background_product = lowered_nodes.at(node.name + ".background_product");
      ShaderNode *sum = lowered_nodes.at(node.name + ".sum");
      ShaderNode *inverse_condition = lowered_nodes.at(node.name + ".inverse_condition");
      ShaderNode *result = lowered_nodes.at(node.name);

      if (burn) {
        if (fg_link != node.links.end()) {
          ShaderOutput *fg = lowered_output(fg_link->second, nodes_by_name, lowered_nodes);
          graph->connect(fg, foreground_term->input("Value1"));
          graph->connect(fg, safe_denominator->input("Value1"));
        }
        if (bg_link != node.links.end()) {
          graph->connect(lowered_output(bg_link->second, nodes_by_name, lowered_nodes),
                         one_minus_background->input("Value2"));
        }
        graph->connect(foreground_term->output("Value"), condition->input("Value1"));
        graph->connect(condition->output("Value"), safe_denominator->input("Value2"));
        graph->connect(safe_denominator->output("Value"), divide->input("Value2"));
        graph->connect(one_minus_background->output("Value"), divide->input("Value1"));
        graph->connect(divide->output("Value"), blend->input("Value2"));
      }
      else {
        if (fg_link != node.links.end()) {
          graph->connect(lowered_output(fg_link->second, nodes_by_name, lowered_nodes),
                         foreground_term->input("Value2"));
        }
        if (bg_link != node.links.end()) {
          graph->connect(lowered_output(bg_link->second, nodes_by_name, lowered_nodes),
                         divide->input("Value1"));
        }
        graph->connect(foreground_term->output("Value"), denominator_abs->input("Value1"));
        graph->connect(denominator_abs->output("Value"), condition->input("Value1"));
        graph->connect(foreground_term->output("Value"), safe_denominator->input("Value1"));
        graph->connect(condition->output("Value"), safe_denominator->input("Value2"));
        graph->connect(safe_denominator->output("Value"), divide->input("Value2"));
      }
      if (bg_link != node.links.end()) {
        graph->connect(lowered_output(bg_link->second, nodes_by_name, lowered_nodes),
                       background_product->input("Value2"));
      }
      if (mix_link != node.links.end()) {
        ShaderOutput *mix = lowered_output(mix_link->second, nodes_by_name, lowered_nodes);
        graph->connect(mix, mix_product->input("Value2"));
        graph->connect(mix, one_minus_mix->input("Value2"));
      }
      graph->connect(blend->output("Value"), mix_product->input("Value1"));
      graph->connect(one_minus_mix->output("Value"), background_product->input("Value1"));
      graph->connect(mix_product->output("Value"), sum->input("Value1"));
      graph->connect(background_product->output("Value"), sum->input("Value2"));
      graph->connect(condition->output("Value"), inverse_condition->input("Value2"));
      graph->connect(sum->output("Value"), result->input("Value1"));
      graph->connect(inverse_condition->output("Value"), result->input("Value2"));
      continue;
    }
    if (is_exact_color_burn_dodge(node.nodedef)) {
      const bool burn = node.nodedef == burn_color3_id || node.nodedef == burn_color4_id;
      const bool color4 = exact_color_burn_dodge_type(node.nodedef) == Type::Color4;
      ShaderNode *foreground = lowered_nodes.at(node.name + ".foreground");
      ShaderNode *background = lowered_nodes.at(node.name + ".background");
      ShaderNode *combine = lowered_nodes.at(node.name);
      const auto fg_link = node.links.find("fg");
      const auto bg_link = node.links.find("bg");
      const auto mix_link = node.links.find("mix");
      if (fg_link != node.links.end()) {
        graph->connect(lowered_output(fg_link->second, nodes_by_name, lowered_nodes),
                       foreground->input("Color"));
      }
      if (bg_link != node.links.end()) {
        graph->connect(lowered_output(bg_link->second, nodes_by_name, lowered_nodes),
                       background->input("Color"));
      }
      for (const char *channel : {"Red", "Green", "Blue", "Alpha"}) {
        if (!color4 && channel[0] == 'A') {
          continue;
        }
        const string prefix = node.name + "." + channel + ".";
        ShaderOutput *fg = fg_link == node.links.end() ?
                               nullptr :
                               (color4 && channel[0] == 'A' ?
                                    lowered_color4_alpha_output(
                                        fg_link->second, nodes_by_name, lowered_nodes) :
                                    foreground->output(channel));
        ShaderOutput *bg = bg_link == node.links.end() ?
                               nullptr :
                               (color4 && channel[0] == 'A' ?
                                    lowered_color4_alpha_output(
                                        bg_link->second, nodes_by_name, lowered_nodes) :
                                    background->output(channel));
        ShaderNode *foreground_term = lowered_nodes.at(prefix +
                                                       (burn ? "foreground_abs" : "denominator"));
        ShaderNode *denominator_abs = burn ? nullptr :
                                             lowered_nodes.at(prefix + "denominator_abs");
        ShaderNode *condition = lowered_nodes.at(prefix + "condition");
        ShaderNode *safe_denominator = lowered_nodes.at(prefix + "safe_denominator");
        ShaderNode *one_minus_background = burn ?
                                               lowered_nodes.at(prefix + "one_minus_background") :
                                               nullptr;
        ShaderNode *divide = lowered_nodes.at(prefix + "divide");
        ShaderNode *blend = burn ? lowered_nodes.at(prefix + "blend") : divide;
        ShaderNode *mix_product = lowered_nodes.at(prefix + "mix_product");
        ShaderNode *one_minus_mix = lowered_nodes.at(prefix + "one_minus_mix");
        ShaderNode *background_product = lowered_nodes.at(prefix + "background_product");
        ShaderNode *sum = lowered_nodes.at(prefix + "sum");
        ShaderNode *inverse_condition = lowered_nodes.at(prefix + "inverse_condition");
        ShaderNode *result = lowered_nodes.at(prefix + "result");

        if (burn) {
          if (fg) {
            graph->connect(fg, foreground_term->input("Value1"));
            graph->connect(fg, safe_denominator->input("Value1"));
          }
          if (bg) {
            graph->connect(bg, one_minus_background->input("Value2"));
          }
          graph->connect(foreground_term->output("Value"), condition->input("Value1"));
          graph->connect(condition->output("Value"), safe_denominator->input("Value2"));
          graph->connect(safe_denominator->output("Value"), divide->input("Value2"));
          graph->connect(one_minus_background->output("Value"), divide->input("Value1"));
          graph->connect(divide->output("Value"), blend->input("Value2"));
        }
        else {
          if (fg) {
            graph->connect(fg, foreground_term->input("Value2"));
          }
          if (bg) {
            graph->connect(bg, divide->input("Value1"));
          }
          graph->connect(foreground_term->output("Value"), denominator_abs->input("Value1"));
          graph->connect(denominator_abs->output("Value"), condition->input("Value1"));
          graph->connect(foreground_term->output("Value"), safe_denominator->input("Value1"));
          graph->connect(condition->output("Value"), safe_denominator->input("Value2"));
          graph->connect(safe_denominator->output("Value"), divide->input("Value2"));
        }
        if (bg) {
          graph->connect(bg, background_product->input("Value2"));
        }
        if (mix_link != node.links.end()) {
          ShaderOutput *mix = lowered_output(mix_link->second, nodes_by_name, lowered_nodes);
          graph->connect(mix, mix_product->input("Value2"));
          graph->connect(mix, one_minus_mix->input("Value2"));
        }
        graph->connect(blend->output("Value"), mix_product->input("Value1"));
        graph->connect(one_minus_mix->output("Value"), background_product->input("Value1"));
        graph->connect(mix_product->output("Value"), sum->input("Value1"));
        graph->connect(background_product->output("Value"), sum->input("Value2"));
        graph->connect(condition->output("Value"), inverse_condition->input("Value2"));
        graph->connect(sum->output("Value"), result->input("Value1"));
        graph->connect(inverse_condition->output("Value"), result->input("Value2"));
        if (channel[0] != 'A') {
          graph->connect(result->output("Value"), combine->input(channel));
        }
      }
      continue;
    }
    if (scalar_blend_type(node.nodedef, nullptr) || color_blend_type(node.nodedef, nullptr) ||
        color4_blend_type(node.nodedef, nullptr))
    {
      MixColorNode *blend = static_cast<MixColorNode *>(lowered_nodes.at(node.name));
      const auto connect_if_linked = [&](const char *input, ShaderInput *socket) {
        if (const auto link = node.links.find(input); link != node.links.end()) {
          graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes), socket);
        }
      };
      connect_if_linked("bg", blend->input("A"));
      connect_if_linked("fg", blend->input("B"));
      connect_if_linked("mix", blend->input("Factor"));
      if (color4_blend_type(node.nodedef, nullptr)) {
        ShaderNode *alpha_background = lowered_nodes.at(node.name + ".Alpha.background");
        ShaderNode *alpha_foreground = lowered_nodes.at(node.name + ".Alpha.foreground");
        ShaderNode *alpha_blend = lowered_nodes.at(node.name + ".Alpha.blend");
        ShaderNode *alpha = lowered_nodes.at(node.name + ".Alpha.legacy_rgb");
        if (const auto link = node.links.find("bg"); link != node.links.end()) {
          ShaderOutput *output = lowered_color4_alpha_output(
              link->second, nodes_by_name, lowered_nodes);
          graph->connect(output, alpha_background->input("Red"));
          graph->connect(output, alpha_background->input("Green"));
          graph->connect(output, alpha_background->input("Blue"));
        }
        if (const auto link = node.links.find("fg"); link != node.links.end()) {
          ShaderOutput *output = lowered_color4_alpha_output(
              link->second, nodes_by_name, lowered_nodes);
          graph->connect(output, alpha_foreground->input("Red"));
          graph->connect(output, alpha_foreground->input("Green"));
          graph->connect(output, alpha_foreground->input("Blue"));
        }
        if (const auto link = node.links.find("mix"); link != node.links.end()) {
          graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                         alpha_blend->input("Factor"));
        }
        graph->connect(alpha_background->output("Color"), alpha_blend->input("A"));
        graph->connect(alpha_foreground->output("Color"), alpha_blend->input("B"));
        graph->connect(alpha_blend->output("Result"), alpha->input("Color"));

        ShaderNode *alpha_delta = lowered_nodes.at(node.name + ".Alpha.delta");
        ShaderNode *alpha_source = alpha_delta;
        if (node.nodedef == difference_color4_id) {
          ShaderNode *alpha_abs = lowered_nodes.at(node.name + ".Alpha.abs");
          graph->connect(alpha_delta->output("Value"), alpha_abs->input("Value1"));
          alpha_source = alpha_abs;
        }
        else if (node.nodedef == screen_color4_id) {
          ShaderNode *alpha_screen = lowered_nodes.at(node.name + ".Alpha.screen");
          graph->connect(alpha_delta->output("Value"), alpha_screen->input("Value2"));
          alpha_source = alpha_screen;
        }
        else if (node.nodedef == overlay_color4_id) {
          ShaderNode *upper_product = lowered_nodes.at(node.name + ".Alpha.overlay_upper_product");
          ShaderNode *upper = lowered_nodes.at(node.name + ".Alpha.overlay_upper");
          ShaderNode *one_minus_background = lowered_nodes.at(
              node.name + ".Alpha.overlay_one_minus_background");
          ShaderNode *one_minus_foreground = lowered_nodes.at(
              node.name + ".Alpha.overlay_one_minus_foreground");
          ShaderNode *lower_product = lowered_nodes.at(node.name + ".Alpha.overlay_lower_product");
          ShaderNode *lower_double = lowered_nodes.at(node.name + ".Alpha.overlay_lower_double");
          ShaderNode *lower = lowered_nodes.at(node.name + ".Alpha.overlay_lower");
          ShaderNode *lower_delta = lowered_nodes.at(node.name + ".Alpha.overlay_delta");
          ShaderNode *lower_product_selected = lowered_nodes.at(node.name +
                                                                ".Alpha.overlay_selected_product");
          ShaderNode *overlay = lowered_nodes.at(node.name + ".Alpha.overlay");
          graph->connect(upper_product->output("Value"), upper->input("Value1"));
          graph->connect(one_minus_background->output("Value"), lower_product->input("Value1"));
          graph->connect(one_minus_foreground->output("Value"), lower_product->input("Value2"));
          graph->connect(lower_product->output("Value"), lower_double->input("Value1"));
          graph->connect(lower_double->output("Value"), lower->input("Value2"));
          graph->connect(lower->output("Value"), lower_delta->input("Value1"));
          graph->connect(upper->output("Value"), lower_delta->input("Value2"));
          graph->connect(lower_delta->output("Value"), lower_product_selected->input("Value1"));
          graph->connect(alpha_delta->output("Value"), lower_product_selected->input("Value2"));
          graph->connect(upper->output("Value"), overlay->input("Value1"));
          graph->connect(lower_product_selected->output("Value"), overlay->input("Value2"));
          alpha_source = overlay;
        }
        ShaderNode *alpha_product = lowered_nodes.at(node.name + ".Alpha.product");
        ShaderNode *alpha_one_minus_mix = lowered_nodes.at(node.name + ".Alpha.one_minus_mix");
        ShaderNode *alpha_background_product = lowered_nodes.at(node.name +
                                                                ".Alpha.background_product");
        ShaderNode *alpha_result = lowered_nodes.at(node.name + ".Alpha");
        if (const auto link = node.links.find("fg"); link != node.links.end()) {
          ShaderOutput *output = lowered_color4_alpha_output(
              link->second, nodes_by_name, lowered_nodes);
          if (node.nodedef == screen_color4_id) {
            MathNode *one_minus_foreground = graph->create_node<MathNode>();
            one_minus_foreground->name = node.name + ".Alpha.one_minus_foreground";
            one_minus_foreground->set_math_type(NODE_MATH_SUBTRACT);
            one_minus_foreground->set_value1(1.0f);
            lowered_nodes.emplace(one_minus_foreground->name, one_minus_foreground);
            graph->connect(output, one_minus_foreground->input("Value2"));
            graph->connect(one_minus_foreground->output("Value"), alpha_delta->input("Value1"));
          }
          else {
            if (node.nodedef == overlay_color4_id) {
              graph->connect(
                  output,
                  lowered_nodes.at(node.name + ".Alpha.overlay_upper_product")->input("Value1"));
              graph->connect(output,
                             lowered_nodes.at(node.name + ".Alpha.overlay_one_minus_foreground")
                                 ->input("Value2"));
            }
            else {
              graph->connect(
                  output,
                  alpha_delta->input(node.nodedef == minus_color4_id ? "Value2" : "Value1"));
            }
          }
        }
        if (const auto link = node.links.find("bg"); link != node.links.end()) {
          ShaderOutput *output = lowered_color4_alpha_output(
              link->second, nodes_by_name, lowered_nodes);
          if (node.nodedef == screen_color4_id) {
            MathNode *one_minus_background = graph->create_node<MathNode>();
            one_minus_background->name = node.name + ".Alpha.one_minus_background";
            one_minus_background->set_math_type(NODE_MATH_SUBTRACT);
            one_minus_background->set_value1(1.0f);
            lowered_nodes.emplace(one_minus_background->name, one_minus_background);
            graph->connect(output, one_minus_background->input("Value2"));
            graph->connect(one_minus_background->output("Value"), alpha_delta->input("Value2"));
          }
          else {
            if (node.nodedef == overlay_color4_id) {
              graph->connect(output, alpha_delta->input("Value1"));
              graph->connect(
                  output,
                  lowered_nodes.at(node.name + ".Alpha.overlay_upper_product")->input("Value2"));
              graph->connect(output,
                             lowered_nodes.at(node.name + ".Alpha.overlay_one_minus_background")
                                 ->input("Value2"));
            }
            else {
              graph->connect(
                  output,
                  alpha_delta->input(node.nodedef == minus_color4_id ? "Value1" : "Value2"));
            }
          }
          graph->connect(output, alpha_background_product->input("Value2"));
        }
        if (const auto link = node.links.find("mix"); link != node.links.end()) {
          ShaderOutput *output = lowered_output(link->second, nodes_by_name, lowered_nodes);
          graph->connect(output, alpha_product->input("Value2"));
          graph->connect(output, alpha_one_minus_mix->input("Value2"));
        }
        graph->connect(alpha_source->output("Value"), alpha_product->input("Value1"));
        graph->connect(alpha_one_minus_mix->output("Value"),
                       alpha_background_product->input("Value1"));
        graph->connect(alpha_product->output("Value"), alpha_result->input("Value1"));
        graph->connect(alpha_background_product->output("Value"), alpha_result->input("Value2"));
      }
      continue;
    }
    if (is_mix(node.nodedef)) {
      const Type value_type = mix_value_type(node.nodedef);
      ShaderNode *delta = lowered_nodes.at(node.name + ".delta");
      ShaderNode *factor = (value_type == Type::Float ||
                            mix_factor_type(node.nodedef) == Type::Color3 ||
                            mix_factor_type(node.nodedef) == Type::Color4 ||
                            mix_factor_type(node.nodedef) == Type::Vector2 ||
                            mix_factor_type(node.nodedef) == Type::Vector3 ||
                            mix_factor_type(node.nodedef) == Type::Vector4) ?
                               nullptr :
                               lowered_nodes.at(node.name + ".factor");
      ShaderNode *product = lowered_nodes.at(node.name + ".product");
      ShaderNode *sum = lowered_nodes.at(node.name);
      const auto connect_if_linked = [&](const char *input, ShaderInput *socket) {
        if (const auto link = node.links.find(input); link != node.links.end()) {
          graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes), socket);
        }
      };
      if (value_type == Type::Float) {
        connect_if_linked("fg", delta->input("Value1"));
        connect_if_linked("bg", delta->input("Value2"));
        graph->connect(delta->output("Value"), product->input("Value1"));
        if (const auto mix = node.links.find("mix"); mix != node.links.end())
          graph->connect(lowered_output(mix->second, nodes_by_name, lowered_nodes),
                         product->input("Value2"));
        connect_if_linked("bg", sum->input("Value1"));
        graph->connect(product->output("Value"), sum->input("Value2"));
      }
      else if (value_type == Type::Color3 || value_type == Type::Color4) {
        connect_if_linked("fg", delta->input("Color1"));
        connect_if_linked("bg", delta->input("Color2"));
        if (const auto mix = node.links.find("mix"); mix != node.links.end()) {
          ShaderOutput *mix_output = lowered_output(mix->second, nodes_by_name, lowered_nodes);
          if (mix_factor_type(node.nodedef) == Type::Color3 ||
              mix_factor_type(node.nodedef) == Type::Color4)
          {
            graph->connect(mix_output, product->input("Color2"));
          }
          else {
            graph->connect(mix_output, factor->input("Red"));
            graph->connect(mix_output, factor->input("Green"));
            graph->connect(mix_output, factor->input("Blue"));
          }
        }
        graph->connect(delta->output("Color"), product->input("Color1"));
        if (mix_factor_type(node.nodedef) == Type::Float) {
          graph->connect(factor->output("Color"), product->input("Color2"));
        }
        connect_if_linked("bg", sum->input("Color1"));
        graph->connect(product->output("Color"), sum->input("Color2"));
        if (value_type == Type::Color4) {
          ShaderNode *alpha_delta = lowered_nodes.at(node.name + ".Alpha.delta");
          ShaderNode *alpha_product = lowered_nodes.at(node.name + ".Alpha.product");
          ShaderNode *alpha_sum = lowered_nodes.at(node.name + ".Alpha");
          if (const auto link = node.links.find("fg"); link != node.links.end()) {
            graph->connect(lowered_color4_alpha_output(link->second, nodes_by_name, lowered_nodes),
                           alpha_delta->input("Value1"));
          }
          if (const auto link = node.links.find("bg"); link != node.links.end()) {
            ShaderOutput *alpha = lowered_color4_alpha_output(
                link->second, nodes_by_name, lowered_nodes);
            graph->connect(alpha, alpha_delta->input("Value2"));
            graph->connect(alpha, alpha_sum->input("Value1"));
          }
          if (const auto mix = node.links.find("mix"); mix != node.links.end()) {
            ShaderOutput *mix_output =
                mix_factor_type(node.nodedef) == Type::Color4 ?
                    lowered_color4_alpha_output(mix->second, nodes_by_name, lowered_nodes) :
                    lowered_output(mix->second, nodes_by_name, lowered_nodes);
            graph->connect(mix_output, alpha_product->input("Value2"));
          }
          graph->connect(alpha_delta->output("Value"), alpha_product->input("Value1"));
          graph->connect(alpha_product->output("Value"), alpha_sum->input("Value2"));
        }
      }
      else {
        connect_if_linked("fg", delta->input("Vector1"));
        connect_if_linked("bg", delta->input("Vector2"));
        if (const auto mix = node.links.find("mix"); mix != node.links.end()) {
          ShaderOutput *mix_output = lowered_output(mix->second, nodes_by_name, lowered_nodes);
          if (mix_factor_type(node.nodedef) == Type::Vector2 ||
              mix_factor_type(node.nodedef) == Type::Vector3 ||
              mix_factor_type(node.nodedef) == Type::Vector4)
          {
            graph->connect(mix_output, product->input("Vector2"));
          }
          else {
            graph->connect(mix_output, factor->input("X"));
            graph->connect(mix_output, factor->input("Y"));
            graph->connect(mix_output, factor->input("Z"));
          }
        }
        graph->connect(delta->output("Vector"), product->input("Vector1"));
        if (mix_factor_type(node.nodedef) == Type::Float) {
          graph->connect(factor->output("Vector"), product->input("Vector2"));
        }
        connect_if_linked("bg", sum->input("Vector1"));
        graph->connect(product->output("Vector"), sum->input("Vector2"));
        if (value_type == Type::Vector4) {
          ShaderNode *w_delta = lowered_nodes.at(node.name + ".W.delta");
          ShaderNode *w_product = lowered_nodes.at(node.name + ".W.product");
          ShaderNode *w_sum = lowered_nodes.at(node.name + ".W");
          if (const auto link = node.links.find("fg"); link != node.links.end()) {
            graph->connect(lowered_vector4_w_output(link->second, nodes_by_name, lowered_nodes),
                           w_delta->input("Value1"));
          }
          if (const auto link = node.links.find("bg"); link != node.links.end()) {
            ShaderOutput *w = lowered_vector4_w_output(link->second, nodes_by_name, lowered_nodes);
            graph->connect(w, w_delta->input("Value2"));
            graph->connect(w, w_sum->input("Value1"));
          }
          if (const auto mix = node.links.find("mix"); mix != node.links.end()) {
            ShaderOutput *mix_output =
                mix_factor_type(node.nodedef) == Type::Vector4 ?
                    lowered_vector4_w_output(mix->second, nodes_by_name, lowered_nodes) :
                    lowered_output(mix->second, nodes_by_name, lowered_nodes);
            graph->connect(mix_output, w_product->input("Value2"));
          }
          graph->connect(w_delta->output("Value"), w_product->input("Value1"));
          graph->connect(w_product->output("Value"), w_sum->input("Value2"));
        }
      }
      continue;
    }
    NodeMathType unused_math_type;
    if (is_safepower_float(node.nodedef)) {
      ShaderNode *absolute = lowered_nodes.at(node.name + ".abs");
      ShaderNode *sign = lowered_nodes.at(node.name + ".sign");
      ShaderNode *power = lowered_nodes.at(node.name + ".power");
      ShaderNode *multiply = lowered_nodes.at(node.name);
      if (const auto input = node.links.find("in1"); input != node.links.end()) {
        ShaderOutput *source = lowered_output(input->second, nodes_by_name, lowered_nodes);
        graph->connect(source, absolute->input("Value1"));
        graph->connect(source, sign->input("Value1"));
      }
      if (const auto input = node.links.find("in2"); input != node.links.end()) {
        graph->connect(lowered_output(input->second, nodes_by_name, lowered_nodes),
                       power->input("Value2"));
      }
      graph->connect(absolute->output("Value"), power->input("Value1"));
      graph->connect(sign->output("Value"), multiply->input("Value1"));
      graph->connect(power->output("Value"), multiply->input("Value2"));
      continue;
    }

    if (is_trianglewave_float(node.nodedef)) {
      ShaderNode *absolute = lowered_nodes.at(node.name + ".abs");
      ShaderNode *modulo = lowered_nodes.at(node.name + ".modulo");
      ShaderNode *center = lowered_nodes.at(node.name + ".center");
      ShaderNode *center_abs = lowered_nodes.at(node.name + ".center_abs");
      ShaderNode *result = lowered_nodes.at(node.name);
      if (const auto input = node.links.find("in"); input != node.links.end()) {
        graph->connect(lowered_output(input->second, nodes_by_name, lowered_nodes),
                       absolute->input("Value1"));
      }
      graph->connect(absolute->output("Value"), modulo->input("Value1"));
      graph->connect(modulo->output("Value"), center->input("Value1"));
      graph->connect(center->output("Value"), center_abs->input("Value1"));
      graph->connect(center_abs->output("Value"), result->input("Value2"));
      continue;
    }

    if (scalar_math_type(node.nodedef, &unused_math_type)) {
      ShaderNode *math = lowered_nodes.at(node.name);
      const bool is_unary = scalar_math_is_unary(node.nodedef);
      const bool is_atan2 = node.nodedef == atan2_float_id;
      if (const auto input = node.links.find(
              is_unary ?
                  "in" :
                  (node.nodedef == invert_float_id ? "amount" : (is_atan2 ? "iny" : "in1")));
          input != node.links.end())
      {
        graph->connect(lowered_output(input->second, nodes_by_name, lowered_nodes),
                       math->input("Value1"));
      }
      if (!is_unary) {
        if (const auto input = node.links.find(
                node.nodedef == invert_float_id ? "in" : (is_atan2 ? "inx" : "in2"));
            input != node.links.end())
        {
          graph->connect(lowered_output(input->second, nodes_by_name, lowered_nodes),
                         math->input("Value2"));
        }
      }
      continue;
    }

    if (is_inside_outside(node.nodedef)) {
      const Type value_type = inside_outside_type(node.nodedef);
      const bool outside = is_outside(node.nodedef);
      ShaderOutput *mask = nullptr;
      if (outside) {
        MathNode *one_minus_mask = static_cast<MathNode *>(lowered_nodes.at(node.name + ".mask"));
        if (const auto link = node.links.find("mask"); link != node.links.end()) {
          graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                         one_minus_mask->input("Value2"));
        }
        mask = one_minus_mask->output("Value");
      }
      else if (const auto link = node.links.find("mask"); link != node.links.end()) {
        mask = lowered_output(link->second, nodes_by_name, lowered_nodes);
      }
      if (value_type == Type::Float) {
        MathNode *multiply = static_cast<MathNode *>(lowered_nodes.at(node.name));
        if (const auto link = node.links.find("in"); link != node.links.end()) {
          graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                         multiply->input("Value1"));
        }
        if (mask) {
          graph->connect(mask, multiply->input("Value2"));
        }
      }
      else {
        ShaderNode *mask_color = lowered_nodes.at(node.name + ".mask_color");
        ShaderNode *multiply = lowered_nodes.at(node.name);
        if (mask) {
          for (const char *channel : {"Red", "Green", "Blue"}) {
            graph->connect(mask, mask_color->input(channel));
          }
        }
        graph->connect(mask_color->output("Color"), multiply->input("Color2"));
        if (const auto link = node.links.find("in"); link != node.links.end()) {
          graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                         multiply->input("Color1"));
          if (value_type == Type::Color4) {
            graph->connect(lowered_color4_alpha_output(link->second, nodes_by_name, lowered_nodes),
                           lowered_nodes.at(node.name + ".Alpha")->input("Value1"));
          }
        }
        if (value_type == Type::Color4) {
          if (mask) {
            graph->connect(mask, lowered_nodes.at(node.name + ".Alpha")->input("Value2"));
          }
        }
      }
      continue;
    }



    if (node.nodedef == facingratio_float_id) {
      VectorMathNode *dot = static_cast<VectorMathNode *>(lowered_nodes.at(node.name + ".dot"));
      ShaderNode *facing = lowered_nodes.at(node.name + ".faceforward");
      if (const auto link = node.links.find("viewdirection"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       dot->input("Vector1"));
      }
      if (const auto link = node.links.find("normal"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       dot->input("Vector2"));
      }
      /* sum = true_value * b + false_value * (1 - b) */
      const auto wire_select = [&](const string &prefix,
                                   ShaderOutput *true_value,
                                   ShaderOutput *false_value,
                                   ShaderOutput *flag,
                                   ShaderNode *sum) {
        ShaderNode *selected = lowered_nodes.at(prefix + ".sel_true");
        ShaderNode *not_b = lowered_nodes.at(prefix + ".not_b");
        ShaderNode *other = lowered_nodes.at(prefix + ".sel_false");
        graph->connect(true_value, selected->input("Value1"));
        graph->connect(flag, selected->input("Value2"));
        graph->connect(flag, not_b->input("Value2"));
        graph->connect(false_value, other->input("Value1"));
        graph->connect(not_b->output("Value"), other->input("Value2"));
        graph->connect(selected->output("Value"), sum->input("Value1"));
        graph->connect(other->output("Value"), sum->input("Value2"));
      };
      if (const auto link = node.links.find("faceforward"); link != node.links.end()) {
        ShaderNode *absolute = lowered_nodes.at(node.name + ".faceforward.abs");
        ShaderNode *negated = lowered_nodes.at(node.name + ".faceforward.neg");
        graph->connect(dot->output("Value"), absolute->input("Value1"));
        graph->connect(dot->output("Value"), negated->input("Value1"));
        wire_select(node.name + ".faceforward",
                    absolute->output("Value"),
                    negated->output("Value"),
                    lowered_output(link->second, nodes_by_name, lowered_nodes),
                    facing);
      }
      else {
        graph->connect(dot->output("Value"), facing->input("Value1"));
      }
      if (const auto link = node.links.find("invert"); link != node.links.end()) {
        ShaderNode *invert = lowered_nodes.at(node.name + ".invert.value");
        graph->connect(facing->output("Value"), invert->input("Value2"));
        wire_select(node.name + ".invert",
                    invert->output("Value"),
                    facing->output("Value"),
                    lowered_output(link->second, nodes_by_name, lowered_nodes),
                    lowered_nodes.at(node.name));
      }
      else if (node.int_inputs.at("invert") != 0) {
        graph->connect(facing->output("Value"), lowered_nodes.at(node.name)->input("Value2"));
      }
      continue;
    }

    if (node.nodedef == gooch_shade_id) {
      ShaderNode *geometry = lowered_nodes.at(node.name + ".geometry");
      ShaderNode *unit_normal = lowered_nodes.at(node.name + ".unit_normal");
      ShaderNode *view = lowered_nodes.at(node.name + ".viewdir");
      ShaderNode *unit_view = lowered_nodes.at(node.name + ".unit_viewdir");
      ShaderNode *unit_light = lowered_nodes.at(node.name + ".unit_lightdir");
      ShaderNode *ndotl = lowered_nodes.at(node.name + ".NdotL");
      ShaderNode *one_plus_ndotl = lowered_nodes.at(node.name + ".one_plus_NdotL");
      ShaderNode *cool_intensity = lowered_nodes.at(node.name + ".cool_intensity");
      ShaderNode *diffuse = lowered_nodes.at(node.name + ".diffuse");
      ShaderNode *reflect = lowered_nodes.at(node.name + ".view_reflect");
      ShaderNode *invert_light = lowered_nodes.at(node.name + ".invert_lightdir");
      ShaderNode *vdotr = lowered_nodes.at(node.name + ".VdotR");
      ShaderNode *vdotr_nonnegative = lowered_nodes.at(node.name + ".VdotR_nonnegative");
      ShaderNode *specular_highlight = lowered_nodes.at(node.name + ".specular_highlight");
      ShaderNode *specular = lowered_nodes.at(node.name + ".specular");
      ShaderNode *specular_color = lowered_nodes.at(node.name + ".specular_color");
      ShaderNode *sum = lowered_nodes.at(node.name);
      graph->connect(geometry->output("Normal"), unit_normal->input("Vector1"));
      /* V = -Incoming (camera -> shading point); see the creation above. */
      graph->connect(geometry->output("Incoming"), view->input("Vector1"));
      graph->connect(view->output("Vector"), unit_view->input("Vector1"));
      graph->connect(unit_normal->output("Vector"), ndotl->input("Vector1"));
      graph->connect(unit_light->output("Vector"), ndotl->input("Vector2"));
      graph->connect(ndotl->output("Value"), one_plus_ndotl->input("Value2"));
      graph->connect(one_plus_ndotl->output("Value"), cool_intensity->input("Value1"));
      graph->connect(cool_intensity->output("Value"), diffuse->input("Fac"));
      graph->connect(unit_view->output("Vector"), reflect->input("Vector1"));
      graph->connect(unit_normal->output("Vector"), reflect->input("Vector2"));
      graph->connect(unit_light->output("Vector"), invert_light->input("Vector1"));
      graph->connect(invert_light->output("Vector"), vdotr->input("Vector1"));
      graph->connect(reflect->output("Vector"), vdotr->input("Vector2"));
      graph->connect(vdotr->output("Value"), vdotr_nonnegative->input("Value1"));
      graph->connect(vdotr_nonnegative->output("Value"), specular_highlight->input("Value1"));
      graph->connect(specular_highlight->output("Value"), specular->input("Value1"));
      for (const char *channel : {"Red", "Green", "Blue"}) {
        graph->connect(specular->output("Value"), specular_color->input(channel));
      }
      graph->connect(diffuse->output("Color"), sum->input("Color1"));
      graph->connect(specular_color->output("Color"), sum->input("Color2"));
      /* Linked controls (lineage: gooch-linked-input-v1 private host, 2026-11-07). All producer
       * outputs exist in phase 2; never depend on IR insertion order. */
      for (const auto &[name, link] : node.links) {
        ShaderOutput *source_output = lowered_output(link, nodes_by_name, lowered_nodes);
        if (!source_output) {
          return rollback();
        }
        ShaderInput *socket = name == "warm_color"      ? diffuse->input("Color1") :
                              name == "cool_color"      ? diffuse->input("Color2") :
                              name == "light_direction" ? unit_light->input("Vector1") :
                              name == "shininess"       ? specular_highlight->input("Value2") :
                                                          specular->input("Value2");
        graph->connect(source_output, socket);
      }
      continue;
    }




    if (node.nodedef == chiang_hair_absorption_from_color_id) {
      ShaderNode *color = lowered_nodes.at(node.name + ".color");
      ShaderNode *beta_sq = lowered_nodes.at(node.name + ".beta_sq");
      ShaderNode *beta_fourth = lowered_nodes.at(node.name + ".beta_fourth");
      ShaderNode *term_linear = lowered_nodes.at(node.name + ".term_linear");
      ShaderNode *term_quadratic = lowered_nodes.at(node.name + ".term_quadratic");
      ShaderNode *term_cubic = lowered_nodes.at(node.name + ".term_cubic");
      ShaderNode *term_cubic_beta = lowered_nodes.at(node.name + ".term_cubic_beta");
      ShaderNode *term_fourth = lowered_nodes.at(node.name + ".term_fourth");
      ShaderNode *term_fifth = lowered_nodes.at(node.name + ".term_fifth");
      ShaderNode *term_fifth_beta = lowered_nodes.at(node.name + ".term_fifth_beta");
      ShaderNode *sum_a = lowered_nodes.at(node.name + ".sum_a");
      ShaderNode *sum_b = lowered_nodes.at(node.name + ".sum_b");
      ShaderNode *sum_c = lowered_nodes.at(node.name + ".sum_c");
      ShaderNode *sum_d = lowered_nodes.at(node.name + ".sum_d");
      ShaderNode *b_fac = lowered_nodes.at(node.name + ".b_fac");

      if (const auto beta = node.links.find("azimuthal_roughness"); beta != node.links.end()) {
        ShaderOutput *beta_output = lowered_output(beta->second, nodes_by_name, lowered_nodes);
        graph->connect(beta_output, beta_sq->input("Value1"));
        graph->connect(beta_output, beta_sq->input("Value2"));
        graph->connect(beta_output, term_linear->input("Value1"));
        graph->connect(beta_output, term_cubic_beta->input("Value2"));
        graph->connect(beta_output, term_fifth_beta->input("Value2"));
      }
      if (const auto color_input = node.links.find("color"); color_input != node.links.end()) {
        graph->connect(lowered_output(color_input->second, nodes_by_name, lowered_nodes),
                       color->input("Color"));
      }
      graph->connect(beta_sq->output("Value"), beta_fourth->input("Value1"));
      graph->connect(beta_sq->output("Value"), beta_fourth->input("Value2"));
      graph->connect(beta_sq->output("Value"), term_quadratic->input("Value1"));
      graph->connect(beta_sq->output("Value"), term_cubic_beta->input("Value1"));
      graph->connect(term_cubic_beta->output("Value"), term_cubic->input("Value1"));
      graph->connect(beta_fourth->output("Value"), term_fourth->input("Value1"));
      graph->connect(beta_fourth->output("Value"), term_fifth_beta->input("Value1"));
      graph->connect(term_fifth_beta->output("Value"), term_fifth->input("Value1"));
      graph->connect(term_linear->output("Value"), sum_a->input("Value2"));
      graph->connect(sum_a->output("Value"), sum_b->input("Value1"));
      graph->connect(term_quadratic->output("Value"), sum_b->input("Value2"));
      graph->connect(sum_b->output("Value"), sum_c->input("Value1"));
      graph->connect(term_cubic->output("Value"), sum_c->input("Value2"));
      graph->connect(sum_c->output("Value"), sum_d->input("Value1"));
      graph->connect(term_fourth->output("Value"), sum_d->input("Value2"));
      graph->connect(sum_d->output("Value"), b_fac->input("Value1"));
      graph->connect(term_fifth->output("Value"), b_fac->input("Value2"));
      for (const char *channel : {"Red", "Green", "Blue"}) {
        ShaderNode *maximum = lowered_nodes.at(node.name + "." + channel + ".maximum");
        if (node.links.contains("color")) {
          graph->connect(color->output(channel), maximum->input("Value1"));
        }
      }
      continue;
    }

    if (node.nodedef == artistic_ior_id) {
      ShaderNode *reflectivity = lowered_nodes.at(node.name + ".reflectivity");
      ShaderNode *edge_color = lowered_nodes.at(node.name + ".edge_color");
      if (node.links.contains("reflectivity")) {
        graph->connect(lowered_output(node.links.at("reflectivity"), nodes_by_name, lowered_nodes),
                       reflectivity->input("Color"));
      }
      if (node.links.contains("edge_color")) {
        graph->connect(lowered_output(node.links.at("edge_color"), nodes_by_name, lowered_nodes),
                       edge_color->input("Color"));
      }
      for (const char *channel : {"Red", "Green", "Blue"}) {
        if (node.links.contains("reflectivity")) {
          graph->connect(
              reflectivity->output(channel),
              lowered_nodes.at(node.name + "." + channel + ".reflectivity_clamp")->input("Value"));
        }
        if (node.links.contains("edge_color")) {
          graph->connect(
              edge_color->output(channel),
              lowered_nodes.at(node.name + "." + channel + ".ior_product")->input("Value2"));
        }
      }
      continue;
    }

    if (node.nodedef == deon_hair_absorption_from_melanin_id) {
      if (node.links.contains("melanin_concentration")) {
        graph->connect(
            lowered_output(node.links.at("melanin_concentration"), nodes_by_name, lowered_nodes),
            lowered_nodes.at(node.name + ".one_minus_melanin")->input("Value2"));
      }
      if (node.links.contains("melanin_redness")) {
        ShaderOutput *redness = lowered_output(
            node.links.at("melanin_redness"), nodes_by_name, lowered_nodes);
        graph->connect(redness,
                       lowered_nodes.at(node.name + ".one_minus_redness")->input("Value2"));
        graph->connect(redness, lowered_nodes.at(node.name + ".pheomelanin")->input("Value2"));
      }
      if (node.links.contains("eumelanin_color")) {
        graph->connect(
            lowered_output(node.links.at("eumelanin_color"), nodes_by_name, lowered_nodes),
            lowered_nodes.at(node.name + ".eumelanin_color")->input("Color"));
      }
      if (node.links.contains("pheomelanin_color")) {
        graph->connect(
            lowered_output(node.links.at("pheomelanin_color"), nodes_by_name, lowered_nodes),
            lowered_nodes.at(node.name + ".pheomelanin_color")->input("Color"));
      }
      for (const char *channel : {"Red", "Green", "Blue"}) {
        if (node.links.contains("eumelanin_color")) {
          graph->connect(
              lowered_nodes.at(node.name + ".eumelanin_color")->output(channel),
              lowered_nodes.at(node.name + "." + channel + ".eumelanin_log")->input("Value1"));
        }
        if (node.links.contains("pheomelanin_color")) {
          graph->connect(
              lowered_nodes.at(node.name + ".pheomelanin_color")->output(channel),
              lowered_nodes.at(node.name + "." + channel + ".pheomelanin_log")->input("Value1"));
        }
      }
      continue;
    }

    if (node.nodedef == chiang_hair_roughness_id) {
      ClampNode *longitudinal = static_cast<ClampNode *>(
          lowered_nodes.at(node.name + ".longitudinal"));
      ClampNode *azimuthal = static_cast<ClampNode *>(lowered_nodes.at(node.name + ".azimuthal"));
      MathNode *lr_sq = static_cast<MathNode *>(lowered_nodes.at(node.name + ".lr_sq"));
      MathNode *lr_pow = static_cast<MathNode *>(lowered_nodes.at(node.name + ".lr_pow20"));
      MathNode *lr_linear = static_cast<MathNode *>(lowered_nodes.at(node.name + ".lr_linear"));
      MathNode *lr_quadratic = static_cast<MathNode *>(
          lowered_nodes.at(node.name + ".lr_quadratic"));
      MathNode *lr_high = static_cast<MathNode *>(lowered_nodes.at(node.name + ".lr_high"));
      MathNode *lr_sum_a = static_cast<MathNode *>(lowered_nodes.at(node.name + ".lr_sum_a"));
      MathNode *lr_sum_b = static_cast<MathNode *>(lowered_nodes.at(node.name + ".lr_sum_b"));
      MathNode *v = static_cast<MathNode *>(lowered_nodes.at(node.name + ".v"));
      MathNode *ar_sq = static_cast<MathNode *>(lowered_nodes.at(node.name + ".ar_sq"));
      MathNode *ar_pow = static_cast<MathNode *>(lowered_nodes.at(node.name + ".ar_pow22"));
      MathNode *ar_linear = static_cast<MathNode *>(lowered_nodes.at(node.name + ".ar_linear"));
      MathNode *ar_quadratic = static_cast<MathNode *>(
          lowered_nodes.at(node.name + ".ar_quadratic"));
      MathNode *ar_high = static_cast<MathNode *>(lowered_nodes.at(node.name + ".ar_high"));
      MathNode *ar_sum_a = static_cast<MathNode *>(lowered_nodes.at(node.name + ".ar_sum_a"));
      MathNode *s = static_cast<MathNode *>(lowered_nodes.at(node.name + ".s"));
      if (node.links.contains("longitudinal")) {
        ShaderOutput *output = lowered_output(
            node.links.at("longitudinal"), nodes_by_name, lowered_nodes);
        graph->connect(output, longitudinal->input("Value"));
      }
      if (node.links.contains("azimuthal")) {
        ShaderOutput *output = lowered_output(
            node.links.at("azimuthal"), nodes_by_name, lowered_nodes);
        graph->connect(output, azimuthal->input("Value"));
      }
      graph->connect(longitudinal->output("Result"), lr_sq->input("Value1"));
      graph->connect(longitudinal->output("Result"), lr_sq->input("Value2"));
      graph->connect(longitudinal->output("Result"), lr_pow->input("Value1"));
      graph->connect(longitudinal->output("Result"), lr_linear->input("Value1"));
      graph->connect(lr_sq->output("Value"), lr_quadratic->input("Value1"));
      graph->connect(lr_pow->output("Value"), lr_high->input("Value1"));
      graph->connect(lr_linear->output("Value"), lr_sum_a->input("Value1"));
      graph->connect(lr_quadratic->output("Value"), lr_sum_a->input("Value2"));
      graph->connect(lr_sum_a->output("Value"), lr_sum_b->input("Value1"));
      graph->connect(lr_high->output("Value"), lr_sum_b->input("Value2"));
      graph->connect(lr_sum_b->output("Value"), v->input("Value1"));
      graph->connect(lr_sum_b->output("Value"), v->input("Value2"));

      graph->connect(azimuthal->output("Result"), ar_sq->input("Value1"));
      graph->connect(azimuthal->output("Result"), ar_sq->input("Value2"));
      graph->connect(azimuthal->output("Result"), ar_pow->input("Value1"));
      graph->connect(azimuthal->output("Result"), ar_linear->input("Value1"));
      graph->connect(ar_sq->output("Value"), ar_quadratic->input("Value1"));
      graph->connect(ar_pow->output("Value"), ar_high->input("Value1"));
      graph->connect(ar_linear->output("Value"), ar_sum_a->input("Value1"));
      graph->connect(ar_quadratic->output("Value"), ar_sum_a->input("Value2"));
      graph->connect(ar_sum_a->output("Value"), s->input("Value1"));
      graph->connect(ar_high->output("Value"), s->input("Value2"));

      for (const char *output : {"roughness_R", "roughness_TT", "roughness_TRT"}) {
        MathNode *scale_sq = static_cast<MathNode *>(
            lowered_nodes.at(node.name + "." + output + ".scale_sq"));
        MathNode *x = static_cast<MathNode *>(lowered_nodes.at(node.name + "." + output + ".x"));
        CombineXYZNode *combine = static_cast<CombineXYZNode *>(
            lowered_nodes.at(node.name + "." + output));
        const char *scale_input = string(output) == "roughness_TT"  ? "scale_TT" :
                                  string(output) == "roughness_TRT" ? "scale_TRT" :
                                                                      nullptr;
        if (scale_input && node.links.contains(scale_input)) {
          ShaderOutput *scale = lowered_output(
              node.links.at(scale_input), nodes_by_name, lowered_nodes);
          graph->connect(scale, scale_sq->input("Value1"));
          graph->connect(scale, scale_sq->input("Value2"));
        }
        graph->connect(v->output("Value"), x->input("Value1"));
        graph->connect(scale_sq->output("Value"), x->input("Value2"));
        graph->connect(x->output("Value"), combine->input("X"));
        graph->connect(s->output("Value"), combine->input("Y"));
      }
      continue;
    }



    if (node.nodedef == latlongimage_id) {
      ShaderNode *viewdir = lowered_nodes.at(node.name + ".viewdir");
      ShaderNode *angle_xz = lowered_nodes.at(node.name + ".angle_xz");
      ShaderNode *scale_xz = lowered_nodes.at(node.name + ".scale_xz");
      ShaderNode *longitude = lowered_nodes.at(node.name + ".longitude");
      ShaderNode *rotation = lowered_nodes.at(node.name + ".rotation");
      ShaderNode *offset_longitude = lowered_nodes.at(node.name + ".offset_longitude");
      ShaderNode *angle_y = lowered_nodes.at(node.name + ".angle_y");
      ShaderNode *scale_y = lowered_nodes.at(node.name + ".scale_y");
      ShaderNode *latitude = lowered_nodes.at(node.name + ".latitude");
      ShaderNode *map_uvs = lowered_nodes.at(node.name + ".map_uvs");
      ShaderNode *image = lowered_nodes.at(node.name);
      if (const auto link = node.links.find("viewdir"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       viewdir->input("Vector"));
      }
      if (const auto link = node.links.find("rotation"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       rotation->input("Value1"));
      }
      graph->connect(viewdir->output("X"), angle_xz->input("Value1"));
      graph->connect(viewdir->output("Z"), angle_xz->input("Value2"));
      graph->connect(angle_xz->output("Value"), scale_xz->input("Value1"));
      graph->connect(scale_xz->output("Value"), longitude->input("Value1"));
      graph->connect(rotation->output("Value"), offset_longitude->input("Value1"));
      graph->connect(longitude->output("Value"), offset_longitude->input("Value2"));
      graph->connect(viewdir->output("Y"), angle_y->input("Value1"));
      graph->connect(angle_y->output("Value"), scale_y->input("Value1"));
      graph->connect(scale_y->output("Value"), latitude->input("Value1"));
      graph->connect(offset_longitude->output("Value"), map_uvs->input("X"));
      graph->connect(latitude->output("Value"), map_uvs->input("Y"));
      graph->connect(map_uvs->output("Vector"), image->input("Vector"));
      continue;
    }

    if (node.nodedef == randomcolor_float_id || node.nodedef == randomcolor_integer_id) {
      ShaderNode *scale_input = lowered_nodes.at(node.name + ".input.scale");
      ShaderNode *rgb = lowered_nodes.at(node.name);
      /* Guarded: an unguarded links.at("in") throws std::out_of_range mid-render
       * as soon as validate() admits a literal for this input -- a renderer
       * abort instead of a rejected graph. lower() seeds the literal. */
      if (const auto _in_link = node.links.find("in"); _in_link != node.links.end()) {
        graph->connect(lowered_output(_in_link->second, nodes_by_name, lowered_nodes),
                       scale_input->input("Value1"));
      }
      for (const auto &[lane, socket] : {std::pair{"hue", "Red"},
                                         std::pair{"saturation", "Green"},
                                         std::pair{"brightness", "Blue"}})
      {
        ShaderNode *seed = lowered_nodes.at(node.name + "." + lane + ".seed");
        ShaderNode *cell_position = lowered_nodes.at(node.name + "." + lane + ".cell_position");
        ShaderNode *floor = lowered_nodes.at(node.name + "." + lane + ".floor");
        ShaderNode *noise = lowered_nodes.at(node.name + "." + lane + ".noise");
        ShaderNode *range = lowered_nodes.at(node.name + "." + lane);
        graph->connect(scale_input->output("Value"), cell_position->input("X"));
        graph->connect(seed->output("Value"), cell_position->input("Y"));
        graph->connect(cell_position->output("Vector"), floor->input("Vector1"));
        graph->connect(floor->output("Vector"), noise->input("Vector"));
        graph->connect(noise->output("Value"), range->input("Value"));
        graph->connect(range->output("Result"), rgb->input(socket));
        for (const auto &[suffix, range_socket] :
             {std::pair{"low", "To Min"}, std::pair{"high", "To Max"}})
        {
          if (const auto link = node.links.find(string(lane) + suffix); link != node.links.end()) {
            graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                           range->input(range_socket));
          }
        }
      }
      continue;
    }

    if (node.nodedef == clamp_float_id) {
      ShaderNode *clamp = lowered_nodes.at(node.name);
      for (const auto &[input_name, socket] :
           {std::pair{"in", "Value"}, std::pair{"low", "Min"}, std::pair{"high", "Max"}})
      {
        if (const auto input = node.links.find(input_name); input != node.links.end()) {
          graph->connect(lowered_output(input->second, nodes_by_name, lowered_nodes),
                         clamp->input(socket));
        }
      }
      continue;
    }








    if (node.nodedef == clamp_vector2_id) {
      ShaderNode *maximum = lowered_nodes.at(node.name + ".maximum");
      ShaderNode *minimum = lowered_nodes.at(node.name);
      if (const auto input = node.links.find("in"); input != node.links.end()) {
        graph->connect(lowered_output(input->second, nodes_by_name, lowered_nodes),
                       maximum->input("Vector1"));
      }
      if (const auto low = node.links.find("low"); low != node.links.end()) {
        graph->connect(lowered_output(low->second, nodes_by_name, lowered_nodes),
                       maximum->input("Vector2"));
      }
      if (const auto high = node.links.find("high"); high != node.links.end()) {
        graph->connect(lowered_output(high->second, nodes_by_name, lowered_nodes),
                       minimum->input("Vector2"));
      }
      graph->connect(maximum->output("Vector"), minimum->input("Vector1"));
      continue;
    }
    if (node.nodedef == clamp_vector2fa_id) {
      ShaderNode *maximum = lowered_nodes.at(node.name + ".maximum");
      ShaderNode *minimum = lowered_nodes.at(node.name);
      if (const auto input = node.links.find("in"); input != node.links.end()) {
        graph->connect(lowered_output(input->second, nodes_by_name, lowered_nodes),
                       maximum->input("Vector1"));
      }
      if (const auto low = node.links.find("low"); low != node.links.end()) {
        graph->connect(lowered_output(low->second, nodes_by_name, lowered_nodes),
                       maximum->input("Vector2"));
      }
      if (const auto high = node.links.find("high"); high != node.links.end()) {
        graph->connect(lowered_output(high->second, nodes_by_name, lowered_nodes),
                       minimum->input("Vector2"));
      }
      graph->connect(maximum->output("Vector"), minimum->input("Vector1"));
      continue;
    }
    if (node.nodedef == clamp_vector3_id || node.nodedef == clamp_vector3fa_id) {
      ShaderNode *maximum = lowered_nodes.at(node.name + ".maximum");
      ShaderNode *minimum = lowered_nodes.at(node.name);
      if (const auto input = node.links.find("in"); input != node.links.end()) {
        graph->connect(lowered_output(input->second, nodes_by_name, lowered_nodes),
                       maximum->input("Vector1"));
      }
      if (const auto low = node.links.find("low"); low != node.links.end()) {
        graph->connect(lowered_output(low->second, nodes_by_name, lowered_nodes),
                       maximum->input("Vector2"));
      }
      if (const auto high = node.links.find("high"); high != node.links.end()) {
        graph->connect(lowered_output(high->second, nodes_by_name, lowered_nodes),
                       minimum->input("Vector2"));
      }
      graph->connect(maximum->output("Vector"), minimum->input("Vector1"));
      continue;
    }

    if (is_randomfloat(node.nodedef)) {
      ShaderNode *coordinate = lowered_nodes.at(node.name + ".coordinate");
      ShaderNode *floor = lowered_nodes.at(node.name + ".floor");
      ShaderNode *noise = lowered_nodes.at(node.name + ".cellnoise");
      ShaderNode *range = lowered_nodes.at(node.name);
      if (const auto input = node.links.find("in"); input != node.links.end()) {
        ShaderOutput *source = lowered_output(input->second, nodes_by_name, lowered_nodes);
        if (node.nodedef == randomfloat_float_id) {
          ShaderNode *scale = lowered_nodes.at(node.name + ".scale_input");
          graph->connect(source, scale->input("Value1"));
          graph->connect(scale->output("Value"), coordinate->input("X"));
        }
        else {
          graph->connect(source, coordinate->input("X"));
        }
      }
      else if (node.nodedef == randomfloat_float_id) {
        graph->connect(lowered_nodes.at(node.name + ".scale_input")->output("Value"),
                       coordinate->input("X"));
      }
      graph->connect(coordinate->output("Vector"), floor->input("Vector1"));
      graph->connect(floor->output("Vector"), noise->input("Vector"));
      graph->connect(noise->output("Value"), range->input("Value"));
      for (const auto &[name, socket] : {std::pair{"min", "To Min"}, std::pair{"max", "To Max"}}) {
        if (const auto link = node.links.find(name); link != node.links.end()) {
          graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                         range->input(socket));
        }
      }
      continue;
    }




    NodeMix unused_mix_type;
    if (color_scalar_mix_type(node.nodedef, &unused_mix_type)) {
      ShaderNode *mix = lowered_nodes.at(node.name);
      ShaderNode *broadcast = lowered_nodes.at(node.name + ".scalar");
      if (const auto color = node.links.find("in1"); color != node.links.end()) {
        graph->connect(lowered_output(color->second, nodes_by_name, lowered_nodes),
                       mix->input("Color1"));
      }
      if (const auto scalar = node.links.find("in2"); scalar != node.links.end()) {
        ShaderOutput *scalar_output = lowered_output(scalar->second, nodes_by_name, lowered_nodes);
        for (const char *channel : {"Red", "Green", "Blue"}) {
          graph->connect(scalar_output, broadcast->input(channel));
        }
      }
      graph->connect(broadcast->output("Color"), mix->input("Color2"));
      continue;
    }
    if (color_mix_type(node.nodedef, &unused_mix_type)) {
      ShaderNode *mix = lowered_nodes.at(node.name);
      const bool is_invert = node.nodedef == invert_color3_id ||
                             node.nodedef == invert_color3fa_id;
      if (node.nodedef == invert_color3fa_id) {
        ShaderNode *broadcast = lowered_nodes.at(node.name + ".scalar");
        if (const auto amount = node.links.find("amount"); amount != node.links.end()) {
          ShaderOutput *output = lowered_output(amount->second, nodes_by_name, lowered_nodes);
          for (const char *channel : {"Red", "Green", "Blue"})
            graph->connect(output, broadcast->input(channel));
        }
        graph->connect(broadcast->output("Color"), mix->input("Color1"));
      }
      else if (const auto first = node.links.find(is_invert ? "amount" : "in1");
               first != node.links.end())
      {
        /* Guarded, matching the `in2` handling directly below. This was an
         * unconditional node.links.at(), which throws std::out_of_range the
         * moment the operand is a LITERAL rather than a connection -- surfacing
         * as an uncaught Microsoft C++ Exception mid-render.
         *
         * validate() was the only thing keeping a literal `in1` away from it,
         * so relaxing validate() to admit literals turned a clean rejection
         * into a crash. Literal operands are folded into the MixNode colour
         * sockets during lowering instead. */
        graph->connect(lowered_output(first->second, nodes_by_name, lowered_nodes),
                       mix->input("Color1"));
      }
      if (const auto input = node.links.find(is_invert ? "in" : "in2"); input != node.links.end())
        graph->connect(lowered_output(input->second, nodes_by_name, lowered_nodes),
                       mix->input("Color2"));
      continue;
    }


    if (color_unary_math_type(node.nodedef, nullptr)) {
      ShaderNode *separate = lowered_nodes.at(node.name + ".separate");
      ShaderNode *combine = lowered_nodes.at(node.name);
      /* Guarded: an unguarded links.at("in") throws std::out_of_range mid-render
       * as soon as validate() admits a literal for this input -- a renderer
       * abort instead of a rejected graph. lower() seeds the literal. */
      if (const auto _in_link = node.links.find("in"); _in_link != node.links.end()) {
        graph->connect(lowered_output(_in_link->second, nodes_by_name, lowered_nodes),
                       separate->input("Color"));
      }
      for (const char *channel : {"Red", "Green", "Blue"}) {
        ShaderNode *math = lowered_nodes.at(node.name + "." + channel);
        graph->connect(separate->output(channel), math->input("Value1"));
        graph->connect(math->output("Value"), combine->input(channel));
      }
      continue;
    }


    if (color_binary_component_math_type(node.nodedef, nullptr)) {
      const bool scalar_second = color_binary_component_math_uses_scalar_second(node.nodedef);
      const bool invert = node.nodedef == invert_color3_id;
      const char *first_name = invert ? "amount" : "in1";
      const char *second_name = invert ? "in" : "in2";
      ShaderNode *first = lowered_nodes.at(node.name + ".first");
      ShaderNode *second = scalar_second ? nullptr : lowered_nodes.at(node.name + ".second");
      ShaderNode *combine = lowered_nodes.at(node.name);
      const bool first_link = node.links.contains(first_name);
      const bool second_link = node.links.contains(second_name);
      if (first_link)
        graph->connect(lowered_output(node.links.at(first_name), nodes_by_name, lowered_nodes),
                       first->input("Color"));
      if (second && second_link)
        graph->connect(lowered_output(node.links.at(second_name), nodes_by_name, lowered_nodes),
                       second->input("Color"));
      for (const char *channel : {"Red", "Green", "Blue"}) {
        ShaderNode *math = lowered_nodes.at(node.name + "." + channel);
        if (first_link)
          graph->connect(first->output(channel), math->input("Value1"));
        if (second && second_link)
          graph->connect(second->output(channel), math->input("Value2"));
        else if (scalar_second && second_link)
          graph->connect(lowered_output(node.links.at(second_name), nodes_by_name, lowered_nodes),
                         math->input("Value2"));
        graph->connect(math->output("Value"), combine->input(channel));
      }
      continue;
    }
    if (node.nodedef == clamp_color3_id || node.nodedef == clamp_color3fa_id) {
      const bool scalar_bounds = node.nodedef == clamp_color3fa_id;
      ShaderNode *input = lowered_nodes.at(node.name + ".input");
      ShaderNode *combine = lowered_nodes.at(node.name);
      if (const auto source = node.links.find("in"); source != node.links.end()) {
        graph->connect(lowered_output(source->second, nodes_by_name, lowered_nodes),
                       input->input("Color"));
      }
      if (!scalar_bounds) {
        for (const char *name : {"low", "high"}) {
          if (node.links.contains(name)) {
            graph->connect(lowered_output(node.links.at(name), nodes_by_name, lowered_nodes),
                           lowered_nodes.at(node.name + "." + name)->input("Color"));
          }
        }
      }
      for (const char *channel : {"Red", "Green", "Blue"}) {
        ShaderNode *minimum = lowered_nodes.at(node.name + "." + channel + ".minimum");
        ShaderNode *maximum = lowered_nodes.at(node.name + "." + channel + ".maximum");
        if (node.links.contains("low")) {
          ShaderOutput *bound = scalar_bounds ?
                                    lowered_output(
                                        node.links.at("low"), nodes_by_name, lowered_nodes) :
                                    lowered_nodes.at(node.name + ".low")->output(channel);
          graph->connect(bound, maximum->input("Value2"));
        }
        if (node.links.contains("high")) {
          ShaderOutput *bound = scalar_bounds ?
                                    lowered_output(
                                        node.links.at("high"), nodes_by_name, lowered_nodes) :
                                    lowered_nodes.at(node.name + ".high")->output(channel);
          graph->connect(bound, minimum->input("Value2"));
        }
        /* Preserve the independent stdlib oracle min(max(in, low), high). */
        graph->connect(input->output(channel), maximum->input("Value1"));
        graph->connect(maximum->output("Value"), minimum->input("Value1"));
        graph->connect(minimum->output("Value"), combine->input(channel));
      }
      continue;
    }
    if (is_safepower_color3(node.nodedef)) {
      const bool scalar_exponent = safepower_color3_uses_scalar_exponent(node.nodedef);
      ShaderNode *first = lowered_nodes.at(node.name + ".first"),
                 *second = scalar_exponent ? nullptr : lowered_nodes.at(node.name + ".second"),
                 *combine = lowered_nodes.at(node.name);
      const bool first_link = node.links.contains("in1"), second_link = node.links.contains("in2");
      if (first_link)
        graph->connect(lowered_output(node.links.at("in1"), nodes_by_name, lowered_nodes),
                       first->input("Color"));
      if (second && second_link)
        graph->connect(lowered_output(node.links.at("in2"), nodes_by_name, lowered_nodes),
                       second->input("Color"));
      for (const char *c : {"Red", "Green", "Blue"}) {
        ShaderNode *abs = lowered_nodes.at(node.name + "." + c + ".abs"),
                   *sign = lowered_nodes.at(node.name + "." + c + ".sign"),
                   *power = lowered_nodes.at(node.name + "." + c + ".power"),
                   *multiply = lowered_nodes.at(node.name + "." + c + ".multiply");
        if (first_link) {
          graph->connect(first->output(c), abs->input("Value1"));
          graph->connect(first->output(c), sign->input("Value1"));
        }
        graph->connect(abs->output("Value"), power->input("Value1"));
        if (second_link)
          graph->connect(scalar_exponent ?
                             lowered_output(node.links.at("in2"), nodes_by_name, lowered_nodes) :
                             second->output(c),
                         power->input("Value2"));
        graph->connect(sign->output("Value"), multiply->input("Value1"));
        graph->connect(power->output("Value"), multiply->input("Value2"));
        graph->connect(multiply->output("Value"), combine->input(c));
      }
      continue;
    }

    if (is_vector4_math_or_clamp(node.nodedef)) {
      if (vector4_unary_math_type(node.nodedef, nullptr)) {
        ShaderNode *input = lowered_nodes.at(node.name + ".input");
        ShaderNode *combine = lowered_nodes.at(node.name);
        ShaderOutput *linked_w = nullptr;
        if (const auto source = node.links.find("in"); source != node.links.end()) {
          graph->connect(lowered_output(source->second, nodes_by_name, lowered_nodes),
                         input->input("Vector"));
          linked_w = lowered_vector4_w_output(source->second, nodes_by_name, lowered_nodes);
        }
        for (const char *channel : {"X", "Y", "Z", "W"}) {
          ShaderNode *math = lowered_nodes.at(node.name +
                                              (channel[0] == 'W' ? ".W" : "." + string(channel)));
          if (channel[0] == 'W') {
            if (linked_w) {
              graph->connect(linked_w, math->input("Value1"));
            }
            continue;
          }
          if (node.links.find("in") != node.links.end()) {
            graph->connect(input->output(channel), math->input("Value1"));
          }
          graph->connect(math->output("Value"), combine->input(channel));
        }
        continue;
      }

      const bool clamp = node.nodedef == clamp_vector4_id || node.nodedef == clamp_vector4fa_id;
      const bool atan2_math = vector4_atan2_type(node.nodedef, nullptr);
      bool scalar_amount = false;
      const bool invert_math = vector4_invert_type(node.nodedef, &scalar_amount);
      const bool safepower_math = is_safepower_vector4(node.nodedef);
      const bool scalar_second = vector4_math_uses_scalar_second(node.nodedef) ||
                                 safepower_vector4_uses_scalar_second(node.nodedef);
      if (clamp) {
        const bool scalar_clamp = node.nodedef == clamp_vector4fa_id;
        ShaderNode *minimum = lowered_nodes.at(node.name + ".minimum");
        ShaderNode *maximum = lowered_nodes.at(node.name);
        ShaderNode *w_minimum = lowered_nodes.at(node.name + ".W.minimum");
        ShaderNode *w_maximum = lowered_nodes.at(node.name + ".W");
        if (const auto low = node.links.find("low"); low != node.links.end()) {
          if (scalar_clamp) {
            ShaderOutput *value = lowered_output(low->second, nodes_by_name, lowered_nodes);
            ShaderNode *broadcast = lowered_nodes.at(node.name + ".low.broadcast");
            graph->connect(value, broadcast->input("X"));
            graph->connect(value, broadcast->input("Y"));
            graph->connect(value, broadcast->input("Z"));
            graph->connect(broadcast->output("Vector"), maximum->input("Vector2"));
            graph->connect(value, w_maximum->input("Value2"));
          }
          else {
            graph->connect(lowered_output(low->second, nodes_by_name, lowered_nodes),
                           maximum->input("Vector2"));
            graph->connect(lowered_vector4_w_output(low->second, nodes_by_name, lowered_nodes),
                           w_maximum->input("Value2"));
          }
        }
        if (const auto high = node.links.find("high"); high != node.links.end()) {
          if (scalar_clamp) {
            ShaderOutput *value = lowered_output(high->second, nodes_by_name, lowered_nodes);
            ShaderNode *broadcast = lowered_nodes.at(node.name + ".high.broadcast");
            graph->connect(value, broadcast->input("X"));
            graph->connect(value, broadcast->input("Y"));
            graph->connect(value, broadcast->input("Z"));
            graph->connect(broadcast->output("Vector"), minimum->input("Vector2"));
            graph->connect(value, w_minimum->input("Value2"));
          }
          else {
            graph->connect(lowered_output(high->second, nodes_by_name, lowered_nodes),
                           minimum->input("Vector2"));
            graph->connect(lowered_vector4_w_output(high->second, nodes_by_name, lowered_nodes),
                           w_minimum->input("Value2"));
          }
        }
        if (const auto input = node.links.find("in"); input != node.links.end()) {
          graph->connect(lowered_output(input->second, nodes_by_name, lowered_nodes),
                         minimum->input("Vector1"));
          graph->connect(lowered_vector4_w_output(input->second, nodes_by_name, lowered_nodes),
                         w_minimum->input("Value1"));
        }
        graph->connect(minimum->output("Vector"), maximum->input("Vector1"));
        graph->connect(w_minimum->output("Value"), w_maximum->input("Value1"));
      }
      else if (atan2_math) {
        ShaderNode *separate_y = lowered_nodes.at(node.name + ".iny.separate");
        ShaderNode *separate_x = lowered_nodes.at(node.name + ".inx.separate");
        ShaderNode *combine = lowered_nodes.at(node.name);
        ShaderOutput *linked_y_w = nullptr;
        ShaderOutput *linked_x_w = nullptr;
        if (const auto input = node.links.find("iny"); input != node.links.end()) {
          graph->connect(lowered_output(input->second, nodes_by_name, lowered_nodes),
                         separate_y->input("Vector"));
          linked_y_w = lowered_vector4_w_output(input->second, nodes_by_name, lowered_nodes);
        }
        if (const auto input = node.links.find("inx"); input != node.links.end()) {
          graph->connect(lowered_output(input->second, nodes_by_name, lowered_nodes),
                         separate_x->input("Vector"));
          linked_x_w = lowered_vector4_w_output(input->second, nodes_by_name, lowered_nodes);
        }
        for (const char *channel : {"X", "Y", "Z", "W"}) {
          ShaderNode *math = lowered_nodes.at(node.name +
                                              (channel[0] == 'W' ? ".W" : "." + string(channel)));
          if (channel[0] == 'W') {
            if (linked_y_w) {
              graph->connect(linked_y_w, math->input("Value1"));
            }
            if (linked_x_w) {
              graph->connect(linked_x_w, math->input("Value2"));
            }
          }
          else {
            if (node.links.contains("iny")) {
              graph->connect(separate_y->output(channel), math->input("Value1"));
            }
            if (node.links.contains("inx")) {
              graph->connect(separate_x->output(channel), math->input("Value2"));
            }
            graph->connect(math->output("Value"), combine->input(channel));
          }
        }
      }
      else if (invert_math) {
        ShaderNode *separate_input = lowered_nodes.at(node.name + ".input");
        ShaderNode *combine = lowered_nodes.at(node.name);
        ShaderNode *separate_amount = scalar_amount ? nullptr :
                                                      lowered_nodes.at(node.name + ".amount");
        ShaderOutput *linked_w = nullptr;
        ShaderOutput *linked_amount_w = nullptr;
        if (const auto input = node.links.find("in"); input != node.links.end()) {
          graph->connect(lowered_output(input->second, nodes_by_name, lowered_nodes),
                         separate_input->input("Vector"));
          linked_w = lowered_vector4_w_output(input->second, nodes_by_name, lowered_nodes);
        }
        if (const auto amount = node.links.find("amount"); amount != node.links.end()) {
          if (scalar_amount) {
            ShaderOutput *value = lowered_output(amount->second, nodes_by_name, lowered_nodes);
            for (const char *channel : {"X", "Y", "Z", "W"}) {
              graph->connect(
                  value,
                  lowered_nodes.at(node.name + (channel[0] == 'W' ? ".W" : "." + string(channel)))
                      ->input("Value1"));
            }
          }
          else {
            graph->connect(lowered_output(amount->second, nodes_by_name, lowered_nodes),
                           separate_amount->input("Vector"));
            linked_amount_w = lowered_vector4_w_output(
                amount->second, nodes_by_name, lowered_nodes);
          }
        }
        for (const char *channel : {"X", "Y", "Z", "W"}) {
          ShaderNode *math = lowered_nodes.at(node.name +
                                              (channel[0] == 'W' ? ".W" : "." + string(channel)));
          if (channel[0] == 'W') {
            if (linked_amount_w) {
              graph->connect(linked_amount_w, math->input("Value1"));
            }
            if (linked_w) {
              graph->connect(linked_w, math->input("Value2"));
            }
          }
          else {
            if (separate_amount && node.links.contains("amount")) {
              graph->connect(separate_amount->output(channel), math->input("Value1"));
            }
            if (node.links.contains("in")) {
              graph->connect(separate_input->output(channel), math->input("Value2"));
            }
            graph->connect(math->output("Value"), combine->input(channel));
          }
        }
      }
      else if (safepower_math) {
        ShaderNode *separate_input = lowered_nodes.at(node.name + ".input");
        ShaderNode *combine = lowered_nodes.at(node.name);
        ShaderNode *separate_exponent = scalar_second ? nullptr :
                                                        lowered_nodes.at(node.name + ".exponent");
        ShaderOutput *linked_w = nullptr;
        ShaderOutput *linked_exponent_w = nullptr;
        if (const auto input = node.links.find("in1"); input != node.links.end()) {
          graph->connect(lowered_output(input->second, nodes_by_name, lowered_nodes),
                         separate_input->input("Vector"));
          linked_w = lowered_vector4_w_output(input->second, nodes_by_name, lowered_nodes);
        }
        if (const auto exponent = node.links.find("in2"); exponent != node.links.end()) {
          if (scalar_second) {
            ShaderOutput *value = lowered_output(exponent->second, nodes_by_name, lowered_nodes);
            for (const char *channel : {"X", "Y", "Z", "W"}) {
              graph->connect(value,
                             lowered_nodes
                                 .at(node.name +
                                     (channel[0] == 'W' ? ".W" : "." + string(channel)) + ".power")
                                 ->input("Value2"));
            }
          }
          else {
            graph->connect(lowered_output(exponent->second, nodes_by_name, lowered_nodes),
                           separate_exponent->input("Vector"));
            linked_exponent_w = lowered_vector4_w_output(
                exponent->second, nodes_by_name, lowered_nodes);
          }
        }
        for (const char *channel : {"X", "Y", "Z", "W"}) {
          const string output_suffix = channel[0] == 'W' ? ".W" : "." + string(channel);
          ShaderNode *absolute = lowered_nodes.at(node.name + output_suffix + ".absolute");
          ShaderNode *power = lowered_nodes.at(node.name + output_suffix + ".power");
          ShaderNode *sign = lowered_nodes.at(node.name + output_suffix + ".sign");
          ShaderNode *result = lowered_nodes.at(node.name + output_suffix);
          if (channel[0] == 'W') {
            if (linked_w) {
              graph->connect(linked_w, absolute->input("Value1"));
              graph->connect(linked_w, sign->input("Value1"));
            }
            if (linked_exponent_w) {
              graph->connect(linked_exponent_w, power->input("Value2"));
            }
          }
          else {
            if (node.links.contains("in1")) {
              graph->connect(separate_input->output(channel), absolute->input("Value1"));
              graph->connect(separate_input->output(channel), sign->input("Value1"));
            }
            if (separate_exponent && node.links.contains("in2")) {
              graph->connect(separate_exponent->output(channel), power->input("Value2"));
            }
            graph->connect(result->output("Value"), combine->input(channel));
          }
          graph->connect(absolute->output("Value"), power->input("Value1"));
          graph->connect(power->output("Value"), result->input("Value1"));
          graph->connect(sign->output("Value"), result->input("Value2"));
        }
      }
      else if (node.nodedef == modulo_vector4_id || node.nodedef == modulo_vector4fa_id) {
        ShaderNode *first = lowered_nodes.at(node.name + ".first");
        ShaderNode *second = scalar_second ? nullptr : lowered_nodes.at(node.name + ".second");
        ShaderNode *combine = lowered_nodes.at(node.name);
        ShaderOutput *first_w = nullptr;
        ShaderOutput *second_w = nullptr;
        if (const auto input = node.links.find("in1"); input != node.links.end()) {
          graph->connect(lowered_output(input->second, nodes_by_name, lowered_nodes),
                         first->input("Vector"));
          first_w = lowered_vector4_w_output(input->second, nodes_by_name, lowered_nodes);
        }
        if (const auto input = node.links.find("in2"); input != node.links.end()) {
          if (scalar_second) {
            ShaderOutput *value = lowered_output(input->second, nodes_by_name, lowered_nodes);
            for (const char *channel : {"X", "Y", "Z", "W"}) {
              graph->connect(
                  value,
                  lowered_nodes.at(node.name + (channel[0] == 'W' ? ".W" : "." + string(channel)))
                      ->input("Value2"));
            }
          }
          else {
            graph->connect(lowered_output(input->second, nodes_by_name, lowered_nodes),
                           second->input("Vector"));
            second_w = lowered_vector4_w_output(input->second, nodes_by_name, lowered_nodes);
          }
        }
        for (const char *channel : {"X", "Y", "Z", "W"}) {
          ShaderNode *math = lowered_nodes.at(node.name +
                                              (channel[0] == 'W' ? ".W" : "." + string(channel)));
          if (channel[0] == 'W') {
            if (first_w) {
              graph->connect(first_w, math->input("Value1"));
            }
            if (second_w) {
              graph->connect(second_w, math->input("Value2"));
            }
          }
          else {
            if (node.links.contains("in1")) {
              graph->connect(first->output(channel), math->input("Value1"));
            }
            if (second && node.links.contains("in2")) {
              graph->connect(second->output(channel), math->input("Value2"));
            }
            graph->connect(math->output("Value"), combine->input(channel));
          }
        }
      }
      else {
        ShaderNode *math = lowered_nodes.at(node.name);
        ShaderNode *w = lowered_nodes.at(node.name + ".W");
        if (const auto input = node.links.find("in1"); input != node.links.end()) {
          graph->connect(lowered_output(input->second, nodes_by_name, lowered_nodes),
                         math->input("Vector1"));
          graph->connect(lowered_vector4_w_output(input->second, nodes_by_name, lowered_nodes),
                         w->input("Value1"));
        }
        if (const auto input = node.links.find("in2"); input != node.links.end()) {
          if (scalar_second) {
            ShaderOutput *value = lowered_output(input->second, nodes_by_name, lowered_nodes);
            graph->connect(value, math->input("Vector2"));
            graph->connect(value, w->input("Value2"));
          }
          else {
            graph->connect(lowered_output(input->second, nodes_by_name, lowered_nodes),
                           math->input("Vector2"));
            graph->connect(lowered_vector4_w_output(input->second, nodes_by_name, lowered_nodes),
                           w->input("Value2"));
          }
        }
      }
      continue;
    }










    if (node.nodedef == roughness_anisotropy_id || node.nodedef == glossiness_anisotropy_id) {
      /* Wires the chain built above -- see roughness_anisotropy_id's
       * declaration comment for the real formula/citation. */
      const bool is_glossiness = node.nodedef == glossiness_anisotropy_id;
      const char *first_name = is_glossiness ? "glossiness" : "roughness";
      ShaderNode *roughness_sqr_mul = lowered_nodes.at(node.name + ".roughness_sqr.multiply");
      ShaderNode *roughness_sqr = lowered_nodes.at(node.name + ".roughness_sqr");
      ShaderNode *anisotropy_clamped = lowered_nodes.at(node.name + ".anisotropy_clamped");
      ShaderNode *one_minus_anisotropy = lowered_nodes.at(node.name + ".one_minus_anisotropy");
      ShaderNode *aspect = lowered_nodes.at(node.name + ".aspect");
      ShaderNode *x_divide = lowered_nodes.at(node.name + ".x.divide");
      ShaderNode *x_min = lowered_nodes.at(node.name + ".x");
      ShaderNode *y_multiply = lowered_nodes.at(node.name + ".y");
      ShaderNode *combine = lowered_nodes.at(node.name);

      if (is_glossiness) {
        ShaderNode *invert = lowered_nodes.at(node.name + ".invert1");
        if (const auto link = node.links.find(first_name); link != node.links.end()) {
          graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                         invert->input("Value2"));
        }
        graph->connect(invert->output("Value"), roughness_sqr_mul->input("Value1"));
        graph->connect(invert->output("Value"), roughness_sqr_mul->input("Value2"));
      }
      else if (const auto link = node.links.find(first_name); link != node.links.end()) {
        ShaderOutput *roughness = lowered_output(link->second, nodes_by_name, lowered_nodes);
        graph->connect(roughness, roughness_sqr_mul->input("Value1"));
        graph->connect(roughness, roughness_sqr_mul->input("Value2"));
      }
      graph->connect(roughness_sqr_mul->output("Value"), roughness_sqr->input("Value"));

      if (const auto link = node.links.find("anisotropy"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       anisotropy_clamped->input("Value"));
      }
      graph->connect(anisotropy_clamped->output("Result"), one_minus_anisotropy->input("Value2"));
      graph->connect(one_minus_anisotropy->output("Value"), aspect->input("Value1"));
      graph->connect(roughness_sqr->output("Result"), x_divide->input("Value1"));
      graph->connect(aspect->output("Value"), x_divide->input("Value2"));
      graph->connect(x_divide->output("Value"), x_min->input("Value1"));
      graph->connect(roughness_sqr->output("Result"), y_multiply->input("Value1"));
      graph->connect(aspect->output("Value"), y_multiply->input("Value2"));
      graph->connect(x_min->output("Value"), combine->input("X"));
      graph->connect(y_multiply->output("Value"), combine->input("Y"));
      continue;
    }

    if (node.nodedef == open_pbr_anisotropy_id) {
      ShaderNode *aniso_invert = lowered_nodes.at(node.name + ".aniso_invert");
      ShaderNode *aniso_invert_sq = lowered_nodes.at(node.name + ".aniso_invert_sq");
      ShaderNode *denom = lowered_nodes.at(node.name + ".denom");
      ShaderNode *fraction = lowered_nodes.at(node.name + ".fraction");
      ShaderNode *sqrt = lowered_nodes.at(node.name + ".sqrt");
      ShaderNode *rough_sq = lowered_nodes.at(node.name + ".rough_sq");
      ShaderNode *alpha_x = lowered_nodes.at(node.name + ".alpha_x");
      ShaderNode *alpha_y = lowered_nodes.at(node.name + ".alpha_y");
      ShaderNode *combine = lowered_nodes.at(node.name);

      if (const auto link = node.links.find("anisotropy"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       aniso_invert->input("Value2"));
      }
      graph->connect(aniso_invert->output("Value"), aniso_invert_sq->input("Value1"));
      graph->connect(aniso_invert->output("Value"), aniso_invert_sq->input("Value2"));
      graph->connect(aniso_invert_sq->output("Value"), denom->input("Value1"));
      graph->connect(denom->output("Value"), fraction->input("Value2"));
      graph->connect(fraction->output("Value"), sqrt->input("Value1"));

      if (const auto link = node.links.find("roughness"); link != node.links.end()) {
        ShaderOutput *roughness = lowered_output(link->second, nodes_by_name, lowered_nodes);
        graph->connect(roughness, rough_sq->input("Value1"));
        graph->connect(roughness, rough_sq->input("Value2"));
      }
      graph->connect(rough_sq->output("Value"), alpha_x->input("Value1"));
      graph->connect(sqrt->output("Value"), alpha_x->input("Value2"));
      graph->connect(aniso_invert->output("Value"), alpha_y->input("Value1"));
      graph->connect(alpha_x->output("Value"), alpha_y->input("Value2"));
      graph->connect(alpha_x->output("Value"), combine->input("X"));
      graph->connect(alpha_y->output("Value"), combine->input("Y"));
      continue;
    }

    if (node.nodedef == blackbody_id) {
      if (const auto temperature = node.links.find("temperature"); temperature != node.links.end())
      {
        graph->connect(lowered_output(temperature->second, nodes_by_name, lowered_nodes),
                       lowered_nodes.at(node.name)->input("Temperature"));
      }
      continue;
    }

    if (node.nodedef == roughness_dual_id) {
      /* Wires the chain built above -- see roughness_dual_id's declaration
       * comment for the real formula/citation. */
      ShaderNode *separate = lowered_nodes.at(node.name + ".separate");
      ShaderNode *x_sqr = lowered_nodes.at(node.name + ".x.multiply");
      ShaderNode *x_clamp = lowered_nodes.at(node.name + ".x");
      ShaderNode *y_sqr = lowered_nodes.at(node.name + ".y.multiply");
      ShaderNode *y_clamp = lowered_nodes.at(node.name + ".y_clamp");
      ShaderNode *condition = lowered_nodes.at(node.name + ".condition");
      ShaderNode *delta = lowered_nodes.at(node.name + ".y.delta");
      ShaderNode *product = lowered_nodes.at(node.name + ".y.product");
      ShaderNode *y_select = lowered_nodes.at(node.name + ".y");
      ShaderNode *combine = lowered_nodes.at(node.name);

      if (const auto link = node.links.find("roughness"); link != node.links.end()) {
        ShaderOutput *roughness = lowered_output(link->second, nodes_by_name, lowered_nodes);
        graph->connect(roughness, separate->input("Vector"));
        graph->connect(separate->output("X"), x_sqr->input("Value1"));
        graph->connect(separate->output("X"), x_sqr->input("Value2"));
        graph->connect(separate->output("Y"), y_sqr->input("Value1"));
        graph->connect(separate->output("Y"), y_sqr->input("Value2"));
        graph->connect(separate->output("Y"), condition->input("Value1"));
      }

      graph->connect(x_sqr->output("Value"), x_clamp->input("Value"));
      graph->connect(y_sqr->output("Value"), y_clamp->input("Value"));
      graph->connect(x_clamp->output("Result"), delta->input("Value1"));
      graph->connect(y_clamp->output("Result"), delta->input("Value2"));
      graph->connect(condition->output("Value"), product->input("Value1"));
      graph->connect(delta->output("Value"), product->input("Value2"));
      graph->connect(product->output("Value"), y_select->input("Value1"));
      graph->connect(y_clamp->output("Result"), y_select->input("Value2"));
      graph->connect(x_clamp->output("Result"), combine->input("X"));
      graph->connect(y_select->output("Value"), combine->input("Y"));
      continue;
    }





    if (node.nodedef == normalmap_float_id || node.nodedef == normalmap_vector2_id) {
      ShaderNode *normalmap = lowered_nodes.at(node.name);
      if (const auto input = node.links.find("in"); input != node.links.end()) {
        ShaderOutput *source = lowered_output(input->second, nodes_by_name, lowered_nodes);
        if (normalmap_scale_nodes.contains(node.name)) {
          const NormalMapScaleNodes &helpers = normalmap_scale_nodes.at(node.name);
          auto *scaled = helpers.scaled;
          auto *presence = helpers.presence;
          auto *nonblack = helpers.nonblack;
          auto *guard = helpers.guard;
          const auto scale_link = node.links.find("scale");
          if (helpers.centered && scale_link != node.links.end()) {
            /* Batch 43: runtime float scale. */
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
      continue;
    }
    if (node.nodedef == heighttonormal_vector3_id && node.links.contains("in")) {
      if (nodes_by_name.at(node.links.at("in").source_node)->nodedef == constant_float_id) {
        continue; /* Exact flat result already created; no derivative sockets. */
      }
      ShaderNode *height = lowered_nodes.at(node.name);
      graph->connect(lowered_output(node.links.at("in"), nodes_by_name, lowered_nodes),
                     height->input("Height"));
      graph->connect(lowered_output(node.links.at("texcoord"), nodes_by_name, lowered_nodes),
                     height->input("Texcoord"));
      if (const auto scale = node.links.find("scale"); scale != node.links.end()) {
        graph->connect(lowered_output(scale->second, nodes_by_name, lowered_nodes),
                       height->input("Scale"));
      }
      continue;
    }
    NodeVectorMathType vector_type;
    if (vector_math_type(node.nodedef, &vector_type)) {
      ShaderNode *math = lowered_nodes.at(node.name);
      const char *first = vector_math_is_unary(node.nodedef) ? "in" : "in1";
      if (const auto input = node.links.find(first); input != node.links.end()) {
        graph->connect(lowered_output(input->second, nodes_by_name, lowered_nodes),
                       math->input("Vector1"));
      }
      if (const auto input = node.links.find("in2"); input != node.links.end()) {
        ShaderOutput *output = lowered_output(input->second, nodes_by_name, lowered_nodes);
        if (vector_math_uses_scalar_broadcast_second(node.nodedef)) {
          ShaderNode *broadcast = lowered_nodes.at(node.name + ".broadcast");
          graph->connect(output, broadcast->input("X"));
          graph->connect(output, broadcast->input("Y"));
          graph->connect(output, broadcast->input("Z"));
          graph->connect(broadcast->output("Vector"), math->input("Vector2"));
        }
        else {
          graph->connect(
              output,
              math->input(vector_math_uses_scalar_second(node.nodedef) ? "Scale" : "Vector2"));
        }
      }
      if (node.nodedef == "ND_refract_vector3") {
        if (const auto input = node.links.find("scale"); input != node.links.end()) {
          graph->connect(lowered_output(input->second, nodes_by_name, lowered_nodes),
                         math->input("Scale"));
        }
      }
      continue;
    }
    if (vector2_math_type(node.nodedef, &vector_type)) {
      const bool returns_float = vector2_math_returns_float(node.nodedef);
      ShaderNode *math = returns_float ? lowered_nodes.at(node.name) :
                                         lowered_nodes.at(node.name + ".vector2.math");
      const char *first_name = vector2_math_is_unary(node.nodedef) ? "in" : "in1";
      if (const auto input = node.links.find(first_name); input != node.links.end()) {
        ShaderOutput *output = lowered_output(input->second, nodes_by_name, lowered_nodes);
        if (node.nodedef == "ND_normalize_vector2") {
          graph->connect(output,
                         lowered_nodes.at(node.name + ".normalize.source")->input("Vector"));
        }
        else {
          graph->connect(output, math->input("Vector1"));
        }
      }
      if (const auto input = node.links.find("in2"); input != node.links.end()) {
        ShaderOutput *output = lowered_output(input->second, nodes_by_name, lowered_nodes);
        if (vector2_math_uses_scalar_broadcast_second(node.nodedef)) {
          ShaderNode *broadcast = lowered_nodes.at(node.name + ".broadcast");
          graph->connect(output, broadcast->input("X"));
          graph->connect(output, broadcast->input("Y"));
          graph->connect(broadcast->output("Vector"), math->input("Vector2"));
        }
        else {
          graph->connect(
              output,
              math->input(vector2_math_uses_scalar_second(node.nodedef) ? "Scale" : "Vector2"));
        }
      }
      if (!returns_float) {
        ShaderNode *separate = lowered_nodes.at(node.name + ".vector2.separate");
        ShaderNode *combine = lowered_nodes.at(node.name);
        graph->connect(math->output("Vector"), separate->input("Vector"));
        graph->connect(separate->output("X"), combine->input("X"));
        graph->connect(separate->output("Y"), combine->input("Y"));
      }
      continue;
    }

    if (is_safepower_vector2(node.nodedef)) {
      const bool scalar_second = safepower_vector2_uses_scalar_second(node.nodedef);
      ShaderNode *first = lowered_nodes.at(node.name + ".first");
      ShaderNode *second = scalar_second ? nullptr : lowered_nodes.at(node.name + ".second");
      ShaderNode *combine = lowered_nodes.at(node.name);
      const auto first_link = node.links.find("in1");
      const auto second_link = node.links.find("in2");
      if (first_link != node.links.end()) {
        graph->connect(lowered_output(first_link->second, nodes_by_name, lowered_nodes),
                       first->input("Vector"));
      }
      if (second && second_link != node.links.end()) {
        graph->connect(lowered_output(second_link->second, nodes_by_name, lowered_nodes),
                       second->input("Vector"));
      }
      for (const char *channel : {"X", "Y"}) {
        ShaderNode *absolute = lowered_nodes.at(node.name + "." + channel + ".abs");
        ShaderNode *sign = lowered_nodes.at(node.name + "." + channel + ".sign");
        ShaderNode *power = lowered_nodes.at(node.name + "." + channel + ".power");
        ShaderNode *multiply = lowered_nodes.at(node.name + "." + channel + ".multiply");
        if (first_link != node.links.end()) {
          graph->connect(first->output(channel), absolute->input("Value1"));
          graph->connect(first->output(channel), sign->input("Value1"));
        }
        graph->connect(absolute->output("Value"), power->input("Value1"));
        if (second && second_link != node.links.end()) {
          graph->connect(second->output(channel), power->input("Value2"));
        }
        else if (!second && second_link != node.links.end()) {
          graph->connect(lowered_output(second_link->second, nodes_by_name, lowered_nodes),
                         power->input("Value2"));
        }
        graph->connect(sign->output("Value"), multiply->input("Value1"));
        graph->connect(power->output("Value"), multiply->input("Value2"));
        graph->connect(multiply->output("Value"), combine->input(channel));
      }
      continue;
    }

    if (vector2_binary_component_math_type(node.nodedef, nullptr)) {
      const bool scalar_second = vector2_binary_component_math_uses_scalar_second(node.nodedef);
      ShaderNode *first = lowered_nodes.at(node.name + ".first");
      ShaderNode *combine = lowered_nodes.at(node.name);
      if (const auto input = node.links.find("in1"); input != node.links.end()) {
        graph->connect(lowered_output(input->second, nodes_by_name, lowered_nodes),
                       first->input("Vector"));
      }
      ShaderNode *second = scalar_second ? nullptr : lowered_nodes.at(node.name + ".second");
      if (second) {
        if (const auto input = node.links.find("in2"); input != node.links.end()) {
          graph->connect(lowered_output(input->second, nodes_by_name, lowered_nodes),
                         second->input("Vector"));
        }
      }
      /* Only wire a Separate output into the math node when that operand was
       * actually a LINK. A connected Cycles input ignores its default value, so
       * connecting unconditionally silently discarded the literal that lower()
       * had just seeded via set_value1/set_value2 -- and `first` has nothing
       * feeding it in the literal case, so it emitted 0.
       *
       * Measured on ND_max_vector2FA: max([2.4, -0.3], 1.1) returned
       * [1.1, 1.1] -- i.e. max(0, 1.1) per component. Sample 0 passed only by
       * coincidence, because its expected answer happened to be uniform, which
       * is why this read as "computes a wrong value" rather than "ignores an
       * operand". */
      const bool first_linked = node.links.find("in1") != node.links.end();
      const bool second_linked = node.links.find("in2") != node.links.end();
      for (const char *channel : {"X", "Y"}) {
        ShaderNode *math = lowered_nodes.at(node.name + "." + channel);
        if (first_linked)
          graph->connect(first->output(channel), math->input("Value1"));
        if (second && second_linked)
          graph->connect(second->output(channel), math->input("Value2"));
        else if (!second && second_linked) {
          graph->connect(lowered_output(node.links.at("in2"), nodes_by_name, lowered_nodes),
                         math->input("Value2"));
        }
        graph->connect(math->output("Value"), combine->input(channel));
      }
      continue;
    }

    if (is_safepower_vector3(node.nodedef)) {
      const bool scalar_second = safepower_vector3_uses_scalar_second(node.nodedef);
      ShaderNode *first = lowered_nodes.at(node.name + ".first");
      ShaderNode *second = scalar_second ? nullptr : lowered_nodes.at(node.name + ".second");
      ShaderNode *combine = lowered_nodes.at(node.name);
      const auto first_link = node.links.find("in1");
      const auto second_link = node.links.find("in2");
      if (first_link != node.links.end()) {
        graph->connect(lowered_output(first_link->second, nodes_by_name, lowered_nodes),
                       first->input("Vector"));
      }
      if (second && second_link != node.links.end()) {
        graph->connect(lowered_output(second_link->second, nodes_by_name, lowered_nodes),
                       second->input("Vector"));
      }
      for (const char *channel : {"X", "Y", "Z"}) {
        ShaderNode *absolute = lowered_nodes.at(node.name + "." + channel + ".abs");
        ShaderNode *sign = lowered_nodes.at(node.name + "." + channel + ".sign");
        ShaderNode *power = lowered_nodes.at(node.name + "." + channel + ".power");
        ShaderNode *multiply = lowered_nodes.at(node.name + "." + channel + ".multiply");
        if (first_link != node.links.end()) {
          graph->connect(first->output(channel), absolute->input("Value1"));
          graph->connect(first->output(channel), sign->input("Value1"));
        }
        graph->connect(absolute->output("Value"), power->input("Value1"));
        if (second && second_link != node.links.end()) {
          graph->connect(second->output(channel), power->input("Value2"));
        }
        else if (!second && second_link != node.links.end()) {
          graph->connect(lowered_output(second_link->second, nodes_by_name, lowered_nodes),
                         power->input("Value2"));
        }
        graph->connect(sign->output("Value"), multiply->input("Value1"));
        graph->connect(power->output("Value"), multiply->input("Value2"));
        graph->connect(multiply->output("Value"), combine->input(channel));
      }
      continue;
    }

    if (vector3_binary_component_math_type(node.nodedef, nullptr)) {
      const bool scalar_second = vector3_binary_component_math_uses_scalar_second(node.nodedef);
      ShaderNode *first = lowered_nodes.at(node.name + ".first");
      ShaderNode *combine = lowered_nodes.at(node.name);
      if (const auto input = node.links.find("in1"); input != node.links.end()) {
        graph->connect(lowered_output(input->second, nodes_by_name, lowered_nodes),
                       first->input("Vector"));
      }
      ShaderNode *second = scalar_second ? nullptr : lowered_nodes.at(node.name + ".second");
      if (second) {
        if (const auto input = node.links.find("in2"); input != node.links.end()) {
          graph->connect(lowered_output(input->second, nodes_by_name, lowered_nodes),
                         second->input("Vector"));
        }
      }
      /* Same defect as the vector2 family: wire a Separate output into the math
       * node ONLY when that operand was a link. A connected Cycles input ignores
       * its default, so connecting unconditionally discarded the literal lower()
       * seeded with set_value1/set_value2, and nothing feeds `first` in the
       * literal case, so it emitted 0. */
      const bool first_linked = node.links.find("in1") != node.links.end();
      const bool second_linked = node.links.find("in2") != node.links.end();
      for (const char *channel : {"X", "Y", "Z"}) {
        ShaderNode *math = lowered_nodes.at(node.name + "." + channel);
        if (first_linked)
          graph->connect(first->output(channel), math->input("Value1"));
        if (second && second_linked)
          graph->connect(second->output(channel), math->input("Value2"));
        else if (!second && second_linked) {
          graph->connect(lowered_output(node.links.at("in2"), nodes_by_name, lowered_nodes),
                         math->input("Value2"));
        }
        graph->connect(math->output("Value"), combine->input(channel));
      }
      continue;
    }

    if (bool scalar_amount; vector2_invert_type(node.nodedef, &scalar_amount)) {
      ShaderNode *input = lowered_nodes.at(node.name + ".in.separate");
      ShaderNode *amount = scalar_amount ? nullptr :
                                           lowered_nodes.at(node.name + ".amount.separate");
      ShaderNode *combine = lowered_nodes.at(node.name);
      if (const auto link = node.links.find("in"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       input->input("Vector"));
      }
      if (amount) {
        if (const auto link = node.links.find("amount"); link != node.links.end()) {
          graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                         amount->input("Vector"));
        }
      }
      const bool input_linked = node.links.find("in") != node.links.end();
      const bool amount_linked = node.links.find("amount") != node.links.end();
      for (const char *channel : {"X", "Y"}) {
        ShaderNode *subtract = lowered_nodes.at(node.name + "." + channel);
        if (amount && amount_linked)
          graph->connect(amount->output(channel), subtract->input("Value1"));
        else if (!amount && amount_linked)
          graph->connect(lowered_output(node.links.at("amount"), nodes_by_name, lowered_nodes),
                         subtract->input("Value1"));
        if (input_linked)
          graph->connect(input->output(channel), subtract->input("Value2"));
        graph->connect(subtract->output("Value"), combine->input(channel));
      }
      continue;
    }

    if (bool scalar_amount; vector3_invert_type(node.nodedef, &scalar_amount)) {
      ShaderNode *input = lowered_nodes.at(node.name + ".in.separate");
      ShaderNode *amount = scalar_amount ? nullptr :
                                           lowered_nodes.at(node.name + ".amount.separate");
      ShaderNode *combine = lowered_nodes.at(node.name);
      if (const auto link = node.links.find("in"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       input->input("Vector"));
      }
      if (amount) {
        if (const auto link = node.links.find("amount"); link != node.links.end()) {
          graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                         amount->input("Vector"));
        }
      }
      const bool input_linked = node.links.find("in") != node.links.end();
      const bool amount_linked = node.links.find("amount") != node.links.end();
      for (const char *channel : {"X", "Y", "Z"}) {
        ShaderNode *subtract = lowered_nodes.at(node.name + "." + channel);
        if (amount && amount_linked)
          graph->connect(amount->output(channel), subtract->input("Value1"));
        else if (!amount && amount_linked)
          graph->connect(lowered_output(node.links.at("amount"), nodes_by_name, lowered_nodes),
                         subtract->input("Value1"));
        if (input_linked)
          graph->connect(input->output(channel), subtract->input("Value2"));
        graph->connect(subtract->output("Value"), combine->input(channel));
      }
      continue;
    }



    if (vector2_domain_math_type(node.nodedef, nullptr)) {
      ShaderNode *separate = lowered_nodes.at(node.name + ".separate");
      ShaderNode *combine = lowered_nodes.at(node.name);
      if (const auto input = node.links.find("in"); input != node.links.end()) {
        graph->connect(lowered_output(input->second, nodes_by_name, lowered_nodes),
                       separate->input("Vector"));
        for (const char *channel : {"X", "Y"}) {
          ShaderNode *math = lowered_nodes.at(node.name + "." + channel);
          graph->connect(separate->output(channel), math->input("Value1"));
          graph->connect(math->output("Value"), combine->input(channel));
        }
      }
      else {
        for (const char *channel : {"X", "Y"}) {
          ShaderNode *math = lowered_nodes.at(node.name + "." + channel);
          graph->connect(math->output("Value"), combine->input(channel));
        }
      }
      continue;
    }

    if (vector3_domain_math_type(node.nodedef, nullptr)) {
      ShaderNode *separate = lowered_nodes.at(node.name + ".separate");
      ShaderNode *combine = lowered_nodes.at(node.name);
      if (const auto input = node.links.find("in"); input != node.links.end()) {
        graph->connect(lowered_output(input->second, nodes_by_name, lowered_nodes),
                       separate->input("Vector"));
        for (const char *channel : {"X", "Y", "Z"}) {
          ShaderNode *math = lowered_nodes.at(node.name + "." + channel);
          graph->connect(separate->output(channel), math->input("Value1"));
          graph->connect(math->output("Value"), combine->input(channel));
        }
      }
      else {
        for (const char *channel : {"X", "Y", "Z"}) {
          ShaderNode *math = lowered_nodes.at(node.name + "." + channel);
          graph->connect(math->output("Value"), combine->input(channel));
        }
      }
      continue;
    }

    if (vector2_atan2_type(node.nodedef, nullptr)) {
      ShaderNode *separate_y = lowered_nodes.at(node.name + ".iny.separate");
      ShaderNode *separate_x = lowered_nodes.at(node.name + ".inx.separate");
      ShaderNode *combine = lowered_nodes.at(node.name);
      if (const auto iny = node.links.find("iny"); iny != node.links.end()) {
        graph->connect(lowered_output(iny->second, nodes_by_name, lowered_nodes),
                       separate_y->input("Vector"));
      }
      if (const auto inx = node.links.find("inx"); inx != node.links.end()) {
        graph->connect(lowered_output(inx->second, nodes_by_name, lowered_nodes),
                       separate_x->input("Vector"));
      }
      for (const char *channel : {"X", "Y"}) {
        ShaderNode *math = lowered_nodes.at(node.name + "." + channel);
        if (node.links.find("iny") != node.links.end()) {
          graph->connect(separate_y->output(channel), math->input("Value1"));
        }
        if (node.links.find("inx") != node.links.end()) {
          graph->connect(separate_x->output(channel), math->input("Value2"));
        }
        graph->connect(math->output("Value"), combine->input(channel));
      }
      continue;
    }

    if (vector3_atan2_type(node.nodedef, nullptr)) {
      ShaderNode *separate_y = lowered_nodes.at(node.name + ".iny.separate");
      ShaderNode *separate_x = lowered_nodes.at(node.name + ".inx.separate");
      ShaderNode *combine = lowered_nodes.at(node.name);
      if (const auto iny = node.links.find("iny"); iny != node.links.end()) {
        graph->connect(lowered_output(iny->second, nodes_by_name, lowered_nodes),
                       separate_y->input("Vector"));
      }
      if (const auto inx = node.links.find("inx"); inx != node.links.end()) {
        graph->connect(lowered_output(inx->second, nodes_by_name, lowered_nodes),
                       separate_x->input("Vector"));
      }
      for (const char *channel : {"X", "Y", "Z"}) {
        ShaderNode *math = lowered_nodes.at(node.name + "." + channel);
        if (node.links.find("iny") != node.links.end()) {
          graph->connect(separate_y->output(channel), math->input("Value1"));
        }
        if (node.links.find("inx") != node.links.end()) {
          graph->connect(separate_x->output(channel), math->input("Value2"));
        }
        graph->connect(math->output("Value"), combine->input(channel));
      }
      continue;
    }

    if (node.nodedef == standard_surface_id) {
      ShaderNode *surface_node = standard_surface_bases.at(node.name);
      const auto connect_if_linked = [&](const char *input, const char *socket) {
        if (const auto link = node.links.find(input); link != node.links.end()) {
          graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                         surface_node->input(socket));
        }
      };
      const float coat_affect_color = node.inputs.contains("coat_affect_color") ?
                                          node.inputs.at("coat_affect_color") :
                                          0.0f;
      const float coat = node.inputs.contains("coat") ? node.inputs.at("coat") : 0.0f;
      if (coat_affect_color != 0.0f) {
        /* standard_surface.mtlx darkens the diffuse base with
         * pow(max(base_color, 0), 1 + clamp(coat, 0, 1) * coat_affect_color). */
        VectorMathNode *maximum = graph->create_node<VectorMathNode>();
        maximum->name = node.name + ".coat_affect_color.maximum";
        maximum->set_math_type(NODE_VECTOR_MATH_MAXIMUM);
        maximum->set_vector1(
            node.color3_inputs.contains("base_color") ?
                node.color3_inputs.at("base_color") :
                static_cast<PrincipledBsdfNode *>(surface_node)->get_base_color());
        maximum->set_vector2(zero_float3());
        if (const auto link = node.links.find("base_color"); link != node.links.end()) {
          graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                         maximum->input("Vector1"));
        }
        VectorMathNode *power = graph->create_node<VectorMathNode>();
        power->name = node.name + ".coat_affect_color.power";
        power->set_math_type(NODE_VECTOR_MATH_POWER);
        power->set_vector2(make_float3(1.0f + std::clamp(coat, 0.0f, 1.0f) * coat_affect_color));
        graph->connect(maximum->output("Vector"), power->input("Vector1"));
        graph->connect(power->output("Vector"), surface_node->input("Base Color"));
      }
      else {
        connect_if_linked("base_color", "Base Color");
      }
      connect_if_linked("metalness", "Metallic");
      connect_if_linked("diffuse_roughness", "Diffuse Roughness");
      connect_if_linked("specular_color", "Specular Tint");
      connect_if_linked("specular_anisotropy", "Anisotropic");
      connect_if_linked("specular_rotation", "Anisotropic Rotation");
      connect_if_linked("subsurface", "Subsurface Weight");
      connect_if_linked("subsurface_color", "Subsurface Color");
      connect_if_linked("subsurface_radius", "Subsurface Radius");
      connect_if_linked("subsurface_scale", "Subsurface Scale");
      connect_if_linked("subsurface_anisotropy", "Subsurface Anisotropy");
      connect_if_linked("emission", "Emission Strength");
      connect_if_linked("emission_color", "Emission Color");
      connect_if_linked("normal", "Normal");
      connect_if_linked("tangent", "Tangent");
      connect_if_linked("base", "Base Weight");
      if (const auto specular = node.links.find("specular"); specular != node.links.end()) {
        MathNode *scale = graph->create_node<MathNode>();
        scale->name = node.name + ".specular_scale";
        scale->set_math_type(NODE_MATH_MULTIPLY);
        scale->set_value2(0.5f);
        graph->connect(lowered_output(specular->second, nodes_by_name, lowered_nodes),
                       scale->input("Value1"));
        graph->connect(scale->output("Value"), surface_node->input("Specular IOR Level"));
      }
      if (const auto opacity = node.links.find("opacity"); opacity != node.links.end()) {
        SeparateColorNode *separate = graph->create_node<SeparateColorNode>();
        separate->name = node.name + ".opacity_luminance.separate";
        separate->set_color_type(NODE_COMBSEP_COLOR_RGB);
        CombineXYZNode *rgb = graph->create_node<CombineXYZNode>();
        rgb->name = node.name + ".opacity_luminance.rgb";
        CombineXYZNode *coefficients = graph->create_node<CombineXYZNode>();
        coefficients->name = node.name + ".opacity_luminance.coefficients";
        coefficients->set_x(0.2126f);
        coefficients->set_y(0.7152f);
        coefficients->set_z(0.0722f);
        VectorMathNode *dot = graph->create_node<VectorMathNode>();
        dot->name = node.name + ".opacity_luminance";
        dot->set_math_type(NODE_VECTOR_MATH_DOT_PRODUCT);
        graph->connect(lowered_output(opacity->second, nodes_by_name, lowered_nodes),
                       separate->input("Color"));
        graph->connect(separate->output("Red"), rgb->input("X"));
        graph->connect(separate->output("Green"), rgb->input("Y"));
        graph->connect(separate->output("Blue"), rgb->input("Z"));
        graph->connect(rgb->output("Vector"), dot->input("Vector1"));
        graph->connect(coefficients->output("Vector"), dot->input("Vector2"));
        graph->connect(dot->output("Value"), surface_node->input("Alpha"));
      }

      /* Leaf lobe weights multiply color. SurfaceMixWeight is reserved for the incoming
       * closure weight assembled by transform_multi_closure(), which adds to stored values. */
      const auto connect_weighted_lobe_color =
          [&](BsdfNode *leaf, const char *weight_name, const char *color_name) {
            const float weight = node.inputs.contains(weight_name) ? node.inputs.at(weight_name) :
                                                                     0.0f;
            const auto weight_link = node.links.find(weight_name);
            const auto color_link = node.links.find(color_name);
            if (weight_link == node.links.end() && color_link == node.links.end()) {
              leaf->set_color(leaf->get_color() * weight);
              return;
            }
            VectorMathNode *scale = graph->create_node<VectorMathNode>();
            scale->name = node.name + "." + weight_name + "_weighted_color";
            scale->set_math_type(NODE_VECTOR_MATH_SCALE);
            scale->set_vector1(leaf->get_color());
            scale->set_scale(weight);
            if (color_link != node.links.end()) {
              graph->connect(lowered_output(color_link->second, nodes_by_name, lowered_nodes),
                             scale->input("Vector1"));
            }
            if (weight_link != node.links.end()) {
              graph->connect(lowered_output(weight_link->second, nodes_by_name, lowered_nodes),
                             scale->input("Scale"));
            }
            graph->connect(scale->output("Vector"), leaf->input("Color"));
          };

      ShaderOutput *closure = surface_node->output("BSDF");
      if (has_standard_surface_sheen(node)) {
        ShaderNode *sheen = lowered_nodes.at(node.name + ".standard_surface_sheen");
        ShaderNode *sum = lowered_nodes.at(node.name + ".standard_surface_sheen_sum");
        connect_weighted_lobe_color(static_cast<BsdfNode *>(sheen), "sheen", "sheen_color");
        if (const auto link = node.links.find("sheen_roughness"); link != node.links.end()) {
          connect_sheen_conty_kulla_roughness(
              graph,
              node.name + ".standard_surface_sheen",
              lowered_output(link->second, nodes_by_name, lowered_nodes),
              sheen->input("Roughness"));
        }
        if (const auto link = node.links.find("normal"); link != node.links.end()) {
          graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                         sheen->input("Normal"));
        }
        /* MaterialX-reference LAYERING (fix-sheen-layering-20261125, ruling Q26): the base
         * is attenuated by 1 - sheen * dirAlbedo(NdotV, sheen_roughness) before the lobe
         * is added; see connect_standard_surface_sheen_layer_attenuation(). Inactive at a
         * literal sheen weight <= 0 (the NodeDef default is 0), where the lobe color is
         * black too and the lowering stays exactly as before. */
        const auto weight_link = node.links.find("sheen");
        const float literal_weight = node.inputs.contains("sheen") ? node.inputs.at("sheen") :
                                                                     0.0f;
        if (weight_link != node.links.end() || literal_weight > 0.0f) {
          MixClosureNode *layer = graph->create_node<MixClosureNode>();
          layer->name = node.name + ".standard_surface_sheen_layer";
          const auto normal_link = node.links.find("normal");
          const auto roughness_link = node.links.find("sheen_roughness");
          const float literal_roughness = node.inputs.contains("sheen_roughness") ?
                                              node.inputs.at("sheen_roughness") :
                                              0.3f;
          /* The energy guard evaluates the lobe's own albedo at the roughness the lobe
           * actually renders with: the remap chain's output when linked (wired onto the
           * lobe's Roughness input by connect_sheen_conty_kulla_roughness above), else
           * the same literal remap the create phase folded. */
          connect_standard_surface_sheen_layer_attenuation(
              graph,
              node.name + ".standard_surface_sheen_layer",
              normal_link != node.links.end() ?
                  lowered_output(normal_link->second, nodes_by_name, lowered_nodes) :
                  nullptr,
              roughness_link != node.links.end() ?
                  lowered_output(roughness_link->second, nodes_by_name, lowered_nodes) :
                  nullptr,
              literal_roughness,
              roughness_link != node.links.end() ? sheen->input("Roughness")->link : nullptr,
              sheen_conty_kulla_microfiber_roughness(literal_roughness),
              weight_link != node.links.end() ?
                  lowered_output(weight_link->second, nodes_by_name, lowered_nodes) :
                  nullptr,
              literal_weight,
              layer->input("Fac"));
          graph->connect(closure, layer->input("Closure1"));
          closure = layer->output("Closure");
        }
        graph->connect(closure, sum->input("Closure1"));
        graph->connect(sheen->output("BSDF"), sum->input("Closure2"));
        closure = sum->output("Closure");
      }

      if (const auto specular_roughness = node.links.find("specular_roughness");
          specular_roughness != node.links.end())
      {
        graph->connect(lowered_output(specular_roughness->second, nodes_by_name, lowered_nodes),
                       surface_node->input("Roughness"));
      }
      if (const auto specular_IOR = node.links.find("specular_IOR");
          specular_IOR != node.links.end())
      {
        graph->connect(lowered_output(specular_IOR->second, nodes_by_name, lowered_nodes),
                       surface_node->input("IOR"));
      }
      if (const auto thin_film_thickness = node.links.find("thin_film_thickness");
          thin_film_thickness != node.links.end())
      {
        graph->connect(lowered_output(thin_film_thickness->second, nodes_by_name, lowered_nodes),
                       surface_node->input("Thin Film Thickness"));
      }
      if (const auto thin_film_IOR = node.links.find("thin_film_IOR");
          thin_film_IOR != node.links.end())
      {
        graph->connect(lowered_output(thin_film_IOR->second, nodes_by_name, lowered_nodes),
                       surface_node->input("Thin Film IOR"));
      }
      if (has_standard_surface_transmission(node)) {
        ShaderNode *transmission = lowered_nodes.at(node.name + ".standard_surface_transmission");
        ShaderNode *mix = lowered_nodes.at(node.name + ".standard_surface_transmission_mix");
        if (const auto link = node.links.find("transmission_color");
            link != node.links.end() && !(node.inputs.contains("transmission_depth") &&
                                          node.inputs.at("transmission_depth") > 0.0f))
        {
          graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                         transmission->input("Color"));
        }
        if (const auto link = node.links.find("specular_roughness"); link != node.links.end()) {
          graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                         transmission->input("Roughness"));
        }
        if (const auto link = node.links.find("specular_IOR"); link != node.links.end()) {
          graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                         transmission->input("IOR"));
        }
        if (const auto link = node.links.find("thin_film_thickness"); link != node.links.end()) {
          graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                         transmission->input("Thin Film Thickness"));
        }
        if (const auto link = node.links.find("thin_film_IOR"); link != node.links.end()) {
          graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                         transmission->input("Thin Film IOR"));
        }
        if (const auto link = node.links.find("normal"); link != node.links.end()) {
          graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                         transmission->input("Normal"));
        }
        if (const auto link = node.links.find("transmission"); link != node.links.end()) {
          graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                         mix->input("Fac"));
        }
        graph->connect(closure, mix->input("Closure1"));
        graph->connect(transmission->output("BSDF"), mix->input("Closure2"));
        closure = mix->output("Closure");
      }

      if (has_standard_surface_coat(node)) {
        /* Principled native coat; see the node-creation block. */
        connect_if_linked("coat", "Coat Weight");
        connect_if_linked("coat_color", "Coat Tint");
        connect_if_linked("coat_roughness", "Coat Roughness");
        connect_if_linked("coat_IOR", "Coat IOR");
        connect_if_linked("coat_normal", "Coat Normal");
        if (const auto literal = node.vector3_inputs.find("coat_normal");
            literal != node.vector3_inputs.end() && !node.links.contains("coat_normal"))
        {
          /* An unlinked LINK_NORMAL socket is replaced by the shading normal, so seed
           * the literal through a constant vector node, as gltf_pbr clearcoat_normal. */
          VectorMathNode *constant = graph->create_node<VectorMathNode>();
          constant->name = node.name + ".coat_normal";
          constant->set_math_type(NODE_VECTOR_MATH_ADD);
          constant->set_vector1(literal->second);
          constant->set_vector2(zero_float3());
          graph->connect(constant->output("Vector"), surface_node->input("Coat Normal"));
        }
      }
      if (!surface_shader_node_has_surface_shader_consumer(source, node.name)) {
        graph->connect(closure, graph->output()->input("Surface"));
      }
      if (node.inputs.contains("transmission_depth") &&
          node.inputs.at("transmission_depth") > 0.0f)
      {
        const float depth = node.inputs.at("transmission_depth");
        constexpr float min_color = 1.0e-6f;
        VolumeCoefficientsNode *volume = graph->create_node<VolumeCoefficientsNode>();
        volume->name = node.name + ".beer_volume";
        if (const auto link = node.links.find("transmission_color"); link != node.links.end()) {
          VectorMathNode *minimum = graph->create_node<VectorMathNode>();
          minimum->name = node.name + ".beer_color_minimum";
          minimum->set_math_type(NODE_VECTOR_MATH_MINIMUM);
          minimum->set_vector2(one_float3());
          graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                         minimum->input("Vector1"));
          VectorMathNode *maximum = graph->create_node<VectorMathNode>();
          maximum->name = node.name + ".beer_color_maximum";
          maximum->set_math_type(NODE_VECTOR_MATH_MAXIMUM);
          maximum->set_vector2(make_float3(min_color));
          graph->connect(minimum->output("Vector"), maximum->input("Vector1"));
          SeparateXYZNode *separate = graph->create_node<SeparateXYZNode>();
          separate->name = node.name + ".beer_color_separate";
          graph->connect(maximum->output("Vector"), separate->input("Vector"));
          CombineXYZNode *combine = graph->create_node<CombineXYZNode>();
          combine->name = node.name + ".beer_color_log";
          for (const char *channel : {"X", "Y", "Z"}) {
            MathNode *logarithm = graph->create_node<MathNode>();
            logarithm->name = node.name + ".beer_log_" + channel;
            logarithm->set_math_type(NODE_MATH_LOGARITHM);
            logarithm->set_value2(M_E);
            graph->connect(separate->output(channel), logarithm->input("Value1"));
            graph->connect(logarithm->output("Value"), combine->input(channel));
          }
          VectorMathNode *scale = graph->create_node<VectorMathNode>();
          scale->name = node.name + ".beer_absorption";
          scale->set_math_type(NODE_VECTOR_MATH_SCALE);
          scale->set_scale(-1.0f / depth);
          graph->connect(combine->output("Vector"), scale->input("Vector1"));
          graph->connect(scale->output("Vector"), volume->input("Absorption Coefficients"));
        }
        else {
          const float3 color = node.color3_inputs.contains("transmission_color") ?
                                   node.color3_inputs.at("transmission_color") :
                                   one_float3();
          volume->set_absorption_coeffs(
              make_float3(-std::log(std::max(color.x, min_color)) / depth,
                          -std::log(std::max(color.y, min_color)) / depth,
                          -std::log(std::max(color.z, min_color)) / depth));
        }
        graph->connect(volume->output("Volume"), graph->output()->input("Volume"));
      }
      continue;
    }

    /* Direct pbrlib/LAMA BSDF leaf dual-purpose connect wiring -- see the
     * matching comments in validate() and in the create-phase loop. Only the
     * SurfaceShader-typed (generic <surface> closure-graph) flavor is wired
     * here. Direct subsurface uses ClosureWeight; the other leaves retain
     * their linked-weight SurfaceMixWeight delta. The BSDF-typed flavor falls
     * through to the generic is_bsdf_producer connect dispatch below. */
    if (node.nodedef == generalized_schlick_bsdf_id) {
      if (const auto normal = node.links.find("normal"); normal != node.links.end()) {
        ShaderNode *bsdf = lowered_nodes.at(node.inputs.contains("weight") &&
                                                    node.inputs.at("weight") != 1.0f ?
                                                node.name + ".weighted_metallic" :
                                                node.name);
        graph->connect(lowered_output(normal->second, nodes_by_name, lowered_nodes),
                       bsdf->input("Normal"));
      }
      continue;
    }
    if ((is_bsdf_producer(node.nodedef) || is_lama_microfacet_surface_bsdf(node.nodedef)) &&
        node.outputs.count("out") && node.outputs.at("out") == Type::SurfaceShader)
    {
      ShaderNode *bsdf = lowered_nodes.at(node.nodedef == conductor_bsdf_id &&
                                                  node.inputs.contains("weight") &&
                                                  node.inputs.at("weight") != 1.0f ?
                                              node.name + ".weighted_metallic" :
                                              node.name);
      if (const auto color = node.links.find("color"); color != node.links.end()) {
        graph->connect(lowered_output(color->second, nodes_by_name, lowered_nodes),
                       bsdf->input("Color"));
      }
      if (const auto tint = node.links.find("tint"); tint != node.links.end()) {
        graph->connect(lowered_output(tint->second, nodes_by_name, lowered_nodes),
                       bsdf->input("Color"));
      }
      if (const auto roughness = node.links.find("roughness"); roughness != node.links.end()) {
        ShaderOutput *source_output = lowered_output(
            roughness->second, nodes_by_name, lowered_nodes);
        if (node.nodedef == sheen_bsdf_id && sheen_uses_conty_kulla(node)) {
          connect_sheen_conty_kulla_roughness(
              graph, node.name, source_output, bsdf->input("Roughness"));
        }
        else {
          graph->connect(source_output, bsdf->input("Roughness"));
        }
      }
      const char *radius_input = node.nodedef == lama_sss_id ? "sssRadius" : "radius";
      if (const auto radius = node.links.find(radius_input); radius != node.links.end()) {
        graph->connect(lowered_output(radius->second, nodes_by_name, lowered_nodes),
                       bsdf->input("Radius"));
      }
      const char *anisotropy_input = node.nodedef == lama_sss_id ? "sssAnisotropy" : "anisotropy";
      if (const auto anisotropy = node.links.find(anisotropy_input);
          anisotropy != node.links.end())
      {
        graph->connect(lowered_output(anisotropy->second, nodes_by_name, lowered_nodes),
                       bsdf->input("Anisotropy"));
      }
      if (const auto ior = node.links.find("ior"); ior != node.links.end()) {
        graph->connect(lowered_output(ior->second, nodes_by_name, lowered_nodes),
                       bsdf->input("IOR"));
      }
      /* Batch 54 (b85x P1 K5): validate() admits a Vector3 link on ND_chiang_hair_bsdf
       * absorption_coefficient for this SurfaceShader flavor too, but only the BSDF-typed
       * connect dispatch below wired it, so a chiang under a generic <surface> rendered
       * with the unauthored absorption 0. Wire it here; never connect a null socket. */
      if (const auto absorption = node.links.find("absorption_coefficient");
          absorption != node.links.end())
      {
        ShaderInput *absorption_input = bsdf->input("Absorption Coefficient");
        if (absorption_input == nullptr) {
          rollback();
          return fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                      ") has a linked absorption_coefficient but its Cycles closure has no "
                      "Absorption Coefficient input");
        }
        graph->connect(lowered_output(absorption->second, nodes_by_name, lowered_nodes),
                       absorption_input);
      }
      if (const auto extinction = node.links.find("extinction"); extinction != node.links.end()) {
        graph->connect(lowered_output(extinction->second, nodes_by_name, lowered_nodes),
                       bsdf->input("Extinction"));
      }
      if (const auto thinfilm_thickness = node.links.find("thinfilm_thickness");
          thinfilm_thickness != node.links.end())
      {
        graph->connect(lowered_output(thinfilm_thickness->second, nodes_by_name, lowered_nodes),
                       bsdf->input("Thin Film Thickness"));
      }
      if (const auto thinfilm_ior = node.links.find("thinfilm_ior");
          thinfilm_ior != node.links.end())
      {
        graph->connect(lowered_output(thinfilm_ior->second, nodes_by_name, lowered_nodes),
                       bsdf->input("Thin Film IOR"));
      }
      if (const auto normal = node.links.find("normal"); normal != node.links.end()) {
        graph->connect(lowered_output(normal->second, nodes_by_name, lowered_nodes),
                       bsdf->input("Normal"));
      }
      else if (const auto literal = node.vector3_inputs.find("normal");
               literal != node.vector3_inputs.end() && !is_zero(literal->second))
      {
        /* Batch 15: an unlinked Normal socket falls back to the shading
         * normal, so the literal is seeded through a constant vector node, as
         * the BSDF-typed leaves already do. */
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
        const char *tangent_name = is_lama_leaf_bsdf(node.nodedef) ? "anisotropyDirection" :
                                                                     "tangent";
        if (const auto tangent = node.links.find(tangent_name); tangent != node.links.end()) {
          graph->connect(lowered_output(tangent->second, nodes_by_name, lowered_nodes),
                         bsdf->input("Tangent"));
        }
      }
      if (node.nodedef == lama_iridescence_id) {
        for (const auto &[film_name, socket] :
             {std::pair{"thinfilm_thickness", "Thin Film Thickness"},
              std::pair{"thinfilm_ior", "Thin Film IOR"}})
        {
          if (const auto film = node.links.find(film_name); film != node.links.end()) {
            graph->connect(lowered_output(film->second, nodes_by_name, lowered_nodes),
                           bsdf->input(socket));
          }
        }
      }
      if (const auto weight = node.links.find("weight"); weight != node.links.end()) {
        if (node.nodedef == subsurface_bsdf_id || node.nodedef == burley_diffuse_bsdf_id) {
          graph->connect(lowered_output(weight->second, nodes_by_name, lowered_nodes),
                         bsdf->input("ClosureWeight"));
        }
        else {
          MathNode *weight_delta = graph->create_node<MathNode>();
          weight_delta->name = node.name + ".weight_delta";
          weight_delta->set_math_type(NODE_MATH_SUBTRACT);
          weight_delta->set_value2(1.0f);
          graph->connect(lowered_output(weight->second, nodes_by_name, lowered_nodes),
                         weight_delta->input("Value1"));
          graph->connect(weight_delta->output("Value"), bsdf->input("SurfaceMixWeight"));
        }
      }
      continue;
    }

    if (node.nodedef == uniform_edf_id || node.nodedef == lama_emission_id) {
      ShaderNode *emission = lowered_nodes.at(node.name);
      if (const auto color = node.links.find("color"); color != node.links.end()) {
        graph->connect(lowered_output(color->second, nodes_by_name, lowered_nodes),
                       emission->input("Color"));
      }
      continue;
    }

    if (node.nodedef == generic_surface_id) {
      ShaderOutput *closure = nullptr;
      const auto bsdf = node.links.find("bsdf");
      const auto edf = node.links.find("edf");
      if (bsdf != node.links.end() && edf != node.links.end()) {
        ShaderNode *add = lowered_nodes.at(node.name + ".add");
        graph->connect(lowered_output(bsdf->second, nodes_by_name, lowered_nodes),
                       add->input("Closure1"));
        graph->connect(lowered_output(edf->second, nodes_by_name, lowered_nodes),
                       add->input("Closure2"));
        closure = add->output("Closure");
      }
      else if (bsdf != node.links.end()) {
        closure = lowered_output(bsdf->second, nodes_by_name, lowered_nodes);
      }
      else if (edf != node.links.end()) {
        closure = lowered_output(edf->second, nodes_by_name, lowered_nodes);
      }
      if (node.links.find("opacity") != node.links.end() ||
          node.inputs.find("opacity") != node.inputs.end())
      {
        ShaderNode *transparent = lowered_nodes.at(node.name + ".transparent");
        ShaderNode *mix = lowered_nodes.at(node.name);
        graph->connect(transparent->output("BSDF"), mix->input("Closure1"));
        graph->connect(closure, mix->input("Closure2"));
        if (const auto opacity = node.links.find("opacity"); opacity != node.links.end()) {
          graph->connect(lowered_output(opacity->second, nodes_by_name, lowered_nodes),
                         mix->input("Fac"));
        }
        closure = mix->output("Closure");
      }
      if (!surface_shader_node_has_surface_shader_consumer(source, node.name)) {
        graph->connect(closure, graph->output()->input("Surface"));
      }
      continue;
    }

    if (node.nodedef == mix_surfaceshader_id) {
      ShaderNode *mix = lowered_nodes.at(node.name);
      const auto surface_shader_closure = [&](const Link &link) -> ShaderOutput * {
        const Node &source = *nodes_by_name.at(link.source_node);
        if (source.nodedef == generic_surface_id && !source.links.contains("opacity") &&
            !source.inputs.contains("opacity"))
        {
          const auto bsdf = source.links.find("bsdf");
          const auto edf = source.links.find("edf");
          if ((bsdf != source.links.end()) != (edf != source.links.end())) {
            return lowered_output(bsdf != source.links.end() ? bsdf->second : edf->second,
                                  nodes_by_name,
                                  lowered_nodes);
          }
        }
        return lowered_output(link, nodes_by_name, lowered_nodes);
      };
      graph->connect(surface_shader_closure(node.links.at("bg")), mix->input("Closure1"));
      graph->connect(surface_shader_closure(node.links.at("fg")), mix->input("Closure2"));
      if (const auto mix_amount = node.links.find("mix"); mix_amount != node.links.end()) {
        graph->connect(lowered_output(mix_amount->second, nodes_by_name, lowered_nodes),
                       mix->input("Fac"));
      }
      if (!surface_shader_node_has_surface_shader_consumer(source, node.name)) {
        graph->connect(mix->output("Closure"), graph->output()->input("Surface"));
      }
      continue;
    }

    if (node.nodedef == surface_material_id) {
      /* surfaceshader shades BOTH faces even with backsurfaceshader connected,
       * matching the MaterialX 1.39.4 reference back ends. No reference back
       * end renders the back surface here:
       *  - genosl stdlib/genosl/mx_surfacematerial.osl:1-5 takes `back` but never
       *    reads it;
       *  - genglsl and genmsl register IM_surfacematerial with C++ MaterialNode
       *    (GlslShaderGenerator.cpp:119, MslShaderGenerator.cpp:124), whose
       *    emitFunctionCall (MaterialXGenShader/Nodes/MaterialNode.cpp:30-55) emits
       *    only the `surfaceshader` input;
       *  - genmdl mdl/materialx/stdlib_1_6.mdl:39-56 passes it as MDL `backface`,
       *    used only when thin_walled (front || back thin_walled), and ND_surface
       *    thin_walled defaults to false (pbrlib_defs.mtlx:244; pbrlib_1_6.mdl:583-585
       *    notes non-thin-walled MDL uses the same surface on both faces) -- so OVRTX
       *    shows the front on both sides.
       * The backsurfaceshader operand is still validated in validate() (an invalid
       * back is refused as before) and its subgraph is still lowered, but it is
       * deliberately left unconnected: no Geometry.Backfacing split exists for this
       * nodedef. Displacement is a graph-level terminal and is unaffected. */
      ShaderNode *placeholder = lowered_nodes.at(node.name);
      /* Same operand unwrapping as mix_surfaceshader above: a unit-opacity
       * ND_surface with only bsdf or only edf contributes that closure. */
      const auto surface_shader_closure = [&](const Link &link) -> ShaderOutput * {
        const Node &operand = *nodes_by_name.at(link.source_node);
        if (operand.nodedef == generic_surface_id && !operand.links.contains("opacity") &&
            !operand.inputs.contains("opacity"))
        {
          const auto bsdf = operand.links.find("bsdf");
          const auto edf = operand.links.find("edf");
          if ((bsdf != operand.links.end()) != (edf != operand.links.end())) {
            return lowered_output(bsdf != operand.links.end() ? bsdf->second : edf->second,
                                  nodes_by_name,
                                  lowered_nodes);
          }
        }
        return lowered_output(link, nodes_by_name, lowered_nodes);
      };
      ShaderOutput *front = surface_shader_closure(node.links.at("surfaceshader"));
      if (surface_shader_node_has_surface_shader_consumer(source, node.name)) {
        graph->connect(front, placeholder->input("Closure1"));
      }
      else {
        graph->connect(front, graph->output()->input("Surface"));
      }
      continue;
    }

    if (node.nodedef == dot_surfaceshader_id) {
      if (!surface_shader_node_has_surface_shader_consumer(source, node.name)) {
        /* Guarded: an unguarded links.at("in") throws std::out_of_range mid-render
         * as soon as validate() admits a literal for this input -- a renderer
         * abort instead of a rejected graph. lower() seeds the literal. */
        if (const auto _in_link = node.links.find("in"); _in_link != node.links.end()) {
          graph->connect(lowered_output(_in_link->second, nodes_by_name, lowered_nodes),
                         graph->output()->input("Surface"));
        }
      }
      continue;
    }

    if (node.nodedef == lama_surface_id) {
      /* materialFront shades BOTH faces, whether or not materialBack is connected,
       * matching the MaterialX 1.39.4 reference back ends. NG_lama_surface wires
       * materialBack into surfacematerial.backsurfaceshader, but no MaterialX
       * 1.39.4 reference back end renders that back surface here:
       *  - genosl stdlib/genosl/mx_surfacematerial.osl:1-5 never reads `back`;
       *  - genglsl (and genmsl) use C++ MaterialNode::emitFunctionCall
       *    (MaterialXGenShader/Nodes/MaterialNode.cpp:30-55), which emits only the
       *    `surfaceshader` input;
       *  - genmdl mdl/materialx/stdlib_1_6.mdl:39-56 passes it as MDL `backface`,
       *    which MDL ignores unless thin_walled, and the ND_surface nodes inside
       *    NG_lama_surface keep thin_walled=false (pbrlib_defs.mtlx:244,
       *    pbrlib_1_6.mdl:583-601) -- so OVRTX shows the front on both sides.
       * The materialBack subgraph is still validated in validate() (an invalid one
       * is refused as before) and still lowered, but it is deliberately not
       * connected: no Geometry.Backfacing split exists for this nodedef. */
      ShaderOutput *closure = lowered_output(
          node.links.at("materialFront"), nodes_by_name, lowered_nodes);
      if (node.links.find("presence") != node.links.end() ||
          node.inputs.find("presence") != node.inputs.end())
      {
        ShaderNode *transparent = lowered_nodes.at(node.name + ".transparent");
        ShaderNode *presence = lowered_nodes.at(node.name);
        graph->connect(transparent->output("BSDF"), presence->input("Closure1"));
        graph->connect(closure, presence->input("Closure2"));
        if (const auto link = node.links.find("presence"); link != node.links.end()) {
          graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                         presence->input("Fac"));
        }
        closure = presence->output("Closure");
      }
      else if (surface_shader_node_has_surface_shader_consumer(source, node.name)) {
        /* Without presence the lowered node is an AddClosure placeholder; a
         * SurfaceShader consumer reads it, so it must carry the front closure
         * (before this ruling a connected materialBack routed consumers through
         * the Backfacing split instead). */
        graph->connect(closure, lowered_nodes.at(node.name)->input("Closure1"));
      }
      if (!surface_shader_node_has_surface_shader_consumer(source, node.name)) {
        graph->connect(closure, graph->output()->input("Surface"));
      }
      continue;
    }

    /* mix_bsdf_id/add_bsdf_id dual-purpose connect wiring -- see the
     * matching comment in the create-phase loop. Only the SurfaceShader-
     * typed flavor is wired here; the BSDF-typed flavor falls through to
     * the generic is_bsdf_combinator connect dispatch below. mix_edf_id/
     * add_edf_id have no other flavor. */
    if (((node.nodedef == mix_bsdf_id || node.nodedef == lama_mix_bsdf_id) &&
         node.outputs.count("out") && node.outputs.at("out") == Type::SurfaceShader) ||
        node.nodedef == mix_edf_id || node.nodedef == lama_mix_edf_id)
    {
      ShaderNode *mix = lowered_nodes.at(node.name);
      graph->connect(lowered_output(node.links.at("bg"), nodes_by_name, lowered_nodes),
                     mix->input("Closure1"));
      graph->connect(lowered_output(node.links.at("fg"), nodes_by_name, lowered_nodes),
                     mix->input("Closure2"));
      if (const auto mix_amount = node.links.find("mix"); mix_amount != node.links.end()) {
        graph->connect(lowered_output(mix_amount->second, nodes_by_name, lowered_nodes),
                       mix->input("Fac"));
      }
      continue;
    }

    if (((node.nodedef == add_bsdf_id || node.nodedef == lama_add_bsdf_id) &&
         node.outputs.count("out") && node.outputs.at("out") == Type::SurfaceShader) ||
        node.nodedef == add_edf_id || node.nodedef == lama_add_edf_id)
    {
      ShaderNode *add = lowered_nodes.at(node.name);
      if (node.nodedef == lama_add_bsdf_id || node.nodedef == lama_add_edf_id) {
        ShaderNode *mul1 = lowered_nodes.at(node.name + ".weight1");
        ShaderNode *null1 = lowered_nodes.at(node.name + ".weight1_null");
        ShaderNode *mul2 = lowered_nodes.at(node.name + ".weight2");
        ShaderNode *null2 = lowered_nodes.at(node.name + ".weight2_null");
        graph->connect(null1->output("BSDF"), mul1->input("Closure1"));
        graph->connect(lowered_output(node.links.at("in1"), nodes_by_name, lowered_nodes),
                       mul1->input("Closure2"));
        graph->connect(null2->output("BSDF"), mul2->input("Closure1"));
        graph->connect(lowered_output(node.links.at("in2"), nodes_by_name, lowered_nodes),
                       mul2->input("Closure2"));
        graph->connect(mul1->output("Closure"), add->input("Closure1"));
        graph->connect(mul2->output("Closure"), add->input("Closure2"));
        for (const auto &[weight_name, mul] :
             {std::pair{"weight1", mul1}, std::pair{"weight2", mul2}})
        {
          if (const auto weight = node.links.find(weight_name); weight != node.links.end()) {
            graph->connect(lowered_output(weight->second, nodes_by_name, lowered_nodes),
                           mul->input("Fac"));
          }
        }
      }
      else {
        graph->connect(lowered_output(node.links.at("in1"), nodes_by_name, lowered_nodes),
                       add->input("Closure1"));
        graph->connect(lowered_output(node.links.at("in2"), nodes_by_name, lowered_nodes),
                       add->input("Closure2"));
      }
      continue;
    }

    /* multiply_bsdff_id/multiply_bsdfc_id dual-purpose connect wiring --
     * see the matching comment in the create-phase loop. Same wiring as the
     * BSDF-typed is_bsdf_combinator connect dispatch below: the null
     * closure into Closure1, the real 'in1' subgraph into Closure2, 'fac'
     * already set to the literal weight at create time. multiply_edff_id/
     * multiply_edfc_id have no other flavor and reuse this exact wiring. */
    if (((node.nodedef == multiply_bsdff_id || node.nodedef == multiply_bsdfc_id) &&
         node.outputs.count("out") && node.outputs.at("out") == Type::SurfaceShader) ||
        node.nodedef == multiply_edff_id || node.nodedef == multiply_edfc_id)
    {
      ShaderNode *mix = lowered_nodes.at(node.name);
      ShaderNode *null_bsdf = lowered_nodes.at(node.name + ".multiply_null");
      graph->connect(null_bsdf->output("BSDF"), mix->input("Closure1"));
      graph->connect(lowered_output(node.links.at("in1"), nodes_by_name, lowered_nodes),
                     mix->input("Closure2"));
      continue;
    }

    if (node.nodedef == generalized_schlick_edf_id && !generalized_schlick_edf_is_scalar(node)) {
      const Node &base = *nodes_by_name.at(node.links.at("base").source_node);
      if (const auto color = base.links.find("color"); color != base.links.end()) {
        graph->connect(lowered_output(color->second, nodes_by_name, lowered_nodes),
                       lowered_nodes.at(node.name + ".schlick_tinted")->input("Vector1"));
      }
      if (const auto exponent = node.links.find("exponent"); exponent != node.links.end()) {
        graph->connect(lowered_output(exponent->second, nodes_by_name, lowered_nodes),
                       lowered_nodes.at(node.name + ".schlick_power")->input("Value2"));
      }
      for (const auto &[color_name, socket] :
           {std::pair{"color0", "Color1"}, std::pair{"color90", "Color2"}})
      {
        if (const auto color = node.links.find(color_name); color != node.links.end()) {
          graph->connect(lowered_output(color->second, nodes_by_name, lowered_nodes),
                         lowered_nodes.at(node.name + ".schlick_factor")->input(socket));
        }
      }
      continue;
    }
    if (node.nodedef == generalized_schlick_edf_id) {
      ShaderNode *mix = lowered_nodes.at(node.name);
      ShaderNode *null_bsdf = lowered_nodes.at(node.name + ".directional_null");
      graph->connect(null_bsdf->output("BSDF"), mix->input("Closure1"));
      graph->connect(lowered_output(node.links.at("base"), nodes_by_name, lowered_nodes),
                     mix->input("Closure2"));
      continue;
    }

    if (node.nodedef == surface_unlit_id) {
      ShaderNode *transmission_bsdf = lowered_nodes.at(node.name + ".unlit_transmission");
      ShaderNode *emission_node = lowered_nodes.at(node.name + ".unlit_emission");
      ShaderNode *sum = lowered_nodes.at(node.name + ".unlit_sum");
      ShaderNode *cutout = lowered_nodes.at(node.name + ".unlit_cutout");
      ShaderNode *mix = lowered_nodes.at(node.name);

      const float trans = std::min(
          1.0f,
          std::max(0.0f,
                   node.inputs.count("transmission") ? node.inputs.at("transmission") : 0.0f));

      /* Batch 16: a connected transmission is clamp(transmission, 0, 1) at
       * runtime (mx_surface_unlit.osl), scaling the transmission tint by
       * trans and the emission by (1 - trans) exactly as the literal path
       * folds them. */
      const auto transmission_link = node.links.find("transmission");
      MathNode *trans_clamp = nullptr;
      MathNode *one_minus_trans = nullptr;
      if (transmission_link != node.links.end()) {
        trans_clamp = graph->create_node<MathNode>();
        trans_clamp->name = node.name + ".unlit_transmission_clamp";
        trans_clamp->set_math_type(NODE_MATH_ADD);
        trans_clamp->set_value2(0.0f);
        trans_clamp->set_use_clamp(true);
        graph->connect(lowered_output(transmission_link->second, nodes_by_name, lowered_nodes),
                       trans_clamp->input("Value1"));
        one_minus_trans = graph->create_node<MathNode>();
        one_minus_trans->name = node.name + ".unlit_one_minus_transmission";
        one_minus_trans->set_math_type(NODE_MATH_SUBTRACT);
        one_minus_trans->set_value1(1.0f);
        graph->connect(trans_clamp->output("Value"), one_minus_trans->input("Value2"));
      }

      const auto transmission_color_link = node.links.find("transmission_color");
      if (transmission_color_link != node.links.end() || trans_clamp) {
        VectorMathNode *scale = graph->create_node<VectorMathNode>();
        scale->name = node.name + ".unlit_transmission_color_scale";
        scale->set_math_type(NODE_VECTOR_MATH_SCALE);
        scale->set_scale(trans);
        if (transmission_color_link != node.links.end()) {
          graph->connect(
              lowered_output(transmission_color_link->second, nodes_by_name, lowered_nodes),
              scale->input("Vector1"));
        }
        else {
          scale->set_vector1(node.color3_inputs.count("transmission_color") ?
                                 node.color3_inputs.at("transmission_color") :
                                 make_float3(1.0f, 1.0f, 1.0f));
        }
        if (trans_clamp) {
          graph->connect(trans_clamp->output("Value"), scale->input("Scale"));
        }
        graph->connect(scale->output("Vector"), transmission_bsdf->input("Color"));
      }
      if (const auto link = node.links.find("emission_color"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       emission_node->input("Color"));
      }
      const auto emission_link = node.links.find("emission");
      if (emission_link != node.links.end() || one_minus_trans) {
        MathNode *scale = graph->create_node<MathNode>();
        scale->name = node.name + ".unlit_emission_weight_scale";
        scale->set_math_type(NODE_MATH_MULTIPLY);
        scale->set_value2(1.0f - trans);
        if (emission_link != node.links.end()) {
          graph->connect(lowered_output(emission_link->second, nodes_by_name, lowered_nodes),
                         scale->input("Value1"));
        }
        else {
          scale->set_value1(node.inputs.count("emission") ? node.inputs.at("emission") : 1.0f);
        }
        if (one_minus_trans) {
          graph->connect(one_minus_trans->output("Value"), scale->input("Value2"));
        }
        graph->connect(scale->output("Value"), emission_node->input("Strength"));
      }

      graph->connect(transmission_bsdf->output("BSDF"), sum->input("Closure1"));
      graph->connect(emission_node->output("Emission"), sum->input("Closure2"));
      /* MixClosureNode is Closure = (1 - Fac) * Closure1 + Fac * Closure2
       * (kernel/osl/shaders/node_mix_closure.osl; MixClosureNode::constant_fold
       * agrees -- Fac >= 1 folds to Closure2). Fac is `opacity`, and MaterialX
       * opacity=1 means fully OPAQUE, so the composed closure must be Closure2
       * and the transparent cutout Closure1. These were the other way round,
       * which made every default-opacity ND_surface_unlit render fully
       * transparent and discard its emission entirely. */
      graph->connect(cutout->output("BSDF"), mix->input("Closure1"));
      graph->connect(sum->output("Closure"), mix->input("Closure2"));
      /* A connected opacity -- e.g. the W/alpha channel that
       * ND_convert_color4/vector4_surfaceshader extract from a varying
       * source -- drives Fac exactly as the literal path does:
       * clamp(opacity, 0, 1) (mx_surface_unlit). It used to be validated and
       * then never wired, so the mix kept its default Fac and the surface
       * rendered opaque whatever W was. */
      if (const auto link = node.links.find("opacity"); link != node.links.end()) {
        MathNode *clamp_opacity = graph->create_node<MathNode>();
        clamp_opacity->name = node.name + ".unlit_opacity_clamp";
        clamp_opacity->set_math_type(NODE_MATH_ADD);
        clamp_opacity->set_value2(0.0f);
        clamp_opacity->set_use_clamp(true);
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       clamp_opacity->input("Value1"));
        graph->connect(clamp_opacity->output("Value"), mix->input("Fac"));
      }
      graph->connect(mix->output("Closure"), graph->output()->input("Surface"));
      continue;
    }

    if (is_bsdf_producer(node.nodedef)) {
      ShaderNode *bsdf = lowered_nodes.at(node.nodedef == conductor_bsdf_id &&
                                                  node.inputs.contains("weight") &&
                                                  node.inputs.at("weight") != 1.0f ?
                                              node.name + ".weighted_metallic" :
                                              node.name);
      if (node.nodedef == subsurface_bsdf_id || node.nodedef == burley_diffuse_bsdf_id) {
        if (const auto link = node.links.find("weight"); link != node.links.end()) {
          graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                         bsdf->input("ClosureWeight"));
        }
      }
      if (const auto link = node.links.find("color"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       bsdf->input("Color"));
      }
      if (const auto link = node.links.find("tint"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       bsdf->input("Color"));
      }
      if (const auto link = node.links.find("radius"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       bsdf->input("Radius"));
      }
      if (const auto link = node.links.find("ior"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       bsdf->input("IOR"));
      }
      if (const auto link = node.links.find("extinction"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       bsdf->input("Extinction"));
      }
      if (const auto link = node.links.find("thinfilm_thickness"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       bsdf->input("Thin Film Thickness"));
      }
      if (const auto link = node.links.find("thinfilm_ior"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       bsdf->input("Thin Film IOR"));
      }
      if (const auto link = node.links.find("anisotropy"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       bsdf->input("Anisotropy"));
      }
      if (node.nodedef == oren_nayar_diffuse_bsdf_id || node.nodedef == burley_diffuse_bsdf_id ||
          node.nodedef == sheen_bsdf_id)
      {
        /* Only these two admit a linked (non-literal) "roughness" -- the
         * others' "roughness" is either transformed before the closure (LAMA
         * sheen) or a vector2 anisotropic-roughness input, which validate()
         * requires to be a literal, isotropic value. */
        if (const auto link = node.links.find("roughness"); link != node.links.end()) {
          ShaderOutput *source_output = lowered_output(link->second, nodes_by_name, lowered_nodes);
          if (node.nodedef == sheen_bsdf_id && sheen_uses_conty_kulla(node)) {
            connect_sheen_conty_kulla_roughness(
                graph, node.name, source_output, bsdf->input("Roughness"));
          }
          else {
            graph->connect(source_output, bsdf->input("Roughness"));
          }
        }
      }
      if (const auto link = node.links.find("absorption_coefficient"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       bsdf->input("Absorption Coefficient"));
      }
      if (const auto link = node.links.find("normal"); link != node.links.end()) {
        /* validate() refuses a linked normal on closures without a Normal socket
         * (chiang_hair_bsdf -> PrincipledHairBsdfNode); never hand
         * ShaderGraph::connect a null input if that ever regresses. */
        ShaderInput *normal_input = bsdf->input("Normal");
        if (normal_input == nullptr) {
          rollback();
          return fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                      ") has a linked normal but its Cycles closure has no Normal input");
        }
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes), normal_input);
      }
      if (node.nodedef == conductor_bsdf_id) {
        if (const auto link = node.links.find("tangent"); link != node.links.end()) {
          graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                         bsdf->input("Tangent"));
        }
      }
      continue;
    }

    if (node.nodedef == usd_preview_surface_id) {
      ShaderNode *surface_node = lowered_nodes.at(node.name);
      const bool specular_workflow = node.int_inputs.contains("useSpecularWorkflow");
      if (const auto link = node.links.find("diffuseColor"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       surface_node->input("Base Color"));
      }
      /* The specular workflow ignores metallic and pins Principled IOR (see lower()). */
      if (const auto link = node.links.find("metallic");
          link != node.links.end() && !specular_workflow)
      {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       surface_node->input("Metallic"));
      }
      if (const auto link = node.links.find("roughness"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       surface_node->input("Roughness"));
      }
      if (const auto link = node.links.find("clearcoat"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       surface_node->input("Coat Weight"));
      }
      if (const auto link = node.links.find("clearcoatRoughness"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       surface_node->input("Coat Roughness"));
      }
      if (const auto link = node.links.find("ior"); link != node.links.end()) {
        if (!specular_workflow) {
          graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                         surface_node->input("IOR"));
        }
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       surface_node->input("Coat IOR"));
      }
      if (const auto link = node.links.find("emissiveColor"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       surface_node->input("Emission Color"));
      }
      graph->connect(surface_node->output("BSDF"), graph->output()->input("Surface"));
      continue;
    }

    if (node.nodedef == gltf_pbr_id) {
      ShaderNode *surface_node = lowered_nodes.at(node.name);
      if (const auto link = node.links.find("base_color"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       surface_node->input("Base Color"));
      }
      if (const auto link = node.links.find("metallic"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       surface_node->input("Metallic"));
      }
      if (const auto link = node.links.find("roughness"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       surface_node->input("Roughness"));
      }
      if (const auto link = node.links.find("clearcoat"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       surface_node->input("Coat Weight"));
      }
      if (const auto link = node.links.find("clearcoat_roughness"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       surface_node->input("Coat Roughness"));
      }
      if (const auto link = node.links.find("ior"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       surface_node->input("IOR"));
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       surface_node->input("Coat IOR"));
      }
      if (const auto link = node.links.find("emissive"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       surface_node->input("Emission Color"));
      }
      if (const auto link = node.links.find("emissive_strength"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       surface_node->input("Emission Strength"));
      }
      /* Batch 54: seed literal world-space normals through a constant vector node (an
       * unlinked Normal socket falls back to the shading normal), as the batch-15 BSDF
       * leaves do. MaterialX 1.39.4 gltf_pbr: `normal` drives the base and sheen lobes
       * (Principled Normal), `clearcoat_normal` the clearcoat lobe (Coat Normal). */
      for (const auto &[field, socket] :
           {std::pair{"normal", "Normal"}, std::pair{"clearcoat_normal", "Coat Normal"}})
      {
        const auto literal = node.vector3_inputs.find(field);
        if (literal == node.vector3_inputs.end()) {
          continue;
        }
        ShaderInput *normal_input = surface_node->input(socket);
        if (normal_input == nullptr) {
          rollback();
          return fail("MaterialX node '" + node.name + "' (" + node.nodedef + ") has a literal " +
                      field + " but its Cycles closure has no " + socket + " input");
        }
        VectorMathNode *constant = graph->create_node<VectorMathNode>();
        constant->name = node.name + "." + field;
        constant->set_math_type(NODE_VECTOR_MATH_ADD);
        constant->set_vector1(literal->second);
        constant->set_vector2(zero_float3());
        graph->connect(constant->output("Vector"), normal_input);
      }
      if (gltf_pbr_sheen_active(node)) {
        if (const auto link = node.links.find("sheen_color"); link != node.links.end()) {
          graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                         surface_node->input("Sheen Tint"));
        }
        if (const auto link = node.links.find("sheen_roughness"); link != node.links.end()) {
          ShaderNode *roughness_sq = lowered_nodes.at(node.name + ".gltf_sheen_roughness_sq");
          ShaderOutput *roughness = lowered_output(link->second, nodes_by_name, lowered_nodes);
          graph->connect(roughness, roughness_sq->input("Value1"));
          graph->connect(roughness, roughness_sq->input("Value2"));
          connect_sheen_conty_kulla_roughness(graph,
                                              node.name + ".gltf_sheen",
                                              roughness_sq->output("Value"),
                                              surface_node->input("Sheen Roughness"));
        }
      }
      graph->connect(surface_node->output("BSDF"), graph->output()->input("Surface"));
      continue;
    }

    if (node.nodedef == disney_principled_id) {
      ShaderNode *surface_node = lowered_nodes.at(node.name);
      ShaderNode *specular_tint = lowered_nodes.at(node.name + ".disney_specular_tint");
      ShaderNode *sheen_tint = lowered_nodes.at(node.name + ".disney_sheen_tint");
      ShaderNode *coat_roughness = lowered_nodes.at(node.name + ".disney_coat_roughness");
      if (const auto link = node.links.find("baseColor"); link != node.links.end()) {
        ShaderOutput *base_color = lowered_output(link->second, nodes_by_name, lowered_nodes);
        graph->connect(base_color, surface_node->input("Base Color"));
        graph->connect(base_color, specular_tint->input("Color2"));
        graph->connect(base_color, sheen_tint->input("Color2"));
      }
      if (const auto link = node.links.find("metallic"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       surface_node->input("Metallic"));
      }
      if (const auto link = node.links.find("roughness"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       surface_node->input("Roughness"));
      }
      if (const auto link = node.links.find("anisotropic"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       surface_node->input("Anisotropic"));
      }
      if (const auto link = node.links.find("specular"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       surface_node->input("Specular IOR Level"));
      }
      if (const auto link = node.links.find("specularTint"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       specular_tint->input("Fac"));
      }
      if (const auto link = node.links.find("sheen"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       surface_node->input("Sheen Weight"));
      }
      if (const auto link = node.links.find("sheenTint"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       sheen_tint->input("Fac"));
      }
      if (const auto link = node.links.find("clearcoat"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       surface_node->input("Coat Weight"));
      }
      if (const auto link = node.links.find("clearcoatGloss"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       coat_roughness->input("Value2"));
      }
      if (const auto link = node.links.find("specTrans"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       surface_node->input("Transmission Weight"));
      }
      if (const auto link = node.links.find("ior"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       surface_node->input("IOR"));
      }
      if (const auto link = node.links.find("subsurface"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       surface_node->input("Subsurface Weight"));
      }
      if (const auto link = node.links.find("subsurfaceDistance"); link != node.links.end()) {
        graph->connect(lowered_output(link->second, nodes_by_name, lowered_nodes),
                       surface_node->input("Subsurface Radius"));
      }
      graph->connect(surface_node->output("BSDF"), graph->output()->input("Surface"));
      continue;
    }

    if (is_bsdf_combinator(node.nodedef)) {
      ShaderNode *combinator = lowered_nodes.at(node.name);
      if (node.nodedef == add_bsdf_id || node.nodedef == lama_add_bsdf_id) {
        if (node.nodedef == lama_add_bsdf_id) {
          ShaderNode *mul1 = lowered_nodes.at(node.name + ".weight1");
          ShaderNode *null1 = lowered_nodes.at(node.name + ".weight1_null");
          ShaderNode *mul2 = lowered_nodes.at(node.name + ".weight2");
          ShaderNode *null2 = lowered_nodes.at(node.name + ".weight2_null");
          graph->connect(null1->output("BSDF"), mul1->input("Closure1"));
          graph->connect(lowered_output(node.links.at("in1"), nodes_by_name, lowered_nodes),
                         mul1->input("Closure2"));
          graph->connect(null2->output("BSDF"), mul2->input("Closure1"));
          graph->connect(lowered_output(node.links.at("in2"), nodes_by_name, lowered_nodes),
                         mul2->input("Closure2"));
          graph->connect(mul1->output("Closure"), combinator->input("Closure1"));
          graph->connect(mul2->output("Closure"), combinator->input("Closure2"));
          for (const auto &[weight_name, mul] :
               {std::pair{"weight1", mul1}, std::pair{"weight2", mul2}})
          {
            if (const auto weight = node.links.find(weight_name); weight != node.links.end()) {
              graph->connect(lowered_output(weight->second, nodes_by_name, lowered_nodes),
                             mul->input("Fac"));
            }
          }
        }
        else {
          graph->connect(lowered_output(node.links.at("in1"), nodes_by_name, lowered_nodes),
                         combinator->input("Closure1"));
          graph->connect(lowered_output(node.links.at("in2"), nodes_by_name, lowered_nodes),
                         combinator->input("Closure2"));
        }
      }
      else if (node.nodedef == mix_bsdf_id || node.nodedef == lama_mix_bsdf_id) {
        graph->connect(lowered_output(node.links.at("bg"), nodes_by_name, lowered_nodes),
                       combinator->input("Closure1"));
        graph->connect(lowered_output(node.links.at("fg"), nodes_by_name, lowered_nodes),
                       combinator->input("Closure2"));
        if (const auto mix_link = node.links.find("mix"); mix_link != node.links.end()) {
          graph->connect(lowered_output(mix_link->second, nodes_by_name, lowered_nodes),
                         combinator->input("Fac"));
        }
      }
      else if (node.nodedef == multiply_bsdff_id || node.nodedef == multiply_bsdfc_id) {
        ShaderNode *null_bsdf = lowered_nodes.at(node.name + ".multiply_null");
        graph->connect(null_bsdf->output("BSDF"), combinator->input("Closure1"));
        graph->connect(lowered_output(node.links.at("in1"), nodes_by_name, lowered_nodes),
                       combinator->input("Closure2"));
      }
      continue;
    }

    if (node.nodedef != open_pbr_surface_id) {
      continue;
    }

    ShaderNode *surface_node = lowered_nodes.at(node.name);
    const auto open_pbr_link = [&](const char *input) -> ShaderOutput * {
      const auto link = node.links.find(input);
      return link == node.links.end() ? nullptr :
                                        lowered_output(link->second, nodes_by_name, lowered_nodes);
    };
    PrincipledBsdfNode *open_pbr_principled = dynamic_cast<PrincipledBsdfNode *>(surface_node);
    const bool open_pbr_coat_base = open_pbr_principled != nullptr &&
                                    open_pbr_coat_may_be_active(node);
    if (open_pbr_coat_base) {
      /* Coat darkening and the coat-relative base IOR (see lower_open_pbr_coat_base). The
       * Principled Base Color / IOR literals set at creation are the OpenPBR values or
       * defaults; replace them (or the links) with the coated-base terms. */
      const auto literal = [&](const char *input, const float fallback) {
        const auto value = node.inputs.find(input);
        return value == node.inputs.end() ? fallback : value->second;
      };
      const auto base_color_literal = node.color3_inputs.find("base_color");
      OpenPbrCoatBaseBuilder builder(graph, node.name);
      const OpenPbrCoatBase coat_base = lower_open_pbr_coat_base(
          builder,
          {base_color_literal == node.color3_inputs.end() ?
               make_float3(open_pbr_default_base_color,
                           open_pbr_default_base_color,
                           open_pbr_default_base_color) :
               base_color_literal->second,
           open_pbr_link("base_color")},
          {literal("specular_ior", open_pbr_default_specular_ior), open_pbr_link("specular_ior")},
          {literal("coat_weight", 0.0f), open_pbr_link("coat_weight")},
          {literal("coat_ior", open_pbr_default_coat_ior), open_pbr_link("coat_ior")});
      if (coat_base.base_color.link != nullptr) {
        graph->connect(coat_base.base_color.link, open_pbr_principled->input("Base Color"));
      }
      else {
        open_pbr_principled->set_base_color(coat_base.base_color.value);
      }
      if (coat_base.ior.link != nullptr) {
        graph->connect(coat_base.ior.link, open_pbr_principled->input("IOR"));
      }
      else {
        open_pbr_principled->set_ior(coat_base.ior.value);
      }
    }
    else {
      if (ShaderOutput *base_color = open_pbr_link("base_color")) {
        graph->connect(base_color, surface_node->input("Base Color"));
      }
    }
    if (const auto base_weight = node.links.find("base_weight"); base_weight != node.links.end()) {
      graph->connect(lowered_output(base_weight->second, nodes_by_name, lowered_nodes),
                     surface_node->input("Base Weight"));
    }
    if (const auto diffuse_roughness = node.links.find("base_diffuse_roughness");
        diffuse_roughness != node.links.end())
    {
      graph->connect(lowered_output(diffuse_roughness->second, nodes_by_name, lowered_nodes),
                     surface_node->input("Diffuse Roughness"));
    }
    if (const auto metalness = node.links.find("base_metalness"); metalness != node.links.end()) {
      graph->connect(lowered_output(metalness->second, nodes_by_name, lowered_nodes),
                     surface_node->input("Metallic"));
    }
    if (const auto roughness = node.links.find("specular_roughness");
        roughness != node.links.end())
    {
      graph->connect(lowered_output(roughness->second, nodes_by_name, lowered_nodes),
                     surface_node->input("Roughness"));
    }
    if (const auto ior = node.links.find("specular_ior");
        ior != node.links.end() && !open_pbr_coat_base)
    {
      graph->connect(lowered_output(ior->second, nodes_by_name, lowered_nodes),
                     surface_node->input("IOR"));
    }
    if (const auto opacity = node.links.find("geometry_opacity"); opacity != node.links.end()) {
      graph->connect(lowered_output(opacity->second, nodes_by_name, lowered_nodes),
                     surface_node->input("Alpha"));
    }
    if (const auto emission_color = node.links.find("emission_color");
        emission_color != node.links.end())
    {
      graph->connect(lowered_output(emission_color->second, nodes_by_name, lowered_nodes),
                     surface_node->input("Emission Color"));
    }
    if (const auto emission_luminance = node.links.find("emission_luminance");
        emission_luminance != node.links.end())
    {
      graph->connect(lowered_output(emission_luminance->second, nodes_by_name, lowered_nodes),
                     surface_node->input("Emission Strength"));
    }
    if (const auto coat_weight = node.links.find("coat_weight"); coat_weight != node.links.end()) {
      graph->connect(lowered_output(coat_weight->second, nodes_by_name, lowered_nodes),
                     surface_node->input("Coat Weight"));
    }
    if (const auto coat_color = node.links.find("coat_color"); coat_color != node.links.end()) {
      graph->connect(lowered_output(coat_color->second, nodes_by_name, lowered_nodes),
                     surface_node->input("Coat Tint"));
    }
    if (const auto coat_roughness = node.links.find("coat_roughness");
        coat_roughness != node.links.end())
    {
      graph->connect(lowered_output(coat_roughness->second, nodes_by_name, lowered_nodes),
                     surface_node->input("Coat Roughness"));
    }
    if (const auto coat_ior = node.links.find("coat_ior"); coat_ior != node.links.end()) {
      graph->connect(lowered_output(coat_ior->second, nodes_by_name, lowered_nodes),
                     surface_node->input("Coat IOR"));
    }
    if (const auto fuzz_weight = node.links.find("fuzz_weight"); fuzz_weight != node.links.end()) {
      graph->connect(lowered_output(fuzz_weight->second, nodes_by_name, lowered_nodes),
                     surface_node->input("Sheen Weight"));
    }
    if (const auto fuzz_color = node.links.find("fuzz_color"); fuzz_color != node.links.end()) {
      graph->connect(lowered_output(fuzz_color->second, nodes_by_name, lowered_nodes),
                     surface_node->input("Sheen Tint"));
    }
    if (const auto fuzz_roughness = node.links.find("fuzz_roughness");
        fuzz_roughness != node.links.end())
    {
      graph->connect(lowered_output(fuzz_roughness->second, nodes_by_name, lowered_nodes),
                     surface_node->input("Sheen Roughness"));
    }
    if (const auto normal = node.links.find("geometry_normal"); normal != node.links.end()) {
      graph->connect(lowered_output(normal->second, nodes_by_name, lowered_nodes),
                     surface_node->input("Normal"));
    }
    if (const auto coat_normal = node.links.find("geometry_coat_normal");
        coat_normal != node.links.end())
    {
      graph->connect(lowered_output(coat_normal->second, nodes_by_name, lowered_nodes),
                     surface_node->input("Coat Normal"));
    }
    /* Batch 36: an OpenPBR consumed as a surfaceshader operand (two-sided
     * surfacematerial, mix_surfaceshader) feeds its consumer instead. */
    if (!surface_shader_node_has_surface_shader_consumer(source, node.name)) {
      graph->connect(surface_node->output("BSDF"), graph->output()->input("Surface"));
    }
  }

  if (source.has_displacement && !source.displacement_is_vector3) {
    /* ND_displacement_float: scalar height displacement along the surface
     * normal -- DisplacementNode is the direct, honest Cycles equivalent. */
    DisplacementNode *displacement = graph->create_node<DisplacementNode>();
    displacement->name = "Displacement";
    displacement->set_midlevel(0.0f);
    if (source.displacement.is_linked) {
      graph->connect(lowered_output(source.displacement.link, nodes_by_name, lowered_nodes),
                     displacement->input("Height"));
    }
    else {
      displacement->set_height(source.displacement.value);
    }
    if (source.displacement_scale.is_linked) {
      graph->connect(lowered_output(source.displacement_scale.link, nodes_by_name, lowered_nodes),
                     displacement->input("Scale"));
    }
    else {
      displacement->set_scale(source.displacement_scale.value);
    }
    graph->connect(displacement->output("Displacement"), graph->output()->input("Displacement"));
  }
  else if (source.has_displacement && source.displacement_is_vector3) {
    /* ND_displacement_vector3: "Vector displacement in (dPdu, dPdv, N)
     * tangent/normal space" (pbrlib/pbrlib_defs.mtlx; genmdl mx_displacement_vector3
     * = x * texture_tangent_u + y * texture_tangent_v + z * normal), i.e. Z is
     * along the normal. Cycles' tangent-space VectorDisplacementNode
     * (kernel/svm/displace.h svm_node_vector_displacement) instead applies
     * dP = tangent * x + normal * y + bitangent * z, i.e. Y is along the normal,
     * with bitangent = sign * cross(normal, tangent) -- the same frame as the
     * tangent-space normal map, whose +Y is +V, so the bitangent follows +dPdv
     * (sign +1; the dPdu fallback without a UV tangent gives the same
     * cross(N, dPdu) = +dPdv direction for a right-handed parametrisation).
     * The conventions therefore differ by a Y/Z swap: MaterialX (x, y, z)
     * lowers to the Cycles vector (x, z, y). Before this swizzle the MaterialX
     * normal component landed on the bitangent (a sideways shift, no growth). */
    VectorDisplacementNode *displacement = graph->create_node<VectorDisplacementNode>();
    displacement->name = "Displacement";
    displacement->set_space(NODE_NORMAL_MAP_TANGENT);
    displacement->set_midlevel(0.0f);
    if (source.displacement_vector3.is_linked) {
      SeparateXYZNode *materialx_axes = graph->create_node<SeparateXYZNode>();
      materialx_axes->name = "Displacement.materialx_tangent_space";
      graph->connect(
          lowered_output(source.displacement_vector3.link, nodes_by_name, lowered_nodes),
          materialx_axes->input("Vector"));
      CombineXYZNode *cycles_axes = graph->create_node<CombineXYZNode>();
      cycles_axes->name = "Displacement.cycles_tangent_space";
      graph->connect(materialx_axes->output("X"), cycles_axes->input("X"));
      graph->connect(materialx_axes->output("Z"), cycles_axes->input("Y"));
      graph->connect(materialx_axes->output("Y"), cycles_axes->input("Z"));
      graph->connect(cycles_axes->output("Vector"), displacement->input("Vector"));
    }
    else {
      const float3 materialx_vector = source.displacement_vector3.value;
      displacement->set_vector(
          make_float3(materialx_vector.x, materialx_vector.z, materialx_vector.y));
    }
    if (source.displacement_scale.is_linked) {
      graph->connect(lowered_output(source.displacement_scale.link, nodes_by_name, lowered_nodes),
                     displacement->input("Scale"));
    }
    else {
      displacement->set_scale(source.displacement_scale.value);
    }
    graph->connect(displacement->output("Displacement"), graph->output()->input("Displacement"));
  }

  /* Task 3: volume terminal. Previously read_usdshade_graph() never queried
   * the material's volume output at all, so a co-authored ND_volume closure
   * was silently dropped no matter what the surface/displacement terminals
   * contained. VolumeCoefficientsNode is the native Cycles node whose
   * scatter_coeffs/absorption_coeffs/anisotropy fields are a direct,
   * physically-based match for MaterialX's ND_anisotropic_vdf
   * (scattering/absorption/anisotropy) and, with scatter_coeffs left at
   * zero, for ND_absorption_vdf (absorption only). ND_volume's optional
   * 'edf' input (when it resolves to ND_uniform_edf) maps onto this same
   * node's "Emission Coefficients" socket -- previously always hardcoded
   * to zero here regardless of what read_usdshade_graph() discovered. */
  if (source.has_volume) {
    VolumeCoefficientsNode *volume = graph->create_node<VolumeCoefficientsNode>();
    volume->name = "Volume";
    volume->set_absorption_coeffs(source.volume_absorption.value);
    volume->set_scatter_coeffs(source.volume_scattering.value);
    volume->set_anisotropy(source.volume_anisotropy.value);
    volume->set_emission_coeffs(source.volume_emission.value);
    if (source.volume_absorption.is_linked) {
      graph->connect(lowered_output(source.volume_absorption.link, nodes_by_name, lowered_nodes),
                     volume->input("Absorption Coefficients"));
    }
    if (source.volume_scattering.is_linked) {
      graph->connect(lowered_output(source.volume_scattering.link, nodes_by_name, lowered_nodes),
                     volume->input("Scatter Coefficients"));
    }
    if (source.volume_anisotropy.is_linked) {
      graph->connect(lowered_output(source.volume_anisotropy.link, nodes_by_name, lowered_nodes),
                     volume->input("Anisotropy"));
    }
    if (source.volume_emission.is_linked) {
      graph->connect(lowered_output(source.volume_emission.link, nodes_by_name, lowered_nodes),
                     volume->input("Emission Coefficients"));
    }
    graph->connect(volume->output("Volume"), graph->output()->input("Volume"));
  }

  /* Per-channel ND_multiply_bsdfC (see multiply_bsdfc_is_per_channel()):
   * Closure2 of the MixClosure (fac 1) becomes
   *   clone_r + clone_g + clone_b,  clone_c = leaf with Color masked to
   *   channel c and ClosureWeight = tint_c. */
  for (const Node &node : source.nodes) {
    if (!multiply_bsdfc_is_per_channel(node)) {
      continue;
    }
    ShaderNode *mix = lowered_nodes.at(node.name);
    ShaderOutput *leaf_output = lowered_output(node.links.at("in1"), nodes_by_name, lowered_nodes);
    MaterialXDiffuseBsdfNode *leaf = leaf_output ? dynamic_cast<MaterialXDiffuseBsdfNode *>(
                                                       leaf_output->parent) :
                                                   nullptr;
    if (leaf == nullptr || leaf->input("ClosureWeight")->link != nullptr ||
        leaf->get_closure_weight() != 1.0f)
    {
      rollback();
      return fail("MaterialX node '" + node.name +
                  "' (ND_multiply_bsdfC) per-channel tint requires an unweighted diffuse leaf");
    }
    ShaderOutput *tint_channels[3] = {nullptr, nullptr, nullptr};
    float3 tint_literal = make_float3(1.0f, 1.0f, 1.0f);
    if (const auto tint = node.links.find("in2"); tint != node.links.end()) {
      SeparateColorNode *separate = graph->create_node<SeparateColorNode>();
      separate->name = node.name + ".tint_channels";
      separate->set_color_type(NODE_COMBSEP_COLOR_RGB);
      graph->connect(lowered_output(tint->second, nodes_by_name, lowered_nodes),
                     separate->input("Color"));
      tint_channels[0] = separate->output("Red");
      tint_channels[1] = separate->output("Green");
      tint_channels[2] = separate->output("Blue");
    }
    else {
      tint_literal = node.color3_inputs.at("in2");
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
        const float4 value = node.vector4_inputs.at(input_name);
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
      const Node &node = *nodes_by_name.at(link.source_node);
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
            const float3 value = node.vector3_inputs.at(name);
            components = {constant(value.x), constant(value.y), constant(value.z), constant(0.0f)};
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
        else {
          const std::array<float, 16> &literal = node.matrix44_inputs.at("mat");
          for (int i = 0; i < 16; i++) {
            matrix[size_t(i)] = constant(literal[size_t(i)]);
          }
        }
      }
      if (!ok) {
        rollback();
        return fail("MaterialX node '" + node.name +
                    "' (ND_transformmatrix_vector4) has a runtime operand without a lowered "
                    "Vector4 component route");
      }
      ShaderNode *xyz = lowered_nodes.at(node.name);
      ShaderNode *w = lowered_nodes.at(node.name + ".W");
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
      else {
        const float3 value = node.vector3_inputs.at("in");
        vector[0] = constant(value.x);
        vector[1] = constant(value.y);
        vector[2] = constant(value.z);
      }
      Matrix matrix;
      if (ok) {
        if (const auto mat = node.links.find("mat"); mat != node.links.end()) {
          ok = matrix_value(mat->second, &matrix, 0);
        }
        else {
          const std::array<float, 16> &literal = node.matrix44_inputs.at("mat");
          for (int i = 0; i < 16; i++) {
            matrix[size_t(i)] = constant(literal[size_t(i)]);
          }
        }
      }
      if (!ok) {
        rollback();
        return fail("MaterialX node '" + node.name +
                    "' (ND_transformmatrix_vector3M4) has a runtime operand without a lowered "
                    "vector3 or Matrix44 route");
      }
      CombineXYZNode *combine = static_cast<CombineXYZNode *>(lowered_nodes.at(node.name));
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
        rollback();
        return fail("MaterialX node '" + node.name +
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
      MathNode *result = static_cast<MathNode *>(lowered_nodes.at(node.name));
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
      const Node &node = *nodes_by_name.at(link.source_node);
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
            const float3 value = node.vector3_inputs.at(name);
            (*matrix)[size_t(row * 3 + 0)] = constant(value.x);
            (*matrix)[size_t(row * 3 + 1)] = constant(value.y);
            (*matrix)[size_t(row * 3 + 2)] = constant(value.z);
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
            const std::array<float, 9> &literal = node.matrix33_inputs.at(name);
            for (int i = 0; i < 9; i++) {
              operands[index][size_t(i)] = constant(literal[size_t(i)]);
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
      else {
        const std::array<float, 9> &literal = node.matrix33_inputs.at(matrix_input);
        for (int i = 0; i < 9; i++) {
          matrix[size_t(i)] = constant(literal[size_t(i)]);
        }
      }
      if (!ok) {
        rollback();
        return fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                    ") has a runtime Matrix33 operand without a lowered component route");
      }
      if (node.nodedef == determinant_matrix33_id) {
        const Scalar det = add(
            add(mul(matrix[0], sub(mul(matrix[4], matrix[8]), mul(matrix[5], matrix[7]))),
                mul(matrix[1], sub(mul(matrix[5], matrix[6]), mul(matrix[3], matrix[8])))),
            mul(matrix[2], sub(mul(matrix[3], matrix[7]), mul(matrix[4], matrix[6]))));
        MathNode *result = static_cast<MathNode *>(lowered_nodes.at(node.name));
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
          rollback();
          return fail("MaterialX node '" + node.name + "' (" + node.nodedef +
                      ") has a connected 'in' without a lowered vector route");
        }
        SeparateXYZNode *separate = graph->create_node<SeparateXYZNode>();
        graph->connect(xyz, separate->input("Vector"));
        vector = {Scalar{separate->output("X")},
                  Scalar{separate->output("Y")},
                  vector2 ? constant(1.0f) : Scalar{separate->output("Z")}};
      }
      else if (vector2) {
        const float2 value = node.vector2_inputs.at("in");
        vector = {constant(value.x), constant(value.y), constant(1.0f)};
      }
      else {
        const float3 value = node.vector3_inputs.at("in");
        vector = {constant(value.x), constant(value.y), constant(value.z)};
      }
      CombineXYZNode *combine = static_cast<CombineXYZNode *>(lowered_nodes.at(node.name));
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

  /* MaterialX round uses nearest integer with upward ties. Generic Cycles
   * ROUND is floor(a + .5f), which changes the predecessor of +.5 to 1 by
   * rounding the addition first. Keep generic Blender math unchanged.
   * Rewrite only the exact MaterialX round component nodes, after literal and
   * linked input routing is complete, preserving their output/consumer links.
   * floor(a) + (1 - (fract(a) < .5f)) avoids that premature addition; large
   * finite integral floats have fract(a)==0 and retain their original value. */
  const auto accurate_materialx_round = [&](const string &name) {
    MathNode *result = static_cast<MathNode *>(lowered_nodes.at(name));
    assert(result->get_math_type() == NODE_MATH_ROUND);
    ShaderInput *input = result->input("Value1");
    ShaderOutput *producer = input->link;
    const float literal = result->get_value1();
    graph->disconnect(input);
    const auto create = [&](const char *suffix, const NodeMathType type) {
      MathNode *math = graph->create_node<MathNode>();
      math->name = name + suffix;
      math->set_math_type(type);
      return math;
    };
    MathNode *floor = create(".nearest.floor", NODE_MATH_FLOOR);
    MathNode *fraction = create(".nearest.fraction", NODE_MATH_FRACTION);
    MathNode *below_half = create(".nearest.below_half", NODE_MATH_LESS_THAN);
    MathNode *step = create(".nearest.step", NODE_MATH_SUBTRACT);
    floor->set_value1(literal);
    fraction->set_value1(literal);
    below_half->set_value2(0.5f);
    step->set_value1(1.0f);
    if (producer) {
      graph->connect(producer, floor->input("Value1"));
      graph->connect(producer, fraction->input("Value1"));
    }
    graph->connect(fraction->output("Value"), below_half->input("Value1"));
    graph->connect(below_half->output("Value"), step->input("Value2"));
    result->set_math_type(NODE_MATH_ADD);
    graph->connect(floor->output("Value"), result->input("Value1"));
    graph->connect(step->output("Value"), result->input("Value2"));
  };
  for (const Node &node : source.nodes) {
    if (node.nodedef == round_float_id) {
      accurate_materialx_round(node.name);
    }
    else if (node.nodedef == round_integer_id && node.links.contains("in")) {
      /* std::round's existing Integer literal ties are away from zero.
       * Round a nonnegative magnitude accurately, then restore the sign. */
      accurate_materialx_round(node.name + ".round.magnitude");
    }
    else if (node.nodedef == "ND_round_vector2" || node.nodedef == "ND_round_vector3" ||
             node.nodedef == round_vector4_id)
    {
      for (const char *channel : {"X", "Y", "Z", "W"}) {
        if ((node.nodedef == "ND_round_vector2" &&
             (string(channel) == "Z" || string(channel) == "W")) ||
            (node.nodedef == "ND_round_vector3" && channel[0] == 'W'))
        {
          continue;
        }
        accurate_materialx_round(node.name + "." + channel);
      }
    }
    else if (node.nodedef == round_color3_id || node.nodedef == round_color4_id) {
      for (const char *channel : {"Red", "Green", "Blue", "Alpha"}) {
        if (node.nodedef == round_color3_id && string(channel) == "Alpha") {
          continue;
        }
        accurate_materialx_round(node.name + "." + channel);
      }
    }
  }

  return true;
}

/* Derivative propagation through Math nodes (needed by the MaterialX
 * heighttonormal chain) is MaterialX-only: stock nodes keep zero derivatives. Flag
 * every node this lowering created. MaterialXNoiseNode always carries them. */
bool lower(const Graph &source, ShaderGraph *graph, string *error_message)
{
  const size_t first_new_node = graph ? graph->nodes.size() : 0;
  if (!lower_nodes(source, graph, error_message)) {
    return false;
  }
  for (size_t i = first_new_node; i < graph->nodes.size(); i++) {
    if (auto *math = dynamic_cast<MathNode *>(graph->nodes[i])) {
      math->set_use_materialx_derivatives(true);
    }
  }
  return true;
}

}  // namespace materialx

CCL_NAMESPACE_END
