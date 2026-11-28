/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <array>
#include <initializer_list>
#include <unordered_map>
#include <unordered_set>

#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/base/vt/value.h>
#include <pxr/usd/usd/attribute.h>
#include <pxr/usd/usdShade/input.h>
#include <pxr/usd/usdShade/shader.h>

#include "materialx/graph.h"

#include "util/map.h"
#include "util/string.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

/* Per-NodeDef dispatch registry for the UsdShade reader: the mirror image of
 * NodeDefRegistry (nodedef_registry.h). Each typed read_*_output() chain in
 * usdshade_reader.cpp dispatches registered NodeDefs through this registry;
 * unregistered NodeDefs fall through to the existing chains unchanged. */

struct ReadContext {
  Graph *graph;
  int depth;
  string *error_message;
  /* The calling typed chain's shader_path -> node-name memo, or nullptr for
   * the chains that keep none at this dispatch position (today only the
   * color4 and vector4 chains record the produced node). */
  std::unordered_map<string, string> *emitted_shaders;
  /* The calling typed chain's recursion/cycle guard. Every chain carries
   * one; the dispatch hooks wire it through so a family handler that
   * recurses into shared readers can honor it. */
  std::unordered_set<string> *active_shaders;
  /* The calling chain's color4 shader_path -> node-name memo, or nullptr
   * for the chains that do not carry one at this dispatch position (today
   * only the float and color3 chains do). */
  std::unordered_map<string, string> *emitted_color4_shaders;
  /* The float chain's emitted-node memo and the exact key its recorded
   * else-if section memoizes results under at its shared tail (shader path
   * plus "." plus the consumed output name). Wired only by the float chain's
   * dispatch hook; nullptr elsewhere. A handler replacing a branch of that
   * recorded section must emplace its produced node under this key on
   * success, exactly as the section tail it replaces did. Distinct from
   * `emitted_shaders`, which stays nullptr at the float hook because the
   * chain did not record at the dispatch position itself. */
  std::unordered_map<string, string> *float_emitted_shaders = nullptr;
  const string *float_emitted_key = nullptr;
  /* The calling chain's selected source-output name (deliberate context
   * extension, phase3n, the extension phase3j's separate3 note anticipated:
   * the surface-model translation rewrites expand a DIFFERENT reference DAG
   * per selected output, which no pre-existing member could express). Wired
   * at the boolean/color3/float/vector3 hooks; nullptr at the chains whose
   * registered handlers never read it. */
  const string *source_output = nullptr;
  /* The color3 chain's float-shader memo (deliberate context extension,
   * phase3n, the color_float_emitted member phase3j's note named): the
   * chain's translation-rewrite arms thread it into shared operand reads,
   * and ReadContext's float_emitted_shaders member is reserved for the
   * float chain's own recorded-section memo. Wired only at the color3
   * hook. */
  std::unordered_map<string, string> *color_float_emitted_shaders = nullptr;
};

/* The closure-graph walker's kind gate: the one category a surface-closure
 * operand may lower as (the walker refuses the other). The walker spine, its
 * membership gate surface_closure_kind() and the typed closure-input readers
 * live in read_core.cpp (the SPLIT-PLAN step-15 carve-out). */
enum class SurfaceClosureKind {
  BSDF,
  EDF,
};

/* A resolved VDF's coefficient bundle, in the absorption/scattering/
 * anisotropy shape VolumeCoefficientsNode natively carries; `has_scattering`
 * distinguishes "scattering is exactly zero" from "scattering may be
 * non-zero" (read_core.cpp's read_vdf_coefficients needs it to decide
 * whether two operands' anisotropy values can be honestly combined). */
struct VdfCoefficients {
  Color3Input absorption;
  Color3Input scattering;
  FloatInput anisotropy;
  bool has_scattering = false;
};

/* A resolved volumeshader terminal: the VDF coefficient bundle plus the
 * optional emission color ND_volume's 'edf' input contributes. Filled by
 * core_resolve_volume_terminal_source() (read_core.cpp) for the volume
 * terminal path in usdshade_reader.cpp. */
struct VolumeTerminal {
  VdfCoefficients coefficients;
  Color3Input emission;
};

/* State the walker hands a per-NodeDef closure handler. The handler fills
 * `closure_node` (already named, nodedef-stamped and SurfaceShader-typed by
 * the walker prologue); the walker's shared tail records and appends it. */
struct SurfaceClosureContext {
  Graph *graph;
  SurfaceClosureKind expected_kind;
  std::unordered_map<string, string> *emitted_float_shaders;
  std::unordered_map<string, string> *emitted_color4_shaders;
  std::unordered_map<string, string> *emitted_closure_shaders;
  std::unordered_set<string> *active_closure_shaders;
  string *error_message;
};

struct ReaderHandlers {
  /* Every member defaults to nullptr so a default-initialized instance never
   * carries an indeterminate pointer past the `handlers->read` dispatch
   * guards. */

  /* Replaces one typed read_*_output() chain branch: admit and parse the
   * shader prim, append Node(s) to ctx.graph, set *result. `output_type` is
   * the calling chain's result type; a handler whose NodeDef fixes its own
   * output type may ignore it (the chains it replaces matched on the
   * NodeDef id alone). Failure routes through ctx.error_message. */
  bool (*read)(const pxr::UsdShadeShader &source,
               const string &nodedef,
               const string &shader_path,
               Type output_type,
               const ReadContext &ctx,
               Link *result) = nullptr;
  /* Replaces one read_connected_surface_closure() arm: parse the closure
   * shader prim's inputs into `closure_node` (recursing through
   * core_read_connected_surface_closure() for closure operands). The walker
   * keeps the prologue (admission, memo, cycle guard, kind gate, node
   * construction) and the shared record/append tail; failure routes through
   * ctx.error_message and the walker unwinds its cycle guard. The ten typed
   * read_*_output() chains do not dispatch this member (closure ids register
   * with `read` null, so the chains fall through for them unchanged). */
  bool (*read_surface_closure)(const pxr::UsdShadeShader &closure,
                               Node &closure_node,
                               const SurfaceClosureContext &ctx) = nullptr;
};

class ReaderRegistry {
 public:
  /* A duplicate id is a programming error: aborts in every build type with
   * the colliding id named on stderr. */
  void add(const char *nodedef_id, const ReaderHandlers &handlers);
  /* nullptr if unregistered. */
  const ReaderHandlers *find(const string &nodedef_id) const;

 private:
  unordered_map<string, ReaderHandlers> handlers_;
};

/* Built once from the explicit per-family registration functions declared
 * in read_families.h (deterministic order, no static initializers). */
const ReaderRegistry &reader_registry();

/* Shared reader services for per-family reader files. Defined in
 * usdshade_reader.cpp, forwarding to its file-internal helpers; when a
 * read_core.cpp is carved out, the definitions move there and the `core_`
 * forwarders dissolve into the real names. */

/* How a MaterialX procedural control input is authored. MaterialX allows
 * every noise/fractal control to be a literal, a connection, or omitted (the
 * NodeDef default applies); a typed USD input with no value and no connection
 * means the same as an omitted one. */
enum class ProceduralControl { Default, Literal, Connected, Invalid };

/* How the matrix runtime-select consumer service resolved a transformmatrix
 * read: not its shape, finished the read itself, or failed. */
enum class RuntimeMatrixSelect { NotApplicable, Done, Error };

void core_set_error(string *error_message, const string &message);
string core_unique_node_name(const Graph &graph,
                             const string &base_name,
                             const string &shader_path);
ProceduralControl core_procedural_control_state(const pxr::UsdShadeInput &input);
bool core_is_usd_vector3_type(const pxr::SdfValueTypeName &type);
size_t core_composed_connection_count(const pxr::UsdAttribute &attribute);
bool core_color4_is_finite(const pxr::GfVec4f &value);
bool core_read_filename_value_input(const pxr::UsdShadeInput &input,
                                    const string &consumer_nodedef,
                                    const char *input_name,
                                    string *file_path,
                                    string *error_message,
                                    bool allow_empty = false);
bool core_read_non_color_file_colorspace(const pxr::UsdShadeInput &file,
                                         const string &nodedef,
                                         const string &input_name,
                                         string *colorspace,
                                         string *error_message);
bool core_connected_shader(const pxr::UsdShadeInput &input,
                           const char *expected_id,
                           pxr::UsdShadeShader *shader,
                           string *error_message,
                           const char *expected_output_name = "out",
                           pxr::UsdAttribute *literal_attribute = nullptr);
bool core_shader_has_exact_signature(const pxr::UsdShadeShader &shader,
                                     std::initializer_list<const char *> expected_inputs,
                                     std::initializer_list<const char *> expected_outputs,
                                     string *error_message);
bool core_read_uniform_integer_selector(const pxr::UsdShadeInput &input,
                                        const string &consumer_nodedef,
                                        const char *input_name,
                                        int *value,
                                        string *error_message);
bool core_shader_inputs_within_signature(
    const pxr::UsdShadeShader &shader,
    const string &nodedef,
    std::initializer_list<const char *> declared_inputs,
    std::initializer_list<const char *> expected_outputs,
    string *error_message);
bool core_constant_source_value(const pxr::UsdShadeInput &input, pxr::VtValue *value);
bool core_usd_value_types_match(const pxr::SdfValueTypeName &actual,
                                const pxr::SdfValueTypeName &expected);
bool core_read_procedural_float_control(const pxr::UsdShadeShader &source,
                                        const string &nodedef,
                                        const char *name,
                                        float default_value,
                                        bool require_positive,
                                        Graph *graph,
                                        Node *node,
                                        std::unordered_set<string> *active_shaders,
                                        std::unordered_map<string, string> *emitted_shaders,
                                        std::unordered_map<string, string> *emitted_color4_shaders,
                                        int depth,
                                        string *error_message);
bool core_read_integer_output(const pxr::UsdShadeInput &input,
                              Graph *graph,
                              Link *result,
                              std::unordered_set<string> *active_shaders,
                              std::unordered_map<string, string> *emitted_shaders,
                              int depth,
                              string *error_message);
bool core_read_uniform_procedural_control(const pxr::UsdShadeShader &source,
                                          const string &nodedef,
                                          const char *name,
                                          const pxr::SdfValueTypeName &type,
                                          int default_value,
                                          int *result,
                                          string *error_message);
bool core_read_uniform_procedural_control(const pxr::UsdShadeShader &source,
                                          const string &nodedef,
                                          const char *name,
                                          const pxr::SdfValueTypeName &type,
                                          float default_value,
                                          float *result,
                                          string *error_message);
bool core_read_uniform_procedural_control(const pxr::UsdShadeShader &source,
                                          const string &nodedef,
                                          const char *name,
                                          const pxr::SdfValueTypeName &type,
                                          bool default_value,
                                          bool *result,
                                          string *error_message);
bool core_read_uniform_procedural_control(const pxr::UsdShadeShader &source,
                                          const string &nodedef,
                                          const char *name,
                                          const pxr::SdfValueTypeName &type,
                                          const pxr::GfVec2f &default_value,
                                          pxr::GfVec2f *result,
                                          string *error_message);
bool core_read_uniform_procedural_control(const pxr::UsdShadeShader &source,
                                          const string &nodedef,
                                          const char *name,
                                          const pxr::SdfValueTypeName &type,
                                          const pxr::GfVec3f &default_value,
                                          pxr::GfVec3f *result,
                                          string *error_message);
bool core_read_constant_color4_output(const pxr::UsdShadeShader &source,
                                      pxr::GfVec4f *value,
                                      string *error_message);
bool core_read_color3_operand(const pxr::UsdShadeShader &shader,
                              const string &nodedef,
                              const char *input_name,
                              Graph *graph,
                              Node *node,
                              std::unordered_set<string> *active_shaders,
                              std::unordered_map<string, string> *emitted_color4_shaders,
                              int depth,
                              string *error_message);
bool core_read_boolean_output(const pxr::UsdShadeInput &input,
                              Graph *graph,
                              Link *result,
                              std::unordered_set<string> *active_shaders,
                              std::unordered_map<string, string> *emitted_shaders,
                              int depth,
                              string *error_message);
bool core_read_literal_vector2_input(const pxr::UsdShadeShader &shader,
                                     const string &nodedef,
                                     const char *input_name,
                                     Node *node,
                                     string *error_message);
bool core_read_literal_vector3_input(const pxr::UsdShadeShader &shader,
                                     const string &nodedef,
                                     const char *input_name,
                                     Node *node,
                                     string *error_message);
bool core_read_image_vector_texcoord(const pxr::UsdShadeShader &source,
                                     const string &nodedef,
                                     Graph *graph,
                                     Link *result,
                                     int depth,
                                     string *error_message);
bool core_read_image_sdk_empty_filename(const pxr::UsdShadeShader &source,
                                        const string &nodedef,
                                        bool *empty_file,
                                        string *error_message);
string core_texcoord_attribute_name(int index);
bool core_read_string_value_input(const pxr::UsdShadeInput &input,
                                  const string &consumer_nodedef,
                                  const char *input_name,
                                  bool require_non_empty,
                                  string *value,
                                  string *error_message);
bool core_read_integer_b_constant_arm(const pxr::UsdShadeInput &input,
                                      const string &nodedef,
                                      const char *name,
                                      int *value,
                                      string *error_message);
/* Conditionals/switch shared services (the definitions stay in
 * usdshade_reader.cpp: the hook-less matrix33/matrix44 typed chains, the
 * matrix-family runtime-select consumer and the surface-interop rewrites
 * still call them there). */
bool core_read_literal_switch_output(const pxr::UsdShadeShader &shader,
                                     const string &nodedef,
                                     Type type,
                                     Graph *graph,
                                     Node *node,
                                     string *error_message,
                                     std::unordered_set<string> *active_vector4_shaders = nullptr,
                                     std::unordered_map<string, string> *emitted_vector4_shaders =
                                         nullptr,
                                     int depth = 0);
bool core_read_integer_predicate_operands(const pxr::UsdShadeShader &shader,
                                          const string &nodedef,
                                          Graph *graph,
                                          Node *node,
                                          int depth,
                                          string *error_message);
bool core_read_boolean_predicate_operands(
    const pxr::UsdShadeShader &shader,
    const string &nodedef,
    Graph *graph,
    Node *node,
    std::unordered_set<string> *active_boolean_shaders,
    std::unordered_map<string, string> *emitted_boolean_shaders,
    int depth,
    string *error_message);
bool core_read_float_predicate_operands(
    const pxr::UsdShadeShader &shader,
    const string &nodedef,
    Graph *graph,
    Node *node,
    std::unordered_set<string> *active_float_shaders,
    std::unordered_map<string, string> *emitted_float_shaders,
    std::unordered_map<string, string> *emitted_color4_shaders,
    int depth,
    string *error_message);
bool core_read_conditional_value_operand(
    const pxr::UsdShadeShader &shader,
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
bool core_read_projected_uniform_float_name(const pxr::UsdShadeShader &consumer,
                                            string *value,
                                            bool *handled,
                                            string *error_message);
bool core_read_vector3_operand(const pxr::UsdShadeShader &shader,
                               const string &nodedef,
                               const char *input_name,
                               Graph *graph,
                               Node *node,
                               std::unordered_set<string> *active_shaders,
                               int depth,
                               string *error_message);
bool core_read_vector2_operand(const pxr::UsdShadeShader &shader,
                               const string &nodedef,
                               const char *input_name,
                               Graph *graph,
                               Node *node,
                               std::unordered_set<string> *active_shaders,
                               int depth,
                               string *error_message);
bool core_read_float_operand(const pxr::UsdShadeShader &shader,
                             const string &nodedef,
                             const char *input_name,
                             Graph *graph,
                             Node *node,
                             std::unordered_set<string> *active_shaders,
                             std::unordered_map<string, string> *emitted_shaders,
                             std::unordered_map<string, string> *emitted_color4_shaders,
                             int depth,
                             string *error_message);
bool core_read_float_output(const pxr::UsdShadeInput &input,
                            Graph *graph,
                            Link *result,
                            std::unordered_set<string> *active_shaders,
                            std::unordered_map<string, string> *emitted_shaders,
                            std::unordered_map<string, string> *emitted_color4_shaders,
                            int depth,
                            string *error_message);
bool core_read_float_output(const pxr::UsdShadeInput &input,
                            Graph *graph,
                            Link *result,
                            std::unordered_set<string> *active_shaders,
                            std::unordered_map<string, string> *emitted_shaders,
                            int depth,
                            string *error_message);
bool core_read_color_output(const pxr::UsdShadeInput &input,
                            Graph *graph,
                            Link *result,
                            std::unordered_set<string> *active_shaders,
                            std::unordered_map<string, string> *emitted_color4_shaders,
                            int depth,
                            string *error_message);
bool core_read_color_output(const pxr::UsdShadeInput &input,
                            Graph *graph,
                            Link *result,
                            std::unordered_set<string> *active_shaders,
                            int depth,
                            string *error_message);
bool core_read_color4_output(const pxr::UsdShadeInput &input,
                             Graph *graph,
                             Link *result,
                             std::unordered_set<string> *active_shaders,
                             std::unordered_map<string, string> *emitted_shaders,
                             int depth,
                             string *error_message);
bool core_read_vector2_output(const pxr::UsdShadeInput &input,
                              Graph *graph,
                              Link *result,
                              std::unordered_set<string> *active_shaders,
                              int depth,
                              string *error_message);
bool core_read_vector3_output(const pxr::UsdShadeInput &input,
                              Graph *graph,
                              Link *result,
                              std::unordered_set<string> *active_shaders,
                              int depth,
                              string *error_message);
bool core_read_vector4_output(const pxr::UsdShadeInput &input,
                              Graph *graph,
                              Link *result,
                              std::unordered_set<string> *active_shaders,
                              std::unordered_map<string, string> *emitted_shaders,
                              int depth,
                              string *error_message);
bool core_read_matrix33_output(const pxr::UsdShadeInput &input,
                               Graph *graph,
                               Link *result,
                               std::unordered_set<string> *active_shaders,
                               std::unordered_map<string, string> *emitted_shaders,
                               int depth,
                               string *error_message);
bool core_read_matrix44_output(const pxr::UsdShadeInput &input,
                               Graph *graph,
                               Link *result,
                               std::unordered_set<string> *active_shaders,
                               std::unordered_map<string, string> *emitted_shaders,
                               int depth,
                               string *error_message);
/* Vector/matrix family shared services (the definitions stay in
 * usdshade_reader.cpp: the staying matrix-conditional chain branches, the
 * matrix fold surface and the surface-interop rewrites still call them
 * there). */
bool core_read_matrix33_conditional_operand(const pxr::UsdShadeShader &shader,
                                            const string &nodedef,
                                            const char *input_name,
                                            Graph *graph,
                                            Node *node,
                                            std::unordered_set<string> *active_shaders,
                                            std::unordered_map<string, string> *emitted_shaders,
                                            int depth,
                                            string *error_message,
                                            const char *usd_input_name = nullptr);
bool core_read_matrix44_conditional_operand(const pxr::UsdShadeShader &shader,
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
bool core_read_vector4_operand(const pxr::UsdShadeShader &shader,
                               const string &nodedef,
                               const char *input_name,
                               Graph *graph,
                               Node *node,
                               std::unordered_set<string> *active_shaders,
                               int depth,
                               string *error_message);
RuntimeMatrixSelect core_read_runtime_matrix_select_consumer(
    const pxr::UsdShadeShader &consumer,
    const string &nodedef,
    Type vector_type,
    Graph *graph,
    std::unordered_set<string> *active_shaders,
    int depth,
    Link *result,
    string *error_message);
int core_fold_static_affine_divisor44(const pxr::UsdShadeShader &shader,
                                      Node *node,
                                      int depth,
                                      string *error_message);
bool core_full16_inverse(const std::array<float, 16> &m, std::array<float, 16> *out);
bool core_inspect_vector2_math_combine_sdk_default(const pxr::UsdShadeShader &shader,
                                                   const string &nodedef,
                                                   const char *input_name,
                                                   bool *use_default,
                                                   float *default_value,
                                                   string *error_message);
bool core_inspect_convert3_sdk_default(const pxr::UsdShadeShader &shader,
                                       const string &nodedef,
                                       bool *is_default,
                                       string *error_message);
bool core_inspect_convert_vector_sdk_default(const pxr::UsdShadeShader &shader,
                                             const string &nodedef,
                                             bool *is_default,
                                             string *error_message);
bool core_read_constant_vector4_output(const pxr::UsdShadeShader &source,
                                       pxr::GfVec4f *value,
                                       string *error_message);
/* The shared stdlib-defaults service (modulo/trianglewave/smoothstep/contrast
 * arms live together); the definition stays in usdshade_reader.cpp because
 * the staying read_float_operand service consults it for every float read. */
bool core_scalar_math_nodedef_default(const string &nodedef,
                                      const char *input_name,
                                      float *value);
/* Endpoint/dot services for read_core.cpp's moved surfaces; the definitions
 * stay in usdshade_reader.cpp with the identity-dot machinery and the
 * composed-connection endpoint resolver they wrap. */
bool core_resolve_connected_shader(const pxr::UsdShadeConnectableAPI &source,
                                   const pxr::TfToken &source_name,
                                   const pxr::UsdShadeAttributeType source_type,
                                   const char *expected_id,
                                   const pxr::SdfValueTypeName &expected_type,
                                   pxr::UsdShadeShader *shader,
                                   std::unordered_set<string> *active_endpoints,
                                   int depth,
                                   string *error_message,
                                   const char *expected_output_name = "out",
                                   pxr::UsdAttribute *literal_attribute = nullptr);
bool core_dot_note_is_organizational(const pxr::UsdShadeInput &note);

/* The volume terminal surface (read_core.cpp, step 15 — the phase3m P10.2
 * deferral 2): resolves a volumeshader terminal source into the coefficient
 * bundle plus emission; the only caller is usdshade_reader.cpp's volume
 * terminal path. */
bool core_resolve_volume_terminal_source(const pxr::UsdShadeConnectableAPI &source,
                                         const pxr::TfToken &source_name,
                                         const pxr::UsdShadeAttributeType source_type,
                                         const pxr::SdfValueTypeName &expected_type,
                                         Graph *graph,
                                         int depth,
                                         VolumeTerminal *result,
                                         string *error_message);

/* Closure-walker shared services (the definitions live in read_core.cpp with
 * the walker spine since the step-15 carve-out; the generic-surface/terminal
 * readers in usdshade_reader.cpp call them through these names).
 * core_read_connected_surface_closure is the walker itself, re-entered by
 * the combinator handlers' recursion. */
bool core_read_connected_surface_closure(const pxr::UsdShadeInput &input,
                                         SurfaceClosureKind expected_kind,
                                         Graph *graph,
                                         Link *result,
                                         std::unordered_map<string, string> *emitted_float_shaders,
                                         std::unordered_map<string, string> *emitted_color4_shaders,
                                         std::unordered_map<string, string> *emitted_closure_shaders,
                                         std::unordered_set<string> *active_closure_shaders,
                                         string *error_message);
bool core_read_surface_float_input(const pxr::UsdShadeShader &shader,
                                   const char *nodedef,
                                   const char *input_name,
                                   Graph *graph,
                                   Node *node,
                                   std::unordered_map<string, string> *emitted_float_shaders,
                                   std::unordered_map<string, string> *emitted_color4_shaders,
                                   string *error_message);
bool core_read_surface_color_input(const pxr::UsdShadeShader &shader,
                                   const char *nodedef,
                                   const char *input_name,
                                   Graph *graph,
                                   Node *node,
                                   std::unordered_map<string, string> *emitted_float_shaders,
                                   std::unordered_map<string, string> *emitted_color4_shaders,
                                   string *error_message);
bool core_read_surface_vector3_input(const pxr::UsdShadeShader &shader,
                                     const char *nodedef,
                                     const char *input_name,
                                     Graph *graph,
                                     Node *node,
                                     string *error_message);
bool core_read_surface_boolean_input(const pxr::UsdShadeShader &shader,
                                     const char *nodedef,
                                     const char *input_name,
                                     Node *node,
                                     string *error_message);
bool core_read_surface_string_literal_input(const pxr::UsdShadeShader &shader,
                                            const char *nodedef,
                                            const char *input_name,
                                            Node *node,
                                            string *error_message);
bool core_read_surface_vector2_literal_input(const pxr::UsdShadeShader &shader,
                                             const char *nodedef,
                                             const char *input_name,
                                             Node *node,
                                             string *error_message);
bool core_read_chiang_hair_linked_roughness(const pxr::UsdShadeShader &hair,
                                            Node *node,
                                            string *error_message);
/* The full color-chain entry with the float-memo and selected-output
 * parameters (the closure handlers' artistic-ior/varying-tint reads use the
 * emitted_float_shaders form). */
bool core_read_color_output(const pxr::UsdShadeInput &input,
                            Graph *graph,
                            Link *result,
                            std::unordered_set<string> *active_shaders,
                            std::unordered_map<string, string> *emitted_color4_shaders,
                            int depth,
                            string *error_message,
                            std::unordered_map<string, string> *emitted_float_shaders);

}  // namespace materialx

CCL_NAMESPACE_END
