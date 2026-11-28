/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <unordered_map>
#include <unordered_set>

#include <pxr/base/gf/vec4f.h>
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

/* Built once from the explicit per-family registration functions below
 * (deterministic order, no static initializers). */
const ReaderRegistry &reader_registry();

/* Per-family reader registration, one function per read_<family>.cpp file.
 * read_registry.cpp calls each exactly once, in declaration order. */
void register_triplanar_reader_nodedefs(ReaderRegistry &registry);

/* Shared reader services for per-family reader files. Defined in
 * usdshade_reader.cpp, forwarding to its file-internal helpers; when a
 * read_core.cpp is carved out, the definitions move there and the `core_`
 * forwarders dissolve into the real names. */

/* How a MaterialX procedural control input is authored. MaterialX allows
 * every noise/fractal control to be a literal, a connection, or omitted (the
 * NodeDef default applies); a typed USD input with no value and no connection
 * means the same as an omitted one. */
enum class ProceduralControl { Default, Literal, Connected, Invalid };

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
bool core_read_color_output(const pxr::UsdShadeInput &input,
                            Graph *graph,
                            Link *result,
                            std::unordered_set<string> *active_shaders,
                            std::unordered_map<string, string> *emitted_color4_shaders,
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

}  // namespace materialx

CCL_NAMESPACE_END
