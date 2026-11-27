/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <unordered_map>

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
};

struct ReaderHandlers {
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
               Link *result);
};

class ReaderRegistry {
 public:
  /* A duplicate id is a programming error: assert. */
  void add(const char *nodedef_id, const ReaderHandlers &handlers);
  /* nullptr if unregistered. */
  const ReaderHandlers *find(const string &nodedef_id) const;

 private:
  unordered_map<string, ReaderHandlers> handlers_;
};

/* Built once from the explicit per-family registration functions declared in
 * nodedef_families.h (deterministic order, no static initializers). */
const ReaderRegistry &reader_registry();

}  // namespace materialx

CCL_NAMESPACE_END
