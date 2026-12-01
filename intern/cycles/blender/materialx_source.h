/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <functional>

#include "util/string.h"
#include "util/unique_ptr.h"
#include "util/types.h"

namespace blender {
struct ID;
struct Material;
}  // namespace blender

CCL_NAMESPACE_BEGIN

class ShaderGraph;

/**
 * The SourceRegistry key for a Blender ID as seen during Cycles sync.
 *
 * Cycles shader sync iterates depsgraph-EVALUATED IDs. An evaluated copy's
 * ID header is rebuilt rather than copied (BKE_libblock_copy_in_lib only
 * copies past the ID header), so the copy does not carry the original's
 * session_uid; the depsgraph instead points the copy at its original through
 * orig_id. Feeders key the registry by the ORIGINAL material's session_uid,
 * so the lookup resolves through orig_id when it is present.
 *
 * Material-preview LOCALIZED copies have no orig_id at all (only the
 * depsgraph sets it); they land on the copy's fresh session_uid, which the
 * preview pipeline registers as a registry lookup alias of the original's
 * uid for the copy's lifetime (SourceRegistry::alias).
 */
uint32_t materialx_source_key(const blender::ID &id);

/**
 * Lower the material's assigned SourceRegistry graph into `graph`.
 *
 * Returns false only when the material has no registry entry (the caller
 * falls through to its other material sources). Once an entry exists the
 * material is selected: a lowering failure logs one stable line, as built by
 * format_lowering_failure_message(), and leaves the graph empty rather than
 * letting an unrelated node tree replace the assigned source.
 *
 * Every lowering outcome is recorded in the registry's status for the
 * material (SourceRegistry::record_lowering), and an exception escaping the
 * lowering is contained as a failure whose reason starts with "internal
 * error: ". When `r_failure_reason` is given it is cleared on entry and holds
 * the single-line, non-empty failure reason when the lowering failed.
 */
bool build_materialx_graph_from_source_registry(const blender::Material &material,
                                                ShaderGraph *graph,
                                                string *r_failure_reason = nullptr);

/**
 * The single-line log message for a failed lowering:
 *
 *   MaterialX source could not be lowered [material "<name>", revision <n>]: <reason>
 *
 * `revision` is printed in decimal and `reason` verbatim (callers pass the
 * single-line output of describe_lowering_failure). In `material_name` every
 * double quote becomes an apostrophe and every line-splitting character (C0
 * controls including CR and LF, DEL, U+0085, U+2028, U+2029) becomes a space,
 * so the first `", revision <digits>]:` on the line is always the real
 * terminator of the bracketed segment, whatever the name contains. Everything
 * else, including brackets, colons, spaces and non-ASCII text, is kept.
 */
string format_lowering_failure_message(const string &material_name,
                                       uint64_t revision,
                                       const string &reason);

/**
 * Run a lowering step so that an exception escaping it becomes a failure:
 * the step's reason is replaced by "internal error: <what>" ("internal error:
 * unknown exception" when the thrown object is not a std::exception).
 * Whenever the step fails, thrown or reported by returning false, everything
 * it added to `graph` is removed again, links into nodes that were already
 * there included (materialx::roll_back_lowered_nodes), so the graph is as it
 * was before the step. The sync seam's failure boundary; exposed so the
 * containment itself can be exercised.
 */
bool lower_with_containment(ShaderGraph *graph,
                            string *r_error,
                            const std::function<bool(string *)> &lowering);

/**
 * Whether the Cycles add-on preference "use_materialx_error_shader" is on.
 * Read from the user preferences each time it is asked, false when the Cycles
 * add-on or the property is missing. Only consulted after a lowering has
 * failed, so it costs nothing on any other path.
 */
bool materialx_error_shader_enabled();

/**
 * Give a material whose MaterialX source failed to lower a visible result.
 * When `enabled` is false nothing changes and false is returned. Otherwise
 * `graph` is replaced by a fresh graph holding exactly one constant magenta
 * Emission (1, 0, 1) with strength 1 connected to the output's Surface
 * socket (Blender's missing-resource convention), nothing connected to Volume
 * or Displacement, and true is returned.
 */
bool apply_materialx_error_shader(unique_ptr<ShaderGraph> &graph, bool enabled);

/**
 * What the Python status query reports for one material: the registry's
 * LoweringStatus in the four fields the reply carries. `state` is one of
 * "unassigned" (no entry and no recorded refusal), "refused", "assigned",
 * "lowered" or "lower_failed"; `error` is non-empty exactly for "refused" and
 * "lower_failed".
 */
struct MaterialXSourceStatusReply {
  string state;
  string phase;
  string error;
  uint64_t revision = 0;
};

/** The status reply for the material's original session_uid. */
MaterialXSourceStatusReply materialx_source_status_reply(uint32_t material_session_uid);

/**
 * Remove the material's SourceRegistry entry, deselecting MaterialX for it:
 * the next sync falls through to the material's ordinary node-tree path. This
 * is the one downstream removal entry the `_cycles.materialx_clear_source`
 * Python function wraps, the disable semantics of the source-registry
 * transport.
 *
 * Returns true when an assigned entry was removed and false when the material
 * had none. Clearing a material with no entry is not an error and changes
 * nothing, so repeated clears are safe (idempotent).
 */
bool clear_materialx_source(uint32_t material_session_uid);

#if defined(WITH_USD)
/**
 * Parse a USDA document once, read the named material into the MaterialX
 * intermediate graph, and assign it to the SourceRegistry under the given
 * Material session_uid. This is the one downstream assignment entry the
 * `_cycles.materialx_assign_source` Python function wraps.
 *
 * On success `r_phase` is "assigned" and `r_revision` carries the new
 * registry revision; on failure `r_phase` is "parse" or "read" and `r_error`
 * says why, and the registry is left unchanged.
 */
bool assign_materialx_source_from_usda(uint32_t material_session_uid,
                                       const string &usda,
                                       const string &material_path,
                                       string *r_phase,
                                       string *r_error,
                                       uint64_t *r_revision);
#endif

CCL_NAMESPACE_END
