/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "materialx/graph.h"

#include "util/map.h"
#include "util/string.h"
#include "util/thread.h"
#include "util/types.h"

CCL_NAMESPACE_BEGIN

namespace materialx {

/**
 * The transport id the Python materialx_capabilities() reply reports: the
 * source-registry contract (a document parsed once at assignment, keyed by
 * the Material's session_uid, re-lowered per sync) that replaced the
 * five-ID-property transport ("cycles-native-idproperties-v1"). External
 * consumers gate on this exact string.
 */
inline constexpr char source_registry_transport[] = "cycles-native-source-v2";

/**
 * One assigned MaterialX source for a Blender Material: the intermediate
 * `Graph` parsed exactly once when the source was assigned, plus a
 * provenance string and a monotonic assignment revision.
 *
 * The registry stores the parsed `Graph`, never USD objects or USDA text:
 * nothing USD-side outlives the assignment call, so there is no stage
 * lifetime coupling, and every subsequent Cycles sync re-lowers this same
 * graph without re-parsing. The per-sync parse cost this removes is measured
 * by materialx_source_cache_test.cpp.
 */
struct MaterialXSource {
  Graph graph;
  /**
   * Diagnostics only, never a cache key: "<root-layer identifier>|<material
   * prim path>" for importer-fed entries, "assigned:usda|<material prim
   * path>" for entries fed through the Python assignment entry.
   */
  string identity;
  /**
   * Monotonic per-registry assignment counter, bumped by every assign(), so
   * a replaced source is observable without comparing graph contents.
   */
  uint64_t revision = 0;
};

/**
 * Process-wide map from a Blender Material's `ID::session_uid` to its
 * assigned MaterialX source.
 *
 * Registry membership IS MaterialX selection: a material with an entry has
 * the entry's graph lowered for it during Cycles shader sync, and a material
 * without one keeps its ordinary node-tree path. No marker is stored on the
 * Material itself. Entries live until re-assignment, clear(), or process
 * exit; the registry is session-scoped and nothing in it persists in the
 * .blend file (the USD importer's Preview Surface node tree is the
 * persistent degraded form a saved file keeps).
 *
 * Thread contract: every member takes the registry mutex, so concurrent
 * calls are safe with respect to the map itself. lookup() returns a pointer
 * into the map; assigning or clearing the SAME key replaces or invalidates
 * what that pointer refers to, so a caller must not hold a looked-up pointer
 * across a feeder call for the same material. In Blender, both feeders
 * (importer and Python assignment) and Cycles shader sync run on the main
 * thread, which serializes them in practice.
 */
class SourceRegistry {
 public:
  /**
   * Store (or replace) the source for a material key. Returns the new
   * entry's revision.
   */
  uint64_t assign(uint32_t material_session_uid, Graph &&graph, string identity);

  /** The current entry for the key, or nullptr when the material has none. */
  const MaterialXSource *lookup(uint32_t material_session_uid) const;

  /** Remove one entry; false when the material had none. */
  bool clear(uint32_t material_session_uid);

  /**
   * Register `alias_session_uid` so that lookup() resolves it to
   * `original_session_uid`'s entry.
   *
   * This is the preview-localization carrier: Blender's preview pipeline
   * localizes the Material into a separate preview Main, and the localized
   * copy's ID header is rebuilt rather than copied -- it gets a fresh
   * session_uid and no orig_id link back to the original -- so a direct
   * lookup for the copy misses. The localization site registers the copy's
   * session_uid as an alias of the original's when the copy is made (the
   * only moment both uids are in hand) and unalias()es it when the copy is
   * freed.
   *
   * An alias is a lookup indirection, never an entry: it does not select
   * MaterialX for anything by itself, lookup() through it misses whenever
   * the aliased ORIGINAL has no current entry, and it follows a later
   * assign()/clear() of the original exactly like a direct lookup would.
   * Aliases resolve in one hop and never chain. A self-alias is ignored.
   * Re-registering an alias uid replaces its target.
   */
  void alias(uint32_t alias_session_uid, uint32_t original_session_uid);

  /**
   * Remove one alias; false when none was registered for that uid. Entries
   * are never touched: the aliased original keeps its source.
   */
  bool unalias(uint32_t alias_session_uid);

  /** Remove every entry and alias (test support / whole-session reset). */
  void clear_all();

 private:
  mutable thread_mutex mutex_;
  unordered_map<uint32_t, MaterialXSource> sources_;
  unordered_map<uint32_t, uint32_t> aliases_;
  uint64_t next_revision_ = 0;
};

/** The process-wide registry that the feeders and the sync lookup share. */
SourceRegistry &source_registry();

}  // namespace materialx

CCL_NAMESPACE_END
