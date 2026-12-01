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
 * What the registry knows about the most recent attempt to use a material's
 * MaterialX source. Lowering happens later than assignment, per Cycles sync,
 * so this record is the only place a refusal or a lowering failure outlives
 * the call that produced it.
 *
 * One record per ORIGINAL material key (never per alias). Invariant:
 * `error` is non-empty and single-line exactly when `state` is Refused or
 * LowerFailed.
 */
struct LoweringStatus {
  enum class State {
    /** An assignment was refused and the material has no entry. */
    Refused,
    /** An entry exists and no sync has lowered it yet. */
    Assigned,
    /** The last sync lowered this entry revision successfully. */
    Lowered,
    /** The last sync's lowering of this entry revision failed. */
    LowerFailed,
  };

  State state = State::Assigned;
  /** "parse" or "read" (Refused), "assigned", or "lower" (Lowered, LowerFailed). */
  string phase;
  string error;
  /** The entry revision this record describes; 0 for a refusal with no entry. */
  uint64_t revision = 0;
};

/** The lowercase name of a status state, as external consumers see it. */
const char *lowering_state_name(LoweringStatus::State state);

/**
 * Turn a raw failure reason into the single non-empty line every consumer
 * (log scrapers, the status record, UI reports) can rely on: an empty or
 * whitespace-only reason becomes `unrecorded_lowering_failure_reason`, runs of
 * line-splitting characters (CR, LF, VT, FF, FS, GS, RS, U+0085, U+2028,
 * U+2029) collapse to one space, and surrounding whitespace is trimmed, in the
 * sense of a Python or regex `\s` (so NBSP and the other Unicode spaces
 * included). Idempotent.
 */
string describe_lowering_failure(const string &raw);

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

  /** Remove every entry, alias and status record (test support / whole-session reset). */
  void clear_all();

  /**
   * Record that an assignment for this material was refused. Ignored when the
   * material has an entry: a refused re-assignment leaves the previous valid
   * entry and its status untouched, exactly as it leaves the entry. The error
   * is stored single-line and never empty.
   */
  void record_refusal(uint32_t material_session_uid, const string &phase, const string &error);

  /**
   * Record the outcome of lowering the entry at `entry_revision`. The uid is
   * resolved like lookup() (one alias hop), so a preview copy and its
   * original share one record. The write is dropped when the material has no
   * entry or its entry has since been replaced (`entry_revision` is no longer
   * current), so a concurrent re-assignment can never be marked lowered or
   * failed by a stale result. A failure's error is stored via
   * describe_lowering_failure().
   */
  void record_lowering(uint32_t material_session_uid,
                       uint64_t entry_revision,
                       bool ok,
                       const string &error);

  /**
   * The status record for the key, resolved like lookup(). False when the
   * material has neither an entry nor a recorded refusal (unassigned).
   * assign() resets the record to Assigned; clear() and clear_all() erase it.
   */
  bool status(uint32_t material_session_uid, LoweringStatus *r_status) const;

 private:
  mutable thread_mutex mutex_;
  unordered_map<uint32_t, MaterialXSource> sources_;
  unordered_map<uint32_t, uint32_t> aliases_;
  unordered_map<uint32_t, LoweringStatus> statuses_;
  uint64_t next_revision_ = 0;
};

/** The process-wide registry that the feeders and the sync lookup share. */
SourceRegistry &source_registry();

}  // namespace materialx

CCL_NAMESPACE_END
