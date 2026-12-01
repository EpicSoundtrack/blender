/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/source_registry.h"

#include <utility>

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

bool is_reason_space(const char c)
{
  return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

/* The reason with CR/LF runs collapsed to one space and surrounding
 * whitespace removed; empty when nothing but whitespace was given. */
string single_line_reason(const string &raw)
{
  string line;
  line.reserve(raw.size());
  bool pending_break = false;
  for (const char c : raw) {
    if (c == '\r' || c == '\n') {
      pending_break = true;
      continue;
    }
    if (pending_break) {
      line += ' ';
      pending_break = false;
    }
    line += c;
  }
  size_t first = 0;
  while (first < line.size() && is_reason_space(line[first])) {
    first++;
  }
  size_t last = line.size();
  while (last > first && is_reason_space(line[last - 1])) {
    last--;
  }
  return line.substr(first, last - first);
}

}  // namespace

const char *lowering_state_name(const LoweringStatus::State state)
{
  switch (state) {
    case LoweringStatus::State::Refused:
      return "refused";
    case LoweringStatus::State::Assigned:
      return "assigned";
    case LoweringStatus::State::Lowered:
      return "lowered";
    case LoweringStatus::State::LowerFailed:
      return "lower_failed";
  }
  return "";
}

string describe_lowering_failure(const string &raw)
{
  string line = single_line_reason(raw);
  return line.empty() ? string(unrecorded_lowering_failure_reason) : line;
}

uint64_t SourceRegistry::assign(const uint32_t material_session_uid,
                                Graph &&graph,
                                string identity)
{
  thread_scoped_lock lock(mutex_);
  MaterialXSource &source = sources_[material_session_uid];
  source.graph = std::move(graph);
  source.identity = std::move(identity);
  source.revision = ++next_revision_;

  /* Lowering of the new revision is pending: a stale Lowered or LowerFailed
   * record must not describe it. */
  LoweringStatus &status = statuses_[material_session_uid];
  status.state = LoweringStatus::State::Assigned;
  status.phase = "assigned";
  status.error.clear();
  status.revision = source.revision;
  return source.revision;
}

const MaterialXSource *SourceRegistry::lookup(const uint32_t material_session_uid) const
{
  thread_scoped_lock lock(mutex_);
  auto it = sources_.find(material_session_uid);
  if (it == sources_.end()) {
    /* One alias hop, for preview-localized Material copies (header
     * rationale): a registered alias resolves to the ORIGINAL's current
     * entry, and misses like any other key when the original has none. */
    const auto alias_it = aliases_.find(material_session_uid);
    if (alias_it == aliases_.end()) {
      return nullptr;
    }
    it = sources_.find(alias_it->second);
    if (it == sources_.end()) {
      return nullptr;
    }
  }
  return &it->second;
}

bool SourceRegistry::clear(const uint32_t material_session_uid)
{
  thread_scoped_lock lock(mutex_);
  statuses_.erase(material_session_uid);
  return sources_.erase(material_session_uid) != 0;
}

void SourceRegistry::alias(const uint32_t alias_session_uid, const uint32_t original_session_uid)
{
  if (alias_session_uid == original_session_uid) {
    return;
  }
  thread_scoped_lock lock(mutex_);
  aliases_[alias_session_uid] = original_session_uid;
}

bool SourceRegistry::unalias(const uint32_t alias_session_uid)
{
  thread_scoped_lock lock(mutex_);
  return aliases_.erase(alias_session_uid) != 0;
}

void SourceRegistry::clear_all()
{
  thread_scoped_lock lock(mutex_);
  sources_.clear();
  aliases_.clear();
  statuses_.clear();
}

void SourceRegistry::record_refusal(const uint32_t material_session_uid,
                                    const string &phase,
                                    const string &error)
{
  thread_scoped_lock lock(mutex_);
  if (sources_.find(material_session_uid) != sources_.end()) {
    return;
  }
  string reason = single_line_reason(error);
  if (reason.empty()) {
    reason = "MaterialX source assignment was refused (no reason was recorded)";
  }
  LoweringStatus &status = statuses_[material_session_uid];
  status.state = LoweringStatus::State::Refused;
  status.phase = phase;
  status.error = std::move(reason);
  status.revision = 0;
}

void SourceRegistry::record_lowering(const uint32_t material_session_uid,
                                     const uint64_t entry_revision,
                                     const bool ok,
                                     const string &error)
{
  thread_scoped_lock lock(mutex_);
  uint32_t key = material_session_uid;
  if (sources_.find(key) == sources_.end()) {
    const auto alias_it = aliases_.find(key);
    if (alias_it == aliases_.end()) {
      return;
    }
    key = alias_it->second;
  }
  const auto source_it = sources_.find(key);
  if (source_it == sources_.end() || source_it->second.revision != entry_revision) {
    return;
  }

  LoweringStatus &status = statuses_[key];
  status.state = ok ? LoweringStatus::State::Lowered : LoweringStatus::State::LowerFailed;
  status.phase = "lower";
  status.error = ok ? string() : describe_lowering_failure(error);
  status.revision = entry_revision;
}

bool SourceRegistry::status(const uint32_t material_session_uid, LoweringStatus *r_status) const
{
  thread_scoped_lock lock(mutex_);
  auto it = statuses_.find(material_session_uid);
  if (it == statuses_.end()) {
    /* One alias hop, as in lookup(). */
    const auto alias_it = aliases_.find(material_session_uid);
    if (alias_it == aliases_.end()) {
      return false;
    }
    it = statuses_.find(alias_it->second);
    if (it == statuses_.end()) {
      return false;
    }
  }
  if (r_status != nullptr) {
    *r_status = it->second;
  }
  return true;
}

SourceRegistry &source_registry()
{
  static SourceRegistry registry;
  return registry;
}

}  // namespace materialx

CCL_NAMESPACE_END
