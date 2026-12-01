/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/source_registry.h"

#include <utility>

CCL_NAMESPACE_BEGIN

namespace materialx {

namespace {

/* One whitespace character at s[i], as a Python or regex `\s` over text sees
 * it, so a reason trimmed here is exactly what such a consumer captures:
 * ASCII space, tab, the C0 line breaks and separators (LF, VT, FF, CR,
 * FS..US) and U+0085, U+00A0, U+1680, U+2000..U+200A, U+2028, U+2029, U+202F,
 * U+205F and U+3000 in UTF-8. `splits_lines` marks the characters that also
 * split lines (LF, VT, FF, CR, FS, GS, RS, NEL, LS, PS). */
struct ReasonSpace {
  size_t length = 0;
  bool splits_lines = false;
};

ReasonSpace reason_space_at(const string &s, const size_t i)
{
  const auto byte = [&](const size_t k) { return k < s.size() ? uint32_t(uint8_t(s[k])) : 0u; };
  const uint32_t lead = byte(i);
  if (lead < 0x80) {
    const bool space = lead == ' ' || (lead >= 0x09 && lead <= 0x0d) ||
                       (lead >= 0x1c && lead <= 0x1f);
    return {space ? size_t(1) : size_t(0), (lead >= 0x0a && lead <= 0x0d) ||
                                               (lead >= 0x1c && lead <= 0x1e)};
  }
  const size_t length = lead >= 0xe0 && lead <= 0xef ? 3 : (lead >= 0xc2 && lead <= 0xdf ? 2 : 0);
  if (length == 0) {
    return {};
  }
  uint32_t cp = lead & (length == 2 ? 0x1f : 0x0f);
  for (size_t k = 1; k < length; k++) {
    if ((byte(i + k) & 0xc0) != 0x80) {
      return {};
    }
    cp = (cp << 6) | (byte(i + k) & 0x3f);
  }
  const bool splits = cp == 0x85 || cp == 0x2028 || cp == 0x2029;
  const bool space = splits || cp == 0xa0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200a) ||
                     cp == 0x202f || cp == 0x205f || cp == 0x3000;
  /* A three-byte form below U+0800 is overlong, not text. */
  if (!space || (length == 3 && cp < 0x800)) {
    return {};
  }
  return {length, splits};
}

/* The reason with every run of line-splitting characters collapsed to one
 * space and surrounding whitespace removed; empty when nothing but whitespace
 * was given. */
string single_line_reason(const string &raw)
{
  string line;
  line.reserve(raw.size());
  bool pending_break = false;
  for (size_t i = 0; i < raw.size();) {
    const ReasonSpace space = reason_space_at(raw, i);
    if (space.splits_lines) {
      pending_break = true;
      i += space.length;
      continue;
    }
    if (pending_break) {
      line += ' ';
      pending_break = false;
    }
    const size_t length = space.length != 0 ? space.length : 1;
    line.append(raw, i, length);
    i += length;
  }
  size_t first = 0;
  while (first < line.size() && reason_space_at(line, first).length != 0) {
    first += reason_space_at(line, first).length;
  }
  size_t last = line.size();
  for (bool trimmed = true; trimmed && last > first;) {
    trimmed = false;
    for (size_t length = 1; length <= 3 && length <= last - first && !trimmed; length++) {
      if (reason_space_at(line, last - length).length == length) {
        last -= length;
        trimmed = true;
      }
    }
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
