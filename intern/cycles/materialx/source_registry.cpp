/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/source_registry.h"

#include <utility>

CCL_NAMESPACE_BEGIN

namespace materialx {

uint64_t SourceRegistry::assign(const uint32_t material_session_uid,
                                Graph &&graph,
                                string identity)
{
  thread_scoped_lock lock(mutex_);
  MaterialXSource &source = sources_[material_session_uid];
  source.graph = std::move(graph);
  source.identity = std::move(identity);
  source.revision = ++next_revision_;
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
}

SourceRegistry &source_registry()
{
  static SourceRegistry registry;
  return registry;
}

}  // namespace materialx

CCL_NAMESPACE_END
