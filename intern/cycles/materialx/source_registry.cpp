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
  const auto it = sources_.find(material_session_uid);
  return it == sources_.end() ? nullptr : &it->second;
}

bool SourceRegistry::clear(const uint32_t material_session_uid)
{
  thread_scoped_lock lock(mutex_);
  return sources_.erase(material_session_uid) != 0;
}

void SourceRegistry::clear_all()
{
  thread_scoped_lock lock(mutex_);
  sources_.clear();
}

SourceRegistry &source_registry()
{
  static SourceRegistry registry;
  return registry;
}

}  // namespace materialx

CCL_NAMESPACE_END
