/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/read_registry.h"

#include <cassert>

CCL_NAMESPACE_BEGIN

namespace materialx {

void ReaderRegistry::add(const char *nodedef_id, const ReaderHandlers &handlers)
{
  const bool inserted = handlers_.emplace(nodedef_id, handlers).second;
  assert(inserted && "duplicate NodeDef reader registration");
  (void)inserted;
}

const ReaderHandlers *ReaderRegistry::find(const string &nodedef_id) const
{
  const auto it = handlers_.find(nodedef_id);
  return it == handlers_.end() ? nullptr : &it->second;
}

const ReaderRegistry &reader_registry()
{
  static const ReaderRegistry registry = []() {
    ReaderRegistry built;
    /* Explicit per-family registration, one call per family file; the first
     * family lands with the triplanar move. */
    return built;
  }();
  return registry;
}

}  // namespace materialx

CCL_NAMESPACE_END
