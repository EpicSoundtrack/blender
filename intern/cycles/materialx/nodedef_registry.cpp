/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "materialx/nodedef_registry.h"

#include "materialx/nodedef_families.h"

#include <cassert>

CCL_NAMESPACE_BEGIN

namespace materialx {

void NodeDefRegistry::add(const char *nodedef_id, const NodeDefHandlers &handlers)
{
  const bool inserted = handlers_.emplace(nodedef_id, handlers).second;
  assert(inserted && "duplicate NodeDef registration");
  (void)inserted;
}

const NodeDefHandlers *NodeDefRegistry::find(const string &nodedef_id) const
{
  const auto it = handlers_.find(nodedef_id);
  return it == handlers_.end() ? nullptr : &it->second;
}

const NodeDefRegistry &nodedef_registry()
{
  static const NodeDefRegistry registry = []() {
    NodeDefRegistry built;
    /* Explicit per-family registration, one call per family file. */
    register_triplanar_nodedefs(built);
    return built;
  }();
  return registry;
}

}  // namespace materialx

CCL_NAMESPACE_END
