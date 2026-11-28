/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "testing/testing.h"

#include "materialx/read_registry.h"

CCL_NAMESPACE_BEGIN

namespace {

bool stub_read(const pxr::UsdShadeShader & /*source*/,
               const string & /*nodedef*/,
               const string & /*shader_path*/,
               materialx::Type /*output_type*/,
               const materialx::ReadContext & /*ctx*/,
               materialx::Link * /*result*/)
{
  return false;
}

}  // namespace

/* Mirror of nodedef_registry_test.cpp for the reader registry: a duplicate
 * NodeDef id must fail loudly in every build type (review finding F2). */
TEST(materialx_read_registry, duplicate_registration_aborts_naming_the_colliding_id)
{
  EXPECT_DEATH(
      {
        materialx::ReaderRegistry registry;
        const materialx::ReaderHandlers handlers{};
        registry.add("ND_phase3b_reader_duplicate_id", handlers);
        registry.add("ND_phase3b_reader_duplicate_id", handlers);
      },
      "duplicate NodeDef reader registration for 'ND_phase3b_reader_duplicate_id'");
}

/* A find miss is a nullptr fall-through to the typed chains, never a throw;
 * default-initialized handlers carry a null read hook (review finding F6),
 * and the worked example -- triplanar's reader family -- is wired into the
 * global registry. */
TEST(materialx_read_registry, find_miss_and_unregistered_ids_fall_through_as_nullptr)
{
  materialx::ReaderRegistry registry;
  EXPECT_EQ(registry.find("ND_phase3b_reader_never_registered"), nullptr);

  materialx::ReaderHandlers handlers;
  EXPECT_EQ(handlers.read, nullptr);

  handlers.read = stub_read;
  registry.add("ND_phase3b_reader_registered_id", handlers);
  const materialx::ReaderHandlers *found = registry.find("ND_phase3b_reader_registered_id");
  ASSERT_NE(found, nullptr);
  EXPECT_EQ(found->read, stub_read);
  EXPECT_EQ(registry.find("ND_phase3b_reader_other_id"), nullptr);

  EXPECT_EQ(materialx::reader_registry().find("ND_phase3b_not_a_real_nodedef"), nullptr);
  const materialx::ReaderHandlers *triplanar = materialx::reader_registry().find(
      "ND_triplanarprojection_color4");
  ASSERT_NE(triplanar, nullptr);
  EXPECT_NE(triplanar->read, nullptr);
}

CCL_NAMESPACE_END
