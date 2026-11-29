/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "testing/testing.h"

#include <thread>
#include <vector>

#include "materialx/source_registry.h"

CCL_NAMESPACE_BEGIN

namespace {

materialx::Graph graph_with_float_constant(const char *node_name, const float value)
{
  materialx::Graph source;
  materialx::Node constant;
  constant.name = node_name;
  constant.nodedef = "ND_dot_float";
  constant.inputs["in"] = value;
  constant.outputs["out"] = materialx::Type::Float;
  source.nodes.push_back(std::move(constant));
  return source;
}

TEST(materialx_source_registry, lookup_misses_when_nothing_assigned)
{
  materialx::SourceRegistry registry;
  EXPECT_EQ(registry.lookup(7u), nullptr);
  EXPECT_FALSE(registry.clear(7u));
}

TEST(materialx_source_registry, assign_then_lookup_returns_graph_identity_and_revision)
{
  materialx::SourceRegistry registry;
  const uint64_t revision = registry.assign(
      11u, graph_with_float_constant("Constant", 0.25f), "layer.usda|/Looks/Material");

  const materialx::MaterialXSource *source = registry.lookup(11u);
  ASSERT_NE(source, nullptr);
  EXPECT_EQ(source->revision, revision);
  EXPECT_EQ(source->identity, "layer.usda|/Looks/Material");
  ASSERT_EQ(source->graph.nodes.size(), 1u);
  EXPECT_EQ(source->graph.nodes[0].name, "Constant");
  EXPECT_EQ(source->graph.nodes[0].nodedef, "ND_dot_float");

  /* The process-wide accessor hands back one shared registry object. */
  EXPECT_EQ(&materialx::source_registry(), &materialx::source_registry());
}

TEST(materialx_source_registry, reassign_replaces_graph_and_bumps_revision_monotonically)
{
  materialx::SourceRegistry registry;
  const uint64_t first = registry.assign(3u, graph_with_float_constant("First", 0.1f), "a|/M");
  const uint64_t other_key = registry.assign(4u, graph_with_float_constant("Other", 0.2f), "b|/M");
  const uint64_t second = registry.assign(3u, graph_with_float_constant("Second", 0.3f), "c|/M");

  /* Monotonic across the whole registry, not per key. */
  EXPECT_LT(first, other_key);
  EXPECT_LT(other_key, second);

  const materialx::MaterialXSource *replaced = registry.lookup(3u);
  ASSERT_NE(replaced, nullptr);
  EXPECT_EQ(replaced->revision, second);
  EXPECT_EQ(replaced->identity, "c|/M");
  ASSERT_EQ(replaced->graph.nodes.size(), 1u);
  EXPECT_EQ(replaced->graph.nodes[0].name, "Second");

  /* The other key's entry is untouched by the replacement. */
  const materialx::MaterialXSource *other = registry.lookup(4u);
  ASSERT_NE(other, nullptr);
  EXPECT_EQ(other->revision, other_key);
  EXPECT_EQ(other->graph.nodes[0].name, "Other");
}

TEST(materialx_source_registry, clear_removes_only_the_cleared_material)
{
  materialx::SourceRegistry registry;
  registry.assign(1u, graph_with_float_constant("Kept", 0.5f), "kept|/M");
  registry.assign(2u, graph_with_float_constant("Cleared", 0.75f), "cleared|/M");

  EXPECT_TRUE(registry.clear(2u));
  EXPECT_EQ(registry.lookup(2u), nullptr);
  /* Clearing an already-cleared key reports absence instead of succeeding. */
  EXPECT_FALSE(registry.clear(2u));

  const materialx::MaterialXSource *kept = registry.lookup(1u);
  ASSERT_NE(kept, nullptr);
  EXPECT_EQ(kept->graph.nodes[0].name, "Kept");
}

TEST(materialx_source_registry, clear_all_empties_every_entry)
{
  materialx::SourceRegistry registry;
  registry.assign(1u, graph_with_float_constant("A", 0.1f), "a|/M");
  registry.assign(2u, graph_with_float_constant("B", 0.2f), "b|/M");

  registry.clear_all();
  EXPECT_EQ(registry.lookup(1u), nullptr);
  EXPECT_EQ(registry.lookup(2u), nullptr);

  /* The revision counter does not restart after a reset: a later assignment
   * is still observably newer than anything handed out before the reset. */
  const uint64_t after_reset = registry.assign(3u, graph_with_float_constant("C", 0.3f), "c|/M");
  EXPECT_GE(after_reset, 3u);
}

TEST(materialx_source_registry, concurrent_assign_and_lookup_on_distinct_keys_is_safe)
{
  materialx::SourceRegistry registry;
  constexpr int threads_count = 8;
  constexpr int keys_per_thread = 32;

  std::vector<std::thread> threads;
  threads.reserve(threads_count);
  for (int thread_index = 0; thread_index < threads_count; thread_index++) {
    threads.emplace_back([&registry, thread_index]() {
      for (int key_index = 0; key_index < keys_per_thread; key_index++) {
        const uint32_t key = uint32_t(thread_index * keys_per_thread + key_index);
        registry.assign(key, graph_with_float_constant("Threaded", float(key)), "thread|/M");
        const materialx::MaterialXSource *source = registry.lookup(key);
        /* Distinct keys: nothing replaces this entry, so the looked-up
         * pointer is valid and carries this thread's node. */
        EXPECT_NE(source, nullptr);
        EXPECT_EQ(source->graph.nodes[0].name, "Threaded");
      }
    });
  }
  for (std::thread &thread : threads) {
    thread.join();
  }

  for (uint32_t key = 0; key < uint32_t(threads_count * keys_per_thread); key++) {
    EXPECT_NE(registry.lookup(key), nullptr);
  }
}

}  // namespace

CCL_NAMESPACE_END
