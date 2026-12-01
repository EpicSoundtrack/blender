/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "testing/testing.h"

#include <thread>
#include <vector>

#include "materialx/source_registry.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"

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

bool lowered_value_node_present(ShaderGraph &graph, const char *node_name)
{
  for (ShaderNode *node : graph.nodes) {
    if (string(node->name.c_str()) == node_name) {
      return dynamic_cast<ValueNode *>(node) != nullptr;
    }
  }
  return false;
}

TEST(materialx_source_registry, hit_relowers_cached_graph_without_reassignment)
{
  materialx::SourceRegistry registry;
  registry.assign(9u, graph_with_float_constant("Constant", 0.25f), "cached|/M");

  const materialx::MaterialXSource *entry = registry.lookup(9u);
  ASSERT_NE(entry, nullptr);
  const uint64_t revision = entry->revision;

  /* The per-sync shape after assignment: lookup + lower, repeatedly. This
   * translation unit (and the registry's own) has no USD parse path at all --
   * parsing exists only in the assignment feeders -- so a stable entry
   * pointer and an unchanged revision across repeated lowers are the
   * observable no-re-parse property: nothing re-parsed because nothing
   * re-assigned. */
  for (int iteration = 0; iteration < 100; iteration++) {
    const materialx::MaterialXSource *source = registry.lookup(9u);
    ASSERT_EQ(source, entry);
    ASSERT_EQ(source->revision, revision);
    ShaderGraph graph;
    string error;
    ASSERT_TRUE(materialx::lower(source->graph, &graph, &error)) << error;
    ASSERT_TRUE(lowered_value_node_present(graph, "Constant"));
  }
}

TEST(materialx_source_registry, miss_returns_null_so_callers_fall_through)
{
  materialx::SourceRegistry registry;
  registry.assign(21u, graph_with_float_constant("Unrelated", 0.5f), "other|/M");

  /* The sync seam's miss contract: an unassigned material returns null --
   * never some other material's entry -- and the caller falls through to its
   * other material sources unchanged. */
  EXPECT_EQ(registry.lookup(22u), nullptr);
  EXPECT_EQ(registry.lookup(0u), nullptr);
}

TEST(materialx_source_registry, reassign_switches_the_lowered_result)
{
  materialx::SourceRegistry registry;
  registry.assign(13u, graph_with_float_constant("First", 0.25f), "first|/M");

  {
    ShaderGraph graph;
    string error;
    const materialx::MaterialXSource *source = registry.lookup(13u);
    ASSERT_NE(source, nullptr);
    ASSERT_TRUE(materialx::lower(source->graph, &graph, &error)) << error;
    EXPECT_TRUE(lowered_value_node_present(graph, "First"));
  }

  registry.assign(13u, graph_with_float_constant("Second", 0.75f), "second|/M");

  {
    ShaderGraph graph;
    string error;
    const materialx::MaterialXSource *source = registry.lookup(13u);
    ASSERT_NE(source, nullptr);
    ASSERT_TRUE(materialx::lower(source->graph, &graph, &error)) << error;
    EXPECT_TRUE(lowered_value_node_present(graph, "Second"));
    EXPECT_FALSE(lowered_value_node_present(graph, "First"));
  }
}

TEST(materialx_source_registry, alias_resolves_the_original_entry_for_a_localized_copy_uid)
{
  materialx::SourceRegistry registry;
  const uint64_t revision = registry.assign(
      5u, graph_with_float_constant("Constant", 0.25f), "layer.usda|/Looks/Material");

  /* The preview-localization carrier: the localized copy's fresh uid is
   * registered as an alias of the original's, and a lookup through it hands
   * back the SAME entry (same object, same revision) a direct lookup of the
   * original does. */
  registry.alias(99u, 5u);
  const materialx::MaterialXSource *via_alias = registry.lookup(99u);
  ASSERT_NE(via_alias, nullptr);
  EXPECT_EQ(via_alias, registry.lookup(5u));
  EXPECT_EQ(via_alias->revision, revision);

  /* Publish-after-preview ordering: an alias registered before the original
   * has an entry misses until the assignment lands, then resolves. */
  registry.alias(98u, 6u);
  EXPECT_EQ(registry.lookup(98u), nullptr);
  registry.assign(6u, graph_with_float_constant("Late", 0.5f), "late|/M");
  const materialx::MaterialXSource *late = registry.lookup(98u);
  ASSERT_NE(late, nullptr);
  EXPECT_EQ(late->graph.nodes[0].name, "Late");

  /* A reassignment of the original is seen through the alias: the alias is
   * an indirection, never a snapshot. */
  registry.assign(5u, graph_with_float_constant("Replaced", 0.75f), "replaced|/M");
  const materialx::MaterialXSource *replaced = registry.lookup(99u);
  ASSERT_NE(replaced, nullptr);
  EXPECT_EQ(replaced->graph.nodes[0].name, "Replaced");
}

TEST(materialx_source_registry, alias_never_fabricates_an_entry_and_misses_when_target_cleared)
{
  materialx::SourceRegistry registry;
  registry.assign(7u, graph_with_float_constant("Target", 0.25f), "target|/M");
  registry.assign(8u, graph_with_float_constant("Unrelated", 0.5f), "unrelated|/M");
  registry.alias(90u, 7u);

  /* Clearing the ORIGINAL makes every route to it miss -- the alias never
   * falls back to another material's entry and never resurrects anything. */
  EXPECT_TRUE(registry.clear(7u));
  EXPECT_EQ(registry.lookup(7u), nullptr);
  EXPECT_EQ(registry.lookup(90u), nullptr);

  /* A later re-assignment of the original resolves through the still
   * registered alias again. */
  registry.assign(7u, graph_with_float_constant("Fresh", 0.75f), "fresh|/M");
  const materialx::MaterialXSource *fresh = registry.lookup(90u);
  ASSERT_NE(fresh, nullptr);
  EXPECT_EQ(fresh->graph.nodes[0].name, "Fresh");

  /* An alias uid that was never registered stays an ordinary miss, and a
   * self-alias is ignored rather than stored. */
  EXPECT_EQ(registry.lookup(91u), nullptr);
  registry.alias(8u, 8u);
  const materialx::MaterialXSource *unrelated = registry.lookup(8u);
  ASSERT_NE(unrelated, nullptr);
  EXPECT_EQ(unrelated->graph.nodes[0].name, "Unrelated");
}

TEST(materialx_source_registry, unalias_and_clear_all_drop_aliases_without_touching_entries)
{
  materialx::SourceRegistry registry;
  registry.assign(12u, graph_with_float_constant("Kept", 0.25f), "kept|/M");
  registry.alias(92u, 12u);
  ASSERT_NE(registry.lookup(92u), nullptr);

  /* unalias removes exactly the indirection: the alias uid misses again,
   * the original keeps its entry, and a repeated unalias reports absence
   * (the preview free path may run against an already dropped alias). */
  EXPECT_TRUE(registry.unalias(92u));
  EXPECT_EQ(registry.lookup(92u), nullptr);
  ASSERT_NE(registry.lookup(12u), nullptr);
  EXPECT_FALSE(registry.unalias(92u));

  /* clear_all drops aliases with the entries: after the reset a re-assigned
   * original does NOT resolve through a pre-reset alias. */
  registry.alias(93u, 12u);
  registry.clear_all();
  EXPECT_EQ(registry.lookup(12u), nullptr);
  registry.assign(12u, graph_with_float_constant("Second", 0.5f), "second|/M");
  EXPECT_NE(registry.lookup(12u), nullptr);
  EXPECT_EQ(registry.lookup(93u), nullptr);
}

TEST(materialx_source_registry, alias_to_an_aliased_uid_misses_rather_than_chaining)
{
  /* The documented one-hop contract: an alias pointing at a uid that is
   * itself only an alias does NOT resolve transitively. A refactor to
   * chained resolution would change the carrier's semantics class, so the
   * miss is pinned here. */
  materialx::SourceRegistry registry;
  registry.assign(5u, graph_with_float_constant("Original", 0.25f), "original|/M");
  registry.alias(50u, 5u);
  registry.alias(51u, 50u);
  ASSERT_NE(registry.lookup(50u), nullptr);
  EXPECT_EQ(registry.lookup(51u), nullptr);
}

TEST(materialx_source_registry, capabilities_transport_names_the_source_registry_contract)
{
  /* The exact capability transport id the Python materialx_capabilities()
   * reply reports (it reads this same constant) and the one external
   * consumers gate on: the v2 source-registry contract, not the retired
   * five-ID-property id. */
  EXPECT_STREQ(materialx::source_registry_transport, "cycles-native-source-v2");
}

TEST(materialx_source_registry, clear_of_unknown_key_reports_absence_and_changes_nothing)
{
  materialx::SourceRegistry registry;
  /* Clearing a key that was never assigned is not an error: it reports
   * absence, repeatedly, and leaves every other entry untouched. The Python
   * removal entry (materialx_clear_source) surfaces exactly this bool as
   * False, so a disable call for a material with no entry is safely
   * idempotent. */
  EXPECT_FALSE(registry.clear(40u));
  EXPECT_FALSE(registry.clear(40u));

  registry.assign(41u, graph_with_float_constant("Kept", 0.5f), "kept|/M");
  EXPECT_FALSE(registry.clear(40u));

  const materialx::MaterialXSource *kept = registry.lookup(41u);
  ASSERT_NE(kept, nullptr);
  EXPECT_EQ(kept->graph.nodes[0].name, "Kept");
}

TEST(materialx_source_registry, reassign_after_clear_creates_a_fresh_newer_entry)
{
  materialx::SourceRegistry registry;
  const uint64_t first = registry.assign(
      17u, graph_with_float_constant("First", 0.25f), "first|/M");

  /* The full disable/re-enable round trip: clear removes the entry (the
   * material falls through to its node tree), and a later assignment of the
   * same key starts a fresh entry with a strictly newer revision rather than
   * resurrecting anything from before the clear. */
  EXPECT_TRUE(registry.clear(17u));
  EXPECT_EQ(registry.lookup(17u), nullptr);

  const uint64_t second = registry.assign(
      17u, graph_with_float_constant("Second", 0.75f), "second|/M");
  EXPECT_GT(second, first);

  const materialx::MaterialXSource *entry = registry.lookup(17u);
  ASSERT_NE(entry, nullptr);
  EXPECT_EQ(entry->revision, second);
  EXPECT_EQ(entry->identity, "second|/M");

  ShaderGraph graph;
  string error;
  ASSERT_TRUE(materialx::lower(entry->graph, &graph, &error)) << error;
  EXPECT_TRUE(lowered_value_node_present(graph, "Second"));
  EXPECT_FALSE(lowered_value_node_present(graph, "First"));
}


materialx::Graph graph_with_unsupported_nodedef()
{
  materialx::Graph source;
  materialx::Node node;
  node.name = "Unsupported";
  node.nodedef = "ND_not_a_registered_nodedef";
  node.outputs["out"] = materialx::Type::Float;
  source.nodes.push_back(std::move(node));
  return source;
}

TEST(materialx_source_registry, status_moves_from_assigned_to_lowered_or_lower_failed)
{
  materialx::SourceRegistry registry;
  materialx::LoweringStatus status;
  EXPECT_FALSE(registry.status(60u, &status));

  const uint64_t revision = registry.assign(60u, graph_with_float_constant("C", 0.5f), "a|/M");
  ASSERT_TRUE(registry.status(60u, &status));
  EXPECT_EQ(status.state, materialx::LoweringStatus::State::Assigned);
  EXPECT_EQ(status.phase, "assigned");
  EXPECT_TRUE(status.error.empty());
  EXPECT_EQ(status.revision, revision);

  registry.record_lowering(60u, revision, true, "");
  ASSERT_TRUE(registry.status(60u, &status));
  EXPECT_EQ(status.state, materialx::LoweringStatus::State::Lowered);
  EXPECT_EQ(status.phase, "lower");
  EXPECT_TRUE(status.error.empty());
  EXPECT_EQ(status.revision, revision);

  registry.record_lowering(60u, revision, false, "node 'N' was rejected");
  ASSERT_TRUE(registry.status(60u, &status));
  EXPECT_EQ(status.state, materialx::LoweringStatus::State::LowerFailed);
  EXPECT_EQ(status.phase, "lower");
  EXPECT_EQ(status.error, "node 'N' was rejected");
  EXPECT_EQ(status.revision, revision);

  /* A later success of the same revision clears the failure text. */
  registry.record_lowering(60u, revision, true, "");
  ASSERT_TRUE(registry.status(60u, &status));
  EXPECT_EQ(status.state, materialx::LoweringStatus::State::Lowered);
  EXPECT_TRUE(status.error.empty());

  EXPECT_STREQ(materialx::lowering_state_name(materialx::LoweringStatus::State::Refused),
               "refused");
  EXPECT_STREQ(materialx::lowering_state_name(materialx::LoweringStatus::State::Assigned),
               "assigned");
  EXPECT_STREQ(materialx::lowering_state_name(materialx::LoweringStatus::State::Lowered),
               "lowered");
  EXPECT_STREQ(materialx::lowering_state_name(materialx::LoweringStatus::State::LowerFailed),
               "lower_failed");
}

TEST(materialx_source_registry, reassign_resets_status_and_revision)
{
  materialx::SourceRegistry registry;
  const uint64_t first = registry.assign(61u, graph_with_float_constant("A", 0.1f), "a|/M");
  registry.record_lowering(61u, first, false, "broken");

  const uint64_t second = registry.assign(61u, graph_with_float_constant("B", 0.2f), "b|/M");
  ASSERT_GT(second, first);

  materialx::LoweringStatus status;
  ASSERT_TRUE(registry.status(61u, &status));
  EXPECT_EQ(status.state, materialx::LoweringStatus::State::Assigned);
  EXPECT_TRUE(status.error.empty());
  EXPECT_EQ(status.revision, second);

  /* A refusal followed by a successful assignment is Assigned, not Refused. */
  registry.record_refusal(62u, "parse", "bad document");
  ASSERT_TRUE(registry.status(62u, &status));
  EXPECT_EQ(status.state, materialx::LoweringStatus::State::Refused);
  const uint64_t third = registry.assign(62u, graph_with_float_constant("C", 0.3f), "c|/M");
  ASSERT_TRUE(registry.status(62u, &status));
  EXPECT_EQ(status.state, materialx::LoweringStatus::State::Assigned);
  EXPECT_EQ(status.revision, third);
}

TEST(materialx_source_registry, clear_and_clear_all_drop_status_records)
{
  materialx::SourceRegistry registry;
  materialx::LoweringStatus status;

  const uint64_t revision = registry.assign(63u, graph_with_float_constant("A", 0.1f), "a|/M");
  registry.record_lowering(63u, revision, true, "");
  registry.record_refusal(64u, "read", "refused");
  registry.assign(65u, graph_with_float_constant("B", 0.2f), "b|/M");

  EXPECT_TRUE(registry.clear(63u));
  EXPECT_FALSE(registry.status(63u, &status));
  EXPECT_FALSE(registry.clear(63u));

  /* A refusal record has no entry; clear() drops the record and reports
   * that no entry was removed. */
  EXPECT_FALSE(registry.clear(64u));
  EXPECT_FALSE(registry.status(64u, &status));

  ASSERT_TRUE(registry.status(65u, &status));
  registry.record_refusal(66u, "parse", "x");
  registry.clear_all();
  EXPECT_FALSE(registry.status(65u, &status));
  EXPECT_FALSE(registry.status(66u, &status));
}

TEST(materialx_source_registry, status_resolves_through_an_alias_and_shares_one_record)
{
  materialx::SourceRegistry registry;
  const uint64_t revision = registry.assign(67u, graph_with_float_constant("A", 0.1f), "a|/M");
  registry.alias(68u, 67u);

  materialx::LoweringStatus status;
  ASSERT_TRUE(registry.status(68u, &status));
  EXPECT_EQ(status.state, materialx::LoweringStatus::State::Assigned);

  /* A write made through the alias lands on the original's record. */
  registry.record_lowering(68u, revision, false, "preview failure");
  ASSERT_TRUE(registry.status(67u, &status));
  EXPECT_EQ(status.state, materialx::LoweringStatus::State::LowerFailed);
  EXPECT_EQ(status.error, "preview failure");
  ASSERT_TRUE(registry.status(68u, &status));
  EXPECT_EQ(status.error, "preview failure");

  /* Removing the alias never touches the record; an unaliased uid misses. */
  EXPECT_TRUE(registry.unalias(68u));
  EXPECT_FALSE(registry.status(68u, &status));
  EXPECT_TRUE(registry.status(67u, &status));

  /* An alias of an unrecorded original misses like lookup() does. */
  registry.alias(69u, 70u);
  EXPECT_FALSE(registry.status(69u, &status));
}

TEST(materialx_source_registry, stale_revision_and_entryless_writes_are_ignored)
{
  materialx::SourceRegistry registry;
  const uint64_t first = registry.assign(71u, graph_with_float_constant("A", 0.1f), "a|/M");
  const uint64_t second = registry.assign(71u, graph_with_float_constant("B", 0.2f), "b|/M");

  /* A result computed for the replaced revision must not mark the new one. */
  registry.record_lowering(71u, first, false, "stale");
  materialx::LoweringStatus status;
  ASSERT_TRUE(registry.status(71u, &status));
  EXPECT_EQ(status.state, materialx::LoweringStatus::State::Assigned);
  EXPECT_EQ(status.revision, second);

  /* A write for a material with no entry creates nothing. */
  registry.record_lowering(72u, 1u, true, "");
  EXPECT_FALSE(registry.status(72u, &status));
  registry.record_lowering(71u, second, true, "");
  ASSERT_TRUE(registry.status(71u, &status));
  EXPECT_EQ(status.state, materialx::LoweringStatus::State::Lowered);
}

TEST(materialx_source_registry, refusal_is_recorded_only_when_no_entry_exists)
{
  materialx::SourceRegistry registry;
  materialx::LoweringStatus status;

  registry.record_refusal(73u, "parse", "MaterialX source USDA could not be parsed");
  ASSERT_TRUE(registry.status(73u, &status));
  EXPECT_EQ(status.state, materialx::LoweringStatus::State::Refused);
  EXPECT_EQ(status.phase, "parse");
  EXPECT_EQ(status.error, "MaterialX source USDA could not be parsed");
  EXPECT_EQ(status.revision, 0u);
  EXPECT_EQ(registry.lookup(73u), nullptr);

  /* An empty reason is replaced, never stored empty. */
  registry.record_refusal(74u, "read", "");
  ASSERT_TRUE(registry.status(74u, &status));
  EXPECT_FALSE(status.error.empty());

  /* A refusal that leaves a previous valid entry in place leaves its status
   * in place too. */
  const uint64_t revision = registry.assign(75u, graph_with_float_constant("A", 0.1f), "a|/M");
  registry.record_lowering(75u, revision, true, "");
  registry.record_refusal(75u, "read", "later refusal");
  ASSERT_TRUE(registry.status(75u, &status));
  EXPECT_EQ(status.state, materialx::LoweringStatus::State::Lowered);
  EXPECT_EQ(status.revision, revision);
  EXPECT_TRUE(status.error.empty());
}

TEST(materialx_source_registry, describe_failure_is_never_empty_and_single_line)
{
  using materialx::describe_lowering_failure;
  const string fallback = materialx::unrecorded_lowering_failure_reason;

  EXPECT_EQ(describe_lowering_failure(""), fallback);
  EXPECT_EQ(describe_lowering_failure("   \t \r\n "), fallback);
  EXPECT_EQ(describe_lowering_failure("one reason"), "one reason");
  EXPECT_EQ(describe_lowering_failure("first\nsecond\r\n\r\nthird"), "first second third");
  EXPECT_EQ(describe_lowering_failure("  padded \n"), "padded");
  /* Inner spaces are kept; only CR/LF runs collapse. */
  EXPECT_EQ(describe_lowering_failure("a  b"), "a  b");

  /* Idempotent, so applying it at several layers cannot drift. */
  const string once = describe_lowering_failure("x\ny");
  EXPECT_EQ(describe_lowering_failure(once), once);

  /* The record applies it: a failing lowering is never stored empty. */
  materialx::SourceRegistry registry;
  const uint64_t revision = registry.assign(76u, graph_with_float_constant("A", 0.1f), "a|/M");
  registry.record_lowering(76u, revision, false, "");
  materialx::LoweringStatus status;
  ASSERT_TRUE(registry.status(76u, &status));
  EXPECT_EQ(status.error, fallback);
  registry.record_lowering(76u, revision, false, "two\nlines");
  ASSERT_TRUE(registry.status(76u, &status));
  EXPECT_EQ(status.error, "two lines");
}

TEST(materialx_source_registry, lower_never_fails_with_an_empty_reason)
{
  /* Null destination graph. */
  {
    string error;
    EXPECT_FALSE(materialx::lower(graph_with_float_constant("C", 0.5f), nullptr, &error));
    EXPECT_FALSE(error.empty());
  }

  /* A NodeDef that no family registers, with and without a pre-seeded
   * message. */
  {
    ShaderGraph graph;
    string error;
    EXPECT_FALSE(materialx::lower(graph_with_unsupported_nodedef(), &graph, &error));
    EXPECT_FALSE(error.empty());
    EXPECT_EQ(error.find('\n'), string::npos);
    error.clear();
    EXPECT_FALSE(materialx::lower(graph_with_unsupported_nodedef(), &graph, &error));
    EXPECT_FALSE(error.empty());
  }
}

}  // namespace

CCL_NAMESPACE_END
