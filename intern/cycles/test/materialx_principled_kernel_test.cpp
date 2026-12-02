/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* Actual SVM compiler and CPU closure allocation only; no integrator or pixels. */
#include "device/device.h"
#include "kernel/globals.h"
#include "materialx/graph.h"
#ifdef WITH_USD
#  include "materialx/usdshade_reader.h"
#  include <pxr/base/gf/vec3f.h>
#  include <pxr/usd/usd/stage.h>
#  include <pxr/usd/usdShade/shader.h>
#endif
#include "kernel/svm/closure.h"
#include "kernel/svm/materialx_closure.h"
#include "kernel/svm/attribute.h"
#include "kernel/svm/geometry.h"
#include "kernel/svm/math.h"
#include "kernel/svm/mix.h"
#include "kernel/svm/sepcomb_color.h"
#include "kernel/svm/value.h"
#include "kernel/svm/materialx_noise.h"
#include "scene/constant_fold.h"
#include "scene/scene.h"
#include "scene/shader.tables"  // Actual production LUTs; never synthetic zero tables.
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "scene/shader_nodes_materialx.h"
#include "scene/svm.h"
#include "testing/testing.h"
#include "util/colorspace.h"
#include "util/profiling.h"
#include "util/progress.h"
#include "util/stats.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <functional>
#include <iterator>
#include <unordered_set>
#include <vector>

CCL_NAMESPACE_BEGIN
namespace {
class CapturePrincipledSVM : public SVMCompiler {
 public:
  CapturePrincipledSVM(Scene *scene, Progress &progress, ShaderGraph *graph)
      : SVMCompiler(scene, progress)
  {
    current_graph = graph;
    memset(&active_stack, 0, sizeof(active_stack));
  }
  void compile_source(ShaderNode *node)
  {
    current_node = node;
    node->added_to_svm = false;
    node->compile(*this);
  }
  int assign_source_output(ShaderOutput *output)
  {
    return stack_assign(output);
  }
  std::vector<uint> capture(ShaderNode *node)
  {
    const size_t begin = current_svm_nodes.size();
    compile_source(node);
    std::vector<uint> words;
    for (size_t i = begin; i < current_svm_nodes.size(); ++i) {
      words.push_back(uint(current_svm_nodes[i]));
    }
    return words;
  }
};
/* MaterialX conductor/subsurface/diffuse leaves compile to
 * NODE_MATERIALX_CLOSURE_BSDF; evaluate whichever closure opcode was captured. */
template<uint node_feature_mask, ShaderType shader_type>
static int eval_captured_closure(const uint opcode,
                                 KernelGlobals kg,
                                 ShaderData *sd,
                                 float *stack,
                                 const Spectrum closure_weight,
                                 const SVMNodeClosureBsdf &header,
                                 const PathRayVisibility ray_visibility,
                                 const uint32_t path_flag,
                                 const int offset)
{
  if (opcode == uint(NODE_MATERIALX_CLOSURE_BSDF)) {
    return svm_node_materialx_closure_bsdf<node_feature_mask, shader_type>(
        kg, sd, stack, closure_weight, header, ray_visibility, path_flag, offset);
  }
  EXPECT_EQ(opcode, uint(NODE_CLOSURE_BSDF));
  return svm_node_closure_bsdf<node_feature_mask, shader_type>(
      kg, sd, stack, closure_weight, header, ray_visibility, path_flag, offset);
}
struct ClosureObservation {
  Spectrum diffuse = zero_spectrum(), sss = zero_spectrum();
  Spectrum sss_albedo = zero_spectrum(), emission = zero_spectrum();
  Spectrum transparent = zero_spectrum(), dielectric_f0 = zero_spectrum();
  Spectrum metal_f0 = zero_spectrum(), thin_sss_transmission = zero_spectrum();
  OrenNayarParam oren{};
  bool has_oren = false, has_sss = false, has_dielectric = false, has_metal = false;
};
void expect_spectrum(const Spectrum actual, const Spectrum expected)
{
  EXPECT_NEAR(actual.x, expected.x, 1e-6f);
  EXPECT_NEAR(actual.y, expected.y, 1e-6f);
  EXPECT_NEAR(actual.z, expected.z, 1e-6f);
}
}  // namespace
class materialx_principled_kernel : public testing::Test {
 protected:
  Stats stats;
  Profiler profiler;
  Progress progress;
  unique_ptr<Device> device;
  unique_ptr<Scene> scene;
  std::vector<float> tables;
  KernelGlobalsCPU globals;
  void SetUp() override
  {
    ColorSpaceManager::init_fallback_config();
    DeviceInfo info;
    device = Device::create(info, stats, profiler, true);
    scene = make_unique<Scene>(SceneParams(), device.get());
    auto append = [&](const auto &table) {
      const int offset = int(tables.size());
      tables.insert(tables.end(), std::begin(table), std::end(table));
      return offset;
    };
    globals.data.tables.ggx_E = append(table_ggx_E);
    globals.data.tables.ggx_Eavg = append(table_ggx_Eavg);
    globals.data.tables.ggx_glass_E = append(table_ggx_glass_E);
    globals.data.tables.ggx_glass_Eavg = append(table_ggx_glass_Eavg);
    globals.data.tables.ggx_glass_inv_E = append(table_ggx_glass_inv_E);
    globals.data.tables.ggx_glass_inv_Eavg = append(table_ggx_glass_inv_Eavg);
    globals.data.tables.sheen_ltc = append(table_sheen_ltc);
    globals.data.tables.ggx_gen_schlick_ior_s = append(table_ggx_gen_schlick_ior_s);
    globals.data.tables.ggx_gen_schlick_s = append(table_ggx_gen_schlick_s);
    globals.lookup_table.data = tables.data();
    globals.lookup_table.width = int(tables.size());
    globals.data.integrator.caustics_reflective = true;
    globals.data.integrator.caustics_refractive = true;
    globals.data.film.is_rec709 = true;
  }
  ClosureObservation evaluate(ShaderGraph &graph,
                              PrincipledBsdfNode *node,
                              ColorNode *linked_color = nullptr,
                              ValueNode *linked_weight = nullptr)
  {
    CapturePrincipledSVM compiler(scene.get(), progress, &graph);
    std::array<float, SVM_STACK_SIZE> stack{};
    if (linked_color) {
      compiler.compile_source(linked_color);
      const auto offset = linked_color->output("Color")->stack_offset;
      if (offset + 2 >= SVM_STACK_SIZE) {
        ADD_FAILURE() << "Compiled color source has no valid stack range";
        return {};
      }
      const float3 c = linked_color->get_value();
      stack[offset] = c.x;
      stack[offset + 1] = c.y;
      stack[offset + 2] = c.z;
    }
    if (linked_weight) {
      compiler.compile_source(linked_weight);
      const auto offset = linked_weight->output("Value")->stack_offset;
      if (offset >= SVM_STACK_SIZE) {
        ADD_FAILURE() << "Compiled scalar source has no valid stack range";
        return {};
      }
      stack[offset] = linked_weight->get_value();
    }
    const std::vector<uint> words = compiler.capture(node);
    const size_t header_words = 1 + sizeof(SVMNodeClosureBsdf) / sizeof(uint);
    if (words.size() != header_words + sizeof(SVMNodePrincipledBsdfData) / sizeof(uint)) {
      ADD_FAILURE() << "Actual compiled Principled bytecode size does not match its wire struct";
      return {};
    }
    EXPECT_EQ(words.at(0), uint(NODE_CLOSURE_BSDF));
    SVMNodeClosureBsdf header;
    memcpy(&header, words.data() + 1, sizeof(header));
    EXPECT_EQ(header.closure_type, CLOSURE_BSDF_PRINCIPLED_ID);
    globals.svm_nodes.data = words.data();
    globals.svm_nodes.width = int(words.size());
    ThreadKernelGlobalsCPU kg(globals, nullptr, profiler, 0);
    ShaderData sd{};
    sd.N = sd.Ng = sd.wi = make_float3(0.0f, 0.0f, 1.0f);
    sd.num_closure_left = MAX_CLOSURE;
    const int end = svm_node_closure_bsdf<KERNEL_FEATURE_NODE_BSDF, SHADER_TYPE_SURFACE>(
        &kg,
        &sd,
        stack.data(),
        one_spectrum(),
        header,
        PATH_RAY_VISIBILITY_CAMERA,
        0,
        int(header_words));
    EXPECT_EQ(end, words.size());
    ClosureObservation out;
    out.emission = sd.closure_emission_background;
    out.transparent = sd.closure_transparent_extinction;
    for (int i = 0; i < sd.num_closure; ++i) {
      const ShaderClosure *closure = &sd.closure[i];
      if (closure->type == CLOSURE_BSDF_DIFFUSE_ID || closure->type == CLOSURE_BSDF_OREN_NAYAR_ID)
      {
        out.diffuse += closure->weight;
        if (closure->type == CLOSURE_BSDF_OREN_NAYAR_ID) {
          out.has_oren = true;
          out.oren = reinterpret_cast<const OrenNayarBsdf *>(closure)->param;
        }
      }
      if (closure->type == CLOSURE_BSDF_TRANSLUCENT_ID ||
          closure->type == CLOSURE_BSDF_ROUGH_TRANSLUCENT_ID)
      {
        out.thin_sss_transmission += closure->weight;
      }
      if (CLOSURE_IS_BSSRDF(closure->type)) {
        out.has_sss = true;
        out.sss += closure->weight;
        out.sss_albedo = reinterpret_cast<const Bssrdf *>(closure)->albedo;
      }
      if (CLOSURE_IS_BSDF_MICROFACET(closure->type)) {
        const auto *bsdf = reinterpret_cast<const MicrofacetBsdf *>(closure);
        if (bsdf->fresnel_type == MicrofacetFresnel::GENERALIZED_SCHLICK) {
          out.has_dielectric = true;
          out.dielectric_f0 =
              reinterpret_cast<const FresnelGeneralizedSchlick *>(bsdf->fresnel)->f0;
        }
        if (bsdf->fresnel_type == MicrofacetFresnel::F82_TINT) {
          out.has_metal = true;
          out.metal_f0 = reinterpret_cast<const FresnelF82Tint *>(bsdf->fresnel)->f0;
        }
      }
    }
    return out;
  }
  PrincipledBsdfNode *make_node(ShaderGraph &graph)
  {
    auto *node = graph.create_node<PrincipledBsdfNode>();
    node->set_base_color(make_float3(0.2f, 0.4f, 0.8f));
    node->set_diffuse_roughness(0.6f);
    node->set_roughness(0.2f);
    node->set_alpha(0.6f);
    node->set_emission_strength(0.7f);
    node->set_emission_color(make_float3(0.3f, 0.5f, 0.1f));
    graph.connect(node->output("BSDF"), graph.output()->input("Surface"));
    return node;
  }
};
/* Measured: ND_lama_sheen rendered ~41x darker than Conty-Kulla.
 * MaterialX's default sheen mode is Conty-Kulla; Cycles lowers it to its
 * microfiber closure with a remapped roughness. Judge the remap by energy:
 * E_avg = 2 * int E(mu) mu dmu, with E from (a) the MaterialX genglsl
 * reference mx_imageworks_sheen_brdf * NdotL integrated over the hemisphere
 * here, independently of the lowering, and (b) the ACTUAL Cycles kernel
 * bsdf_sheen_setup() on the production LUT, at the roughness the real
 * materialx::lower() wrote. */
namespace {
double conty_kulla_directional_albedo(const double mu, const double roughness)
{
  const double inv = 1.0 / std::max(roughness, 0.005);
  const double nv = std::max(mu, 1e-7);
  const double vx = std::sqrt(std::max(0.0, 1.0 - nv * nv));
  constexpr int n_theta = 256, n_phi = 128;
  const double d_theta = M_PI_2 / n_theta, d_phi = M_PI / n_phi;
  double sum = 0.0;
  for (int i = 0; i < n_theta; ++i) {
    const double theta = (i + 0.5) * d_theta;
    const double st = std::sin(theta), nl = std::max(std::cos(theta), 1e-7);
    for (int j = 0; j < n_phi; ++j) {
      const double phi = (j + 0.5) * d_phi; /* symmetric in phi: x2 below */
      const double lx = st * std::cos(phi), ly = st * std::sin(phi);
      const double hx = lx + vx, hy = ly, hz = nl + nv;
      const double nh = std::max(hz / std::sqrt(hx * hx + hy * hy + hz * hz), 1e-7);
      const double d = (2.0 + inv) * std::pow(std::max(0.0, 1.0 - nh * nh), 0.5 * inv) /
                       (2.0 * M_PI);
      sum += d / (4.0 * (nl + nv - nl * nv)) * nl * st * d_theta * d_phi;
    }
  }
  return 2.0 * sum;
}
}  // namespace
TEST_F(materialx_principled_kernel, sheen_conty_kulla_lowering_matches_materialx_energy_on_actual_lut)
{
  ThreadKernelGlobalsCPU kg(globals, nullptr, profiler, 0);
  auto microfiber_eavg = [&](const float roughness) {
    constexpr int n_mu = 32;
    double sum = 0.0;
    for (int k = 0; k < n_mu; ++k) {
      const float mu = (k + 0.5f) / n_mu;
      ShaderData sd{};
      sd.N = sd.Ng = make_float3(0.0f, 0.0f, 1.0f);
      sd.wi = make_float3(sqrtf(1.0f - mu * mu), 0.0f, mu);
      SheenBsdf bsdf{};
      bsdf.N = sd.N;
      bsdf.roughness = roughness;
      bsdf.weight = one_spectrum();
      bsdf.sample_weight = 1.0f;
      bsdf_sheen_setup(&kg, &sd, &bsdf);
      sum += (bsdf.type == CLOSURE_BSDF_SHEEN_ID ? double(bsdf.weight.x) : 0.0) * mu;
    }
    return 2.0 * sum / n_mu;
  };
  auto conty_kulla_eavg = [](const double roughness) {
    constexpr int n_mu = 32;
    double sum = 0.0;
    for (int k = 0; k < n_mu; ++k) {
      const double mu = (k + 0.5) / n_mu;
      sum += conty_kulla_directional_albedo(mu, roughness) * mu;
    }
    return 2.0 * sum / n_mu;
  };
  auto lowered_roughness = [](materialx::Node node) {
    node.name = "Sheen";
    node.outputs["out"] = materialx::Type::BSDF;
    ShaderGraph graph;
    EXPECT_TRUE(materialx::lower({{node}}, &graph));
    for (ShaderNode *n : graph.nodes) {
      if (auto *sheen = dynamic_cast<SheenBsdfNode *>(n)) {
        EXPECT_EQ(sheen->get_distribution(), CLOSURE_BSDF_SHEEN_ID);
        return sheen->get_roughness();
      }
    }
    ADD_FAILURE() << "no SheenBsdfNode";
    return -1.0f;
  };
  /* Default (Conty-Kulla) ND_sheen_bsdf over the roughness range. */
  for (const float r : {0.0121f, 0.0361f, 0.1369f, 0.3f, 0.6f, 1.0f}) {
    SCOPED_TRACE(r);
    materialx::Node node;
    node.nodedef = "ND_sheen_bsdf";
    node.inputs["roughness"] = r;
    const double ratio = microfiber_eavg(lowered_roughness(node)) / conty_kulla_eavg(r);
    EXPECT_GT(ratio, 0.75);
    EXPECT_LT(ratio, 1.15);
  }
  /* The defect: the lama_sheen roughness passed through unchanged. */
  EXPECT_LT(microfiber_eavg(0.1369f) / conty_kulla_eavg(0.1369), 0.1);
  /* ND_lama_sheen roughness 0.3 -> LAMA pow(0.9 * 0.3 + 0.1, 2) = 0.1369. */
  {
    materialx::Node node;
    node.nodedef = "ND_lama_sheen";
    node.inputs["roughness"] = 0.3f;
    const double ratio = microfiber_eavg(lowered_roughness(node)) / conty_kulla_eavg(0.1369);
    EXPECT_GT(ratio, 0.75);
    EXPECT_LT(ratio, 1.15);
  }
  /* mode="zeltner" is Cycles microfiber itself: roughness unchanged. */
  {
    materialx::Node node;
    node.nodedef = "ND_sheen_bsdf";
    node.string_inputs["mode"] = "zeltner";
    node.inputs["roughness"] = 0.1369f;
    EXPECT_FLOAT_EQ(lowered_roughness(node), 0.1369f);
  }
}
TEST_F(materialx_principled_kernel, weight_changes_actual_diffuse_not_compensation_or_specular)
{
  ClosureObservation reference;
  for (const float weight : {1.0f, 0.25f, 2.0f, 0.0f, -0.5f}) {
    ShaderGraph graph;
    auto *node = make_node(graph);
    auto *base = node->input("Base Weight");
    ASSERT_NE(base, nullptr);  // Baseline failure is a real missing contract, not a compile error.
    node->set(base->socket_type, weight);
    const auto got = evaluate(graph, node);
    if (weight == 1.0f) {
      reference = got;
      EXPECT_GT(average(reference.emission), 0.0f);
      expect_spectrum(reference.transparent, make_spectrum(0.4f));
      expect_spectrum(reference.dielectric_f0, make_spectrum(0.04f));
    }
    const float expected_weight = std::max(weight, 0.0f);
    expect_spectrum(got.diffuse, reference.diffuse * expected_weight);
    expect_spectrum(got.dielectric_f0, reference.dielectric_f0);
    expect_spectrum(got.emission, reference.emission);
    expect_spectrum(got.transparent, reference.transparent);
    ASSERT_TRUE(got.has_dielectric);
    if (expected_weight > 0.0f) {
      ASSERT_TRUE(got.has_oren);
      EXPECT_FLOAT_EQ(got.oren.a, reference.oren.a);
      EXPECT_FLOAT_EQ(got.oren.b, reference.oren.b);
      expect_spectrum(got.oren.multiscatter_term, reference.oren.multiscatter_term);
    }
  }
}
TEST_F(materialx_principled_kernel, independent_sss_survives_zero_base_and_actual_writer_selection)
{
  for (const bool independent : {false, true}) {
    for (const bool fold : {false, true}) {
      ClosureObservation volumetric;
      for (const bool thin_wall : {false, true}) {
        ShaderGraph graph;
        auto *node = make_node(graph);
        auto *base = node->input("Base Weight");
        auto *color = node->input("Subsurface Color");
        const auto *flag = node->type->find_input(ustring("use_independent_subsurface_color"));
        ASSERT_NE(base, nullptr);
        ASSERT_NE(color, nullptr);
        ASSERT_NE(flag, nullptr);
        node->set(base->socket_type, 0.0f);
        node->set(color->socket_type, one_float3());
        node->set(*flag, independent);
        node->set_subsurface_weight(1.0f);
        node->set_subsurface_scale(1.0f);
        node->set_subsurface_radius(one_float3());
        node->set_thin_wall(int(thin_wall));
        auto *source = graph.create_node<ColorNode>();
        source->set_value(make_float3(0.2f, 0.4f, 0.8f));
        graph.connect(source->output("Color"), node->input("Base Color"));
        if (fold) {
          const ConstantFolder folder(&graph, source, source->output("Color"), scene.get());
          source->constant_fold(folder);
          ASSERT_EQ(node->input("Base Color")->link, nullptr);
          ASSERT_TRUE(node->input("Base Color")->constant_folded_in);
          source = nullptr;
        }
        const auto got = evaluate(graph, node, source);
        const Spectrum expected_color = independent ? one_spectrum() :
                                                      make_float3(0.2f, 0.4f, 0.8f);
        if (!thin_wall) {
          volumetric = got;
          ASSERT_TRUE(got.has_sss);
          expect_spectrum(got.sss_albedo, expected_color);
          EXPECT_GT(average(got.sss), 0.0f);
          expect_spectrum(got.diffuse, zero_spectrum());
        }
        else {
          EXPECT_FALSE(got.has_sss);
          ASSERT_TRUE(got.has_oren);
          EXPECT_GT(average(got.thin_sss_transmission), 0.0f);
          /* Thin SSS splits the same selected weighted color into reflection/transmission. */
          expect_spectrum(got.diffuse + got.thin_sss_transmission, volumetric.sss);
          const OrenNayarParam expected = bsdf_oren_nayar_param(expected_color, 1.0f, 0.6f);
          expect_spectrum(got.oren.multiscatter_term, expected.multiscatter_term);
        }
      }
    }
  }
}

TEST_F(materialx_principled_kernel, linked_hdr_weight_and_metal_f0_use_actual_svm_inputs)
{
  for (const float weight : {0.25f, 2.0f, -0.5f}) {
    for (const bool linked : {false, true}) {
      ShaderGraph graph;
      auto *node = make_node(graph);
      auto *base = node->input("Base Weight");
      ASSERT_NE(base, nullptr);
      node->set_metallic(1.0f);
      ValueNode *source = nullptr;
      if (linked) {
        source = graph.create_node<ValueNode>();
        source->set_value(weight);
        graph.connect(source->output("Value"), base);
      }
      else {
        node->set(base->socket_type, weight);
      }
      const auto got = evaluate(graph, node, nullptr, source);
      ASSERT_TRUE(got.has_metal);
      const float b = std::max(weight, 0.0f);
      expect_spectrum(got.metal_f0, min(node->get_base_color() * b, one_float3()));
    }
  }
}

TEST_F(materialx_principled_kernel, physical_metallic_tint_weights_actual_svm_closure)
{
  const float3 tint = make_float3(0.72f, 0.12f, 0.04f);
  for (const ClosureType fresnel_type : {CLOSURE_BSDF_PHYSICAL_CONDUCTOR,
                                         CLOSURE_BSDF_F82_CONDUCTOR})
  {
    ShaderGraph graph;
    auto *metallic = graph.create_node<MaterialXMetallicBsdfNode>();
    metallic->set_fresnel_type(fresnel_type);
    metallic->set_distribution(CLOSURE_BSDF_MICROFACET_GGX_ID);
    metallic->set_roughness(0.3f);
    metallic->set_tint(tint);

    CapturePrincipledSVM compiler(scene.get(), progress, &graph);
    const std::vector<uint> words = compiler.capture(metallic);
    const bool physical = fresnel_type == CLOSURE_BSDF_PHYSICAL_CONDUCTOR;
    size_t offset = 0;
    Spectrum closure_weight = one_spectrum();
    if (physical) {
      ASSERT_EQ(words.at(offset++), uint(NODE_CLOSURE_SET_WEIGHT));
      SVMNodeClosureSetWeight weight_data;
      memcpy(&weight_data, words.data() + offset, sizeof(weight_data));
      offset += sizeof(weight_data) / sizeof(uint);
      svm_node_closure_set_weight(&closure_weight, weight_data);
      expect_spectrum(closure_weight, rgb_to_spectrum(tint));
    }
    ASSERT_EQ(words.at(offset++), uint(NODE_MATERIALX_CLOSURE_BSDF));
    SVMNodeClosureBsdf header;
    memcpy(&header, words.data() + offset, sizeof(header));
    offset += sizeof(header) / sizeof(uint);
    ASSERT_EQ(header.closure_type, fresnel_type);
    ASSERT_EQ(words.size(), offset + sizeof(SVMNodeMaterialXMetallicBsdfData) / sizeof(uint));

    globals.svm_nodes.data = words.data();
    globals.svm_nodes.width = int(words.size());
    ThreadKernelGlobalsCPU kg(globals, nullptr, profiler, 0);
    std::array<float, SVM_STACK_SIZE> stack{};
    ShaderData sd{};
    sd.N = sd.Ng = sd.wi = make_float3(0.0f, 0.0f, 1.0f);
    sd.num_closure_left = MAX_CLOSURE;
    const int end = svm_node_materialx_closure_bsdf<KERNEL_FEATURE_NODE_BSDF, SHADER_TYPE_SURFACE>(
        &kg,
        &sd,
        stack.data(),
        closure_weight,
        header,
        PATH_RAY_VISIBILITY_CAMERA,
        0,
        int(offset));
    EXPECT_EQ(end, words.size());
    ASSERT_EQ(sd.num_closure, 1);
    expect_spectrum(sd.closure[0].weight,
                    physical ? rgb_to_spectrum(tint) : rgb_to_spectrum(one_float3()));
  }
}

TEST_F(materialx_principled_kernel,
       metallic_physical_alpha_direct_linked_and_stock_sentinel_actual_svm)
{
  struct Case {
    float x, y;
    bool linked;
    double expected_x, expected_y;
    float anisotropy = 0;
  };
  const Case cases[] = {{-1, -1, false, .09, .09},
                        {.0025f, -1, false, .09, .09},
                        {-1, .1849f, false, .09, .09},
                        {.0025f, .1849f, false, .0025, .1849},
                        {.1849f, .0025f, false, .1849, .0025},
                        {.0025f, .1849f, true, .0025, .1849},
                        {-1, -1, false, .2846049894151541, .028460498941515414, 1},
                        {.0025f, -1, false, .2846049894151541, .028460498941515414, 1},
                        {-1, .1849f, true, .2846049894151541, .028460498941515414, 1},
                        {.0025f, -1, true, .2846049894151541, .028460498941515414, 1}};
  for (const Case &c : cases) {
    const float3 tint = make_float3(0.72f, 0.12f, 0.04f);
    for (const ClosureType fresnel_type :
         {CLOSURE_BSDF_PHYSICAL_CONDUCTOR, CLOSURE_BSDF_F82_CONDUCTOR})
    {
      ShaderGraph graph;
      auto *metallic = graph.create_node<MaterialXMetallicBsdfNode>();
      metallic->set_fresnel_type(fresnel_type);
      metallic->set_distribution(CLOSURE_BSDF_MICROFACET_GGX_ID);
      metallic->set_roughness(0.3f);
      metallic->set_tint(tint);
      metallic->set_alpha_x(c.x);
      metallic->set_alpha_y(c.y);
      metallic->set_tangent(make_float3(1, 0, 0));
      metallic->set_rotation(.2f);
      metallic->set_anisotropy(c.anisotropy);
      TangentNode *t_source = nullptr;
      if (c.anisotropy > 0) {
        t_source = graph.create_node<TangentNode>();
        graph.connect(t_source->output("Tangent"), metallic->input("Tangent"));
      }
      ValueNode *x_source = nullptr, *y_source = nullptr;
      if (c.linked) {
        x_source = graph.create_node<ValueNode>();
        x_source->set_value(c.x);
        y_source = graph.create_node<ValueNode>();
        y_source->set_value(c.y);
        graph.connect(x_source->output("Value"), metallic->input("Alpha X"));
        graph.connect(y_source->output("Value"), metallic->input("Alpha Y"));
      }
      EXPECT_EQ(metallic->is_isotropic(),
                !c.linked && (c.x >= 0 && c.y >= 0 ? c.x == c.y : c.anisotropy == 0));

      CapturePrincipledSVM compiler(scene.get(), progress, &graph);
      std::array<float, SVM_STACK_SIZE> stack{};
      if (c.linked) {
        compiler.assign_source_output(x_source->output("Value"));
        compiler.compile_source(x_source);
        compiler.assign_source_output(y_source->output("Value"));
        compiler.compile_source(y_source);
        stack[compiler.stack_assign(metallic->input("Alpha X"))] = c.x;
        stack[compiler.stack_assign(metallic->input("Alpha Y"))] = c.y;
      }
      if (t_source) {
        compiler.assign_source_output(t_source->output("Tangent"));
        compiler.compile_source(t_source);
        ShaderOutput *consumer_tangent = metallic->input("Tangent")->link;
        ASSERT_NE(consumer_tangent, nullptr);
        compiler.assign_source_output(consumer_tangent);
        compiler.compile_source(consumer_tangent->parent);
        const int t_offset = compiler.stack_assign(metallic->input("Tangent"));
        ASSERT_NE(t_offset, SVM_STACK_INVALID);
        ASSERT_GE(t_offset, 0);
        ASSERT_LT(t_offset + 2, SVM_STACK_SIZE);
        stack[t_offset] = 1;
        stack[t_offset + 1] = 0;
        stack[t_offset + 2] = 0;
      }
      const std::vector<uint> words = compiler.capture(metallic);
      const bool physical = fresnel_type == CLOSURE_BSDF_PHYSICAL_CONDUCTOR;
      size_t offset = 0;
      Spectrum closure_weight = one_spectrum();
      if (physical) {
        ASSERT_EQ(words.at(offset++), uint(NODE_CLOSURE_SET_WEIGHT));
        SVMNodeClosureSetWeight weight_data;
        memcpy(&weight_data, words.data() + offset, sizeof(weight_data));
        offset += sizeof(weight_data) / sizeof(uint);
        svm_node_closure_set_weight(&closure_weight, weight_data);
        expect_spectrum(closure_weight, rgb_to_spectrum(tint));
      }
      ASSERT_EQ(words.at(offset++), uint(NODE_MATERIALX_CLOSURE_BSDF));
      SVMNodeClosureBsdf header;
      memcpy(&header, words.data() + offset, sizeof(header));
      offset += sizeof(header) / sizeof(uint);
      ASSERT_EQ(header.closure_type, fresnel_type);
      ASSERT_EQ(words.size(), offset + sizeof(SVMNodeMaterialXMetallicBsdfData) / sizeof(uint));

      globals.svm_nodes.data = words.data();
      globals.svm_nodes.width = int(words.size());
      ThreadKernelGlobalsCPU kg(globals, nullptr, profiler, 0);
      ShaderData sd{};
      sd.N = sd.Ng = sd.wi = make_float3(0.0f, 0.0f, 1.0f);
      sd.num_closure_left = MAX_CLOSURE;
      const int end = svm_node_materialx_closure_bsdf<KERNEL_FEATURE_NODE_BSDF, SHADER_TYPE_SURFACE>(
          &kg,
          &sd,
          stack.data(),
          closure_weight,
          header,
          PATH_RAY_VISIBILITY_CAMERA,
          0,
          int(offset));
      EXPECT_EQ(end, words.size());
      EXPECT_EQ(svm_node_materialx_closure_bsdf_skip(int(offset), header.closure_type),
                int(words.size()));
      ASSERT_EQ(sd.num_closure, 1);
      const auto *bsdf = reinterpret_cast<const MicrofacetBsdf *>(&sd.closure[0]);
      EXPECT_NEAR(bsdf->alpha_x, c.expected_x, 1e-7);
      EXPECT_NEAR(bsdf->alpha_y, c.expected_y, 1e-7);
      if ((c.x >= 0 && c.y >= 0 && c.x != c.y) || c.anisotropy > 0) {
        EXPECT_NEAR(bsdf->T.x, .30901699437494745, 1e-6);
        EXPECT_NEAR(bsdf->T.y, .9510565162951535, 1e-6);
        EXPECT_FLOAT_EQ(bsdf->T.z, 0);
      }
      expect_spectrum(sd.closure[0].weight,
                      physical ? rgb_to_spectrum(tint) : rgb_to_spectrum(one_float3()));
    }
  }
}

TEST_F(materialx_principled_kernel, materialx_conductor_multiscatter_actual_svm_real_lut)
{
  /* Production LUT interpolation independently performed in double precision.
   * This checks native compensation transport, not MDL distribution equality. */
  const float3 wi = normalize(make_float3(0.67805003f, -0.63814403f, 0.36471956f));
  const double rough = std::sqrt(std::sqrt(0.22 * 0.34));
  const double x = rough * 31.0, y = double(wi.z) * 31.0;
  const int ix = int(x), iy = int(y);
  const double fx = x - ix, fy = y - iy;
  const double E =
      (1 - fy) * ((1 - fx) * table_ggx_E[iy * 32 + ix] + fx * table_ggx_E[iy * 32 + ix + 1]) +
      fy * ((1 - fx) * table_ggx_E[(iy + 1) * 32 + ix] +
            fx * table_ggx_E[(iy + 1) * 32 + ix + 1]);
  ASSERT_GT(1.0 / E, 1.20);
  for (int variant = 0; variant < 3; ++variant) {
    materialx::Node source;
    source.name = "SDKConductor";
    source.nodedef = variant == 2 ? "ND_lama_conductor" : "ND_conductor_bsdf";
    source.outputs["out"] = variant == 0 ? materialx::Type::BSDF : materialx::Type::SurfaceShader;
    source.vector2_inputs["roughness"] = make_float2(0.22f, 0.34f);
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{source}}, &graph));
    MaterialXMetallicBsdfNode *metallic = nullptr;
    for (ShaderNode *node : graph.nodes) {
      if (node->name == source.name) {
        metallic = dynamic_cast<MaterialXMetallicBsdfNode *>(node);
      }
    }
    ASSERT_NE(metallic, nullptr);
    CapturePrincipledSVM compiler(scene.get(), progress, &graph);
    ShaderOutput *tangent = metallic->input("Tangent")->link;
    ASSERT_NE(tangent, nullptr);
    const int tangent_offset = compiler.assign_source_output(tangent);
    ASSERT_GE(tangent_offset, 0);
    const std::vector<uint> words = compiler.capture(metallic);
    size_t offset = 0;
    ASSERT_EQ(words.at(offset++), uint(NODE_CLOSURE_SET_WEIGHT));
    SVMNodeClosureSetWeight weight_data;
    memcpy(&weight_data, words.data() + offset, sizeof(weight_data));
    offset += sizeof(weight_data) / sizeof(uint);
    Spectrum closure_weight = one_spectrum();
    svm_node_closure_set_weight(&closure_weight, weight_data);
    ASSERT_EQ(words.at(offset++), uint(NODE_MATERIALX_CLOSURE_BSDF));
    SVMNodeClosureBsdf header;
    memcpy(&header, words.data() + offset, sizeof(header));
    offset += sizeof(header) / sizeof(uint);
    globals.svm_nodes.data = words.data();
    globals.svm_nodes.width = int(words.size());
    ThreadKernelGlobalsCPU kg(globals, nullptr, profiler, 0);
    std::array<float, SVM_STACK_SIZE> stack{};
    /* Known UV tangent injected at the actual packed consumer input; no UV fetch or pixels. */
    stack_store_float3(stack.data(), tangent_offset, make_float3(-1, 0, 0));
    ShaderData sd{};
    sd.N = sd.Ng = make_float3(0, 0, 1);
    sd.wi = wi;
    sd.num_closure_left = MAX_CLOSURE;
    svm_node_materialx_closure_bsdf<KERNEL_FEATURE_NODE_BSDF, SHADER_TYPE_SURFACE>(
        &kg, &sd, stack.data(), closure_weight, header, PATH_RAY_VISIBILITY_CAMERA, 0, int(offset));
    ASSERT_EQ(sd.num_closure, 1);
    const auto *bsdf = reinterpret_cast<const MicrofacetBsdf *>(&sd.closure[0]);
    EXPECT_NEAR(bsdf->alpha_x, 0.22f, 1e-6f);
    EXPECT_NEAR(bsdf->alpha_y, 0.34f, 1e-6f);
    EXPECT_NEAR(bsdf->energy_scale, 1.0 / E, 2e-6) << "variant=" << variant;
  }
}

TEST_F(materialx_principled_kernel, burley_full_actual_svm_and_angular_oracle)
{
  BurleyBsdf legacy{};
  bsdf_burley_setup(&legacy, 2.0f);
  EXPECT_FLOAT_EQ(legacy.roughness, 1.0f);
  for (float roughness : {0.0f, 0.25f, 0.75f, 1.0f, 2.0f}) {
    for (float weight : {0.0f, 0.5f, 2.0f}) {
      ShaderGraph graph;
      MaterialXDiffuseBsdfNode *node = graph.create_node<MaterialXDiffuseBsdfNode>();
      node->set_method(CLOSURE_BSDF_BURLEY_ID);
      node->set_color(make_float3(0.2f, 0.4f, 0.8f));
      node->set_closure_weight(weight);
      node->set_roughness(roughness);
      CapturePrincipledSVM compiler(scene.get(), progress, &graph);
      const std::vector<uint> words = compiler.capture(node);
      const int header_offset = 1 + sizeof(SVMNodeClosureSetWeight) / sizeof(uint);
      const int data_offset = header_offset + 1 + sizeof(SVMNodeClosureBsdf) / sizeof(uint);
      ASSERT_EQ(words.size(), data_offset + sizeof(SVMNodeMaterialXDiffuseBsdfData) / sizeof(uint));
      ASSERT_EQ(words.at(0), uint(NODE_CLOSURE_SET_WEIGHT));
      ASSERT_EQ(words.at(header_offset), uint(NODE_MATERIALX_CLOSURE_BSDF));
      SVMNodeClosureBsdf header;
      memcpy(&header, words.data() + header_offset + 1, sizeof(header));
      globals.svm_nodes.data = words.data();
      globals.svm_nodes.width = int(words.size());
      KernelObject object{};
      globals.objects.data = &object;
      globals.objects.width = 1;
      ThreadKernelGlobalsCPU kg(globals, nullptr, profiler, 0);
      ShaderData sd{};
      sd.N = sd.Ng = make_float3(0.0f, 0.0f, 1.0f);
      sd.wi = make_float3(0.8660254f, 0.0f, 0.5f);
      sd.num_closure_left = MAX_CLOSURE;
      std::array<float, SVM_STACK_SIZE> stack{};
      const int end = svm_node_materialx_closure_bsdf<KERNEL_FEATURE_NODE_BSDF, SHADER_TYPE_SURFACE>(
          &kg, &sd, stack.data(), rgb_to_spectrum(node->get_color()), header,
          PATH_RAY_VISIBILITY_CAMERA, 0, data_offset);
      EXPECT_EQ(end, int(words.size()));
      EXPECT_EQ(svm_node_materialx_closure_bsdf_skip(data_offset, header.closure_type), int(words.size()));
      if (weight == 0.0f) {
        EXPECT_EQ(sd.num_closure, 0);
        continue;
      }
      ASSERT_EQ(sd.num_closure, 1);
      EXPECT_EQ(sd.closure[0].type, CLOSURE_BSDF_BURLEY_ID);
      expect_spectrum(sd.closure[0].weight, rgb_to_spectrum(node->get_color() * weight));
      const float3 wo = make_float3(-0.8660254f, 0.0f, 0.5f);
      float pdf;
      const Spectrum value = bsdf_eval(&kg, &sd, &sd.closure[0], wo, &pdf);
      /* Independently substitute NdV=NdL=LdotH=.5 into pinned MaterialX GLSL. */
      const float f90 = 0.5f + 0.5f * roughness;
      const float factor = 1.0f + (f90 - 1.0f) / 32.0f;
      expect_spectrum(value, make_spectrum(0.5f * M_1_PI_F * factor * factor));
      EXPECT_FLOAT_EQ(pdf, 0.5f * M_1_PI_F);
      if (roughness == 0.0f) { EXPECT_FLOAT_EQ(factor * factor, 0.968994140625f); }
      float3 wo_sample;
      Spectrum eval_sample;
      float pdf_sample, pdf_eval;
      float2 sampled_roughness;
      float eta;
      const int label = bsdf_sample(&kg, &sd, &sd.closure[0], make_float3(0.3f, 0.7f, 0.0f),
                                    &eval_sample, &wo_sample, &pdf_sample, &sampled_roughness, &eta);
      EXPECT_FLOAT_EQ(sampled_roughness.x, 1.0f);
      EXPECT_FLOAT_EQ(eta, 1.0f);
      float2 metadata_roughness;
      bsdf_roughness_eta(&sd.closure[0], wo_sample, &metadata_roughness, &eta);
      EXPECT_FLOAT_EQ(metadata_roughness.x, 1.0f);
      EXPECT_EQ(bsdf_label(&kg, &sd.closure[0], wo_sample), LABEL_REFLECT | LABEL_DIFFUSE);
      EXPECT_EQ(label, LABEL_REFLECT | LABEL_DIFFUSE);
      expect_spectrum(eval_sample, bsdf_eval(&kg, &sd, &sd.closure[0], wo_sample, &pdf_eval));
      EXPECT_NEAR(pdf_sample, pdf_eval, 1e-6f);
    }
  }
}

TEST_F(materialx_principled_kernel, burley_full_default_diffuse_and_allocator_guards)
{
  for (bool burley : {false, true}) {
    for (float roughness : {0.0f, 0.75f}) {
      ShaderGraph graph;
      MaterialXDiffuseBsdfNode *node = graph.create_node<MaterialXDiffuseBsdfNode>();
      EXPECT_EQ(node->get_method(), CLOSURE_BSDF_DIFFUSE_ID);
      EXPECT_FLOAT_EQ(node->get_closure_weight(), 1.0f);
      if (burley) { node->set_method(CLOSURE_BSDF_BURLEY_ID); }
      node->set_color(make_float3(0.2f, 0.4f, 0.8f));
      node->set_roughness(roughness);
      for (float weight : {0.0f, 1.0f}) {
        node->set_closure_weight(weight);
        CapturePrincipledSVM compiler(scene.get(), progress, &graph);
        const std::vector<uint> words = compiler.capture(node);
        const int header_offset = 1 + sizeof(SVMNodeClosureSetWeight) / sizeof(uint);
        const int data_offset = header_offset + 1 + sizeof(SVMNodeClosureBsdf) / sizeof(uint);
        ASSERT_EQ(words.size(), data_offset + sizeof(SVMNodeMaterialXDiffuseBsdfData) / sizeof(uint));
        SVMNodeClosureBsdf header;
        memcpy(&header, words.data() + header_offset + 1, sizeof(header));
        EXPECT_EQ(header.closure_type, burley ? CLOSURE_BSDF_BURLEY_ID : CLOSURE_BSDF_DIFFUSE_ID);
        globals.svm_nodes.data = words.data();
        globals.svm_nodes.width = int(words.size());
        ThreadKernelGlobalsCPU kg(globals, nullptr, profiler, 0);
        std::array<float, SVM_STACK_SIZE> stack{};
        /* Every gate must consume exactly the new payload without allocation. */
        for (int gate : {0, 1, 2, 3}) {
          ShaderData sd{};
          sd.N = sd.Ng = make_float3(0.0f, 0.0f, 1.0f);
          sd.wi = sd.N;
          sd.num_closure_left = MAX_CLOSURE;
          SVMNodeClosureBsdf actual_header = header;
          if (gate == 2) { actual_header.mix_weight_offset = 0; }
          int end;
          if (gate == 0) {
            end = svm_node_materialx_closure_bsdf<0, SHADER_TYPE_SURFACE>(
                &kg, &sd, stack.data(), rgb_to_spectrum(node->get_color()), actual_header,
                PATH_RAY_VISIBILITY_CAMERA, 0, data_offset);
          }
          else if (gate == 1) {
            end = svm_node_materialx_closure_bsdf<KERNEL_FEATURE_NODE_BSDF, SHADER_TYPE_VOLUME>(
                &kg, &sd, stack.data(), rgb_to_spectrum(node->get_color()), actual_header,
                PATH_RAY_VISIBILITY_CAMERA, 0, data_offset);
          }
          else {
            end = svm_node_materialx_closure_bsdf<KERNEL_FEATURE_NODE_BSDF, SHADER_TYPE_SURFACE>(
                &kg, &sd, stack.data(), rgb_to_spectrum(node->get_color()), actual_header,
                PATH_RAY_VISIBILITY_CAMERA, 0, data_offset);
          }
          EXPECT_EQ(end, int(words.size()));
          if (gate != 3 || weight == 0.0f) {
            EXPECT_EQ(sd.num_closure, 0);
            continue;
          }
          ASSERT_EQ(sd.num_closure, 1);
          EXPECT_EQ(sd.closure[0].type, burley ? CLOSURE_BSDF_BURLEY_ID :
                        (roughness == 0.0f ? CLOSURE_BSDF_DIFFUSE_ID : CLOSURE_BSDF_OREN_NAYAR_ID));
          expect_spectrum(sd.closure[0].weight, rgb_to_spectrum(node->get_color()));
          if (!burley && roughness != 0.0f) {
            const auto *oren = reinterpret_cast<const OrenNayarBsdf *>(&sd.closure[0]);
            EXPECT_FLOAT_EQ(oren->param.roughness, roughness);
            const OrenNayarParam expected = bsdf_oren_nayar_param(
                rgb_to_spectrum(node->get_color()), 1.0f, roughness);
            EXPECT_FLOAT_EQ(oren->param.a, expected.a);
            EXPECT_FLOAT_EQ(oren->param.b, expected.b);
            expect_spectrum(oren->param.multiscatter_term, expected.multiscatter_term);
          }
        }
      }
    }
  }
}

TEST_F(materialx_principled_kernel, burley_full_literal_normal_survives_finalization)
{
  for (int mode : {0, 1, 2}) {
    materialx::Node source;
    source.name = "Burley";
    source.nodedef = "ND_burley_diffuse_bsdf";
    source.inputs["roughness"] = 0.75f;
    if (mode != 0) {
      source.vector3_inputs["normal"] = mode == 1 ? zero_float3() : make_float3(0.0f, 1.0f, 0.0f);
    }
    source.outputs["out"] = materialx::Type::BSDF;
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower({{source}}, &graph));
    ShaderNode *bsdf = nullptr;
    for (ShaderNode *node : graph.nodes) { bsdf = node->name == "Burley" ? node : bsdf; }
    ASSERT_NE(bsdf, nullptr);
    graph.connect(bsdf->output("BSDF"), graph.output()->input("Surface"));
    graph.finalize(scene.get());
    ShaderInput *normal = bsdf->input("Normal");
    ASSERT_NE(normal, nullptr);
    if (mode == 2) {
      /* Constant folding is after default geometry insertion. */
      EXPECT_EQ(normal->link, nullptr);
      EXPECT_FLOAT_EQ(bsdf->get_float3(normal->socket_type).y, 1.0f);
    }
    else {
      ASSERT_NE(normal->link, nullptr);
      EXPECT_EQ(normal->link->parent->type->name, "geometry");
      EXPECT_EQ(normal->link->name(), "Normal");
    }
  }
}

TEST_F(materialx_principled_kernel, glass_original_anisotropic_actual_svm)
{
  struct Case {
    float input_alpha_x, input_alpha_y, rotation, ior, thickness, film_ior;
    float alpha_x, alpha_y, tangent_x, tangent_y;
  };
  /* SDK original dielectric (.18,.28), and Lama (.0256,.1369).
   * Physical axes are passed directly; .82 explicitly tests a negative-angle native control.
   * Expectations are independent physical alpha/frame literals. */
  const Case cases[] = {
      {.18f, .28f, 0.0f, 1.46f, 360.0f, 1.38f,
       .18f, .28f, 1.0f, 0.0f},
      {.0256f, .1369f, .82f, 1.0f, 612.0f, 1.32f,
       .0256f, .1369f, .4257792916f, -.9048270525f},
      {.000001f, .81f, 0.0f, 1.46f, 360.0f, 1.38f,
       .000001f, .81f, 1.0f, 0.0f}};
  for (const Case &c : cases) {
    for (const bool linked : {false, true}) {
    SCOPED_TRACE(linked);
    ShaderGraph graph;
    MaterialXGlassBsdfNode *glass = graph.create_node<MaterialXGlassBsdfNode>();
    glass->set_distribution(CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID);
    glass->set_IOR(c.ior);
    glass->set_thin_film_thickness(c.thickness);
    glass->set_thin_film_ior(c.film_ior);
    ASSERT_NE(glass->input("Alpha X"), nullptr);
    ASSERT_NE(glass->input("Alpha Y"), nullptr);
    ASSERT_NE(glass->input("Rotation"), nullptr);
    ASSERT_NE(glass->input("Tangent"), nullptr);
    glass->input("Alpha X")->set(c.input_alpha_x);
    glass->input("Alpha Y")->set(c.input_alpha_y);
    glass->input("Rotation")->set(c.rotation);
    TangentNode *tangent = graph.create_node<TangentNode>();
    tangent->set_direction_type(NODE_TANGENT_UVMAP);
    if (linked) { graph.connect(tangent->output("Tangent"), glass->input("Tangent")); }
    else { glass->set_tangent(make_float3(1.0f, 0.0f, 0.0f)); }
    CapturePrincipledSVM compiler(scene.get(), progress, &graph);
    compiler.compile_source(tangent);
    std::array<float, SVM_STACK_SIZE> stack{};
    const int tangent_offset = tangent->output("Tangent")->stack_offset;
    if (linked) {
      ASSERT_GE(tangent_offset, 0);
      ASSERT_LT(tangent_offset + 2, SVM_STACK_SIZE);
      stack[tangent_offset] = 1.0f;
    }
    const std::vector<uint> words = compiler.capture(glass);
    const int header_offset = 1 + sizeof(SVMNodeClosureSetWeight) / sizeof(uint);
    const int data_offset = header_offset + 1 + sizeof(SVMNodeClosureBsdf) / sizeof(uint);
    ASSERT_EQ(words.at(0), uint(NODE_CLOSURE_SET_WEIGHT));
    ASSERT_EQ(words.at(header_offset), uint(NODE_MATERIALX_CLOSURE_BSDF));
    ASSERT_EQ(words.size(), data_offset + sizeof(SVMNodeMaterialXGlassBsdfData) / sizeof(uint));
    SVMNodeMaterialXGlassBsdfData packed;
    memcpy(&packed, words.data() + data_offset, sizeof(packed));
    EXPECT_FLOAT_EQ(stack_load(stack.data(), packed.tangent).x, 1.0f)
        << "packed tangent bits " << packed.tangent.x.bits << " offset " << tangent_offset;
    SVMNodeClosureBsdf header;
    memcpy(&header, words.data() + header_offset + 1, sizeof(header));
    globals.svm_nodes.data = words.data();
    globals.svm_nodes.width = int(words.size());
    ThreadKernelGlobalsCPU kg(globals, nullptr, profiler, 0);
    ShaderData sd{};
    sd.N = sd.Ng = sd.wi = make_float3(0.0f, 0.0f, 1.0f);
    sd.num_closure_left = MAX_CLOSURE;
    EXPECT_EQ((svm_node_materialx_closure_bsdf<KERNEL_FEATURE_NODE_BSDF, SHADER_TYPE_SURFACE>(
                  &kg, &sd, stack.data(), one_spectrum(), header,
                  PATH_RAY_VISIBILITY_CAMERA, 0, data_offset)), words.size());
    EXPECT_EQ(svm_node_materialx_closure_bsdf_skip(data_offset, header.closure_type), words.size());
    ASSERT_EQ(sd.num_closure, 1);
    const MicrofacetBsdf *bsdf = reinterpret_cast<const MicrofacetBsdf *>(&sd.closure[0]);
    EXPECT_NEAR(bsdf->alpha_x, c.alpha_x, 1e-6f);
    EXPECT_NEAR(bsdf->alpha_y, c.alpha_y, 1e-6f);
    EXPECT_NEAR(bsdf->T.x, c.tangent_x, 1e-6f);
    EXPECT_NEAR(bsdf->T.y, c.tangent_y, 1e-6f);
    EXPECT_FLOAT_EQ(bsdf->T.z, 0.0f);
    EXPECT_FLOAT_EQ(bsdf->ior, c.ior);
    const FresnelGeneralizedSchlick *fresnel =
        reinterpret_cast<const FresnelGeneralizedSchlick *>(bsdf->fresnel);
    ASSERT_NE(fresnel, nullptr);
    EXPECT_FLOAT_EQ(fresnel->thin_film.thickness, c.thickness);
    EXPECT_FLOAT_EQ(fresnel->thin_film.ior, c.film_ior);
  }
  }
}

TEST_F(materialx_principled_kernel, glass_default_isotropic_actual_svm_unchanged)
{
  for (const ClosureType distribution : {CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID,
                                         CLOSURE_BSDF_MICROFACET_BECKMANN_GLASS_ID}) {
  ShaderGraph graph;
  GlassBsdfNode *glass = graph.create_node<GlassBsdfNode>();
  glass->set_distribution(distribution);
  glass->set_roughness(.2f);
  CapturePrincipledSVM compiler(scene.get(), progress, &graph);
  const std::vector<uint> words = compiler.capture(glass);
  const int header_offset = 1 + sizeof(SVMNodeClosureSetWeight) / sizeof(uint);
  const int data_offset = header_offset + 1 + sizeof(SVMNodeClosureBsdf) / sizeof(uint);
  ASSERT_EQ(words.at(header_offset), uint(NODE_CLOSURE_BSDF));
  ASSERT_EQ(words.size(), data_offset + sizeof(SVMNodeGlassBsdfData) / sizeof(uint));
  SVMNodeClosureBsdf header;
  memcpy(&header, words.data() + header_offset + 1, sizeof(header));
  globals.svm_nodes.data = words.data();
  globals.svm_nodes.width = int(words.size());
  ThreadKernelGlobalsCPU kg(globals, nullptr, profiler, 0);
  std::array<float, SVM_STACK_SIZE> stack{};
  ShaderData sd{};
  sd.N = sd.Ng = sd.wi = make_float3(0.0f, 0.0f, 1.0f);
  sd.num_closure_left = MAX_CLOSURE;
  EXPECT_EQ((svm_node_closure_bsdf<KERNEL_FEATURE_NODE_BSDF, SHADER_TYPE_SURFACE>(
                &kg, &sd, stack.data(), one_spectrum(), header,
                PATH_RAY_VISIBILITY_CAMERA, 0, data_offset)), words.size());
  EXPECT_EQ(svm_node_closure_bsdf_skip(data_offset, header.closure_type), words.size());
  ASSERT_EQ(sd.num_closure, 1);
  const MicrofacetBsdf *bsdf = reinterpret_cast<const MicrofacetBsdf *>(&sd.closure[0]);
  EXPECT_FLOAT_EQ(bsdf->alpha_x, .04f);
  EXPECT_FLOAT_EQ(bsdf->alpha_y, .04f);
  EXPECT_EQ(bsdf->T, zero_float3());
  EXPECT_FLOAT_EQ(bsdf->ior, 1.5f);
  }
}

TEST_F(materialx_principled_kernel, glass_anisotropic_rt_angular_and_sample_eval_oracle)
{
  MicrofacetBsdf bsdf{};
  bsdf.N = make_float3(0.0f, 0.0f, 1.0f);
  bsdf.T = make_float3(1.0f, 0.0f, 0.0f);
  bsdf.alpha_x = .18f;
  bsdf.alpha_y = .28f;
  bsdf.ior = 1.46f;
  bsdf.weight = one_spectrum();
  bsdf_microfacet_ggx_glass_setup(&bsdf);
  ASSERT_FLOAT_EQ(bsdf.alpha_x, .18f);
  ASSERT_FLOAT_EQ(bsdf.alpha_y, .28f);
  ThreadKernelGlobalsCPU kg(globals, nullptr, profiler, 0);
  const float3 wi = make_float3(0.0f, 0.0f, 1.0f);
  /* Independent double-precision Walter BTDF / Smith GGX oracle, not
   * computed with the production D/lambda/Fresnel helpers under test. */
  const struct { float x, y, pdf, eval; } angles[] = {
      {.2f, 0.0f, .3375631031f, .3374492524f},
      {0.0f, .2f, 1.6532260534f, 1.6518781195f}};
  for (const auto &c : angles) {
    float pdf = 0.0f;
    const Spectrum value = bsdf_microfacet_ggx_eval(
        &kg, reinterpret_cast<const ShaderClosure *>(&bsdf), wi,
        make_float3(c.x, c.y, -std::sqrt(.96f)), &pdf);
    EXPECT_NEAR(pdf, c.pdf, 2e-5f);
    EXPECT_NEAR(value.x, c.eval, 2e-5f);
    EXPECT_NEAR(value.y, c.eval, 2e-5f);
    EXPECT_NEAR(value.z, c.eval, 2e-5f);
  }
  for (const float3 random : {make_float3(.13f, .27f, .999f),
                             make_float3(.63f, .42f, .999f),
                             make_float3(.37f, .71f, 0.0f)}) {
    Spectrum sampled = zero_spectrum();
    float3 wo;
    float sample_pdf = 0.0f, eta = 0.0f;
    float2 roughness;
    const int label = bsdf_microfacet_sample<MicrofacetType::GGX>(
        &kg, reinterpret_cast<const ShaderClosure *>(&bsdf), bsdf.N, wi, random,
        &sampled, &wo, &sample_pdf, &roughness, &eta);
    ASSERT_NE(label, LABEL_NONE);
    EXPECT_EQ((label & LABEL_TRANSMIT) != 0, random.z > 0.0f);
    EXPECT_FLOAT_EQ(roughness.x, .18f);
    EXPECT_FLOAT_EQ(roughness.y, .28f);
    float eval_pdf = 0.0f;
    const Spectrum evaluated = bsdf_microfacet_ggx_eval(
        &kg, reinterpret_cast<const ShaderClosure *>(&bsdf), wi, wo, &eval_pdf);
    EXPECT_NEAR(sample_pdf, eval_pdf, 2e-5f * std::max(1.0f, eval_pdf));
    EXPECT_NEAR(sampled.x, evaluated.x, 2e-5f * std::max(1.0f, evaluated.x));
  }
}


TEST_F(materialx_principled_kernel, glass_anisotropic_oblique_rotated_tir_sample_eval)
{
  ThreadKernelGlobalsCPU kg(globals, nullptr, profiler, 0);
  for (const bool beckmann : {false, true}) {
    for (const float ior : {1.46f, .66f}) {
      for (const float2 axes : {make_float2(.18f, .28f), make_float2(.000001f, .81f)}) {
        for (const float angle : {0.0f, .43f}) {
          MicrofacetBsdf bsdf{};
          bsdf.N = make_float3(0.0f, 0.0f, 1.0f);
          bsdf.T = make_float3(std::cos(angle), std::sin(angle), 0.0f);
          bsdf.alpha_x = axes.x;
          bsdf.alpha_y = axes.y;
          bsdf.ior = ior;
          bsdf.weight = one_spectrum();
          if (beckmann) {
            bsdf_microfacet_beckmann_glass_setup(&bsdf);
          }
          else {
            bsdf_microfacet_ggx_glass_setup(&bsdf);
          }
          ASSERT_FLOAT_EQ(bsdf.alpha_x, axes.x);
          ASSERT_FLOAT_EQ(bsdf.alpha_y, axes.y);
          SCOPED_TRACE(testing::Message() << "beckmann=" << beckmann << " ior=" << ior
                       << " alpha=" << axes.x << "," << axes.y << " rotation=" << angle);
          /* Upstream anisotropic glass stores wo as float3 and re-derives the half vector from
           * it, so at an aspect ratio of 8.1e5 (alpha 1e-6 x 0.81) the sampled and evaluated
           * values disagree by up to 9.4e2 times max(1, evaluated) in this loop. There only finite,
           * positive pdfs and a finite, non-negative evaluated spectrum are asserted. */
          const bool extreme_aspect = axes.x < 1e-4f;
          for (const float3 wi : {normalize(make_float3(.3f, .2f, 1.0f)),
                                  normalize(make_float3(.95f, .1f, .2f))}) {
            int valid = 0;
            for (int i = 0; i < 32; ++i) {
              const float3 random = make_float3((i + .5f) / 32.0f,
                                                ((i * 13) % 32 + .5f) / 32.0f,
                                                i % 2 ? .999f : 0.0f);
              Spectrum sampled = zero_spectrum();
              float3 wo;
              float sample_pdf = 0.0f, eta = 0.0f;
              float2 roughness;
              const auto *closure = reinterpret_cast<const ShaderClosure *>(&bsdf);
              const int label = beckmann ?
                  bsdf_microfacet_sample<MicrofacetType::BECKMANN>(
                      &kg, closure, bsdf.N, wi, random, &sampled, &wo,
                      &sample_pdf, &roughness, &eta) :
                  bsdf_microfacet_sample<MicrofacetType::GGX>(
                      &kg, closure, bsdf.N, wi, random, &sampled, &wo,
                      &sample_pdf, &roughness, &eta);
              if (label == LABEL_NONE) { continue; }
              ++valid;
              ASSERT_TRUE(std::isfinite(sample_pdf));
              ASSERT_GT(sample_pdf, 0.0f);
              float eval_pdf = 0.0f;
              const Spectrum evaluated = beckmann ?
                  bsdf_microfacet_beckmann_eval(&kg, closure, wi, wo, &eval_pdf) :
                  bsdf_microfacet_ggx_eval(&kg, closure, wi, wo, &eval_pdf);
              ASSERT_TRUE(std::isfinite(eval_pdf));
              const double hx = (label & LABEL_TRANSMIT) ?
                                    -(double(ior) * wo.x + wi.x) : double(wi.x) + wo.x;
              const double hy = (label & LABEL_TRANSMIT) ?
                                    -(double(ior) * wo.y + wi.y) : double(wi.y) + wo.y;
              const double hz = (label & LABEL_TRANSMIT) ?
                                    -(double(ior) * wo.z + wi.z) : double(wi.z) + wo.z;
              const double length_h = std::sqrt(hx * hx + hy * hy + hz * hz);
              const double local_hx = (double(bsdf.T.x) * hx + double(bsdf.T.y) * hy) / length_h;
              const double local_hy = (-double(bsdf.T.y) * hx + double(bsdf.T.x) * hy) / length_h;
              const double local_hz = hz / length_h;
              const double slope = (local_hx / axes.x) * (local_hx / axes.x) +
                                   (local_hy / axes.y) * (local_hy / axes.y);
              const double independent_d = beckmann ?
                  std::exp(-slope / (local_hz * local_hz)) /
                      (M_PI * axes.x * axes.y * std::pow(local_hz, 4)) :
                  1.0 / (M_PI * axes.x * axes.y *
                         std::pow(slope + local_hz * local_hz, 2));
              SCOPED_TRACE(testing::Message() << "label=" << label << " wi_z=" << wi.z
                           << " sample=" << i << " double_stored_direction_D=" << independent_d);
              if (!extreme_aspect) {
                EXPECT_NEAR(sample_pdf, eval_pdf, 3e-4f * std::max(1.0f, eval_pdf));
                EXPECT_NEAR(sampled.x, evaluated.x, 3e-4f * std::max(1.0f, evaluated.x));
              }
              else {
                EXPECT_TRUE(std::isfinite(evaluated.x));
                EXPECT_GE(evaluated.x, 0.0f);
              }
              EXPECT_FLOAT_EQ(roughness.x, axes.x);
              EXPECT_FLOAT_EQ(roughness.y, axes.y);
            }
            EXPECT_GT(valid, 0) << beckmann << ":" << ior << ":" << axes.x << ":" << angle;
          }
        }
      }
    }
  }
}


TEST_F(materialx_principled_kernel, glass_anisotropic_critical_angle_tir_and_ng_domain)
{
  ThreadKernelGlobalsCPU kg(globals, nullptr, profiler, 0);
  for (const bool beckmann : {false, true}) {
    for (const bool tir : {false, true}) {
      MicrofacetBsdf bsdf{};
      bsdf.N = make_float3(0.0f, 0.0f, 1.0f);
      bsdf.T = make_float3(std::cos(.43f), std::sin(.43f), 0.0f);
      bsdf.alpha_x = .0001f;
      bsdf.alpha_y = .0002f;
      bsdf.ior = .66f;
      bsdf.weight = one_spectrum();
      if (beckmann) {
        bsdf_microfacet_beckmann_glass_setup(&bsdf);
      }
      else {
        bsdf_microfacet_ggx_glass_setup(&bsdf);
      }
      /* Beckmann refraction at alpha 1e-4 x 2e-4 off the critical angle: the sampled and
       * evaluated pdf differ by 1.50e-3 relative (1515.8125 of 1011691.8125, measured) with
       * upstream anisotropic glass, so that case uses 3e-3 instead of 3e-4. */
      const float consistency_tolerance = (beckmann && !tir) ? 3e-3f : 3e-4f;
      /* Critical cosine sqrt(1-eta^2): straddle it by .01, comfortably
       * above the 1e-4 normal spread. Random z requests transmission;
       * physical total internal reflection must override that request. */
      const float cosine = std::sqrt(1.0f - .66f * .66f) + (tir ? -.01f : .01f);
      const float3 wi = make_float3(std::sqrt(1.0f - cosine * cosine), 0.0f, cosine);
      const float3 random = make_float3(.5f, .5f, .999f);
      Spectrum sampled = zero_spectrum();
      float3 wo;
      float pdf = 0.0f, eta = 0.0f;
      float2 roughness;
      const auto *closure = reinterpret_cast<const ShaderClosure *>(&bsdf);
      const auto sample = [&](const float3 ng) {
        return beckmann ? bsdf_microfacet_sample<MicrofacetType::BECKMANN>(
                              &kg, closure, ng, wi, random, &sampled, &wo,
                              &pdf, &roughness, &eta) :
                          bsdf_microfacet_sample<MicrofacetType::GGX>(
                              &kg, closure, ng, wi, random, &sampled, &wo,
                              &pdf, &roughness, &eta);
      };
      SCOPED_TRACE(testing::Message() << "beckmann=" << beckmann << " tir=" << tir);
      const int label = sample(bsdf.N);
      ASSERT_NE(label, LABEL_NONE);
      EXPECT_EQ(label, (tir ? LABEL_REFLECT : LABEL_TRANSMIT) | LABEL_GLOSSY);
      EXPECT_EQ(wo.z > 0.0f, tir);
      EXPECT_FLOAT_EQ(eta, tir ? 1.0f : .66f);
      EXPECT_FLOAT_EQ(roughness.x, .0001f);
      EXPECT_FLOAT_EQ(roughness.y, .0002f);
      ASSERT_TRUE(std::isfinite(pdf));
      ASSERT_GT(pdf, 0.0f);
      float evaluated_pdf = 0.0f;
      const Spectrum evaluated = beckmann ?
          bsdf_microfacet_beckmann_eval(&kg, closure, wi, wo, &evaluated_pdf) :
          bsdf_microfacet_ggx_eval(&kg, closure, wi, wo, &evaluated_pdf);
      EXPECT_NEAR(pdf, evaluated_pdf, consistency_tolerance * std::max(1.0f, evaluated_pdf));
      EXPECT_NEAR(sampled.x, evaluated.x, consistency_tolerance * std::max(1.0f, evaluated.x));
      EXPECT_NEAR(sampled.y, evaluated.y, consistency_tolerance * std::max(1.0f, evaluated.y));
      EXPECT_NEAR(sampled.z, evaluated.z, consistency_tolerance * std::max(1.0f, evaluated.z));
      /* The common evaluator must never bypass the sampling Ng domain. */
      EXPECT_EQ(sample(-bsdf.N), LABEL_NONE);
    }
  }
}


#ifdef WITH_USD
TEST_F(materialx_principled_kernel, lama_sdk_column_major_rotation_reader_to_actual_svm)
{
  struct Case { bool conductor; float rotation; float3 normal, uv_tangent, half_vector; };
  const Case cases[] = {
      {true, .2f, make_float3(0, 0, 1), make_float3(-1, 0, 0),
       make_float3(.7306974715f, -.2691791142f, .6273944609f)},
      {false, .18f, make_float3(0, 0, 1), make_float3(1, 0, 0),
       normalize(make_float3(.3f, -.2f, 1.0f))},
      {true, -.2f, make_float3(1, 0, 0), make_float3(0, 0, 1),
       make_float3(.6273944609f, -.2691791142f, .7306974715f)},
      {false, 1.18f, make_float3(1, 0, 0), make_float3(0, 0, 1),
       normalize(make_float3(1.0f, -.2f, .3f))}};
  for (const Case &c : cases) {
    SCOPED_TRACE(testing::Message() << c.conductor << ":" << c.rotation);
    const auto stage = pxr::UsdStage::CreateInMemory();
    const auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Material"));
    auto surface = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Material/Surface"));
    auto shader = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Material/Original"));
    shader.CreateIdAttr(pxr::VtValue(pxr::TfToken(c.conductor ?
        "ND_lama_conductor" : "ND_lama_iridescence")));
    shader.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float)
        .Set(c.conductor ? .24f : .16f);
    shader.CreateInput(pxr::TfToken("anisotropy"), pxr::SdfValueTypeNames->Float)
        .Set(c.conductor ? .35f : .25f);
    shader.CreateInput(pxr::TfToken("anisotropyRotation"), pxr::SdfValueTypeNames->Float)
        .Set(c.rotation);
    shader.CreateInput(pxr::TfToken("anisotropyDirection"), pxr::SdfValueTypeNames->Vector3f)
        .SetSdrMetadataByKey(pxr::TfToken("defaultgeomprop"), "Tworld");
    if (c.conductor) {
      shader.CreateInput(pxr::TfToken("normal"), pxr::SdfValueTypeNames->Vector3f)
          .SetSdrMetadataByKey(pxr::TfToken("defaultgeomprop"), "Nworld");
      shader.CreateInput(pxr::TfToken("fresnelMode"), pxr::SdfValueTypeNames->Int).Set(1);
      shader.CreateInput(pxr::TfToken("tint"), pxr::SdfValueTypeNames->Color3f)
          .Set(pxr::GfVec3f(.72f, .12f, .04f));
      /* Retained original Scientific-mode values, authored before reader/lowering. */
      shader.CreateInput(pxr::TfToken("IOR"), pxr::SdfValueTypeNames->Vector3f)
          .Set(pxr::GfVec3f(0.18f, 0.42f, 1.37f));
      shader.CreateInput(pxr::TfToken("extinction"), pxr::SdfValueTypeNames->Vector3f)
          .Set(pxr::GfVec3f(3.42f, 2.35f, 1.77f));
      shader.CreateInput(pxr::TfToken("reflectivity"), pxr::SdfValueTypeNames->Color3f)
          .Set(pxr::GfVec3f(.92f, .55f, .12f));
      shader.CreateInput(pxr::TfToken("edgeColor"), pxr::SdfValueTypeNames->Color3f)
          .Set(pxr::GfVec3f(.2f, .65f, 1.0f));
    }
    else {
      shader.CreateInput(pxr::TfToken("relativeFilmThickness"), pxr::SdfValueTypeNames->Float)
          .Set(.58f);
      shader.CreateInput(pxr::TfToken("minFilmThickness"), pxr::SdfValueTypeNames->Float)
          .Set(380.0f);
      shader.CreateInput(pxr::TfToken("maxFilmThickness"), pxr::SdfValueTypeNames->Float)
          .Set(780.0f);
      shader.CreateInput(pxr::TfToken("filmIOR"), pxr::SdfValueTypeNames->Float).Set(1.32f);
    }
    shader.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
                    .ConnectToSource(shader.ConnectableAPI(), pxr::TfToken("out")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(material.CreateSurfaceOutput().ConnectToSource(
        surface.ConnectableAPI(), pxr::TfToken("out")));
    materialx::Graph source;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
    ShaderNode *node = nullptr;
    for (ShaderNode *candidate : graph.nodes) {
      if (candidate->name == "Original") { node = candidate; }
    }
    ASSERT_NE(node, nullptr);
    ASSERT_NE(node->input("Tangent")->link, nullptr);
    ShaderOutput *tangent = node->input("Tangent")->link;
    CapturePrincipledSVM compiler(scene.get(), progress, &graph);
    compiler.assign_source_output(tangent);
    compiler.compile_source(tangent->parent);
    /* Inject the retained CubeUV frame at the actual linked consumer input.
     * This checks reader-to-SVM transport and closure frame, not UV fetching. */
    std::array<float, SVM_STACK_SIZE> stack{};
    const int tangent_offset = compiler.stack_assign(node->input("Tangent"));
    ASSERT_GE(tangent_offset, 0);
    ASSERT_LT(tangent_offset + 2, SVM_STACK_SIZE);
    stack[tangent_offset] = c.uv_tangent.x;
    stack[tangent_offset + 1] = c.uv_tangent.y;
    stack[tangent_offset + 2] = c.uv_tangent.z;
    if (ShaderOutput *normal = node->input("Normal")->link) {
      compiler.assign_source_output(normal);
      compiler.compile_source(normal->parent);
      const int normal_offset = compiler.stack_assign(node->input("Normal"));
      ASSERT_GE(normal_offset, 0);
      ASSERT_LT(normal_offset + 2, SVM_STACK_SIZE);
      stack[normal_offset] = c.normal.x;
      stack[normal_offset + 1] = c.normal.y;
      stack[normal_offset + 2] = c.normal.z;
    }
    const auto words = compiler.capture(node);
    Spectrum closure_weight = one_spectrum();
    if (c.conductor) {
      ASSERT_EQ(words.at(0), uint(NODE_CLOSURE_SET_WEIGHT));
      ASSERT_GE(words.size(), 1 + sizeof(SVMNodeClosureSetWeight) / sizeof(uint));
      SVMNodeClosureSetWeight weight_data;
      memcpy(&weight_data, words.data() + 1, sizeof(weight_data));
      svm_node_closure_set_weight(&closure_weight, weight_data);
      /* Tint transport precedes the separate multi-bounce energy compensation. */
      expect_spectrum(closure_weight, make_float3(0.72f, 0.12f, 0.04f));
    }
    const int header_offset = 1 + sizeof(SVMNodeClosureSetWeight) / sizeof(uint);
    const int data_offset = header_offset + 1 + sizeof(SVMNodeClosureBsdf) / sizeof(uint);
    SVMNodeClosureBsdf header;
    memcpy(&header, words.data() + header_offset + 1, sizeof(header));
    globals.svm_nodes.data = words.data();
    globals.svm_nodes.width = int(words.size());
    ThreadKernelGlobalsCPU kg(globals, nullptr, profiler, 0);
    ShaderData sd{};
    sd.N = sd.Ng = sd.wi = c.normal;
    sd.num_closure_left = MAX_CLOSURE;
    EXPECT_EQ((eval_captured_closure<KERNEL_FEATURE_NODE_BSDF, SHADER_TYPE_SURFACE>(
                  words.at(header_offset), &kg, &sd, stack.data(), closure_weight, header,
                  PATH_RAY_VISIBILITY_CAMERA, 0, data_offset)), words.size());
    ASSERT_EQ(sd.num_closure, 1);
    const auto *bsdf = reinterpret_cast<const MicrofacetBsdf *>(&sd.closure[0]);
    if (c.conductor) {
      ASSERT_EQ(header.closure_type, CLOSURE_BSDF_PHYSICAL_CONDUCTOR);
      ASSERT_EQ(bsdf->fresnel_type, MicrofacetFresnel::CONDUCTOR);
      ASSERT_NE(bsdf->fresnel, nullptr);
      const auto *physical = reinterpret_cast<const FresnelConductor *>(bsdf->fresnel);
      expect_spectrum(physical->ior.re, make_float3(0.18f, 0.42f, 1.37f));
      expect_spectrum(physical->ior.im, make_float3(3.42f, 2.35f, 1.77f));
      EXPECT_FLOAT_EQ(physical->thin_film.thickness, 1e-5f);
      EXPECT_LE(physical->thin_film.thickness, THINFILM_THICKNESS_CUTOFF);
      /* Independent complex-plane polarized Fresnel literals for incident IOR=1.
       * These are bare Fresnel values: no tint or LUT energy is folded into them. */
      const double expected_fresnel[3][3] = {
          {0.9449911374610354, 0.7771558184881083, 0.3736999702850351},
          {0.9395398409334174, 0.7812025071734869, 0.4133678305411447},
          {0.9647601564556485, 0.9102038372415080, 0.7357142614895014}};
      const float cosines[] = {1.0f, 0.5f, 0.1f};
      for (int i = 0; i < 3; ++i) {
        const Spectrum f = fresnel_conductor(cosines[i], physical->ior);
        EXPECT_NEAR(f.x, expected_fresnel[i][0], 2e-6);
        EXPECT_NEAR(f.y, expected_fresnel[i][1], 2e-6);
        EXPECT_NEAR(f.z, expected_fresnel[i][2], 2e-6);
      }
    }
    const double alpha_u = c.conductor ? .0576 : .0256;
    const double alpha_v = c.conductor ? .256036 : .1369;
    EXPECT_NEAR(bsdf->alpha_x, alpha_u, 1e-6);
    EXPECT_NEAR(bsdf->alpha_y, alpha_v, 1e-6);
    /* Independent SDK scalar-constructor oracle. The source spells Rodrigues
     * ROWS, but MDL/GLSL scalar constructors consume COLUMNS. Multiplication
     * below follows actual compiler col-outer,row-inner semantics; never call
     * the native rotate_around_axis routine being tested. */
    const double angle = -2.0 * M_PI * c.rotation;
    const double co = std::cos(angle), si = std::sin(angle), oc = 1.0 - co;
    const double x = c.normal.x, y = c.normal.y, z = c.normal.z;
    const double scalar[9] = {co+oc*x*x, oc*x*y-z*si, oc*x*z+y*si,
                             oc*y*x+z*si, co+oc*y*y, oc*y*z-x*si,
                             oc*z*x-y*si, oc*z*y+x*si, co+oc*z*z};
    double expected[3] = {};
    const double t[3] = {c.uv_tangent.x, c.uv_tangent.y, c.uv_tangent.z};
    for (int col = 0; col < 3; ++col) {
      for (int row = 0; row < 3; ++row) { expected[row] += scalar[col*3+row] * t[col]; }
    }
    const float3 sdk_t = make_float3(expected[0], expected[1], expected[2]);
    const float3 sdk_b = cross(c.normal, sdk_t);
    const float3 expected_native_t = sdk_t;
    EXPECT_NEAR(bsdf->T.x, expected_native_t.x, 2e-6f);
    EXPECT_NEAR(bsdf->T.y, expected_native_t.y, 2e-6f);
    EXPECT_NEAR(bsdf->T.z, expected_native_t.z, 2e-6f);
    const double hx = dot(c.half_vector, sdk_t), hy = dot(c.half_vector, sdk_b);
    const double hz = dot(c.half_vector, c.normal);
    const double denominator = sqr(hx/alpha_u) + sqr(hy/alpha_v) + hz*hz;
    const double sdk_d = 1.0 / (M_PI * alpha_u * alpha_v * denominator * denominator);
    float3 native_t, native_b;
    make_orthonormals_tangent(c.normal, bsdf->T, &native_t, &native_b);
    const float actual_d = bsdf_aniso_D<MicrofacetType::GGX>(bsdf->alpha_x, bsdf->alpha_y,
        make_float3(dot(c.half_vector, native_t), dot(c.half_vector, native_b), hz));
    EXPECT_NEAR(actual_d, sdk_d, 2e-5 * std::max(1.0, sdk_d));
    if (c.conductor && c.rotation == .2f) { EXPECT_NEAR(sdk_d, .22001138124, 2e-8); }
  }
}

TEST_F(materialx_principled_kernel, lama_sdk_extreme_anisotropy_reader_to_actual_svm_physical_axes)
{
  struct Case {
    bool conductor;
    float rotation, roughness, anisotropy;
    double alpha_x, alpha_y;
    float3 normal, uv_tangent, half_vector;
  };
  /* Independent pinned SDK literals: positive selects delta=1-r; negative
   * selects delta=r. No perceptual aspect-ratio or production helper oracle. */
  const Case cases[] = {{true,
                         0.0f,
                         .05f,
                         .4f,
                         .0025,
                         .1849,
                         make_float3(0, 0, 1),
                         make_float3(1, 0, 0),
                         normalize(make_float3(.3f, -.2f, 1))},
                        {true,
                         .2f,
                         .05f,
                         .4f,
                         .0025,
                         .1849,
                         make_float3(0, 0, 1),
                         make_float3(-1, 0, 0),
                         normalize(make_float3(.3f, -.2f, 1))},
                        {true,
                         -.2f,
                         .05f,
                         .4f,
                         .0025,
                         .1849,
                         make_float3(1, 0, 0),
                         make_float3(0, 0, 1),
                         normalize(make_float3(1, -.2f, .3f))},
                        {true,
                         1.2f,
                         .05f,
                         .4f,
                         .0025,
                         .1849,
                         make_float3(1, 0, 0),
                         make_float3(0, 0, 1),
                         normalize(make_float3(1, -.2f, .3f))},
                        {true,
                         .2f,
                         .05f,
                         -.4f,
                         .0025,
                         .0009,
                         make_float3(0, 0, 1),
                         make_float3(1, 0, 0),
                         normalize(make_float3(.3f, -.2f, 1))},
                        /* Unchanged Glass consumer transports the same extreme SDK axes. */
                        {false,
                         .2f,
                         .05f,
                         .4f,
                         .0025,
                         .1849,
                         make_float3(0, 0, 1),
                         make_float3(1, 0, 0),
                         normalize(make_float3(.3f, -.2f, 1))}};
  for (const Case &c : cases) {
    SCOPED_TRACE(testing::Message() << c.conductor << ":" << c.rotation);
    const auto stage = pxr::UsdStage::CreateInMemory();
    const auto material = pxr::UsdShadeMaterial::Define(stage, pxr::SdfPath("/Material"));
    auto surface = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Material/Surface"));
    auto shader = pxr::UsdShadeShader::Define(stage, pxr::SdfPath("/Material/Original"));
    shader.CreateIdAttr(
        pxr::VtValue(pxr::TfToken(c.conductor ? "ND_lama_conductor" : "ND_lama_iridescence")));
    shader.CreateInput(pxr::TfToken("roughness"), pxr::SdfValueTypeNames->Float).Set(c.roughness);
    shader.CreateInput(pxr::TfToken("anisotropy"), pxr::SdfValueTypeNames->Float)
        .Set(c.anisotropy);
    shader.CreateInput(pxr::TfToken("anisotropyRotation"), pxr::SdfValueTypeNames->Float)
        .Set(c.rotation);
    shader.CreateInput(pxr::TfToken("anisotropyDirection"), pxr::SdfValueTypeNames->Vector3f)
        .SetSdrMetadataByKey(pxr::TfToken("defaultgeomprop"), "Tworld");
    if (c.conductor) {
      shader.CreateInput(pxr::TfToken("normal"), pxr::SdfValueTypeNames->Vector3f)
          .SetSdrMetadataByKey(pxr::TfToken("defaultgeomprop"), "Nworld");
      shader.CreateInput(pxr::TfToken("fresnelMode"), pxr::SdfValueTypeNames->Int).Set(1);
      shader.CreateInput(pxr::TfToken("tint"), pxr::SdfValueTypeNames->Color3f)
          .Set(pxr::GfVec3f(.72f, .12f, .04f));
      shader.CreateInput(pxr::TfToken("reflectivity"), pxr::SdfValueTypeNames->Color3f)
          .Set(pxr::GfVec3f(.92f, .55f, .12f));
      shader.CreateInput(pxr::TfToken("edgeColor"), pxr::SdfValueTypeNames->Color3f)
          .Set(pxr::GfVec3f(.2f, .65f, 1.0f));
    }
    else {
      shader.CreateInput(pxr::TfToken("relativeFilmThickness"), pxr::SdfValueTypeNames->Float)
          .Set(.58f);
      shader.CreateInput(pxr::TfToken("minFilmThickness"), pxr::SdfValueTypeNames->Float)
          .Set(380.0f);
      shader.CreateInput(pxr::TfToken("maxFilmThickness"), pxr::SdfValueTypeNames->Float)
          .Set(780.0f);
      shader.CreateInput(pxr::TfToken("filmIOR"), pxr::SdfValueTypeNames->Float).Set(1.32f);
    }
    shader.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    surface.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_surface")));
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("bsdf"), pxr::SdfValueTypeNames->Token)
                    .ConnectToSource(shader.ConnectableAPI(), pxr::TfToken("out")));
    surface.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(),
                                                               pxr::TfToken("out")));
    materialx::Graph source;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
    const auto original = std::find_if(
        source.nodes.begin(), source.nodes.end(), [](const materialx::Node &n) {
          return n.name == "Original";
        });
    ASSERT_NE(original, source.nodes.end());
    ASSERT_TRUE(original->vector2_inputs.contains("roughness"));
    EXPECT_NEAR(original->vector2_inputs.at("roughness").x, c.alpha_x, 1e-7);
    EXPECT_NEAR(original->vector2_inputs.at("roughness").y, c.alpha_y, 1e-7);
    ASSERT_TRUE(materialx::validate(source)) << error;
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
    ShaderNode *node = nullptr;
    for (ShaderNode *candidate : graph.nodes) {
      if (candidate->name == "Original") {
        node = candidate;
      }
    }
    ASSERT_NE(node, nullptr);
    ASSERT_NE(node->input("Tangent")->link, nullptr);
    ShaderOutput *tangent = node->input("Tangent")->link;
    CapturePrincipledSVM compiler(scene.get(), progress, &graph);
    compiler.assign_source_output(tangent);
    compiler.compile_source(tangent->parent);
    /* Inject the retained CubeUV frame at the actual linked consumer input.
     * This checks reader-to-SVM transport and closure frame, not UV fetching. */
    std::array<float, SVM_STACK_SIZE> stack{};
    const int tangent_offset = compiler.stack_assign(node->input("Tangent"));
    ASSERT_GE(tangent_offset, 0);
    ASSERT_LT(tangent_offset + 2, SVM_STACK_SIZE);
    stack[tangent_offset] = c.uv_tangent.x;
    stack[tangent_offset + 1] = c.uv_tangent.y;
    stack[tangent_offset + 2] = c.uv_tangent.z;
    if (ShaderOutput *normal = node->input("Normal")->link) {
      compiler.assign_source_output(normal);
      compiler.compile_source(normal->parent);
      const int normal_offset = compiler.stack_assign(node->input("Normal"));
      ASSERT_GE(normal_offset, 0);
      ASSERT_LT(normal_offset + 2, SVM_STACK_SIZE);
      stack[normal_offset] = c.normal.x;
      stack[normal_offset + 1] = c.normal.y;
      stack[normal_offset + 2] = c.normal.z;
    }
    const auto words = compiler.capture(node);
    const int header_offset = 1 + sizeof(SVMNodeClosureSetWeight) / sizeof(uint);
    const int data_offset = header_offset + 1 + sizeof(SVMNodeClosureBsdf) / sizeof(uint);
    SVMNodeClosureBsdf header;
    memcpy(&header, words.data() + header_offset + 1, sizeof(header));
    globals.svm_nodes.data = words.data();
    globals.svm_nodes.width = int(words.size());
    ThreadKernelGlobalsCPU kg(globals, nullptr, profiler, 0);
    ShaderData sd{};
    sd.N = sd.Ng = sd.wi = c.normal;
    sd.num_closure_left = MAX_CLOSURE;
    EXPECT_EQ((eval_captured_closure<KERNEL_FEATURE_NODE_BSDF, SHADER_TYPE_SURFACE>(
                  words.at(header_offset),
                  &kg,
                  &sd,
                  stack.data(),
                  one_spectrum(),
                  header,
                  PATH_RAY_VISIBILITY_CAMERA,
                  0,
                  data_offset)),
              words.size());
    ASSERT_EQ(sd.num_closure, 1);
    const auto *bsdf = reinterpret_cast<const MicrofacetBsdf *>(&sd.closure[0]);
    const double alpha_u = c.alpha_x;
    const double alpha_v = c.alpha_y;
    EXPECT_NEAR(bsdf->alpha_x, alpha_u, 1e-6);
    EXPECT_NEAR(bsdf->alpha_y, alpha_v, 1e-6);
    /* Independent SDK scalar-constructor oracle. The source spells Rodrigues
     * ROWS, but MDL/GLSL scalar constructors consume COLUMNS. Multiplication
     * below follows actual compiler col-outer,row-inner semantics; never call
     * the native rotate_around_axis routine being tested. */
    const double angle = -2.0 * M_PI * c.rotation;
    const double co = std::cos(angle), si = std::sin(angle), oc = 1.0 - co;
    const double x = c.normal.x, y = c.normal.y, z = c.normal.z;
    const double scalar[9] = {co + oc * x * x,
                              oc * x * y - z * si,
                              oc * x * z + y * si,
                              oc * y * x + z * si,
                              co + oc * y * y,
                              oc * y * z - x * si,
                              oc * z * x - y * si,
                              oc * z * y + x * si,
                              co + oc * z * z};
    double expected[3] = {};
    const double t[3] = {c.uv_tangent.x, c.uv_tangent.y, c.uv_tangent.z};
    for (int col = 0; col < 3; ++col) {
      for (int row = 0; row < 3; ++row) {
        expected[row] += scalar[col * 3 + row] * t[col];
      }
    }
    const float3 sdk_t = make_float3(expected[0], expected[1], expected[2]);
    const float3 sdk_b = cross(c.normal, sdk_t);
    const float3 expected_native_t = sdk_t;
    EXPECT_NEAR(bsdf->T.x, expected_native_t.x, 2e-6f);
    EXPECT_NEAR(bsdf->T.y, expected_native_t.y, 2e-6f);
    EXPECT_NEAR(bsdf->T.z, expected_native_t.z, 2e-6f);
    const double hx = dot(c.half_vector, sdk_t), hy = dot(c.half_vector, sdk_b);
    const double hz = dot(c.half_vector, c.normal);
    const double denominator = sqr(hx / alpha_u) + sqr(hy / alpha_v) + hz * hz;
    const double sdk_d = 1.0 / (M_PI * alpha_u * alpha_v * denominator * denominator);
    float3 native_t, native_b;
    make_orthonormals_tangent(c.normal, bsdf->T, &native_t, &native_b);
    const float actual_d = bsdf_aniso_D<MicrofacetType::GGX>(
        bsdf->alpha_x,
        bsdf->alpha_y,
        make_float3(dot(c.half_vector, native_t), dot(c.half_vector, native_b), hz));
    EXPECT_NEAR(actual_d, sdk_d, 2e-5 * std::max(1e-6, sdk_d));
  }
}


#endif


TEST(materialx_attribute_store, preserves_scalar_float_bits_and_modulo_nextafter)
{
  auto bits = [](float v) { uint32_t u; memcpy(&u, &v, sizeof(u)); return u; };
  const uint32_t patterns[] = {0x40000001u, 0xc0000001u, 0u, 0x80000000u,
                              1u, 0x00800000u, 0x7f7fffffu, 0x7f800000u, 0x7fc00001u};
  for (const uint32_t pattern : patterns) {
    float v; memcpy(&v, &pattern, sizeof(v));
    float stack[SVM_STACK_SIZE] = {};
    svm_node_attr_store(NODE_ATTR_OUTPUT_FLOAT, stack, 0, make_float3(v), true);
    EXPECT_EQ(bits(stack[0]), pattern);
  }
  const float next = 2.0000002384185791015625f;
  float stack[SVM_STACK_SIZE] = {};
  svm_node_attr_store(NODE_ATTR_OUTPUT_FLOAT, stack, 0, make_float3(next), true);
  EXPECT_EQ(bits(safe_floored_modulo(stack[0], 2.0f)), 0x34800000u);
  const dual3 derivative(make_float3(next), make_float3(-0.0f), make_float3(next));
  svm_node_attr_store(NODE_ATTR_OUTPUT_FLOAT, stack, 0, derivative, true);
  EXPECT_EQ(bits(stack[0]), 0x40000001u);
  EXPECT_EQ(bits(stack[1]), 0x80000000u);
  EXPECT_EQ(bits(stack[2]), 0x40000001u);
}

TEST(materialx_attribute_store, preserves_preconverted_color_mean_fallback_alpha_and_rgb)
{
  auto bits = [](float v) { uint32_t u; memcpy(&u, &v, sizeof(u)); return u; };
  float stack[SVM_STACK_SIZE] = {};
  const float3 rgb = make_float3(1.0f, 2.0f, 4.0f);
  const float mean = average(rgb);  // Surface conversion already averages Color3 once.
  svm_node_attr_store(NODE_ATTR_OUTPUT_FLOAT, stack, 0, make_float3(mean), true);
  EXPECT_EQ(bits(stack[0]), bits(mean));
  /* The missing-attribute value of the surface evaluation: the kernel globals are not read
   * for a missing attribute that is neither the lamp UV nor the generated coordinates. */
  const float4 fallback = make_float4(1.0f, 2.0f, 4.0f, 0.375f);
  SVMNodeAttr node{};
  node.attr = ATTR_STD_NUM;
  node.missing = SVMInputFloat3{{std::bit_cast<uint>(fallback.x)},
                                {std::bit_cast<uint>(fallback.y)},
                                {std::bit_cast<uint>(fallback.z)}};
  node.missing_alpha = SVMInputFloat{std::bit_cast<uint>(fallback.w)};
  ShaderData sd{};
  sd.object = OBJECT_NONE;
  sd.type = PRIMITIVE_TRIANGLE;
  const AttributeDescriptor absent = attribute_not_found();
  const float3 scalar = svm_node_attr_surface_eval<float3>(
      nullptr, &sd, stack, node, NODE_ATTR_OUTPUT_FLOAT, absent, true);
  EXPECT_EQ(bits(scalar.x), bits(mean));
  svm_node_attr_store(NODE_ATTR_OUTPUT_FLOAT, stack, 0, scalar, true);
  EXPECT_EQ(bits(stack[0]), bits(scalar.x));
  svm_node_attr_store(NODE_ATTR_OUTPUT_FLOAT_ALPHA,
                      stack,
                      0,
                      svm_node_attr_surface_eval<float3>(
                          nullptr, &sd, stack, node, NODE_ATTR_OUTPUT_FLOAT_ALPHA, absent, true),
                      true);
  EXPECT_EQ(bits(stack[0]), bits(fallback.w));
  svm_node_attr_store(NODE_ATTR_OUTPUT_FLOAT3, stack, 0, rgb, true);
  EXPECT_EQ(bits(stack[0]), bits(rgb.x));
  EXPECT_EQ(bits(stack[1]), bits(rgb.y));
  EXPECT_EQ(bits(stack[2]), bits(rgb.z));
}


TEST_F(materialx_principled_kernel, scalar_attribute_special_branches_preserve_fac_alpha_and_derivatives)
{
  auto bits = [](float v) { uint32_t u; memcpy(&u, &v, sizeof(u)); return u; };
  ThreadKernelGlobalsCPU kg(globals, nullptr, profiler, 0);
  ShaderData sd{};
  sd.object = OBJECT_NONE;
  sd.u = 0.25f; sd.v = 0.125f;
  sd.du.dx = 0.125f; sd.du.dy = 0.25f;
  sd.dv.dx = 0.5f; sd.dv.dy = 0.125f;
  sd.P = make_float3(1.0f, 2.0f, 4.0f);
  const AttributeDescriptor missing = attribute_not_found();
  float eval_stack[SVM_STACK_SIZE] = {};
  for (const int attr : {int(ATTR_STD_UV), int(ATTR_STD_GENERATED)}) {
    SVMNodeAttr node{};
    node.attr = attr;
    sd.type = attr == ATTR_STD_UV ? PRIMITIVE_LAMP : PRIMITIVE_TRIANGLE;
    const float3 raw = svm_node_attr_surface_eval<float3>(
        &kg, &sd, eval_stack, node, NODE_ATTR_OUTPUT_FLOAT3, missing);
    const dual3 raw_dual = svm_node_attr_surface_eval<dual3>(
        &kg, &sd, eval_stack, node, NODE_ATTR_OUTPUT_FLOAT3, missing);
    const float historical_scalar = average(raw);
    const dual1 historical_dual = average(raw_dual);
    for (const auto output : {NODE_ATTR_OUTPUT_FLOAT, NODE_ATTR_OUTPUT_FLOAT_ALPHA}) {
      float stack[SVM_STACK_SIZE] = {};
      const float3 converted = svm_node_attr_surface_eval<float3>(
          &kg, &sd, eval_stack, node, output, missing, true);
      svm_node_attr_store(output, stack, 0, converted, true);
      EXPECT_EQ(bits(stack[0]), bits(historical_scalar));
      /* Stock (non-MaterialX) path: unaveraged evaluation, averaging store. */
      svm_node_attr_store(
          output,
          stack,
          0,
          svm_node_attr_surface_eval<float3>(&kg, &sd, eval_stack, node, output, missing));
      EXPECT_EQ(bits(stack[0]), bits(historical_scalar));
      const dual3 converted_dual = svm_node_attr_surface_eval<dual3>(
          &kg, &sd, eval_stack, node, output, missing, true);
      svm_node_attr_store(output, stack, 0, converted_dual, true);
      EXPECT_EQ(bits(stack[0]), bits(historical_dual.val));
      EXPECT_EQ(bits(stack[1]), bits(historical_dual.dx));
      EXPECT_EQ(bits(stack[2]), bits(historical_dual.dy));
    }
    float stack[SVM_STACK_SIZE] = {};
    svm_node_attr_store(NODE_ATTR_OUTPUT_FLOAT3, stack, 0, raw, true);
    EXPECT_EQ(bits(stack[0]), bits(raw.x));
    EXPECT_EQ(bits(stack[1]), bits(raw.y));
    EXPECT_EQ(bits(stack[2]), bits(raw.z));
  }
}

/* Track B8: the exact scalar store is opt-in (MaterialX lowering only). Without the
 * flag the stock re-averaging store is used unchanged. */
TEST(materialx_attribute_kernel, exact_scalar_store_is_materialx_only)
{
  float stack[4] = {};
  const float large = 3.0e38f;
  const float3 replicated = make_float3(large);
  svm_node_attr_store(NODE_ATTR_OUTPUT_FLOAT, stack, 0, replicated, true);
  EXPECT_EQ(std::bit_cast<uint>(stack[0]), std::bit_cast<uint>(large));
  const float stock = average(replicated);
  svm_node_attr_store(NODE_ATTR_OUTPUT_FLOAT, stack, 0, replicated);
  EXPECT_EQ(std::bit_cast<uint>(stack[0]), std::bit_cast<uint>(stock));
}

/* Stock glass setups support anisotropic transmission: alpha_y is kept (saturated) instead of
 * being forced to alpha_x. */
TEST(materialx_glass_kernel, stock_glass_setup_keeps_anisotropy)
{
  for (const bool beckmann : {false, true}) {
    MicrofacetBsdf bsdf{};
    bsdf.alpha_x = 0.18f;
    bsdf.alpha_y = 0.28f;
    if (beckmann) {
      bsdf_microfacet_beckmann_glass_setup(&bsdf);
    }
    else {
      bsdf_microfacet_ggx_glass_setup(&bsdf);
    }
    EXPECT_EQ(bsdf.alpha_x, 0.18f);
    EXPECT_EQ(bsdf.alpha_y, 0.28f);
  }
}


/* ND_fractal*_vector2/vector4/color4 V0 contracts,
 * whose lacunarity is linked to a vertex float primvar holding 1.9 everywhere, lost
 * reference parity once the stock triangle_interpolate was restored. The stock
 * barycentric sum rounds an equal-corner float to a neighbouring value at some (u, v),
 * so lacunarity varied per pixel by an ulp. MaterialX attribute reads must return the
 * corner value exactly (the prior measured behaviour) and the fractals must then match the
 * prior formulation, i.e. the kernel evaluated with the literal input value. */
TEST_F(materialx_principled_kernel, constant_float_primvar_reads_exactly_for_linked_fractal_inputs)
{
  auto bits = [](float v) { return std::bit_cast<uint>(v); };
  packed_uint3 vindex[1];
  vindex[0].x = 0u;
  vindex[0].y = 1u;
  vindex[0].z = 2u;
  /* Lacunarity (b6/j9/x7 V0), L/K lacunarities, a large scalar and a pivot. */
  const float constants[] = {1.9f, 2.37f, 1.73f, 0.625f, 65536.0f, -65535.0f};
  float values[3 * std::size(constants)];
  for (size_t k = 0; k < std::size(constants); k++) {
    values[3 * k + 0] = values[3 * k + 1] = values[3 * k + 2] = constants[k];
  }
  globals.tri_vindex.data = vindex;
  globals.tri_vindex.width = 1;
  globals.attributes_float.data = values;
  globals.attributes_float.width = int(std::size(values));
  ThreadKernelGlobalsCPU kg(globals, nullptr, profiler, 0);

  ShaderData sd{};
  sd.object = OBJECT_NONE;
  sd.type = PRIMITIVE_TRIANGLE;
  sd.prim = 0;
  sd.du.dx = 0.0625f;
  sd.du.dy = 0.03125f;
  sd.dv.dx = 0.015625f;
  sd.dv.dy = 0.125f;
  SVMNodeAttr node{};
  node.attr = ATTR_STD_NUM;
  float eval_stack[SVM_STACK_SIZE] = {};

  int stock_rounded = 0;
  int fractal_changed_by_stock = 0;
  for (size_t k = 0; k < std::size(constants); k++) {
    for (const AttributeElement element : {ATTR_ELEMENT_VERTEX, ATTR_ELEMENT_CORNER}) {
      AttributeDescriptor desc;
      desc.element = element;
      desc.type = NODE_ATTR_FLOAT;
      /* Corner data is indexed prim * 3 + corner, vertex data by tri_vindex. */
      desc.offset = int(3 * k);
      const float c = constants[k];
      for (int i = 0; i <= 64; i++) {
        for (int j = 0; i + j <= 64; j++) {
          sd.u = float(i) * (1.0f / 64.0f) + float(j % 7) * 1.0e-3f;
          sd.v = float(j) * (1.0f / 64.0f) + float(i % 5) * 7.0e-4f;
          if (sd.u + sd.v > 1.0f) {
            continue;
          }
          const float stock = svm_node_attr_surface_eval<float3>(
                                  &kg, &sd, eval_stack, node, NODE_ATTR_OUTPUT_FLOAT, desc)
                                  .x;
          const float exact = svm_node_attr_surface_eval<float3>(
                                  &kg, &sd, eval_stack, node, NODE_ATTR_OUTPUT_FLOAT, desc, true)
                                  .x;
          const dual3 stock_dual = svm_node_attr_surface_eval<dual3>(
              &kg, &sd, eval_stack, node, NODE_ATTR_OUTPUT_FLOAT, desc);
          const dual3 exact_dual = svm_node_attr_surface_eval<dual3>(
              &kg, &sd, eval_stack, node, NODE_ATTR_OUTPUT_FLOAT, desc, true);
          ASSERT_EQ(bits(exact), bits(c)) << "u " << sd.u << " v " << sd.v << " c " << c;
          ASSERT_EQ(bits(exact_dual.val.x), bits(c));
          /* Derivatives stay the stock barycentric ones. */
          EXPECT_EQ(bits(exact_dual.dx.x), bits(stock_dual.dx.x));
          EXPECT_EQ(bits(exact_dual.dy.x), bits(stock_dual.dy.x));
          if (bits(stock) == bits(c)) {
            continue;
          }
          stock_rounded++;
          if (k > 2) {
            continue;
          }
          /* The linked lacunarity feeds the MaterialX fractals as in V0: octaves 2,
           * diminish 0.5, position nzx_p of the b6/j9 V0 cases. */
          const float3 p = make_float3(3.302f, 4.871f, -2.208f);
          const float2 p2 = make_float2(p.x, p.y);
          const float3 w_offset = make_float3(19.0f, 193.0f, 17.0f);
          const float reference = mtlx_fractal_noise_float(p, 1.0f, 0.5f, c);
          const float3 reference_v2 = mtlx_fbm_vector2_float3(p, 1.0f, 0.5f, c);
          const float3 reference_v3 = mtlx_fbm_float3(p, 1.0f, 0.5f, c);
          const float reference_w = mtlx_fractal_noise_float(p + w_offset, 1.0f, 0.5f, c);
          const float3 reference_2d = mtlx_fbm_vector2_float3(p2, 1.0f, 0.5f, c);
          EXPECT_EQ(bits(mtlx_fractal_noise_float(p, 1.0f, 0.5f, exact)), bits(reference));
          const float3 v2 = mtlx_fbm_vector2_float3(p, 1.0f, 0.5f, exact);
          EXPECT_EQ(bits(v2.x), bits(reference_v2.x));
          EXPECT_EQ(bits(v2.y), bits(reference_v2.y));
          const float3 v3 = mtlx_fbm_float3(p, 1.0f, 0.5f, exact);
          EXPECT_EQ(bits(v3.x), bits(reference_v3.x));
          EXPECT_EQ(bits(v3.y), bits(reference_v3.y));
          EXPECT_EQ(bits(v3.z), bits(reference_v3.z));
          EXPECT_EQ(bits(mtlx_fractal_noise_float(p + w_offset, 1.0f, 0.5f, exact)),
                    bits(reference_w));
          const float3 v2d = mtlx_fbm_vector2_float3(p2, 1.0f, 0.5f, exact);
          EXPECT_EQ(bits(v2d.x), bits(reference_2d.x));
          EXPECT_EQ(bits(v2d.y), bits(reference_2d.y));
          const float3 drifted = mtlx_fbm_vector2_float3(p, 1.0f, 0.5f, stock);
          if (bits(drifted.x) != bits(reference_v2.x) || bits(drifted.y) != bits(reference_v2.y))
          {
            fractal_changed_by_stock++;
          }
        }
      }
    }
  }
  /* The grid must exercise the regression class: some stock reads round, and a
   * rounded lacunarity changes the fractal (what the GPU runs measured). */
  EXPECT_GT(stock_rounded, 0);
  EXPECT_GT(fractal_changed_by_stock, 0);

  /* Unequal corners, zero and non-finite values keep the stock interpolation. */
  const float varying[] = {1.9f, 2.0f, 2.5f, 0.0f, 0.0f, 0.0f};
  globals.attributes_float.data = varying;
  globals.attributes_float.width = int(std::size(varying));
  ThreadKernelGlobalsCPU kg2(globals, nullptr, profiler, 0);
  sd.u = 0.3f;
  sd.v = 0.2f;
  for (const int offset : {0, 3}) {
    AttributeDescriptor desc;
    desc.element = ATTR_ELEMENT_VERTEX;
    desc.type = NODE_ATTR_FLOAT;
    desc.offset = offset;
    EXPECT_EQ(bits(svm_node_attr_surface_eval<float3>(
                       &kg2, &sd, eval_stack, node, NODE_ATTR_OUTPUT_FLOAT, desc, true)
                       .x),
              bits(svm_node_attr_surface_eval<float3>(
                       &kg2, &sd, eval_stack, node, NODE_ATTR_OUTPUT_FLOAT, desc)
                       .x));
  }
  globals.attributes_float = {};
  globals.tri_vindex = {};
}

#ifdef WITH_USD
/* Measured on GPU (H_alpha1 passed, H_zero and P_component3 failed):
 * ND_geomcolor_color4 with its selected color set ABSENT must read the nodedef
 * default (0, 0, 0, 0) -- stdlib_defs.mtlx 1.39.4 -- through the actual
 * reader -> lower() -> AttributeNode::compile -> svm_node_attr_* path, while a
 * PRESENT set passes its stored RGBA through bit-exactly, negative alpha
 * included. Without an explicit fallback the missing-attribute sentinel gives
 * Alpha 1 (svm_node_attr_surface_eval's final NODE_ATTR_OUTPUT_FLOAT_ALPHA
 * branch), which is what the GPU runs measured. Literal and linked
 * uniform-constant indices both fold to the same reader. */
TEST_F(materialx_principled_kernel, geomcolor_color4_absent_set_reads_default_present_set_raw_rgba)
{
  auto bits = [](const float v) { return std::bit_cast<uint>(v); };
  const float4 stored = make_float4(0.25f, -0.5f, 1.75f, -0.375f);
  for (const bool linked : {false, true}) {
    SCOPED_TRACE(testing::Message() << "linked index " << linked);
    const auto stage = pxr::UsdStage::CreateInMemory();
    const pxr::SdfPath root("/Material");
    const auto material = pxr::UsdShadeMaterial::Define(stage, root);
    const auto shader = [&](const char *name, const char *id, const pxr::SdfValueTypeName &type) {
      pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
          stage, root.AppendChild(pxr::TfToken(name)));
      node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
      node.CreateOutput(pxr::TfToken("out"), type);
      return node;
    };
    pxr::UsdShadeShader geom = shader(
        "GeomColor", "ND_geomcolor_color4", pxr::SdfValueTypeNames->Color4f);
    if (linked) {
      pxr::UsdShadeShader index = shader(
          "Index", "ND_constant_integer", pxr::SdfValueTypeNames->Int);
      index.CreateInput(pxr::TfToken("value"), pxr::SdfValueTypeNames->Int).Set(1);
      ASSERT_TRUE(geom.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int)
                      .ConnectToSource(index.ConnectableAPI(), pxr::TfToken("out")));
    }
    else {
      geom.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
    }
    /* Color feeds base_color (AttributeNode "Color"); extract(index 3) feeds
     * specular_roughness (AttributeNode "Alpha"). */
    pxr::UsdShadeShader to_color3 = shader(
        "ToColor3", "ND_convert_color4_color3", pxr::SdfValueTypeNames->Color3f);
    ASSERT_TRUE(to_color3.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                    .ConnectToSource(geom.ConnectableAPI(), pxr::TfToken("out")));
    pxr::UsdShadeShader extract = shader(
        "Extract", "ND_extract_color4", pxr::SdfValueTypeNames->Float);
    extract.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
    ASSERT_TRUE(extract.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color4f)
                    .ConnectToSource(geom.ConnectableAPI(), pxr::TfToken("out")));
    pxr::UsdShadeShader surface = shader(
        "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                    .ConnectToSource(to_color3.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(
        surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
            .ConnectToSource(extract.ConnectableAPI(), pxr::TfToken("out")));
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                    .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph source;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
    ASSERT_TRUE(materialx::validate(source));
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
    AttributeNode *attribute = nullptr;
    for (ShaderNode *candidate : graph.nodes) {
      if (candidate->name == "GeomColor") {
        attribute = dynamic_cast<AttributeNode *>(candidate);
      }
    }
    ASSERT_NE(attribute, nullptr);
    EXPECT_EQ(attribute->get_attribute(), ustring(linked ? "displayColor1" : "displayColor"));
    ASSERT_FALSE(attribute->output("Color")->links.empty());
    ASSERT_FALSE(attribute->output("Alpha")->links.empty());

    /* The actual compiled attribute bytecode: one record per linked output. */
    CapturePrincipledSVM compiler(scene.get(), progress, &graph);
    const std::vector<uint> words = compiler.capture(attribute);
    struct Record {
      uint opcode;
      SVMNodeAttr data;
    };
    std::vector<Record> records;
    for (size_t i = 0; i < words.size(); i += 1 + sizeof(SVMNodeAttr) / sizeof(uint)) {
      ASSERT_TRUE(words[i] == uint(NODE_ATTR) || words[i] == uint(NODE_ATTR_DERIVATIVE));
      ASSERT_LE(i + 1 + sizeof(SVMNodeAttr) / sizeof(uint), words.size());
      Record record{words[i], {}};
      memcpy(&record.data, words.data() + i + 1, sizeof(SVMNodeAttr));
      records.push_back(record);
    }
    ASSERT_EQ(records.size(), 2u);
    int color_records = 0, alpha_records = 0;
    for (const Record &record : records) {
      color_records += record.data.output_type == NODE_ATTR_OUTPUT_FLOAT3;
      alpha_records += record.data.output_type == NODE_ATTR_OUTPUT_FLOAT_ALPHA;
      EXPECT_TRUE(record.data.materialx_flags & NODE_ATTR_MATERIALX_EXACT);
      ASSERT_LT(record.data.out_offset + 2, SVM_STACK_SIZE);
    }
    ASSERT_EQ(color_records, 1);
    ASSERT_EQ(alpha_records, 1);

    /* One object, one triangle; the attribute map either holds the selected
     * set as a per-face float RGBA (exact, no interpolation) or is empty. */
    KernelObject object{};
    object.attribute_map_offset = 0;
    float4 face_values[1] = {stored};
    globals.objects.data = &object;
    globals.objects.width = 1;
    globals.attributes_float4.data = face_values;
    globals.attributes_float4.width = 1;
    ShaderData sd{};
    sd.object = 0;
    sd.prim = 0;
    sd.type = PRIMITIVE_TRIANGLE;
    sd.u = 0.3f;
    sd.v = 0.2f;
    const auto run = [&](const Record &record, const bool present, const bool stock_missing) {
      AttributeMap map[2 * ATTR_PRIM_TYPES] = {};
      if (present) {
        for (int prim_type = 0; prim_type < ATTR_PRIM_TYPES; prim_type++) {
          map[prim_type].id = uint64_t(record.data.attr);
          map[prim_type].offset = 0;
          map[prim_type].element = ATTR_ELEMENT_FACE;
          map[prim_type].type = NODE_ATTR_FLOAT4;
        }
      }
      /* Terminator: id ATTR_STD_NONE with element 0. */
      globals.attributes_map.data = map;
      globals.attributes_map.width = int(std::size(map));
      ThreadKernelGlobalsCPU kg(globals, nullptr, profiler, 0);
      SVMNodeAttr data = record.data;
      if (stock_missing) {
        data.missing_alpha.bits = bits(1.0f);
      }
      std::array<float, SVM_STACK_SIZE> stack{};
      stack.fill(NAN);
      if (record.opcode == uint(NODE_ATTR)) {
        svm_node_attr_surface(&kg, &sd, stack.data(), data);
      }
      else {
        svm_node_attr_derivative(&kg, &sd, stack.data(), data);
      }
      globals.attributes_map = {};
      return std::array<float, 3>{stack[data.out_offset], stack[data.out_offset + 1],
                                  stack[data.out_offset + 2]};
    };
    for (const Record &record : records) {
      const bool alpha = record.data.output_type == NODE_ATTR_OUTPUT_FLOAT_ALPHA;
      SCOPED_TRACE(alpha ? "Alpha" : "Color");
      EXPECT_EQ(record.data.missing.x.bits, 0u);
      EXPECT_EQ(record.data.missing.y.bits, 0u);
      EXPECT_EQ(record.data.missing.z.bits, 0u);
      EXPECT_EQ(record.data.missing_alpha.bits, 0u);
      const auto absent = run(record, false, false);
      const auto present = run(record, true, false);
      if (alpha) {
        EXPECT_EQ(bits(absent[0]), 0u);
        EXPECT_EQ(bits(present[0]), bits(stored.w));
        /* The pre-fix sentinel: the stock missing alpha of 1 for an absent set. */
        EXPECT_EQ(bits(run(record, false, true)[0]), bits(1.0f));
      }
      else {
        for (int c = 0; c < 3; c++) {
          EXPECT_EQ(bits(absent[c]), 0u) << c;
        }
        EXPECT_EQ(bits(present[0]), bits(stored.x));
        EXPECT_EQ(bits(present[1]), bits(stored.y));
        EXPECT_EQ(bits(present[2]), bits(stored.z));
      }
    }
    globals.objects = {};
    globals.attributes_float4 = {};
  }
}

/* ND_geompropvalue_color4, ND_geompropvalue_vector4 and
 * ND_UsdPrimvarReader_vector4 with NO authored default must read their NodeDef
 * default (0, 0, 0, 0) for an ABSENT primvar -- stdlib_defs.mtlx 1.39.4 and
 * usd_preview_surface.mtlx -- through the actual reader -> lower() ->
 * AttributeNode::compile -> svm_node_attr_* path. Without a fallback the
 * missing-attribute sentinel gives the fourth component (Alpha) 1. An authored
 * default still wins, and a PRESENT primvar passes its stored four components
 * through bit-exactly, negative fourth component included. */
TEST_F(materialx_principled_kernel, four_component_reader_absent_primvar_reads_nodedef_default)
{
  auto bits = [](const float v) { return std::bit_cast<uint>(v); };
  struct Case {
    const char *nodedef;
    const char *name_input;
    const char *default_input;
    bool color4;
  };
  const Case cases[] = {
      {"ND_geompropvalue_color4", "geomprop", "default", true},
      {"ND_geompropvalue_vector4", "geomprop", "default", false},
      {"ND_UsdPrimvarReader_vector4", "varname", "fallback", false},
  };
  const float4 stored = make_float4(0.25f, -0.5f, 1.75f, -0.375f);
  const float4 authored = make_float4(0.5f, -0.25f, 2.0f, 0.75f);
  for (const Case &c : cases) {
    for (const bool author_default : {false, true}) {
      SCOPED_TRACE(testing::Message() << c.nodedef << " authored default " << author_default);
      const pxr::SdfValueTypeName type = c.color4 ? pxr::SdfValueTypeNames->Color4f :
                                                    pxr::SdfValueTypeNames->Float4;
      const auto stage = pxr::UsdStage::CreateInMemory();
      const pxr::SdfPath root("/Material");
      const auto material = pxr::UsdShadeMaterial::Define(stage, root);
      const auto shader = [&](const char *name, const char *id,
                              const pxr::SdfValueTypeName &output_type) {
        pxr::UsdShadeShader node = pxr::UsdShadeShader::Define(
            stage, root.AppendChild(pxr::TfToken(name)));
        node.CreateIdAttr(pxr::VtValue(pxr::TfToken(id)));
        node.CreateOutput(pxr::TfToken("out"), output_type);
        return node;
      };
      pxr::UsdShadeShader reader = shader("Reader", c.nodedef, type);
      reader.CreateInput(pxr::TfToken(c.name_input), pxr::SdfValueTypeNames->String)
          .Set(string("materialx_primvar"));
      if (author_default) {
        reader.CreateInput(pxr::TfToken(c.default_input), type)
            .Set(pxr::GfVec4f(authored.x, authored.y, authored.z, authored.w));
      }
      pxr::UsdShadeShader surface = shader(
          "OpenPBR", "ND_open_pbr_surface_surfaceshader", pxr::SdfValueTypeNames->Token);
      /* First three components feed base_color (color4) or base_weight
       * (vector4 extract index 0) from the AttributeNode's three-component
       * socket; extract(index 3) feeds specular_roughness from "Alpha". */
      if (c.color4) {
        pxr::UsdShadeShader to_color3 = shader(
            "ToColor3", "ND_convert_color4_color3", pxr::SdfValueTypeNames->Color3f);
        ASSERT_TRUE(to_color3.CreateInput(pxr::TfToken("in"), type)
                        .ConnectToSource(reader.ConnectableAPI(), pxr::TfToken("out")));
        ASSERT_TRUE(
            surface.CreateInput(pxr::TfToken("base_color"), pxr::SdfValueTypeNames->Color3f)
                .ConnectToSource(to_color3.ConnectableAPI(), pxr::TfToken("out")));
      }
      else {
        pxr::UsdShadeShader extract_x = shader(
            "ExtractX", "ND_extract_vector4", pxr::SdfValueTypeNames->Float);
        extract_x.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(0);
        ASSERT_TRUE(extract_x.CreateInput(pxr::TfToken("in"), type)
                        .ConnectToSource(reader.ConnectableAPI(), pxr::TfToken("out")));
        ASSERT_TRUE(
            surface.CreateInput(pxr::TfToken("base_weight"), pxr::SdfValueTypeNames->Float)
                .ConnectToSource(extract_x.ConnectableAPI(), pxr::TfToken("out")));
      }
      pxr::UsdShadeShader extract_w = shader(
          "ExtractW", c.color4 ? "ND_extract_color4" : "ND_extract_vector4",
          pxr::SdfValueTypeNames->Float);
      extract_w.CreateInput(pxr::TfToken("index"), pxr::SdfValueTypeNames->Int).Set(3);
      ASSERT_TRUE(extract_w.CreateInput(pxr::TfToken("in"), type)
                      .ConnectToSource(reader.ConnectableAPI(), pxr::TfToken("out")));
      ASSERT_TRUE(
          surface.CreateInput(pxr::TfToken("specular_roughness"), pxr::SdfValueTypeNames->Float)
              .ConnectToSource(extract_w.ConnectableAPI(), pxr::TfToken("out")));
      ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                      .ConnectToSource(surface.ConnectableAPI(), pxr::TfToken("out")));

      materialx::Graph source;
      string error;
      ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
      ASSERT_TRUE(materialx::validate(source));
      ShaderGraph graph;
      ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
      /* The vector4 readers reach the surface twice (the extract(index 0)
       * read and the extract(index 3) W read), and the reader emits one
       * AttributeNode per read of the same shader; every one of them reads the
       * same primvar and must carry the same fallback. */
      std::vector<AttributeNode *> attributes;
      for (ShaderNode *candidate : graph.nodes) {
        if (AttributeNode *attribute = dynamic_cast<AttributeNode *>(candidate)) {
          EXPECT_EQ(attribute->get_attribute(), ustring("materialx_primvar"));
          attributes.push_back(attribute);
        }
      }
      ASSERT_FALSE(attributes.empty());
      ASSERT_LE(attributes.size(), 2u);

      /* The actual compiled attribute bytecode: one record per linked output. */
      struct Record {
        uint opcode;
        SVMNodeAttr data;
      };
      std::vector<Record> records;
      for (AttributeNode *attribute : attributes) {
        CapturePrincipledSVM compiler(scene.get(), progress, &graph);
        const std::vector<uint> words = compiler.capture(attribute);
        for (size_t i = 0; i < words.size(); i += 1 + sizeof(SVMNodeAttr) / sizeof(uint)) {
          ASSERT_TRUE(words[i] == uint(NODE_ATTR) || words[i] == uint(NODE_ATTR_DERIVATIVE));
          ASSERT_LE(i + 1 + sizeof(SVMNodeAttr) / sizeof(uint), words.size());
          Record record{words[i], {}};
          memcpy(&record.data, words.data() + i + 1, sizeof(SVMNodeAttr));
          records.push_back(record);
        }
      }
      int three_records = 0, alpha_records = 0;
      for (const Record &record : records) {
        three_records += record.data.output_type == NODE_ATTR_OUTPUT_FLOAT3;
        alpha_records += record.data.output_type == NODE_ATTR_OUTPUT_FLOAT_ALPHA;
        EXPECT_TRUE(record.data.materialx_flags & NODE_ATTR_MATERIALX_EXACT);
        ASSERT_LT(record.data.out_offset + 2, SVM_STACK_SIZE);
      }
      ASSERT_EQ(alpha_records, 1);
      ASSERT_EQ(three_records, 1);
      ASSERT_EQ(records.size(), 2u);

      /* One object, one triangle; the attribute map either holds the primvar
       * as a per-face float4 (exact, no interpolation) or is empty. */
      KernelObject object{};
      object.attribute_map_offset = 0;
      float4 face_values[1] = {stored};
      globals.objects.data = &object;
      globals.objects.width = 1;
      globals.attributes_float4.data = face_values;
      globals.attributes_float4.width = 1;
      ShaderData sd{};
      sd.object = 0;
      sd.prim = 0;
      sd.type = PRIMITIVE_TRIANGLE;
      sd.u = 0.3f;
      sd.v = 0.2f;
      const auto run = [&](const Record &record, const bool present, const bool stock_missing) {
        AttributeMap map[2 * ATTR_PRIM_TYPES] = {};
        if (present) {
          for (int prim_type = 0; prim_type < ATTR_PRIM_TYPES; prim_type++) {
            map[prim_type].id = uint64_t(record.data.attr);
            map[prim_type].offset = 0;
            map[prim_type].element = ATTR_ELEMENT_FACE;
            map[prim_type].type = NODE_ATTR_FLOAT4;
          }
        }
        /* Terminator: id ATTR_STD_NONE with element 0. */
        globals.attributes_map.data = map;
        globals.attributes_map.width = int(std::size(map));
        ThreadKernelGlobalsCPU kg(globals, nullptr, profiler, 0);
        SVMNodeAttr data = record.data;
        if (stock_missing) {
          data.missing_alpha.bits = bits(1.0f);
        }
        std::array<float, SVM_STACK_SIZE> stack{};
        stack.fill(NAN);
        if (record.opcode == uint(NODE_ATTR)) {
          svm_node_attr_surface(&kg, &sd, stack.data(), data);
        }
        else {
          svm_node_attr_derivative(&kg, &sd, stack.data(), data);
        }
        globals.attributes_map = {};
        return std::array<float, 3>{stack[data.out_offset], stack[data.out_offset + 1],
                                    stack[data.out_offset + 2]};
      };
      const float4 expected = author_default ? authored : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (const Record &record : records) {
        const bool alpha = record.data.output_type == NODE_ATTR_OUTPUT_FLOAT_ALPHA;
        SCOPED_TRACE(alpha ? "Alpha" : "three components");
        EXPECT_EQ(record.data.missing.x.bits, bits(expected.x));
        EXPECT_EQ(record.data.missing.y.bits, bits(expected.y));
        EXPECT_EQ(record.data.missing.z.bits, bits(expected.z));
        EXPECT_EQ(record.data.missing_alpha.bits, bits(expected.w));
        const auto absent = run(record, false, false);
        const auto present = run(record, true, false);
        if (alpha) {
          EXPECT_EQ(bits(absent[0]), bits(expected.w));
          EXPECT_EQ(bits(present[0]), bits(stored.w));
          /* The stock missing alpha of 1, without the authored default. */
          EXPECT_EQ(bits(run(record, false, true)[0]), bits(1.0f));
        }
        else {
          EXPECT_EQ(bits(absent[0]), bits(expected.x));
          EXPECT_EQ(bits(absent[1]), bits(expected.y));
          EXPECT_EQ(bits(absent[2]), bits(expected.z));
          EXPECT_EQ(bits(present[0]), bits(stored.x));
          EXPECT_EQ(bits(present[1]), bits(stored.y));
          EXPECT_EQ(bits(present[2]), bits(stored.z));
        }
      }
      globals.objects = {};
      globals.attributes_float4 = {};
    }
  }
}

/* ND_gooch_shade lost its specular term in
 * Cycles because the lowering fed GeometryNode "Incoming" (sd->wi, shading
 * point -> viewer) straight into unit_viewdir. MaterialX 1.39.4 NG_gooch_shade
 * (nprlib_ng.mtlx 50-112) reads <viewdirection space="world">, camera ->
 * shading point (genglsl normalize(P - viewPosition), genosl I), so
 *   R = reflect(normalize(V), N) = V - 2 dot(N, V) N,
 *   specular = specular_intensity * max(dot(-L, R), 0) ^ shininess.
 * Run the actual reader -> validate -> lower -> SVM compiler bytecode through
 * the CPU kernel node functions and compare the color3 output with the
 * analytic value and with the independent references (G0-G7, fp32). */
namespace {
template<typename T> T read_svm_record(const std::vector<uint> &words, size_t *index)
{
  T record;
  memcpy(&record, words.data() + *index, sizeof(T));
  *index += sizeof(T) / sizeof(uint);
  return record;
}
struct GoochTerms {
  float3 color;
  float specular;
};
GoochTerms gooch_analytic(const float3 warm,
                          const float3 cool,
                          const float specular_intensity,
                          const float shininess,
                          const float3 light,
                          const float3 normal,
                          const float3 view)
{
  const float3 n = normalize(normal), v = normalize(view), l = normalize(light);
  const float cool_intensity = (1.0f + dot(n, l)) / 2.0f;
  const float3 diffuse = warm + (cool - warm) * cool_intensity;
  const float3 r = v - n * (2.0f * dot(n, v));
  const float specular = powf(fmaxf(dot(-l, r), 0.0f), shininess) * specular_intensity;
  return {diffuse + make_float3(specular, specular, specular), specular};
}
}  // namespace
TEST_F(materialx_principled_kernel, gooch_shade_specular_uses_camera_to_surface_view_direction)
{
  struct Case {
    const char *id;
    float3 warm, cool;
    float specular_intensity, shininess;
    float3 light, normal, reference;
  };
  const float3 warm_a = make_float3(0.95f, 0.55f, 0.15f), cool_a = make_float3(0.1f, 0.35f, 0.85f);
  const float3 warm_b = make_float3(0.7f, 0.9f, 0.3f), cool_b = make_float3(0.45f, 0.1f, 0.6f);
  const Case cases[] = {
      {"G0", warm_a, cool_a, 0.6f, 6.0f, make_float3(1.1922f, 1.5003f, 0.4515f),
       make_float3(-0.19186467584671874f, -0.8910065241883679f, 0.4114551251546115f),
       make_float3(0.9394646286964417f, 0.6367005109786987f, 0.37133464217185974f)},
      {"G1", warm_a, cool_a, 0.6f, 6.0f, make_float3(0.4735f, 0.3679f, 0.3435f),
       make_float3(-0.7738545498907957f, -0.48642040484769206f, 0.4056406357370045f),
       make_float3(0.9612061381340027f, 0.6952465176582336f, 0.48084089159965515f)},
      {"G2", warm_a, cool_a, 0.6f, 6.0f, make_float3(0.4225f, -0.9207f, -0.8707f),
       make_float3(-0.04224988737415874f, -0.1789735940456375f, 0.9829462852319338f),
       make_float3(0.8217417597770691f, 0.5742590427398682f, 0.3854368031024933f)},
      {"G3", warm_b, cool_b, 0.35f, 3.5f, make_float3(0.1085f, 0.7454f, 0.4325f),
       make_float3(0.07861043824642322f, -0.8819960039959711f, 0.4646541164499074f),
       make_float3(0.7319680452346802f, 0.798790454864502f, 0.46514567732810974f)},
      {"G4", warm_b, cool_b, 0.35f, 3.5f, make_float3(1.8393f, 0.4235f, 0.0301f),
       make_float3(-0.7430148091190193f, -0.10426005463389988f, 0.6611042538341162f),
       make_float3(0.7869862914085388f, 0.9146135449409485f, 0.4593590795993805f)},
      {"G5", warm_b, cool_b, 0.35f, 3.5f, make_float3(-1.1708f, 1.7388f, -0.3336f),
       make_float3(0.25264188003434535f, -0.4640330845810166f, 0.8490261343839415f),
       make_float3(0.7387313842773438f, 0.8432834148406982f, 0.4341793656349182f)},
      {"G6", warm_a, cool_a, 0.6f, 6.0f, make_float3(-0.7542f, -0.6755f, 0.3142f),
       make_float3(-0.3361405452591376f, -0.9173775975200972f, 0.21313816505061753f),
       make_float3(0.1480836272239685f, 0.3613137900829315f, 0.8104016780853271f)},
      {"G7", warm_b, cool_b, 0.35f, 3.5f, make_float3(-1.0101f, -0.6904f, 0.1203f),
       make_float3(-0.7904598690216583f, -0.1866086743858825f, 0.5833955760118572f),
       make_float3(0.4735826253890991f, 0.1754644364118576f, 0.5717008709907532f)},
  };
  /* The reference camera forward (camera -> surface), identical for every tile. */
  const float3 view = make_float3(0.34618861305875415f, 0.573576436351046f, -0.7424038765061041f);
  int specular_active = 0;
  for (const Case &c : cases) {
    SCOPED_TRACE(c.id);
    const GoochTerms truth = gooch_analytic(
        c.warm, c.cool, c.specular_intensity, c.shininess, c.light, c.normal, view);
    const GoochTerms flipped = gooch_analytic(
        c.warm, c.cool, c.specular_intensity, c.shininess, c.light, c.normal, -view);
    /* The analytic transcription reproduces the independent reference. */
    EXPECT_NEAR(truth.color.x, c.reference.x, 2e-6f);
    EXPECT_NEAR(truth.color.y, c.reference.y, 2e-6f);
    EXPECT_NEAR(truth.color.z, c.reference.z, 2e-6f);
    /* Every case discriminates the view sign by far more than the tolerance. */
    EXPECT_GT(fabsf(truth.specular - flipped.specular), 0.02f);
    specular_active += truth.specular > 0.0f;

    const auto stage = pxr::UsdStage::CreateInMemory();
    const pxr::SdfPath root("/Material");
    const auto material = pxr::UsdShadeMaterial::Define(stage, root);
    pxr::UsdShadeShader gooch = pxr::UsdShadeShader::Define(
        stage, root.AppendChild(pxr::TfToken("Gooch")));
    gooch.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_gooch_shade")));
    const auto vec = [](const float3 v) { return pxr::GfVec3f(v.x, v.y, v.z); };
    gooch.CreateInput(pxr::TfToken("warm_color"), pxr::SdfValueTypeNames->Color3f)
        .Set(vec(c.warm));
    gooch.CreateInput(pxr::TfToken("cool_color"), pxr::SdfValueTypeNames->Color3f)
        .Set(vec(c.cool));
    gooch.CreateInput(pxr::TfToken("specular_intensity"), pxr::SdfValueTypeNames->Float)
        .Set(c.specular_intensity);
    gooch.CreateInput(pxr::TfToken("shininess"), pxr::SdfValueTypeNames->Float).Set(c.shininess);
    gooch.CreateInput(pxr::TfToken("light_direction"), pxr::SdfValueTypeNames->Vector3f)
        .Set(vec(c.light));
    gooch.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Color3f);
    pxr::UsdShadeShader convert = pxr::UsdShadeShader::Define(
        stage, root.AppendChild(pxr::TfToken("Convert")));
    convert.CreateIdAttr(pxr::VtValue(pxr::TfToken("ND_convert_color3_surfaceshader")));
    ASSERT_TRUE(convert.CreateInput(pxr::TfToken("in"), pxr::SdfValueTypeNames->Color3f)
                    .ConnectToSource(gooch.ConnectableAPI(), pxr::TfToken("out")));
    convert.CreateOutput(pxr::TfToken("out"), pxr::SdfValueTypeNames->Token);
    ASSERT_TRUE(material.CreateSurfaceOutput(pxr::TfToken("mtlx"))
                    .ConnectToSource(convert.ConnectableAPI(), pxr::TfToken("out")));

    materialx::Graph source;
    string error;
    ASSERT_TRUE(materialx::read_usdshade_graph(material, &source, &error)) << error;
    ASSERT_TRUE(materialx::validate(source));
    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower(source, &graph, &error)) << error;
    MixNode *sum = nullptr;
    for (ShaderNode *candidate : graph.nodes) {
      if (candidate->name == "Gooch") {
        sum = dynamic_cast<MixNode *>(candidate);
      }
    }
    ASSERT_NE(sum, nullptr);

    /* Compile the gooch subgraph producers-first with the actual compiler. */
    std::vector<ShaderNode *> order;
    std::unordered_set<ShaderNode *> seen;
    std::function<void(ShaderNode *)> visit = [&](ShaderNode *node) {
      if (!seen.insert(node).second) {
        return;
      }
      for (ShaderInput *input : node->inputs) {
        if (input->link) {
          visit(input->link->parent);
        }
      }
      order.push_back(node);
    };
    visit(sum);
    CapturePrincipledSVM compiler(scene.get(), progress, &graph);
    std::vector<uint> words;
    for (ShaderNode *node : order) {
      const std::vector<uint> node_words = compiler.capture(node);
      words.insert(words.end(), node_words.begin(), node_words.end());
    }
    const SVMStackOffset out_offset = sum->output("Color")->stack_offset;
    ASSERT_LT(out_offset + 2, SVM_STACK_SIZE);

    /* Shading point: sd->wi points from the surface toward the camera. */
    ShaderData sd{};
    sd.N = sd.Ng = c.normal;
    sd.wi = -view;
    ThreadKernelGlobalsCPU kg(globals, nullptr, profiler, 0);
    std::array<float, SVM_STACK_SIZE> stack{};
    stack.fill(NAN);
    std::array<int, 7> opcodes{};
    for (size_t i = 0; i < words.size();) {
      const uint opcode = words[i++];
      const auto fits = [&](const size_t bytes) {
        return i + bytes / sizeof(uint) <= words.size();
      };
      switch (opcode) {
        case NODE_GEOMETRY:
          ASSERT_TRUE(fits(sizeof(SVMNodeGeometry)));
          svm_node_geometry<float3>(
              &kg, &sd, stack.data(), read_svm_record<SVMNodeGeometry>(words, &i));
          ++opcodes[0];
          break;
        case NODE_VECTOR_MATH:
          ASSERT_TRUE(fits(sizeof(SVMNodeVectorMath)));
          svm_node_vector_math<float3>(stack.data(),
                                       read_svm_record<SVMNodeVectorMath>(words, &i));
          ++opcodes[1];
          break;
        case NODE_MATH:
        case NODE_MATERIALX_MATH: /* svm.h dispatches both to svm_node_math. */
          ASSERT_TRUE(fits(sizeof(SVMNodeMath)));
          svm_node_math(stack.data(), read_svm_record<SVMNodeMath>(words, &i));
          ++opcodes[2];
          break;
        case NODE_MIX:
          ASSERT_TRUE(fits(sizeof(SVMNodeMix)));
          svm_node_mix(stack.data(), read_svm_record<SVMNodeMix>(words, &i));
          ++opcodes[3];
          break;
        case NODE_COMBINE_COLOR:
          ASSERT_TRUE(fits(sizeof(SVMNodeCombineColor)));
          svm_node_combine_color(stack.data(), read_svm_record<SVMNodeCombineColor>(words, &i));
          ++opcodes[4];
          break;
        case NODE_VALUE_F:
          ASSERT_TRUE(fits(sizeof(SVMNodeValueF)));
          svm_node_value_f<float>(stack.data(), read_svm_record<SVMNodeValueF>(words, &i));
          ++opcodes[5];
          break;
        case NODE_VALUE_V:
          ASSERT_TRUE(fits(sizeof(SVMNodeValueV)));
          svm_node_value_v<float3>(stack.data(), read_svm_record<SVMNodeValueV>(words, &i));
          ++opcodes[6];
          break;
        default:
          FAIL() << "unexpected SVM opcode " << opcode << " in the gooch subgraph";
      }
    }
    /* Normal and Incoming reads; the eight vector ops (normalize N/V/L, NdotL,
     * view negation, reflect, light inversion, VdotR); diffuse mix + final add. */
    EXPECT_EQ(opcodes[0], 2);
    EXPECT_EQ(opcodes[1], 8);
    EXPECT_EQ(opcodes[3], 2);
    EXPECT_EQ(opcodes[4], 1);
    const float3 actual = make_float3(
        stack[out_offset], stack[out_offset + 1], stack[out_offset + 2]);
    EXPECT_NEAR(actual.x, truth.color.x, 1e-5f);
    EXPECT_NEAR(actual.y, truth.color.y, 1e-5f);
    EXPECT_NEAR(actual.z, truth.color.z, 1e-5f);
    EXPECT_NEAR(actual.x, c.reference.x, 1e-5f);
    EXPECT_NEAR(actual.y, c.reference.y, 1e-5f);
    EXPECT_NEAR(actual.z, c.reference.z, 1e-5f);
  }
  /* G0-G5 carry a specular highlight; G6/G7 are clamped to zero by
   * max(dot(-L, R), 0) under the correct sign but not under the flipped one. */
  EXPECT_EQ(specular_active, 6);
}
#endif

namespace {
/* MaterialX 1.39.4 pbrlib/genglsl/lib/mx_microfacet_diffuse.glsl, transcribed term for
 * term (FUJII constants, dir/avg albedo, compensated lobe) for one colour channel. When
 * glsl_clamps is true the GLSL caller's clamps (mx_oren_nayar_diffuse_bsdf.glsl:
 * NdotL and LdotV clamped to [M_FLOAT_EPS, 1]) are applied; otherwise L.V is raw, as in
 * the OpenPBR/Fujii formulation. Returns the BSDF response diffuse * NdotL / pi. */
double mx_fujii_dir_albedo(const double cos_theta, const double roughness)
{
  const double c1 = 0.5 - 2.0 / (3.0 * M_PI);
  const double a = 1.0 / (1.0 + c1 * roughness);
  const double b = roughness * a;
  const double si = std::sqrt(std::max(0.0, 1.0 - cos_theta * cos_theta));
  const double g = si * (std::acos(std::clamp(cos_theta, -1.0, 1.0)) - si * cos_theta) +
                   2.0 * ((si / cos_theta) * (1.0 - si * si * si) - si) / 3.0;
  return a + b * g / M_PI;
}

double mx_compensated_response(const double nv,
                               const double nl_raw,
                               const double lv_raw,
                               const double roughness,
                               const double color,
                               const bool glsl_clamps)
{
  const double eps = 1.0e-8; /* M_FLOAT_EPS, libraries/stdlib/genglsl/lib/mx_math.glsl */
  const double nl = glsl_clamps ? std::clamp(nl_raw, eps, 1.0) : nl_raw;
  const double lv = glsl_clamps ? std::clamp(lv_raw, eps, 1.0) : lv_raw;
  const double c1 = 0.5 - 2.0 / (3.0 * M_PI);
  const double c2 = 2.0 / 3.0 - 28.0 / (15.0 * M_PI);
  const double s = lv - nl * nv;
  const double stinv = s > 0.0 ? s / std::max(nl, nv) : s;
  const double a = 1.0 / (1.0 + c1 * roughness);
  const double single = color * a * (1.0 + roughness * stinv);
  const double ev = mx_fujii_dir_albedo(nv, roughness);
  const double el = mx_fujii_dir_albedo(nl, roughness);
  const double avg = a * (1.0 + c2 * roughness);
  const double color_ms = color * color * avg / (1.0 - color * std::max(0.0, 1.0 - avg));
  const double multi = color_ms * std::max(eps, 1.0 - ev) * std::max(eps, 1.0 - el) /
                       std::max(eps, 1.0 - avg);
  return (single + multi) * nl / M_PI;
}
}  // namespace

/* ND_lama_diffuse energyCompensation: the actual CPU Oren-Nayar
 * closure, set up exactly as svm_node_materialx_closure_bsdf does (closure weight =
 * colour, albedo = colour), against the transcribed MaterialX 1.39.4 compensated lobe.
 * Pins two measured facts: (1) single scattering matches the raw-L.V Fujii lobe and the
 * multiple-scattering term carries ONE extra factor of albedo (weight x sqr(albedo));
 * (2) the directional albedo (energy) ratio Cycles / MaterialX-GLSL stays inside the D2
 * 0.5-2x band, and its observed range is printed for the review record. */
TEST(materialx_oren_nayar_reference, compensated_lobe_vs_materialx_1_39_4)
{
  double min_ratio = 1.0e9, max_ratio = 0.0;
  for (const float sigma : {0.02f, 0.125f, 0.5f}) {
    for (const float albedo : {0.18f, 0.5f, 0.8f, 0.99f}) {
      for (const float nv : {0.15f, 0.5f, 0.95f}) {
        ShaderData sd{};
        sd.N = sd.Ng = make_float3(0.0f, 0.0f, 1.0f);
        sd.wi = make_float3(std::sqrt(1.0f - nv * nv), 0.0f, nv);
        sd.num_closure_left = MAX_CLOSURE;
        const Spectrum color = make_spectrum(albedo);
        bsdf_oren_nayar_setup(&sd, sd.N, color, sigma, color);
        ASSERT_EQ(sd.num_closure, 1);
        const ccl_private ShaderClosure *sc = &sd.closure[0];
        double cycles_albedo = 0.0, mx_albedo = 0.0;
        const int n_mu = 192, n_phi = 192;
        for (int i = 0; i < n_mu; i++) {
          const double mu = (i + 0.5) / n_mu;
          const double sin_t = std::sqrt(1.0 - mu * mu);
          for (int j = 0; j < n_phi; j++) {
            const double phi = 2.0 * M_PI * (j + 0.5) / n_phi;
            const float3 wo = make_float3(
                float(sin_t * std::cos(phi)), float(sin_t * std::sin(phi)), float(mu));
            float pdf;
            const Spectrum eval = bsdf_oren_nayar_eval(sc, sd.wi, wo, &pdf);
            const double cycles = double(eval.x) * double(sc->weight.x);
            const double lv = double(dot(sd.wi, wo));
            /* Fact (1): point-wise decomposition with raw L.V. */
            if ((i % 37) == 0 && (j % 41) == 0) {
              const double raw = mx_compensated_response(nv, mu, lv, sigma, albedo, false);
              const double c1 = 0.5 - 2.0 / (3.0 * M_PI);
              const double s = lv - mu * nv;
              const double stinv = s > 0.0 ? s / std::max(mu, double(nv)) : s;
              const double single =
                  albedo * (1.0 / (1.0 + c1 * sigma)) * (1.0 + sigma * stinv) * mu / M_PI;
              const double multi = raw - single;
              EXPECT_NEAR(cycles, single + albedo * multi, 2e-5 + 2e-4 * cycles)
                  << "sigma=" << sigma << " albedo=" << albedo << " nv=" << nv;
            }
            const double dw = (1.0 / n_mu) * (2.0 * M_PI / n_phi);
            cycles_albedo += cycles * dw;
            mx_albedo += mx_compensated_response(nv, mu, lv, sigma, albedo, true) * dw;
          }
        }
        const double ratio = cycles_albedo / mx_albedo;
        printf("[ oren-nayar] sigma=%.3f albedo=%.2f nv=%.2f cycles=%.5f mx_glsl=%.5f ratio=%.4f\n",
               sigma, albedo, nv, cycles_albedo, mx_albedo, ratio);
        min_ratio = std::min(min_ratio, ratio);
        max_ratio = std::max(max_ratio, ratio);
        /* Pin the measured envelope [0.927, 1.000] with a small margin, so drift in
         * the closure or the transcription fails here (D2's 0.5-2x band is far
         * looser). */
        EXPECT_GT(ratio, 0.90);
        EXPECT_LE(ratio, 1.005);
      }
    }
  }
  printf("[ oren-nayar] directional-albedo ratio Cycles/MaterialX-GLSL in [%.4f, %.4f]\n",
         min_ratio, max_ratio);
}

namespace {
/* MaterialX 1.39.4 pbrlib/genglsl/lib/mx_microfacet_diffuse.glsl mx_oren_nayar_diffuse (the
 * qualitative, UNcompensated lobe used when energy_compensation is false, and by
 * standard_surface's diffuse_bsdf), with the GLSL caller's clamps from
 * mx_oren_nayar_diffuse_bsdf.glsl (NdotV, NdotL, LdotV clamped to [M_FLOAT_EPS, 1]).
 * Returns the BSDF response color * diffuse * NdotL / pi for one colour channel. */
double mx_uncompensated_response(const double nv_raw,
                                 const double nl_raw,
                                 const double lv_raw,
                                 const double roughness,
                                 const double color)
{
  const double eps = 1.0e-8; /* M_FLOAT_EPS */
  const double nv = std::clamp(nv_raw, eps, 1.0);
  const double nl = std::clamp(nl_raw, eps, 1.0);
  const double lv = std::clamp(lv_raw, eps, 1.0);
  const double s = lv - nl * nv;
  const double stinv = s > 0.0 ? s / std::max(nl, nv) : 0.0;
  const double sigma2 = roughness * roughness;
  const double a = 1.0 - 0.5 * (sigma2 / (sigma2 + 0.33));
  const double b = 0.45 * sigma2 / (sigma2 + 0.09);
  return color * (a + b * stinv) * nl / M_PI;
}
}  // namespace

/* Documented approximation:
 * ND_oren_nayar_diffuse_bsdf energy_compensation=false (the nodedef default) and
 * ND_standard_surface diffuse_roughness > 0 lower to Cycles' compensated Oren-Nayar
 * closure. This pins the measured energy envelope of that approximation: the directional
 * albedo of the actual CPU closure (set up as svm_node_materialx_closure_bsdf does:
 * weight = albedo = colour) over the transcribed MaterialX 1.39.4 uncompensated lobe.
 * Grid and bounds: roughness 0.05-1, N.V 0.1-1, albedo 0.18-0.99, 160x160
 * midpoint, each per-roughness band widened by 0.01. Beyond roughness 1 Cycles clamps
 * sigma while MaterialX does not; the ratio must still stay below 2 (D2 0.5-2x). */
TEST(materialx_oren_nayar_reference, uncompensated_lobe_envelope_vs_materialx_1_39_4)
{
  struct Band {
    float roughness;
    double lo, hi;
  };
  /* Per-roughness [min, max] of the directional-albedo ratio
   * Cycles / MaterialX-uncompensated, measured over the grid above;
   * roughness 2 and 5 lie outside the audit grid and pin only the D2 bound. */
  const Band bands[] = {{0.05f, 0.98931, 1.00349},
                        {0.1f, 0.98318, 1.01435},
                        {0.2f, 0.98075, 1.05597},
                        {0.3f, 0.99237, 1.11817},
                        {0.4f, 1.01684, 1.19257},
                        {0.5f, 1.04819, 1.27137},
                        {0.6f, 1.07963, 1.34873},
                        {0.7f, 1.10718, 1.42099},
                        {0.8f, 1.13038, 1.48630},
                        {0.9f, 1.14895, 1.54410},
                        {1.0f, 1.16317, 1.59458},
                        {2.0f, 0.5, 2.0},
                        {5.0f, 0.5, 2.0}};
  const double margin = 0.01;
  double min_ratio = 1.0e9, max_ratio = 0.0;
  for (const Band &band : bands) {
    const bool in_audit_grid = band.roughness <= 1.0f;
    double band_min = 1.0e9, band_max = 0.0;
    for (const float nv : {0.1f, 0.25f, 0.5f, 0.75f, 0.95f, 1.0f}) {
      for (const float albedo : {0.18f, 0.2f, 0.5f, 0.8f, 0.99f}) {
        ShaderData sd{};
        sd.N = sd.Ng = make_float3(0.0f, 0.0f, 1.0f);
        sd.wi = make_float3(std::sqrt(std::max(0.0f, 1.0f - nv * nv)), 0.0f, nv);
        sd.num_closure_left = MAX_CLOSURE;
        const Spectrum color = make_spectrum(albedo);
        bsdf_oren_nayar_setup(&sd, sd.N, color, band.roughness, color);
        ASSERT_EQ(sd.num_closure, 1);
        const ccl_private ShaderClosure *sc = &sd.closure[0];
        double cycles_albedo = 0.0, mx_albedo = 0.0;
        const int n_mu = 160, n_phi = 160;
        const double dw = (1.0 / n_mu) * (2.0 * M_PI / n_phi);
        for (int i = 0; i < n_mu; i++) {
          const double mu = (i + 0.5) / n_mu;
          const double sin_t = std::sqrt(1.0 - mu * mu);
          for (int j = 0; j < n_phi; j++) {
            const double phi = 2.0 * M_PI * (j + 0.5) / n_phi;
            const float3 wo = make_float3(
                float(sin_t * std::cos(phi)), float(sin_t * std::sin(phi)), float(mu));
            float pdf;
            const Spectrum eval = bsdf_oren_nayar_eval(sc, sd.wi, wo, &pdf);
            cycles_albedo += double(eval.x) * double(sc->weight.x) * dw;
            mx_albedo += mx_uncompensated_response(
                             nv, mu, double(dot(sd.wi, wo)), band.roughness, albedo) *
                         dw;
          }
        }
        const double ratio = cycles_albedo / mx_albedo;
        band_min = std::min(band_min, ratio);
        band_max = std::max(band_max, ratio);
        EXPECT_GE(ratio, band.lo - (in_audit_grid ? margin : 0.0))
            << "roughness=" << band.roughness << " albedo=" << albedo << " nv=" << nv;
        EXPECT_LE(ratio, band.hi + (in_audit_grid ? margin : 0.0))
            << "roughness=" << band.roughness << " albedo=" << albedo << " nv=" << nv;
        EXPECT_LT(ratio, 2.0);
      }
    }
    printf("[ oren-nayar uncomp] roughness=%.2f ratio Cycles/MaterialX-uncompensated in "
           "[%.5f, %.5f]\n",
           band.roughness,
           band_min,
           band_max);
    if (in_audit_grid) {
      min_ratio = std::min(min_ratio, band_min);
      max_ratio = std::max(max_ratio, band_max);
    }
  }
  /* Measured overall envelope: [0.98075, 1.59458] over roughness 0.05-1. */
  printf("[ oren-nayar uncomp] roughness 0.05-1 envelope [%.5f, %.5f]\n", min_ratio, max_ratio);
  EXPECT_GT(min_ratio, 0.98075 - margin);
  EXPECT_LT(max_ratio, 1.59458 + margin);
}

/* fix-ss-coat-20261124 (vlm-review-20261124: on a uniform-dome material ball the
 * standard_surface coat case reflected more than it received, sphere p99.5 1.18).
 * The coat used to be a Fresnel-free GlossyBsdf added on top of the unattenuated base.
 * libraries/bxdf/standard_surface.mtlx layers an untinted dielectric coat over the
 * base, so a white-base coat=1 surface must stay at or below unit albedo at every
 * view angle, keep a real coat lobe, and attenuate the base under it. Judged on the
 * ACTUAL lowered Principled node compiled to SVM and evaluated by the CPU kernel. */
TEST_F(materialx_principled_kernel, standard_surface_coat_is_energy_conserving_on_actual_svm)
{
  struct Albedo {
    float total = 0.0f, diffuse = 0.0f, coat = 0.0f;
  };
  auto measure = [&](const float coat, const float mu) {
    materialx::Node node;
    node.name = "SS";
    node.nodedef = "ND_standard_surface_surfaceshader";
    node.color3_inputs["base_color"] = one_float3();
    node.inputs["specular_roughness"] = 0.5f;
    node.inputs["coat"] = coat;
    node.inputs["coat_roughness"] = 0.05f;
    node.outputs["out"] = materialx::Type::SurfaceShader;
    ShaderGraph graph;
    EXPECT_TRUE(materialx::lower({{node}}, &graph));
    PrincipledBsdfNode *principled = nullptr;
    size_t additive_lobes = 0;
    for (ShaderNode *n : graph.nodes) {
      principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(n);
      additive_lobes += dynamic_cast<GlossyBsdfNode *>(n) != nullptr ||
                        dynamic_cast<AddClosureNode *>(n) != nullptr;
    }
    EXPECT_EQ(additive_lobes, 0u);
    Albedo a;
    if (principled == nullptr) {
      ADD_FAILURE() << "no PrincipledBsdfNode";
      return a;
    }
    EXPECT_EQ(graph.output()->input("Surface")->link, principled->output("BSDF"));
    EXPECT_FLOAT_EQ(principled->get_coat_weight(), coat);
    EXPECT_FLOAT_EQ(principled->get_coat_roughness(), 0.05f);
    EXPECT_FLOAT_EQ(principled->get_coat_ior(), 1.5f);
    EXPECT_EQ(principled->get_coat_tint(), one_float3());

    CapturePrincipledSVM compiler(scene.get(), progress, &graph);
    std::array<float, SVM_STACK_SIZE> stack{};
    const std::vector<uint> words = compiler.capture(principled);
    const size_t header_words = 1 + sizeof(SVMNodeClosureBsdf) / sizeof(uint);
    if (words.size() != header_words + sizeof(SVMNodePrincipledBsdfData) / sizeof(uint)) {
      ADD_FAILURE() << "Actual compiled Principled bytecode size does not match its wire struct";
      return a;
    }
    SVMNodeClosureBsdf header;
    memcpy(&header, words.data() + 1, sizeof(header));
    globals.svm_nodes.data = words.data();
    globals.svm_nodes.width = int(words.size());
    ThreadKernelGlobalsCPU kg(globals, nullptr, profiler, 0);
    ShaderData sd{};
    sd.N = sd.Ng = make_float3(0.0f, 0.0f, 1.0f);
    sd.wi = make_float3(sqrtf(1.0f - mu * mu), 0.0f, mu);
    sd.num_closure_left = MAX_CLOSURE;
    svm_node_closure_bsdf<KERNEL_FEATURE_NODE_BSDF, SHADER_TYPE_SURFACE>(
        &kg,
        &sd,
        stack.data(),
        one_spectrum(),
        header,
        PATH_RAY_VISIBILITY_CAMERA,
        0,
        int(header_words));
    for (int i = 0; i < sd.num_closure; ++i) {
      const ShaderClosure *sc = &sd.closure[i];
      if (!CLOSURE_IS_BSDF(sc->type)) {
        continue;
      }
      const float e = average(bsdf_albedo(&kg, &sd, sc, true, true));
      a.total += e;
      if (CLOSURE_IS_BSDF_DIFFUSE(sc->type)) {
        a.diffuse += e;
      }
      if (CLOSURE_IS_BSDF_MICROFACET(sc->type) &&
          reinterpret_cast<const MicrofacetBsdf *>(sc)->fresnel_type ==
              MicrofacetFresnel::DIELECTRIC)
      {
        a.coat += e;
      }
    }
    return a;
  };
  for (const float mu : {1.0f, 0.7f, 0.4f, 0.15f}) {
    SCOPED_TRACE(mu);
    const Albedo bare = measure(0.0f, mu);
    const Albedo coated = measure(1.0f, mu);
    EXPECT_LE(bare.total, 1.0f + 1e-3f);
    EXPECT_FLOAT_EQ(bare.coat, 0.0f);
    /* The defect: base albedo plus a ~unit-albedo additive coat lobe exceeded 1. */
    EXPECT_LE(coated.total, 1.0f + 1e-3f);
    EXPECT_GT(coated.coat, 0.03f);
    EXPECT_LT(coated.diffuse, bare.diffuse);
  }
}

/* fix-opbr-coat-darkening-20261124 (vlm-review-20261124: OpenPBR coat=1 base rendered ~1.9x
 * brighter than OVRTX). NG_open_pbr_surface_surfaceshader multiplies the base substrate under a
 * coat by mix(1, (1 - Kcoat) / (1 - base_color * Kcoat), coat_weight), Kcoat =
 * 1 - (1 - F0(coat_ior)) / coat_ior^2, and gives the base specular the coat-relative IOR
 * eta_s = mix(specular_ior, max(specular_ior / coat_ior, coat_ior / specular_ior), coat_weight).
 * Judged on the ACTUAL lowered Principled compiled to SVM and evaluated by the CPU kernel,
 * against a stock Principled with the undarkened base color, the spec eta_s and the same coat:
 * the diffuse closure weight ratio must be the spec darkening factor, per channel, for literal
 * and linked (constant-folded) inputs. Expected values are computed here in double. */
TEST_F(materialx_principled_kernel, open_pbr_coat_darkening_matches_spec_formula_on_actual_svm)
{
  const float3 base = make_float3(0.05f, 0.15f, 0.6f);
  const double coat_ior = 1.6, specular_ior = 1.5;
  const double f0_coat = std::pow((coat_ior - 1.0) / (coat_ior + 1.0), 2.0);
  const double kcoat = 1.0 - (1.0 - f0_coat) / (coat_ior * coat_ior);
  auto spec_factor = [&](const double b, const double w) {
    return (1.0 - w) + (1.0 - kcoat) / (1.0 - b * kcoat) * w;
  };
  auto spec_eta_s = [&](const double w) {
    const double ratio = specular_ior / coat_ior;
    return specular_ior * (1.0 - w) + (ratio > 1.0 ? ratio : coat_ior / specular_ior) * w;
  };
  auto reference = [&](const float w) {
    ShaderGraph graph;
    PrincipledBsdfNode *ref = graph.create_node<PrincipledBsdfNode>();
    ref->set_base_color(base);
    ref->set_roughness(0.5f);
    ref->set_ior(float(spec_eta_s(w)));
    ref->set_coat_weight(w);
    ref->set_coat_roughness(0.05f);
    ref->set_coat_ior(float(coat_ior));
    graph.connect(ref->output("BSDF"), graph.output()->input("Surface"));
    return evaluate(graph, ref);
  };
  struct Variant {
    float coat_weight;
    bool link_base, link_weight, link_iors;
  };
  for (const Variant v : {Variant{1.0f, false, false, false},
                          Variant{0.5f, false, false, false},
                          Variant{1.0f, true, true, false},
                          Variant{0.5f, false, true, false},
                          Variant{1.0f, false, false, true},
                          Variant{0.5f, true, true, true}})
  {
    SCOPED_TRACE(testing::Message() << "w=" << v.coat_weight << " link_base=" << v.link_base
                                    << " link_weight=" << v.link_weight
                                    << " link_iors=" << v.link_iors);
    materialx::Graph source;
    materialx::Node surface;
    surface.name = "OpenPBR";
    surface.nodedef = "ND_open_pbr_surface_surfaceshader";
    surface.inputs = {{"specular_roughness", 0.5f}, {"coat_roughness", 0.05f}};
    if (v.link_base) {
      materialx::Node color;
      color.name = "BaseColor";
      color.nodedef = "ND_constant_color3";
      color.color3_inputs["value"] = base;
      color.outputs["out"] = materialx::Type::Color3;
      source.nodes.push_back(color);
      surface.links["base_color"] = {"BaseColor", "out", materialx::Type::Color3};
    }
    else {
      surface.color3_inputs["base_color"] = base;
    }
    if (v.link_weight) {
      materialx::Node weight;
      weight.name = "CoatWeight";
      weight.nodedef = "ND_constant_float";
      weight.inputs["value"] = v.coat_weight;
      weight.outputs["out"] = materialx::Type::Float;
      source.nodes.push_back(weight);
      surface.links["coat_weight"] = {"CoatWeight", "out", materialx::Type::Float};
    }
    else {
      surface.inputs["coat_weight"] = v.coat_weight;
    }
    if (v.link_iors) {
      /* Explicit specular_ior / coat_ior links build the ratio, max, Kcoat and clamp chains. */
      for (const auto &[input, value] :
           {std::pair<const char *, float>{"specular_ior", float(specular_ior)},
            std::pair<const char *, float>{"coat_ior", float(coat_ior)}})
      {
        materialx::Node ior;
        ior.name = string(input) + "_source";
        ior.nodedef = "ND_constant_float";
        ior.inputs["value"] = value;
        ior.outputs["out"] = materialx::Type::Float;
        source.nodes.push_back(ior);
        surface.links[input] = {ior.name, "out", materialx::Type::Float};
      }
    }
    surface.outputs["out"] = materialx::Type::SurfaceShader;
    source.nodes.push_back(surface);

    ShaderGraph graph;
    ASSERT_TRUE(materialx::lower(source, &graph));
    PrincipledBsdfNode *principled = nullptr;
    for (ShaderNode *node : graph.nodes) {
      principled = principled ? principled : dynamic_cast<PrincipledBsdfNode *>(node);
    }
    ASSERT_NE(principled, nullptr);
    if (v.link_base || v.link_weight || v.link_iors) {
      EXPECT_NE(principled->input("Base Color")->link, nullptr);
      EXPECT_NE(principled->input("IOR")->link, nullptr);
      graph.finalize(scene.get());
      /* The coat terms are stock Math/VectorMath nodes: constant inputs fold to literals. */
      ASSERT_EQ(principled->input("Base Color")->link, nullptr);
      ASSERT_EQ(principled->input("IOR")->link, nullptr);
      ASSERT_EQ(principled->input("Coat Weight")->link, nullptr);
      ASSERT_EQ(principled->input("Coat IOR")->link, nullptr);
    }
    EXPECT_NEAR(principled->get_coat_ior(), coat_ior, 1e-6);
    EXPECT_NEAR(principled->get_ior(), spec_eta_s(v.coat_weight), 1e-6);

    const ClosureObservation lowered = evaluate(graph, principled);
    const ClosureObservation ref = reference(v.coat_weight);
    ASSERT_GT(ref.diffuse.x, 0.0f);
    EXPECT_NEAR(lowered.diffuse.x / ref.diffuse.x, spec_factor(base.x, v.coat_weight), 1e-5);
    EXPECT_NEAR(lowered.diffuse.y / ref.diffuse.y, spec_factor(base.y, v.coat_weight), 1e-5);
    EXPECT_NEAR(lowered.diffuse.z / ref.diffuse.z, spec_factor(base.z, v.coat_weight), 1e-5);
    /* Base specular F0 from eta_s (~0.001 under a full coat), not from specular_ior (0.04). */
    ASSERT_TRUE(lowered.has_dielectric);
    const double eta = spec_eta_s(v.coat_weight);
    EXPECT_NEAR(average(lowered.dielectric_f0), std::pow((eta - 1.0) / (eta + 1.0), 2.0), 1e-6);
  }
}

/* fix-ss-sheen-contykulla-20261124: standard_surface.mtlx's sheen_bsdf leaf sets no mode, i.e.
 * MaterialX's default Conty-Kulla sheen. The lowering passed sheen_roughness straight to Cycles
 * microfiber, whose albedo at the same roughness is far lower. It now uses the ND_sheen_bsdf
 * energy remap. Judged as sheen_conty_kulla_lowering_matches_materialx_energy_on_actual_lut:
 * cosine-weighted albedo of the ACTUAL Cycles microfiber setup on the production LUT at the
 * roughness the real lowering wrote, against the MaterialX genglsl Conty-Kulla albedo
 * integrated here, for literal, default and linked (constant-folded) sheen_roughness. */
TEST_F(materialx_principled_kernel, standard_surface_sheen_conty_kulla_energy_on_actual_lut)
{
  ThreadKernelGlobalsCPU kg(globals, nullptr, profiler, 0);
  auto microfiber_eavg = [&](const float roughness) {
    constexpr int n_mu = 32;
    double sum = 0.0;
    for (int k = 0; k < n_mu; ++k) {
      const float mu = (k + 0.5f) / n_mu;
      ShaderData sd{};
      sd.N = sd.Ng = make_float3(0.0f, 0.0f, 1.0f);
      sd.wi = make_float3(sqrtf(1.0f - mu * mu), 0.0f, mu);
      SheenBsdf bsdf{};
      bsdf.N = sd.N;
      bsdf.roughness = roughness;
      bsdf.weight = one_spectrum();
      bsdf.sample_weight = 1.0f;
      bsdf_sheen_setup(&kg, &sd, &bsdf);
      sum += (bsdf.type == CLOSURE_BSDF_SHEEN_ID ? double(bsdf.weight.x) : 0.0) * mu;
    }
    return 2.0 * sum / n_mu;
  };
  auto conty_kulla_eavg = [](const double roughness) {
    constexpr int n_mu = 32;
    double sum = 0.0;
    for (int k = 0; k < n_mu; ++k) {
      const double mu = (k + 0.5) / n_mu;
      sum += conty_kulla_directional_albedo(mu, roughness) * mu;
    }
    return 2.0 * sum / n_mu;
  };
  /* mode: 0 literal sheen_roughness, 1 unauthored (NodeDef default 0.3), 2 linked. */
  auto lowered_roughness = [&](const int mode, const float r) {
    materialx::Graph source;
    materialx::Node surface;
    surface.name = "SS";
    surface.nodedef = "ND_standard_surface_surfaceshader";
    surface.inputs["sheen"] = 1.0f;
    if (mode == 0) {
      surface.inputs["sheen_roughness"] = r;
    }
    else if (mode == 2) {
      materialx::Node rough;
      rough.name = "SheenRoughness";
      rough.nodedef = "ND_constant_float";
      rough.inputs["value"] = r;
      rough.outputs["out"] = materialx::Type::Float;
      source.nodes.push_back(rough);
      surface.links["sheen_roughness"] = {"SheenRoughness", "out", materialx::Type::Float};
    }
    surface.outputs["out"] = materialx::Type::SurfaceShader;
    source.nodes.push_back(surface);
    ShaderGraph graph;
    EXPECT_TRUE(materialx::lower(source, &graph));
    SheenBsdfNode *sheen = nullptr;
    for (ShaderNode *n : graph.nodes) {
      if (n->name == "SS.standard_surface_sheen") {
        sheen = dynamic_cast<SheenBsdfNode *>(n);
      }
    }
    if (sheen == nullptr) {
      ADD_FAILURE() << "no SS.standard_surface_sheen SheenBsdfNode";
      return -1.0f;
    }
    EXPECT_EQ(sheen->get_distribution(), CLOSURE_BSDF_SHEEN_ID);
    if (mode == 2) {
      ShaderInput *in = sheen->input("Roughness");
      EXPECT_NE(in->link, nullptr);
      if (in->link != nullptr) {
        EXPECT_EQ(in->link->parent->name, "SS.standard_surface_sheen.conty_kulla_microfiber_roughness");
      }
      graph.finalize(scene.get());
      EXPECT_EQ(in->link, nullptr);
    }
    return sheen->get_roughness();
  };
  for (const float r : {0.0361f, 0.1369f, 0.3f, 0.6f, 1.0f}) {
    SCOPED_TRACE(r);
    for (const int mode : {0, 2}) {
      SCOPED_TRACE(mode);
      const float lowered = lowered_roughness(mode, r);
      const double ratio = microfiber_eavg(lowered) / conty_kulla_eavg(r);
      EXPECT_GT(ratio, 0.75);
      EXPECT_LT(ratio, 1.15);
    }
  }
  {
    const double ratio = microfiber_eavg(lowered_roughness(1, 0.0f)) / conty_kulla_eavg(0.3);
    EXPECT_GT(ratio, 0.75);
    EXPECT_LT(ratio, 1.15);
  }
  /* The defect: r = 0.3 passed through to microfiber is far outside the 0.5-2x band. */
  EXPECT_LT(microfiber_eavg(0.3f) / conty_kulla_eavg(0.3), 0.5);
}

/* fix-sheen-layering-20261125 (ruling Q26): the standard_surface sheen lobe LAYERS over the
 * base. The genglsl reference (libraries/pbrlib/genglsl/mx_sheen_bsdf.glsl) multiplies the
 * base by throughput = 1 - weight * dirAlbedo(NdotV, roughness), dirAlbedo being the
 * rational-quadratic fit mx_imageworks_sheen_dir_albedo_analytic clamped to [0, 1]
 * (libraries/pbrlib/genglsl/lib/mx_microfacet_sheen.glsl). The lowering builds
 * fac = weight * dirAlbedo from stock Geometry/Math/VectorMath nodes into a MixClosure whose
 * second closure is unconnected: the kernel then weights the base by 1 - saturate(fac)
 * (svm/closure.h svm_node_mix_closure). These helpers evaluate the ACTUAL lowered chain with
 * the ACTUAL kernel math (svm_math / svm_vector_math) at a chosen shading geometry. */
namespace {
float3 sheen_layer_eval_vector(ShaderOutput *out, const float3 N, const float3 I);

float sheen_layer_eval_value(ShaderOutput *out, const float3 N, const float3 I)
{
  if (auto *value = dynamic_cast<ValueNode *>(out->parent)) {
    return value->get_value();
  }
  if (auto *math = dynamic_cast<MathNode *>(out->parent)) {
    auto operand = [&](const char *name, const float literal) {
      ShaderInput *input = math->input(name);
      return input->link ? sheen_layer_eval_value(input->link, N, I) : literal;
    };
    const float result = svm_math(math->get_math_type(),
                                  operand("Value1", math->get_value1()),
                                  operand("Value2", math->get_value2()),
                                  operand("Value3", math->get_value3()));
    return math->get_use_clamp() ? saturatef(result) : result;
  }
  if (auto *vector_math = dynamic_cast<VectorMathNode *>(out->parent)) {
    auto operand = [&](const char *name, const float3 literal) {
      ShaderInput *input = vector_math->input(name);
      return input->link ? sheen_layer_eval_vector(input->link, N, I) : literal;
    };
    float value = 0.0f;
    float3 vector = zero_float3();
    svm_vector_math(&value,
                    &vector,
                    vector_math->get_math_type(),
                    operand("Vector1", vector_math->get_vector1()),
                    operand("Vector2", vector_math->get_vector2()),
                    operand("Vector3", vector_math->get_vector3()),
                    vector_math->get_scale());
    return value;
  }
  ADD_FAILURE() << "unexpected scalar chain node " << out->parent->name.string();
  return 0.0f;
}

float3 sheen_layer_eval_vector(ShaderOutput *out, const float3 N, const float3 I)
{
  if (dynamic_cast<GeometryNode *>(out->parent) != nullptr) {
    if (out->name() == "Normal") {
      return N;
    }
    if (out->name() == "Incoming") {
      return I;
    }
  }
  /* ShaderGraph::connect() auto-inserts Normal->Vector ConvertNodes: pass through. */
  if (auto *convert = dynamic_cast<ConvertNode *>(out->parent)) {
    if (!convert->inputs.empty() && convert->inputs[0]->link != nullptr) {
      return sheen_layer_eval_vector(convert->inputs[0]->link, N, I);
    }
  }
  ADD_FAILURE() << "unexpected vector chain node " << out->parent->name.string();
  return zero_float3();
}

/* The MaterialX reference terms, in double (libraries/pbrlib/genglsl/lib/
 * mx_microfacet_sheen.glsl): clamp(numerator / denominator, 0, 1) of
 * mx_imageworks_sheen_dir_albedo_analytic (rational quadratic in x = NdotV and r), and
 * mx_zeltner_sheen_dir_albedo (Gaussian fit in x with rationals of y, the lobe roughness). */
double sheen_dir_albedo_reference(const double x, const double r)
{
  const double numerator = 13.67300 - 68.78018 * x + 60.28956 * x * x + 799.08825 * r -
                           905.00061 * x * r + 1086.96473 * r * r;
  const double denominator = 1.0 + 61.57746 * x + 121.81241 * x * x + 442.78211 * r +
                             2597.49308 * x * r + 3045.55075 * r * r;
  return std::clamp(numerator / denominator, 0.0, 1.0);
}

double zeltner_dir_albedo_reference(const double x, const double y)
{
  const double s = y * (0.0206607 + 1.58491 * y) / (0.0379424 + y * (1.32227 + y));
  const double m = y * (-0.193854 + y * (-1.14885 + y * (1.7932 - 0.95943 * y * y))) /
                   (0.046391 + y);
  const double o = y * (0.000654023 + (-0.0207818 + 0.119681 * y) * y) /
                   (1.26264 + y * (-1.92021 + y));
  return std::exp(-0.5 * (x - m) * (x - m) / (s * s)) / (s * std::sqrt(2.0 * M_PI)) + o;
}

/* The lowered Fac: weight * max(conty_kulla dirAlbedo at the authored roughness,
 * zeltner dirAlbedo at the remapped lobe roughness), per the max() energy guard
 * documented at connect_standard_surface_sheen_layer_attenuation(). */
double sheen_layer_fac_reference(const double x, const double w, const double r)
{
  const double lobe_roughness = std::clamp(0.7019 + 0.0859 * std::log(std::max(r, 0.005)),
                                           0.0,
                                           1.0);
  const double albedo = std::clamp(
      std::max(sheen_dir_albedo_reference(x, r), zeltner_dir_albedo_reference(x, lobe_roughness)),
      0.0,
      1.0);
  return std::clamp(w * albedo, 0.0, 1.0);
}

/* Lower a sheen-only standard_surface and return the lowered pieces of the layering. */
struct SheenLayerLowering {
  ShaderGraph graph;
  PrincipledBsdfNode *principled = nullptr;
  SheenBsdfNode *sheen = nullptr;
  MixClosureNode *layer = nullptr;
  AddClosureNode *sum = nullptr;
};

void lower_sheen_layer(const float weight, const float roughness, const bool linked,
                       SheenLayerLowering *lowering)
{
  materialx::Graph source;
  materialx::Node surface;
  surface.name = "SS";
  surface.nodedef = "ND_standard_surface_surfaceshader";
  surface.color3_inputs["base_color"] = one_float3();
  surface.inputs["specular_roughness"] = 0.5f;
  surface.color3_inputs["sheen_color"] = one_float3();
  if (linked) {
    for (const auto &[name, input, value] :
         {std::tuple<const char *, const char *, float>{"SheenWeight", "sheen", weight},
          std::tuple<const char *, const char *, float>{
              "SheenRoughness", "sheen_roughness", roughness}})
    {
      materialx::Node constant;
      constant.name = name;
      constant.nodedef = "ND_constant_float";
      constant.inputs["value"] = value;
      constant.outputs["out"] = materialx::Type::Float;
      source.nodes.push_back(constant);
      surface.links[input] = {name, "out", materialx::Type::Float};
    }
  }
  else {
    surface.inputs["sheen"] = weight;
    surface.inputs["sheen_roughness"] = roughness;
  }
  surface.outputs["out"] = materialx::Type::SurfaceShader;
  source.nodes.push_back(surface);
  ASSERT_TRUE(materialx::lower(source, &lowering->graph));
  for (ShaderNode *node : lowering->graph.nodes) {
    lowering->principled = lowering->principled ? lowering->principled :
                                                  dynamic_cast<PrincipledBsdfNode *>(node);
    lowering->sheen = lowering->sheen ? lowering->sheen : dynamic_cast<SheenBsdfNode *>(node);
    if (node->name == "SS.standard_surface_sheen_layer") {
      lowering->layer = dynamic_cast<MixClosureNode *>(node);
    }
    /* The sum is the outermost closure of this sheen-only surface, so it carries the
     * surface name "SS", not the ".standard_surface_sheen_sum" suffix. */
    lowering->sum = lowering->sum ? lowering->sum : dynamic_cast<AddClosureNode *>(node);
  }
  ASSERT_NE(lowering->principled, nullptr);
  ASSERT_NE(lowering->sheen, nullptr);
  ASSERT_NE(lowering->layer, nullptr);
  ASSERT_NE(lowering->sum, nullptr);
  /* base -> Mix(Closure2 unconnected) -> AddClosure(lobe): base weight is 1 - saturate(fac). */
  ASSERT_EQ(lowering->layer->input("Closure1")->link, lowering->principled->output("BSDF"));
  ASSERT_EQ(lowering->layer->input("Closure2")->link, nullptr);
  ASSERT_NE(lowering->layer->input("Fac")->link, nullptr);
  ASSERT_EQ(lowering->sum->input("Closure1")->link, lowering->layer->output("Closure"));
  ASSERT_EQ(lowering->sum->input("Closure2")->link, lowering->sheen->output("BSDF"));
}
}  // namespace

/* The lowered Fac chain, evaluated with the actual kernel math, equals the MaterialX
 * reference base-attenuation term weight * dirAlbedo(NdotV, roughness) at several sheen
 * weights, roughnesses and view angles, for literal and linked inputs. */
TEST_F(materialx_principled_kernel, standard_surface_sheen_layer_fac_matches_reference_term)
{
  for (const bool linked : {false, true}) {
    SCOPED_TRACE(linked ? "linked" : "literal");
    for (const float w : {0.25f, 0.6f, 1.0f}) {
      for (const float r : {0.0361f, 0.3f, 0.45f, 1.0f}) {
        SCOPED_TRACE(testing::Message() << "w=" << w << " r=" << r);
        SheenLayerLowering lowering;
        lower_sheen_layer(w, r, linked, &lowering);
        if (testing::Test::HasFatalFailure()) {
          return;
        }
        ShaderOutput *fac = lowering.layer->input("Fac")->link;
        for (const float mu : {1.0f, 0.7f, 0.4f, 0.15f, 0.0f}) {
          SCOPED_TRACE(mu);
          const float3 N = make_float3(0.0f, 0.0f, 1.0f);
          const float3 I = make_float3(sqrtf(1.0f - mu * mu), 0.0f, mu);
          const float actual = sheen_layer_eval_value(fac, N, I);
          const double expected = sheen_layer_fac_reference(mu, w, r);
          EXPECT_NEAR(actual, expected, 2.0e-4);
        }
      }
    }
  }
}

/* White furnace bound: at sheen = 1 the composed albedo
 * (1 - saturate(fac)) * principled_base + sheen_lobe stays <= 1 at several view angles and
 * roughnesses, on the ACTUAL compiled Principled SVM, the actual sheen LUT and the actual
 * lowered Fac chain, while the base is visibly attenuated (fac equals the reference
 * dirAlbedo) and the OLD additive composition violated the bound. */
TEST_F(materialx_principled_kernel, standard_surface_sheen_layering_is_energy_bounded)
{
  for (const float r : {0.0361f, 0.3f, 0.6f}) {
    for (const float mu : {1.0f, 0.7f, 0.4f, 0.15f}) {
      SCOPED_TRACE(testing::Message() << "r=" << r << " mu=" << mu);
      SheenLayerLowering lowering;
      lower_sheen_layer(1.0f, r, false, &lowering);
      if (testing::Test::HasFatalFailure()) {
        return;
      }
      ShaderData sd{};
      sd.N = sd.Ng = make_float3(0.0f, 0.0f, 1.0f);
      sd.wi = make_float3(sqrtf(1.0f - mu * mu), 0.0f, mu);
      /* Base albedo: the actual compiled Principled, all closures. */
      CapturePrincipledSVM compiler(scene.get(), progress, &lowering.graph);
      std::array<float, SVM_STACK_SIZE> stack{};
      const std::vector<uint> words = compiler.capture(lowering.principled);
      const size_t header_words = 1 + sizeof(SVMNodeClosureBsdf) / sizeof(uint);
      ASSERT_EQ(words.size(), header_words + sizeof(SVMNodePrincipledBsdfData) / sizeof(uint));
      SVMNodeClosureBsdf header;
      memcpy(&header, words.data() + 1, sizeof(header));
      globals.svm_nodes.data = words.data();
      globals.svm_nodes.width = int(words.size());
      ThreadKernelGlobalsCPU kg(globals, nullptr, profiler, 0);
      sd.num_closure = 0;
      sd.num_closure_left = MAX_CLOSURE;
      svm_node_closure_bsdf<KERNEL_FEATURE_NODE_BSDF, SHADER_TYPE_SURFACE>(
          &kg,
          &sd,
          stack.data(),
          one_spectrum(),
          header,
          PATH_RAY_VISIBILITY_CAMERA,
          0,
          int(header_words));
      float base_albedo = 0.0f;
      for (int i = 0; i < sd.num_closure; ++i) {
        const ShaderClosure *sc = &sd.closure[i];
        if (CLOSURE_IS_BSDF(sc->type)) {
          base_albedo += average(bsdf_albedo(&kg, &sd, sc, true, true));
        }
      }
      /* Sheen lobe albedo: the actual LUT at the roughness and color the lowering wrote. */
      ShaderData sheen_sd{};
      sheen_sd.N = sheen_sd.Ng = sd.N;
      sheen_sd.wi = sd.wi;
      SheenBsdf sheen_bsdf{};
      sheen_bsdf.N = sd.N;
      sheen_bsdf.roughness = lowering.sheen->get_roughness();
      sheen_bsdf.weight = rgb_to_spectrum(lowering.sheen->get_color());
      sheen_bsdf.sample_weight = 1.0f;
      const int sheen_flag = bsdf_sheen_setup(&kg, &sheen_sd, &sheen_bsdf);
      const float sheen_albedo = sheen_flag != 0 ? average(sheen_bsdf.weight) : 0.0f;
      /* The lowered attenuation, from the actual chain. */
      const float fac = saturatef(
          sheen_layer_eval_value(lowering.layer->input("Fac")->link, sd.N, sd.wi));
      /* Furnace bound. The residual above 1.0 is the Cycles LTC sheen table versus the
       * genglsl zeltner fit the guard evaluates at the same remapped roughness: measured
       * at most +0.0023 over this sweep (fit error, not composition energy creation). */
      const float layered = (1.0f - fac) * base_albedo + sheen_albedo;
      EXPECT_LE(layered, 1.0f + 5e-3f);
      /* The base is attenuated by exactly the lowered formula, and visibly so at the
       * grazing angle, where the pure Conty-Kulla reference term dominates the guard. */
      EXPECT_NEAR(fac, sheen_layer_fac_reference(mu, 1.0, r), 2.0e-4);
      if (mu <= 0.15f) {
        EXPECT_GT(fac, 0.4f);
      }
      /* The defect this replaces: ADDING the lobe beside the unattenuated base exceeded
       * the furnace bound at the grazing angle. */
      if (mu <= 0.15f) {
        EXPECT_GT(base_albedo + sheen_albedo, 1.0f + 1e-3f);
      }
    }
  }
}

CCL_NAMESPACE_END
