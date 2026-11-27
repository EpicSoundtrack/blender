/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "scene/shader_nodes_materialx.h"

#include "kernel/svm/node_types.h"
#include "kernel/svm/types.h"
#include "kernel/types.h"

#include "scene/attribute.h"
#include "scene/constant_fold.h"
#include "scene/osl.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/svm.h"

#include "kernel/svm/materialx_blackbody.h"

#include "util/math_float3.h"

CCL_NAMESPACE_BEGIN

/* Texture Mapping sockets, mirroring TEXTURE_MAPPING_DEFINE in shader_nodes.cpp. */

#define TEXTURE_MAPPING_DEFINE(TextureNode) \
  SOCKET_POINT(tex_mapping.translation, "Translation", zero_float3()); \
  SOCKET_VECTOR(tex_mapping.rotation, "Rotation", zero_float3()); \
  SOCKET_VECTOR(tex_mapping.scale, "Scale", one_float3()); \
\
  SOCKET_VECTOR(tex_mapping.min, "Min", make_float3(-FLT_MAX, -FLT_MAX, -FLT_MAX)); \
  SOCKET_VECTOR(tex_mapping.max, "Max", make_float3(FLT_MAX, FLT_MAX, FLT_MAX)); \
  SOCKET_BOOLEAN(tex_mapping.use_minmax, "Use Min Max", false); \
\
  static NodeEnum mapping_axis_enum; \
  mapping_axis_enum.insert("none", TextureMapping::NONE); \
  mapping_axis_enum.insert("x", TextureMapping::X); \
  mapping_axis_enum.insert("y", TextureMapping::Y); \
  mapping_axis_enum.insert("z", TextureMapping::Z); \
  SOCKET_ENUM(tex_mapping.x_mapping, "x_mapping", mapping_axis_enum, TextureMapping::X); \
  SOCKET_ENUM(tex_mapping.y_mapping, "y_mapping", mapping_axis_enum, TextureMapping::Y); \
  SOCKET_ENUM(tex_mapping.z_mapping, "z_mapping", mapping_axis_enum, TextureMapping::Z); \
\
  static NodeEnum mapping_type_enum; \
  mapping_type_enum.insert("point", TextureMapping::POINT); \
  mapping_type_enum.insert("texture", TextureMapping::TEXTURE); \
  mapping_type_enum.insert("vector", TextureMapping::VECTOR); \
  mapping_type_enum.insert("normal", TextureMapping::NORMAL); \
  SOCKET_ENUM(tex_mapping.type, "Type", mapping_type_enum, TextureMapping::TEXTURE); \
\
  static NodeEnum mapping_projection_enum; \
  mapping_projection_enum.insert("flat", TextureMapping::FLAT); \
  mapping_projection_enum.insert("cube", TextureMapping::CUBE); \
  mapping_projection_enum.insert("tube", TextureMapping::TUBE); \
  mapping_projection_enum.insert("sphere", TextureMapping::SPHERE); \
  SOCKET_ENUM(tex_mapping.projection, "Projection", mapping_projection_enum, TextureMapping::FLAT);

/* MaterialX Height To Normal */

NODE_DEFINE(MaterialXHeightToNormalNode)
{
  NodeType *type = NodeType::add("materialx_heighttonormal", create, NodeType::SHADER);
  SOCKET_IN_FLOAT(height, "Height", 0.0f);
  SOCKET_IN_VECTOR(texcoord, "Texcoord", zero_float3());
  SOCKET_IN_FLOAT(scale, "Scale", 1.0f);
  SOCKET_OUT_VECTOR(vector, "Vector");
  return type;
}

MaterialXHeightToNormalNode::MaterialXHeightToNormalNode() : ShaderNode(get_node_type()) {}

void MaterialXHeightToNormalNode::compile(SVMCompiler &compiler)
{
  compiler.add_node(this,
                    NODE_MATERIALX_HEIGHTTONORMAL,
                    SVMNodeMaterialXHeightToNormal{
                        .height = compiler.input_float("Height"),
                        .texcoord = compiler.input_float3("Texcoord"),
                        .scale = compiler.input_float("Scale"),
                        .out_offset = compiler.output("Vector"),
                    });
}

void MaterialXHeightToNormalNode::compile(OSLCompiler &compiler)
{
  compiler.add(this, "node_materialx_heighttonormal");
}

/* MaterialX Noise */

NODE_DEFINE(MaterialXNoiseNode)
{
  NodeType *type = NodeType::add("materialx_noise", create, NodeType::SHADER);

  TEXTURE_MAPPING_DEFINE(MaterialXNoiseNode);

  static NodeEnum dimensions_enum;
  dimensions_enum.insert("2D", 2);
  dimensions_enum.insert("3D", 3);
  SOCKET_ENUM(dimensions, "Dimensions", dimensions_enum, 3);

  static NodeEnum type_enum;
  type_enum.insert("multifractal", NODE_NOISE_MULTIFRACTAL);
  type_enum.insert("fBM", NODE_NOISE_FBM);
  type_enum.insert("hybrid_multifractal", NODE_NOISE_HYBRID_MULTIFRACTAL);
  type_enum.insert("ridged_multifractal", NODE_NOISE_RIDGED_MULTIFRACTAL);
  type_enum.insert("hetero_terrain", NODE_NOISE_HETERO_TERRAIN);
  SOCKET_ENUM(type, "Type", type_enum, NODE_NOISE_FBM);

  SOCKET_BOOLEAN(use_normalize, "Normalize", true);
  SOCKET_BOOLEAN(use_materialx_vector_fbm, "Vector fBM", false);
  SOCKET_BOOLEAN(use_materialx_vector2_fbm, "Vector2 fBM", false);

  SOCKET_IN_POINT(vector, "Vector", zero_float3(), SocketType::LINK_TEXTURE_GENERATED);
  SOCKET_IN_FLOAT(scale, "Scale", 1.0f);
  SOCKET_IN_FLOAT(detail, "Detail", 2.0f);
  SOCKET_IN_FLOAT(roughness, "Roughness", 0.5f);
  SOCKET_IN_FLOAT(lacunarity, "Lacunarity", 2.0f);
  SOCKET_IN_FLOAT(distortion, "Distortion", 0.0f);

  SOCKET_OUT_FLOAT(fac, "Fac");
  SOCKET_OUT_COLOR(color, "Color");

  return type;
}

MaterialXNoiseNode::MaterialXNoiseNode() : TextureNode(get_node_type()) {}

void MaterialXNoiseNode::compile(SVMCompiler &compiler)
{
  ShaderInput *vector_in = input("Vector");

  const SVMStackOffset vector_stack_offset = tex_mapping.compile_begin(
      compiler, vector_in, nullptr);
  compiler.add_node(this,
                    NODE_MATERIALX_NOISE,
                    SVMNodeMaterialXNoise{
                        .dimensions = uint(dimensions),
                        .noise_type = type,
                        .normalize = uint(use_normalize),
                        .vector_fbm = uint(use_materialx_vector_fbm),
                        .vector2_fbm = uint(use_materialx_vector2_fbm),
                        .scale = compiler.input_float("Scale"),
                        .detail = compiler.input_float("Detail"),
                        .roughness = compiler.input_float("Roughness"),
                        .lacunarity = compiler.input_float("Lacunarity"),
                        .distortion = compiler.input_float("Distortion"),
                        .vector = vector_stack_offset,
                        .value_offset = compiler.output("Fac"),
                        .color_offset = compiler.output("Color"),
                    });

  tex_mapping.compile_end(compiler, vector_in, vector_stack_offset);
}

void MaterialXNoiseNode::compile(OSLCompiler &compiler)
{
  tex_mapping.compile(compiler);
  compiler.parameter(this, "dimensions");
  compiler.parameter(this, "use_materialx_vector_fbm");
  compiler.parameter(this, "use_materialx_vector2_fbm");
  compiler.add(this, "node_materialx_noise");
}

/* MaterialX Worley */

NODE_DEFINE(MaterialXWorleyNode)
{
  NodeType *type = NodeType::add("materialx_worley", create, NodeType::SHADER);

  static NodeEnum dimensions_enum;
  dimensions_enum.insert("2D", 2);
  dimensions_enum.insert("3D", 3);
  SOCKET_ENUM(dimensions, "Dimensions", dimensions_enum, 3);
  SOCKET_INT(component, "Component", 0);
  SOCKET_INT(mode, "Mode", 1);

  SOCKET_IN_POINT(vector, "Vector", zero_float3(), SocketType::LINK_TEXTURE_GENERATED);
  SOCKET_IN_FLOAT(scale, "Scale", 1.0f);
  SOCKET_IN_FLOAT(randomness, "Randomness", 1.0f);

  SOCKET_OUT_FLOAT(distance, "Distance");
  SOCKET_OUT_COLOR(color, "Color");

  return type;
}

MaterialXWorleyNode::MaterialXWorleyNode() : ShaderNode(get_node_type()) {}

void MaterialXWorleyNode::compile(SVMCompiler &compiler)
{
  compiler.add_node(this,
                    NODE_MATERIALX_WORLEY,
                    SVMNodeMaterialXWorley{
                        .dimensions = uint(dimensions),
                        .component = uint(component),
                        .mode = uint(mode),
                        .scale = compiler.input_float("Scale"),
                        .jitter = compiler.input_float("Randomness"),
                        .coord = compiler.input_float3("Vector"),
                        .distance_offset = compiler.output("Distance"),
                        .color_offset = compiler.output("Color"),
                    });
}

void MaterialXWorleyNode::compile(OSLCompiler &compiler)
{
  compiler.parameter(this, "dimensions");
  compiler.parameter(this, "component");
  compiler.parameter(this, "mode");
  compiler.add(this, "node_materialx_worley");
}

/* MaterialX Cell Noise */

NODE_DEFINE(MaterialXCellNoiseNode)
{
  NodeType *type = NodeType::add("materialx_cell_noise", create, NodeType::SHADER);

  static NodeEnum dimensions_enum;
  dimensions_enum.insert("2D", 2);
  dimensions_enum.insert("3D", 3);
  SOCKET_ENUM(dimensions, "Dimensions", dimensions_enum, 3);

  SOCKET_IN_POINT(vector, "Vector", zero_float3());
  SOCKET_IN_FLOAT(w, "W", 0.0f);

  SOCKET_OUT_FLOAT(value, "Value");
  SOCKET_OUT_COLOR(color, "Color");

  return type;
}

MaterialXCellNoiseNode::MaterialXCellNoiseNode() : ShaderNode(get_node_type()) {}

void MaterialXCellNoiseNode::compile(SVMCompiler &compiler)
{
  compiler.add_node(this,
                    NODE_MATERIALX_CELL_NOISE,
                    SVMNodeTexWhiteNoise{
                        .dimensions = uint(dimensions),
                        .vector = compiler.input_float3("Vector"),
                        .w = compiler.input_float("W"),
                        .value_offset = compiler.output("Value"),
                        .color_offset = compiler.output("Color"),
                    });
}

void MaterialXCellNoiseNode::compile(OSLCompiler &compiler)
{
  compiler.parameter(this, "dimensions");
  compiler.add(this, "node_materialx_cell_noise");
}

/* MaterialX Normal Map */

NODE_DEFINE(MaterialXNormalMapNode)
{
  NodeType *type = NodeType::add("materialx_normal_map", create, NodeType::SHADER);

  SOCKET_IN_FLOAT(strength, "Strength", 1.0f);
  SOCKET_IN_COLOR(color, "Color", make_float3(0.5f, 0.5f, 1.0f));
  SOCKET_OUT_NORMAL(normal, "Normal");

  return type;
}

MaterialXNormalMapNode::MaterialXNormalMapNode() : ShaderNode(get_node_type()) {}

void MaterialXNormalMapNode::compile(SVMCompiler &compiler)
{
  compiler.add_node(this,
                    NODE_MATERIALX_NORMAL_MAP,
                    SVMNodeNormalMap{
                        .space = NODE_NORMAL_MAP_TANGENT,
                        .invert_green = 0,
                        .use_original_base = 0,
                        .attr = 0,
                        .attr_sign = 0,
                        .color = compiler.input_float3("Color"),
                        .strength = compiler.input_float("Strength"),
                        .normal_offset = compiler.output("Normal"),
                    });
}

void MaterialXNormalMapNode::compile(OSLCompiler &compiler)
{
  compiler.add(this, "node_materialx_normal_map");
}

/* MaterialX closures: the stock closure color weight (NODE_CLOSURE_WEIGHT or
 * NODE_CLOSURE_SET_WEIGHT, as BsdfNode::compile emits it) followed by
 * NODE_MATERIALX_CLOSURE_BSDF and its MaterialX-only data. */
template<typename T>
static void materialx_closure_compile(BsdfNode *node,
                                      SVMCompiler &compiler,
                                      const char *weight_name,
                                      const float3 weight,
                                      const ClosureType closure,
                                      const T &data,
                                      const bool use_weight = true)
{
  if (!use_weight) {
    /* No closure weight node (the closure ignores it), as the stock node. */
  }
  else if (node->input(weight_name)->link) {
    compiler.add_node(node,
                      NODE_CLOSURE_WEIGHT,
                      SVMNodeClosureWeight{
                          .weight_offset = compiler.input_link(weight_name),
                      });
  }
  else {
    compiler.add_node(node,
                      NODE_CLOSURE_SET_WEIGHT,
                      SVMNodeClosureSetWeight{
                          .rgb = weight,
                      });
  }
  compiler.add_node(node,
                    NODE_MATERIALX_CLOSURE_BSDF,
                    SVMNodeClosureBsdf{
                        .closure_type = closure,
                        .mix_weight_offset = compiler.closure_mix_weight_offset(),
                    });
  compiler.add_node_data(data);
}

/* MaterialX Diffuse BSDF */

NODE_DEFINE(MaterialXDiffuseBsdfNode)
{
  NodeType *type = NodeType::add("materialx_diffuse_bsdf", create, NodeType::SHADER);

  SOCKET_IN_COLOR(color, "Color", make_float3(0.8f, 0.8f, 0.8f));
  SOCKET_IN_NORMAL(normal, "Normal", zero_float3(), SocketType::LINK_NORMAL);
  SOCKET_IN_FLOAT(surface_mix_weight, "SurfaceMixWeight", 0.0f, SocketType::SVM_INTERNAL);
  SOCKET_IN_FLOAT(roughness, "Roughness", 0.0f);
  SOCKET_IN_FLOAT(closure_weight, "ClosureWeight", 1.0f);
  static NodeEnum method_enum;
  method_enum.insert("oren_nayar", CLOSURE_BSDF_DIFFUSE_ID);
  method_enum.insert("burley", CLOSURE_BSDF_BURLEY_ID);
  SOCKET_ENUM(method, "Method", method_enum, CLOSURE_BSDF_DIFFUSE_ID);

  SOCKET_OUT_CLOSURE(BSDF, "BSDF");

  return type;
}

MaterialXDiffuseBsdfNode::MaterialXDiffuseBsdfNode() : BsdfNode(get_node_type())
{
  closure = CLOSURE_BSDF_DIFFUSE_ID;
}

void MaterialXDiffuseBsdfNode::compile(SVMCompiler &compiler)
{
  closure = method;
  materialx_closure_compile(this,
                            compiler,
                            "Color",
                            color,
                            closure,
                            SVMNodeMaterialXDiffuseBsdfData{
                                .color = compiler.input_float3("Color"),
                                .roughness = compiler.input_float("Roughness"),
                                .closure_weight = compiler.input_float("ClosureWeight"),
                                .normal = compiler.input_float3("Normal"),
                            });
}

void MaterialXDiffuseBsdfNode::compile(OSLCompiler &compiler)
{
  compiler.parameter(this, "method");
  compiler.add(this, "node_materialx_diffuse_bsdf");
}

/* MaterialX Metallic BSDF */

NODE_DEFINE(MaterialXMetallicBsdfNode)
{
  NodeType *type = NodeType::add("materialx_metallic_bsdf", create, NodeType::SHADER);

  SOCKET_IN_COLOR(color, "Base Color", make_float3(0.617f, 0.577f, 0.540f));
  SOCKET_IN_COLOR(tint, "Tint", one_float3());
  SOCKET_IN_NORMAL(normal, "Normal", zero_float3(), SocketType::LINK_NORMAL);
  SOCKET_IN_FLOAT(surface_mix_weight, "SurfaceMixWeight", 0.0f, SocketType::SVM_INTERNAL);

  static NodeEnum distribution_enum;
  distribution_enum.insert("beckmann", CLOSURE_BSDF_MICROFACET_BECKMANN_ID);
  distribution_enum.insert("ggx", CLOSURE_BSDF_MICROFACET_GGX_ID);
  distribution_enum.insert("multi_ggx", CLOSURE_BSDF_MICROFACET_MULTI_GGX_ID);
  SOCKET_ENUM(
      distribution, "Distribution", distribution_enum, CLOSURE_BSDF_MICROFACET_MULTI_GGX_ID);

  static NodeEnum fresnel_type_enum;
  fresnel_type_enum.insert("f82", CLOSURE_BSDF_F82_CONDUCTOR);
  fresnel_type_enum.insert("physical_conductor", CLOSURE_BSDF_PHYSICAL_CONDUCTOR);
  SOCKET_ENUM(fresnel_type, "fresnel_type", fresnel_type_enum, CLOSURE_BSDF_F82_CONDUCTOR);

  SOCKET_IN_COLOR(edge_tint, "Edge Tint", make_float3(0.695f, 0.726f, 0.770f));

  SOCKET_IN_VECTOR(ior, "IOR", make_float3(2.757f, 2.513f, 2.231f));
  SOCKET_IN_VECTOR(k, "Extinction", make_float3(3.867f, 3.404f, 3.009f));

  SOCKET_IN_VECTOR(tangent, "Tangent", zero_float3(), SocketType::LINK_TANGENT);

  /* Negative overrides preserve the stock perceptual roughness path. */
  SOCKET_IN_FLOAT(alpha_x, "Alpha X", -1.0f);
  SOCKET_IN_FLOAT(alpha_y, "Alpha Y", -1.0f);
  SOCKET_IN_FLOAT(roughness, "Roughness", 0.5f);
  SOCKET_IN_FLOAT(anisotropy, "Anisotropy", 0.0f);
  SOCKET_IN_FLOAT(rotation, "Rotation", 0.0f);

  SOCKET_IN_FLOAT(thin_film_thickness, "Thin Film Thickness", 0.0f);
  SOCKET_IN_FLOAT(thin_film_ior, "Thin Film IOR", 1.33f);

  SOCKET_OUT_CLOSURE(BSDF, "BSDF");

  return type;
}

MaterialXMetallicBsdfNode::MaterialXMetallicBsdfNode() : BsdfNode(get_node_type())
{
  closure = CLOSURE_BSDF_PHYSICAL_CONDUCTOR;
}

bool MaterialXMetallicBsdfNode::is_isotropic()
{
  /* Keep in sync with the thresholds in OSL's node_conductor_bsdf and SVM's
   * svm_node_metallic_bsdf. */
  if (input("Alpha X")->link || input("Alpha Y")->link) {
    return false;
  }
  if (alpha_x >= 0.0f && alpha_y >= 0.0f) {
    return alpha_x == alpha_y;
  }
  return (!input("Anisotropy")->link && fabsf(anisotropy) <= 1e-4f);
}

void MaterialXMetallicBsdfNode::attributes(Shader *shader, AttributeRequestSet *attributes)
{
  if (shader->has_surface_link()) {
    if (!input("Tangent")->link && !is_isotropic()) {
      attributes->add(ATTR_STD_GENERATED);
    }
  }

  ShaderNode::attributes(shader, attributes);
}

void MaterialXMetallicBsdfNode::simplify_settings(Scene * /* scene */)
{
  /* If the anisotropy is close enough to zero, fall back to the isotropic case. */
  if (is_isotropic()) {
    disconnect_unused_input("Tangent");
  }
}

void MaterialXMetallicBsdfNode::compile(SVMCompiler &compiler)
{
  /* Tint is the physical conductor's closure weight; F82 ignores the closure weight. */
  materialx_closure_compile(
      this,
      compiler,
      "Tint",
      tint,
      fresnel_type,
      SVMNodeMaterialXMetallicBsdfData{
          .distribution = distribution,
          .base_ior = fresnel_type == CLOSURE_BSDF_PHYSICAL_CONDUCTOR ?
                          compiler.input_float3("IOR") :
                          compiler.input_float3("Base Color"),
          .edge_tint_k = fresnel_type == CLOSURE_BSDF_PHYSICAL_CONDUCTOR ?
                             compiler.input_float3("Extinction") :
                             compiler.input_float3("Edge Tint"),
          .alpha_x = compiler.input_float("Alpha X"),
          .alpha_y = compiler.input_float("Alpha Y"),
          .tangent = compiler.input_float3("Tangent"),
          .roughness = compiler.input_float("Roughness"),
          .anisotropy = compiler.input_float("Anisotropy"),
          .rotation = compiler.input_float("Rotation"),
          .thin_film_thickness = compiler.input_float("Thin Film Thickness"),
          .thin_film_ior = compiler.input_float("Thin Film IOR"),
          .normal_offset = compiler.input_link("Normal"),
          .tangent_offset = compiler.input_link("Tangent"),
      },
      fresnel_type == CLOSURE_BSDF_PHYSICAL_CONDUCTOR);
}

void MaterialXMetallicBsdfNode::compile(OSLCompiler &compiler)
{
  compiler.parameter(this, "distribution");
  compiler.parameter(this, "fresnel_type");
  compiler.add(this, "node_materialx_metallic_bsdf");
}

/* MaterialX Subsurface Scattering */

NODE_DEFINE(MaterialXSubsurfaceScatteringNode)
{
  NodeType *type = NodeType::add("materialx_subsurface_scattering", create, NodeType::SHADER);

  SOCKET_IN_COLOR(color, "Color", make_float3(0.8f, 0.8f, 0.8f));
  SOCKET_IN_NORMAL(normal, "Normal", zero_float3(), SocketType::LINK_NORMAL);
  SOCKET_IN_FLOAT(surface_mix_weight, "SurfaceMixWeight", 0.0f, SocketType::SVM_INTERNAL);

  static NodeEnum method_enum;
  method_enum.insert("burley", CLOSURE_BSSRDF_BURLEY_ID);
  method_enum.insert("random_walk", CLOSURE_BSSRDF_RANDOM_WALK_ID);
  method_enum.insert("random_walk_skin", CLOSURE_BSSRDF_RANDOM_WALK_SKIN_ID);
  method_enum.insert("random_walk_legacy", CLOSURE_BSSRDF_RANDOM_WALK_LEGACY_ID);
  SOCKET_ENUM(method, "Method", method_enum, CLOSURE_BSSRDF_RANDOM_WALK_ID);

  SOCKET_IN_FLOAT(scale, "Scale", 0.005f);
  SOCKET_IN_FLOAT(closure_weight, "ClosureWeight", 1.0f);
  SOCKET_IN_VECTOR(radius, "Radius", make_float3(1.0f, 0.2f, 0.1f));

  SOCKET_IN_FLOAT(subsurface_ior, "IOR", 1.4f);
  SOCKET_IN_FLOAT(subsurface_roughness, "Roughness", 1.0f);
  SOCKET_IN_FLOAT(subsurface_anisotropy, "Anisotropy", 0.0f);

  SOCKET_OUT_CLOSURE(BSSRDF, "BSSRDF");

  return type;
}

MaterialXSubsurfaceScatteringNode::MaterialXSubsurfaceScatteringNode() : BsdfNode(get_node_type())
{
  closure = method;
}

void MaterialXSubsurfaceScatteringNode::compile(SVMCompiler &compiler)
{
  closure = method;
  materialx_closure_compile(this,
                            compiler,
                            "Color",
                            color,
                            closure,
                            SVMNodeMaterialXBssrdfData{
                        .radius = compiler.input_float3("Radius"),
                        .scale = compiler.input_float("Scale"),
                        .closure_weight = compiler.input_float("ClosureWeight"),
                        .ior = compiler.input_float("IOR"),
                        .anisotropy = compiler.input_float("Anisotropy"),
                        .roughness = compiler.input_float("Roughness"),
                        .normal_offset = compiler.input_link("Normal"),
                    });
}

void MaterialXSubsurfaceScatteringNode::compile(OSLCompiler &compiler)
{
  closure = method;
  compiler.parameter(this, "method");
  compiler.add(this, "node_materialx_subsurface_scattering");
}

bool MaterialXSubsurfaceScatteringNode::has_bssrdf_bump()
{
  /* detect if anything is plugged into the normal input besides the default */
  ShaderInput *normal_in = input("Normal");
  return (normal_in->link &&
          normal_in->link->parent->special_type != SHADER_SPECIAL_TYPE_GEOMETRY);
}

/* MaterialX Glass BSDF */

NODE_DEFINE(MaterialXGlassBsdfNode)
{
  NodeType *type = NodeType::add("materialx_glass_bsdf", create, NodeType::SHADER);

  SOCKET_IN_COLOR(color, "Color", make_float3(0.8f, 0.8f, 0.8f));
  SOCKET_IN_NORMAL(normal, "Normal", zero_float3(), SocketType::LINK_NORMAL);
  SOCKET_IN_FLOAT(surface_mix_weight, "SurfaceMixWeight", 0.0f, SocketType::SVM_INTERNAL);

  static NodeEnum distribution_enum;
  distribution_enum.insert("beckmann", CLOSURE_BSDF_MICROFACET_BECKMANN_GLASS_ID);
  distribution_enum.insert("ggx", CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID);
  distribution_enum.insert("multi_ggx", CLOSURE_BSDF_MICROFACET_MULTI_GGX_GLASS_ID);
  SOCKET_ENUM(
      distribution, "Distribution", distribution_enum, CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID);
  SOCKET_IN_FLOAT(roughness, "Roughness", 0.0f);
  /* Negative physical alpha overrides retain the stock Roughness path. */
  SOCKET_IN_FLOAT(alpha_x, "Alpha X", -1.0f);
  SOCKET_IN_FLOAT(alpha_y, "Alpha Y", -1.0f);
  SOCKET_IN_FLOAT(rotation, "Rotation", 0.0f);
  SOCKET_IN_NORMAL(tangent, "Tangent", zero_float3());
  SOCKET_IN_FLOAT(IOR, "IOR", 1.5f);

  SOCKET_IN_FLOAT(thin_film_thickness, "Thin Film Thickness", 0.0f);
  SOCKET_IN_FLOAT(thin_film_ior, "Thin Film IOR", 1.33f);

  SOCKET_OUT_CLOSURE(BSDF, "BSDF");

  return type;
}

MaterialXGlassBsdfNode::MaterialXGlassBsdfNode() : BsdfNode(get_node_type())
{
  closure = CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID;
}

void MaterialXGlassBsdfNode::compile(SVMCompiler &compiler)
{
  closure = distribution;
  materialx_closure_compile(this,
                            compiler,
                            "Color",
                            color,
                            closure,
                            SVMNodeMaterialXGlassBsdfData{
                        .color = compiler.input_float3("Color"),
                        .roughness = compiler.input_float("Roughness"),
                        .ior = compiler.input_float("IOR"),
                        .alpha_x = compiler.input_float("Alpha X"),
                        .alpha_y = compiler.input_float("Alpha Y"),
                        .rotation = compiler.input_float("Rotation"),
                        .tangent = compiler.input_float3("Tangent"),
                        .thin_film_thickness = compiler.input_float("Thin Film Thickness"),
                        .thin_film_ior = compiler.input_float("Thin Film IOR"),
                        .normal_offset = compiler.input_link("Normal"),
                    });
}

void MaterialXGlassBsdfNode::compile(OSLCompiler &compiler)
{
  compiler.parameter(this, "distribution");
  compiler.add(this, "node_materialx_glass_bsdf");
}

/* MaterialX Blackbody */

NODE_DEFINE(MaterialXBlackbodyNode)
{
  NodeType *type = NodeType::add("materialx_blackbody", create, NodeType::SHADER);

  SOCKET_IN_FLOAT(temperature, "Temperature", 1200.0f);
  SOCKET_OUT_COLOR(color, "Color");

  return type;
}

MaterialXBlackbodyNode::MaterialXBlackbodyNode() : ShaderNode(get_node_type()) {}

void MaterialXBlackbodyNode::constant_fold(const ConstantFolder &folder)
{
  if (folder.all_inputs_constant()) {
    const float3 rgb_rec709 = svm_math_materialx_blackbody_rec709(temperature);
    const float3 rgb = folder.scene->shader_manager->rec709_to_scene_linear(rgb_rec709);
    folder.make_constant(max(rgb, zero_float3()));
  }
}

void MaterialXBlackbodyNode::compile(SVMCompiler &compiler)
{
  compiler.add_node(this,
                    NODE_MATERIALX_BLACKBODY,
                    SVMNodeBlackbody{
                        .temperature = compiler.input_float("Temperature"),
                        .color_offset = compiler.output("Color"),
                    });
}

void MaterialXBlackbodyNode::compile(OSLCompiler &compiler)
{
  /* Unchanged from the batch-22 fork: OSL evaluates Blender's blackbody for a
   * linked temperature (constant temperatures fold above). */
  compiler.add(this, "node_blackbody");
}

/* MaterialX Vector Rotate */

NODE_DEFINE(MaterialXVectorRotateNode)
{
  NodeType *type = NodeType::add("materialx_vector_rotate", create, NodeType::SHADER);

  static NodeEnum type_enum;
  type_enum.insert("axis", NODE_VECTOR_ROTATE_TYPE_AXIS);
  type_enum.insert("x_axis", NODE_VECTOR_ROTATE_TYPE_AXIS_X);
  type_enum.insert("y_axis", NODE_VECTOR_ROTATE_TYPE_AXIS_Y);
  type_enum.insert("z_axis", NODE_VECTOR_ROTATE_TYPE_AXIS_Z);
  SOCKET_ENUM(rotate_type, "Type", type_enum, NODE_VECTOR_ROTATE_TYPE_AXIS);

  SOCKET_BOOLEAN(invert, "Invert", false);

  SOCKET_IN_VECTOR(vector, "Vector", zero_float3());
  SOCKET_IN_POINT(center, "Center", zero_float3());
  SOCKET_IN_VECTOR(axis, "Axis", make_float3(0.0f, 0.0f, 1.0f));
  SOCKET_IN_FLOAT(angle, "Angle", 0.0f);
  SOCKET_OUT_VECTOR(vector, "Vector");

  return type;
}

MaterialXVectorRotateNode::MaterialXVectorRotateNode() : ShaderNode(get_node_type()) {}

void MaterialXVectorRotateNode::compile(SVMCompiler &compiler)
{
  compiler.add_node(this,
                    NODE_MATERIALX_VECTOR_ROTATE,
                    SVMNodeVectorRotate{
                        .rotate_type = rotate_type,
                        .vector = compiler.input_float3("Vector"),
                        .center = compiler.input_float3("Center"),
                        .axis = compiler.input_float3("Axis"),
                        .rotation = {},
                        .angle = compiler.input_float("Angle"),
                        .invert = invert,
                        .result_offset = compiler.output("Vector"),
                    });
}

void MaterialXVectorRotateNode::compile(OSLCompiler &compiler)
{
  /* OSL sin/cos stay accurate for large angles: reuse the stock shader. */
  compiler.parameter(this, "rotate_type");
  compiler.parameter(this, "invert");
  compiler.add(this, "node_vector_rotate");
}

CCL_NAMESPACE_END
