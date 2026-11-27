/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "scene/shader_nodes.h"

CCL_NAMESPACE_BEGIN

/* MaterialX noise2d/3d, fractal2d/3d and the unifiednoise Perlin/fractal
 * branches: MaterialX's mx_noise.glsl Perlin and fractals. It carries screen
 * derivatives of Fac for the heighttonormal chain. */
class MaterialXNoiseNode : public TextureNode {
 public:
  SHADER_NODE_CLASS(MaterialXNoiseNode)
  ShaderNodeType shader_node_type() const override
  {
    return NODE_MATERIALX_NOISE;
  }

  NODE_SOCKET_API(int, dimensions)
  NODE_SOCKET_API(NodeNoiseType, type)
  NODE_SOCKET_API(bool, use_normalize)
  NODE_SOCKET_API(bool, use_materialx_vector_fbm)
  NODE_SOCKET_API(bool, use_materialx_vector2_fbm)
  NODE_SOCKET_API(float, scale)
  NODE_SOCKET_API(float, detail)
  NODE_SOCKET_API(float, roughness)
  NODE_SOCKET_API(float, lacunarity)
  NODE_SOCKET_API(float, distortion)
  NODE_SOCKET_API(float3, vector)
};

/* MaterialX worleynoise2d/3d and unifiednoise type 2: exact mx_worley_noise.
 * component selects F1/F2/F3 for Distance; mode holds style, vector output
 * and metric bits (see svm_node_materialx_worley). */
class MaterialXWorleyNode : public ShaderNode {
 public:
  SHADER_NODE_CLASS(MaterialXWorleyNode)

  NODE_SOCKET_API(int, dimensions)
  NODE_SOCKET_API(int, component)
  NODE_SOCKET_API(int, mode)
  NODE_SOCKET_API(float3, vector)
  NODE_SOCKET_API(float, scale)
  NODE_SOCKET_API(float, randomness)

  ShaderNodeType shader_node_type() const override
  {
    return NODE_MATERIALX_WORLEY;
  }
};

/* MaterialX cellnoise2d/3d: exact mx_cell_noise_float / _vec3 (lookup3 of the
 * integer cell), unlike Blender's White Noise, which hashes the float bits. */
class MaterialXCellNoiseNode : public ShaderNode {
 public:
  SHADER_NODE_CLASS(MaterialXCellNoiseNode)

  NODE_SOCKET_API(int, dimensions)
  NODE_SOCKET_API(float3, vector)
  NODE_SOCKET_API(float, w)

  ShaderNodeType shader_node_type() const override
  {
    return NODE_MATERIALX_CELL_NOISE;
  }
};

/* MaterialX normalmap_float fed by heighttonormal: the mx_normalmap_float
 * frame from dPdu/dPdv instead of the UV tangent attribute. */
class MaterialXNormalMapNode : public ShaderNode {
 public:
  SHADER_NODE_CLASS(MaterialXNormalMapNode)
  bool has_spatial_varying() override
  {
    return true;
  }

  NODE_SOCKET_API(float, strength)
  NODE_SOCKET_API(float3, color)

  ShaderNodeType shader_node_type() const override
  {
    return NODE_MATERIALX_NORMAL_MAP;
  }
};

/* MaterialX diffuse leaves (oren_nayar_diffuse_bsdf, burley_diffuse_bsdf, lama diffuse):
 * the stock Diffuse closure plus a scalar closure weight (MaterialX weight, also the
 * per-channel ND_multiply_bsdfC tint) and the unclamped Burley diffuse. */
class MaterialXDiffuseBsdfNode : public BsdfNode {
 public:
  SHADER_NODE_CLASS(MaterialXDiffuseBsdfNode)
  bool is_linear_operation() override
  {
    return true;
  }
  ShaderNodeType shader_node_type() const override
  {
    return NODE_MATERIALX_CLOSURE_BSDF;
  }
  ClosureType get_closure_type() override
  {
    return method;
  }

  NODE_SOCKET_API(float, roughness)
  NODE_SOCKET_API(float, closure_weight)
  NODE_SOCKET_API(ClosureType, method)
};

/* MaterialX conductor_bsdf / lama conductor leaves: the stock Metallic closure plus Tint
 * (physical conductor closure weight) and physical Alpha X/Y overrides. */
class MaterialXMetallicBsdfNode : public BsdfNode {
 public:
  SHADER_NODE_CLASS(MaterialXMetallicBsdfNode)
  ShaderNodeType shader_node_type() const override
  {
    return NODE_MATERIALX_CLOSURE_BSDF;
  }

  void simplify_settings(Scene *scene) override;
  ClosureType get_closure_type() override
  {
    return closure;
  }

  NODE_SOCKET_API(float3, edge_tint)
  NODE_SOCKET_API(float3, tint)
  NODE_SOCKET_API(float3, ior)
  NODE_SOCKET_API(float3, k)
  NODE_SOCKET_API(float3, tangent)
  NODE_SOCKET_API(float, alpha_x)
  NODE_SOCKET_API(float, alpha_y)
  NODE_SOCKET_API(float, roughness)
  NODE_SOCKET_API(float, anisotropy)
  NODE_SOCKET_API(float, rotation)
  NODE_SOCKET_API(float, thin_film_thickness)
  NODE_SOCKET_API(float, thin_film_ior)
  NODE_SOCKET_API(ClosureType, distribution)
  NODE_SOCKET_API(ClosureType, fresnel_type)

  void attributes(Shader *shader, AttributeRequestSet *attributes) override;
  bool has_attribute_dependency() override
  {
    return true;
  }

  bool is_isotropic();
};

/* MaterialX subsurface_bsdf / lama sss leaves: the stock Subsurface Scattering closure plus a
 * scalar closure weight that does not scale the albedo. */
class MaterialXSubsurfaceScatteringNode : public BsdfNode {
 public:
  SHADER_NODE_CLASS(MaterialXSubsurfaceScatteringNode)
  ShaderNodeType shader_node_type() const override
  {
    return NODE_MATERIALX_CLOSURE_BSDF;
  }
  bool has_surface_bssrdf() override
  {
    return true;
  }
  bool has_bssrdf_bump() override;
  ClosureType get_closure_type() override
  {
    return method;
  }

  NODE_SOCKET_API(float, scale)
  NODE_SOCKET_API(float, closure_weight)
  NODE_SOCKET_API(float3, radius)
  NODE_SOCKET_API(float, subsurface_ior)
  NODE_SOCKET_API(float, subsurface_roughness)
  NODE_SOCKET_API(float, subsurface_anisotropy)
  NODE_SOCKET_API(ClosureType, method)
};

/* MaterialX dielectric_bsdf / lama dielectric and the standard_surface / open_pbr
 * transmission lobes: the stock Glass closure plus physical (possibly anisotropic)
 * Alpha X/Y overrides with rotation and tangent. */
class MaterialXGlassBsdfNode : public BsdfNode {
 public:
  SHADER_NODE_CLASS(MaterialXGlassBsdfNode)
  ShaderNodeType shader_node_type() const override
  {
    return NODE_MATERIALX_CLOSURE_BSDF;
  }

  NODE_SOCKET_API(float, alpha_x)
  NODE_SOCKET_API(float, alpha_y)
  NODE_SOCKET_API(float, rotation)
  NODE_SOCKET_API(float3, tangent)

  ClosureType get_closure_type() override
  {
    return distribution;
  }

  NODE_SOCKET_API(float, roughness)
  NODE_SOCKET_API(float, IOR)
  NODE_SOCKET_API(float, thin_film_thickness)
  NODE_SOCKET_API(float, thin_film_ior)
  NODE_SOCKET_API(ClosureType, distribution)
};

/* MaterialX blackbody: mx_blackbody (MaterialX pbrlib) instead of Blender's model. */
class MaterialXBlackbodyNode : public ShaderNode {
 public:
  SHADER_NODE_CLASS(MaterialXBlackbodyNode)
  void constant_fold(const ConstantFolder &folder) override;

  NODE_SOCKET_API(float, temperature)

  ShaderNodeType shader_node_type() const override
  {
    return NODE_MATERIALX_BLACKBODY;
  }
};

/* MaterialX rotate2d/rotate3d/place2d rotation: the stock Vector Rotate axis
 * forms with the MaterialX Sin/Cos accuracy for large angles on CUDA. */
class MaterialXVectorRotateNode : public ShaderNode {
 public:
  SHADER_NODE_CLASS(MaterialXVectorRotateNode)

  NODE_SOCKET_API(NodeVectorRotateType, rotate_type)
  NODE_SOCKET_API(bool, invert)
  NODE_SOCKET_API(float3, vector)
  NODE_SOCKET_API(float3, center)
  NODE_SOCKET_API(float3, axis)
  NODE_SOCKET_API(float, angle)

  ShaderNodeType shader_node_type() const override
  {
    return NODE_MATERIALX_VECTOR_ROTATE;
  }
};

/* MaterialX's screen-derivative height conversion. It marks its ancestors so
 * the SVM stack carries dual values through the procedural height chain. */
class MaterialXHeightToNormalNode : public ShaderNode {
 public:
  SHADER_NODE_CLASS(MaterialXHeightToNormalNode)
  ShaderNodeType shader_node_type() const override
  {
    return NODE_MATERIALX_HEIGHTTONORMAL;
  }
  bool is_texture_node_and_needs_derivatives(const SVMCompiler & /*compiler*/) override
  {
    return true;
  }
  bool has_spatial_varying() override
  {
    return true;
  }

  NODE_SOCKET_API(float, height)
  NODE_SOCKET_API(float3, texcoord)
  NODE_SOCKET_API(float, scale)
};

CCL_NAMESPACE_END
