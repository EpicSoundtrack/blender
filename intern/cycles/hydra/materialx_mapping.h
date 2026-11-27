/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "graph/node.h"
#include "hydra/config.h"
#include "kernel/svm/types.h"

#include <pxr/base/gf/vec4f.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/value.h>
#include <pxr/imaging/hd/materialConnectionSchema.h>
#include <pxr/imaging/hd/materialNetworkSchema.h>
#include <pxr/imaging/hd/materialNodeParameterSchema.h>
#include <pxr/imaging/hd/materialNodeSchema.h>

#include <initializer_list>
#include <unordered_set>

HDCYCLES_NAMESPACE_OPEN_SCOPE

/* MaterialX-specific helpers for the Hydra material delegate, used by
 * HdCyclesMaterial in hydra/material.cpp. Definitions live in
 * hydra/materialx_mapping.cpp. */

bool IsMaterialXColor4UnaryMath(const TfToken &nodeTypeIdToken);
bool IsMaterialXColor4FAScalarMath(const TfToken &nodeTypeIdToken);
bool GetFiniteMaterialXColor4Value(const VtValue &value, GfVec4f *result);
void SetMaterialXNodeValue(CCL_NS::Node *node,
                           const CCL_NS::SocketType &socket,
                           const VtValue &value);
bool ValidateMaterialXColor4Network(const HdMaterialNetworkSchema &network);

bool MaterialXIntegerLiteralParameter(HdMaterialNodeParameterContainerSchema params,
                                      const TfToken &name,
                                      int *value);
bool MaterialXBooleanLiteralParameter(HdMaterialNodeParameterContainerSchema params,
                                      const TfToken &name,
                                      bool *value);
bool MaterialXHasInputConnection(HdMaterialConnectionVectorContainerSchema connections,
                                 const TfToken &name);
bool MaterialXIntegerLiteralResult(const TfToken &node_type,
                                   HdMaterialNodeParameterContainerSchema params,
                                   HdMaterialConnectionVectorContainerSchema connections,
                                   int *result);
bool MaterialXIntegerIsExactlyRepresentableAsFloat(const int value);
bool MaterialXColor3MathType(const TfToken &nodeTypeIdToken, NodeMathType *math_type);
bool MaterialXColor3FloatMathType(const TfToken &nodeTypeIdToken, NodeMathType *math_type);
float MaterialXColor3FloatMathDefaultIn2(const TfToken &nodeTypeIdToken);
bool MaterialXColor3BlendType(const TfToken &nodeTypeIdToken, NodeMix *blend_type);
bool MaterialXColor3HasOnlyExpectedNames(
    HdMaterialNodeSchema node_schema,
    HdMaterialConnectionVectorContainerSchema connections,
    const TfToken &nodeTypeIdToken,
    const std::unordered_set<TfToken, TfToken::HashFunctor> &expected);
bool MaterialXColor3RequiredConnectionsAreWellFormed(
    HdMaterialConnectionVectorContainerSchema connections,
    const TfToken &nodeTypeIdToken,
    std::initializer_list<TfToken> names);
bool MaterialXColor3RejectsDivisorDomain(HdMaterialNodeContainerSchema nodes,
                                         HdMaterialNodeSchema node_schema,
                                         HdMaterialConnectionVectorContainerSchema connections,
                                         const TfToken &nodeTypeIdToken,
                                         const bool scalar_second_input);
bool MaterialXColor3RejectsSafePowerDomain(HdMaterialNodeContainerSchema nodes,
                                           HdMaterialNodeSchema node_schema,
                                           HdMaterialConnectionVectorContainerSchema connections,
                                           const TfToken &nodeTypeIdToken);

bool MaterialXParameterHasValue(const HdMaterialNodeParameterContainerSchema &parameters,
                                const TfToken &input_name);
bool MaterialXNetworkHasNodeDef(HdMaterialNodeContainerSchema node_schemas);
bool MaterialXNetworkHasCycle(HdMaterialNodeContainerSchema node_schemas);

bool IsMaterialXNoise2D(const TfToken &node_type);
bool IsMaterialXTrueVector4UnaryMath(const TfToken &node_type);
float MaterialXVector4FADefaultValue(const TfToken &node_type, const TfToken &input_name);
GfVec4f MaterialXVector4DefaultValue(const TfToken &node_type, const TfToken &input_name);
bool ValidateMaterialXVector4InputTypes(HdMaterialNodeContainerSchema node_schemas);

HDCYCLES_NAMESPACE_CLOSE_SCOPE
