/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <Python.h>

#include "util/types.h"

/* Python entry points of the `_cycles` module for the native MaterialX source
 * registry. They are compiled in every build: without WITH_MATERIALX the
 * capability query reports the feature as unavailable and the other calls
 * report an explicit error. */

CCL_NAMESPACE_BEGIN

PyObject *materialx_capabilities_func(PyObject *self, PyObject *args);
PyObject *materialx_assign_source_func(PyObject *self, PyObject *args, PyObject *keywords);
PyObject *materialx_clear_source_func(PyObject *self, PyObject *args, PyObject *keywords);
PyObject *materialx_source_status_func(PyObject *self, PyObject *args, PyObject *keywords);

CCL_NAMESPACE_END
