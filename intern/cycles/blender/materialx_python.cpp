/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <Python.h>

#include "blender/materialx_python.h"

#ifdef WITH_MATERIALX
#  include "blender/materialx_source.h"
#  include "materialx/source_registry.h"
#endif

#include "util/string.h"
#include "util/types.h"

CCL_NAMESPACE_BEGIN

PyObject *materialx_capabilities_func(PyObject * /*self*/, PyObject * /*args*/)
{
#if defined(WITH_MATERIALX) && defined(WITH_USD)
  PyObject *available = Py_True;
  PyObject *native_compilation_flag = Py_True;
  const char *transport = materialx::source_registry_transport;
  const char *reason = "";
#elif defined(WITH_MATERIALX)
  PyObject *available = Py_False;
  PyObject *native_compilation_flag = Py_True;
  const char *transport = materialx::source_registry_transport;
  const char *reason =
      "Cycles was built without WITH_USD; native MaterialX source rendering is unavailable.";
#else
  /* No SourceRegistry is compiled into this build, so there is no transport
   * to name; the reply keeps its shape with a placeholder id. */
  PyObject *available = Py_False;
  PyObject *native_compilation_flag = Py_False;
  const char *transport = "none";
  const char *reason =
      "Cycles was built without WITH_MATERIALX; native MaterialX source rendering is "
      "unavailable.";
#endif

  /* The capability reply: availability + transport + api_version + reason.
   * The source-registry transport stores nothing on the Material, so no
   * per-Material property list is reported. */
  return Py_BuildValue("{s:O,s:s,s:i,s:s,s:O}",
                       "available",
                       available,
                       "transport",
                       transport,
                       "api_version",
                       1,
                       "reason",
                       reason,
                       "native_compilation_flag",
                       native_compilation_flag);
}

/**
 * Assign a MaterialX source to the process-wide SourceRegistry.
 *
 * materialx_assign_source(session_uid, usda, material_path) parses the USDA
 * document ONCE, reads the named material into the MaterialX intermediate
 * graph and stores it under the Material's session_uid; every later Cycles
 * sync re-lowers the stored graph without re-parsing. Nothing is written to
 * Blender data and nothing persists in the .blend file. Returns
 * {"ok": bool, "phase": "parse"|"read"|"assigned", "error": str,
 * "revision": int}; assignment fails closed with the phase that rejected it.
 */
PyObject *materialx_assign_source_func(PyObject * /*self*/, PyObject *args, PyObject *keywords)
{
  static const char *keyword_list[] = {"session_uid", "usda", "material_path", nullptr};
  unsigned int session_uid = 0;
  const char *usda = nullptr;
  const char *material_path = nullptr;

  if (!PyArg_ParseTupleAndKeywords(args,
                                   keywords,
                                   "Iss" /* Exact Material session_uid, USDA text, prim path. */,
                                   (char **)keyword_list,
                                   &session_uid,
                                   &usda,
                                   &material_path))
  {
    return nullptr;
  }

#if defined(WITH_USD) && defined(WITH_MATERIALX)
  string phase;
  string error;
  uint64_t revision = 0;
  const bool ok = assign_materialx_source_from_usda(
      session_uid, usda, material_path, &phase, &error, &revision);
  return Py_BuildValue("{s:O,s:s,s:s,s:K}",
                       "ok",
                       ok ? Py_True : Py_False,
                       "phase",
                       phase.c_str(),
                       "error",
                       error.c_str(),
                       "revision",
                       (unsigned long long)revision);
#elif defined(WITH_MATERIALX)
  return Py_BuildValue(
      "{s:O,s:s,s:s,s:K}",
      "ok",
      Py_False,
      "phase",
      "unavailable",
      "error",
      "Cycles was built without WITH_USD; native MaterialX source assignment is unavailable.",
      "revision",
      (unsigned long long)0);
#else
  return Py_BuildValue("{s:O,s:s,s:s,s:K}",
                       "ok",
                       Py_False,
                       "phase",
                       "unavailable",
                       "error",
                       "Cycles was built without WITH_MATERIALX; native MaterialX source "
                       "assignment is unavailable.",
                       "revision",
                       (unsigned long long)0);
#endif
}

/**
 * Remove a material's assigned MaterialX source from the SourceRegistry.
 *
 * materialx_clear_source(session_uid) is the disable semantics of the
 * source-registry transport: after the call the material has no registry
 * entry, so the next Cycles sync falls through to its ordinary node-tree
 * path. Returns True when an assigned entry was removed and False when the
 * material had none; clearing a material with no entry is not an error and
 * changes nothing, so repeated clears are safe (idempotent).
 */
PyObject *materialx_clear_source_func(PyObject * /*self*/, PyObject *args, PyObject *keywords)
{
  static const char *keyword_list[] = {"session_uid", nullptr};
  unsigned int session_uid = 0;

  if (!PyArg_ParseTupleAndKeywords(args,
                                   keywords,
                                   "I" /* Exact Material session_uid. */,
                                   (char **)keyword_list,
                                   &session_uid))
  {
    return nullptr;
  }

#ifdef WITH_MATERIALX
  if (clear_materialx_source(session_uid)) {
    Py_RETURN_TRUE;
  }
  Py_RETURN_FALSE;
#else
  /* This build carries no MaterialX SourceRegistry, so no material has an
   * entry to remove; report absence exactly like an unassigned material. */
  Py_RETURN_FALSE;
#endif
}

/**
 * Report what the SourceRegistry knows about a material's MaterialX source.
 *
 * materialx_source_status(session_uid) returns {"state": str, "phase": str,
 * "error": str, "revision": int}. state is "unassigned" (no entry and no
 * recorded refusal), "refused" (an assignment was refused and no entry
 * exists), "assigned" (an entry exists and no sync has lowered it yet),
 * "lowered" or "lower_failed" (the last sync's lowering of this entry
 * revision), or "unavailable" (a build without native MaterialX source
 * support). error is non-empty exactly for "refused", "lower_failed" and
 * "unavailable". The query only reads; it never changes the registry.
 */
PyObject *materialx_source_status_func(PyObject * /*self*/, PyObject *args, PyObject *keywords)
{
  static const char *keyword_list[] = {"session_uid", nullptr};
  unsigned int session_uid = 0;

  if (!PyArg_ParseTupleAndKeywords(args,
                                   keywords,
                                   "I" /* Exact Material session_uid. */,
                                   (char **)keyword_list,
                                   &session_uid))
  {
    return nullptr;
  }

#if defined(WITH_USD) && defined(WITH_MATERIALX)
  const MaterialXSourceStatusReply reply = materialx_source_status_reply(session_uid);
  return Py_BuildValue("{s:s,s:s,s:s,s:K}",
                       "state",
                       reply.state.c_str(),
                       "phase",
                       reply.phase.c_str(),
                       "error",
                       reply.error.c_str(),
                       "revision",
                       (unsigned long long)reply.revision);
#elif defined(WITH_MATERIALX)
  return Py_BuildValue(
      "{s:s,s:s,s:s,s:K}",
      "state",
      "unavailable",
      "phase",
      "unavailable",
      "error",
      "Cycles was built without WITH_USD; native MaterialX source status is unavailable.",
      "revision",
      (unsigned long long)0);
#else
  return Py_BuildValue("{s:s,s:s,s:s,s:K}",
                       "state",
                       "unavailable",
                       "phase",
                       "unavailable",
                       "error",
                       "Cycles was built without WITH_MATERIALX; native MaterialX source "
                       "status is unavailable.",
                       "revision",
                       (unsigned long long)0);
#endif
}

CCL_NAMESPACE_END
