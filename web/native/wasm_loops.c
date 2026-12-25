/* Faster inner loops for the NumPy in Pyodide, which is built without BLAS or
 * SIMD. Importing this module swaps them into np.matmul, np.exp and np.tanh,
 * so the learner's own arrays get them too, and adds the few functions that
 * the browser's torch leans on. It also keeps an eye on how much memory
 * arrays hold. ./build.sh compiles it. */

#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_2_0_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <numpy/ufuncobject.h>
#include <math.h>
#include <string.h>

enum { DEPTH = 256 };

static void *
scratch(size_t bytes)
{
    static void *memory;
    static size_t size;
    if (bytes > size) {
        free(memory);
        memory = malloc(bytes);
        size = memory ? bytes : 0;
    }
    return memory;
}

static void
out_of_memory(void)
{
    PyGILState_STATE state = PyGILState_Ensure();
    PyErr_NoMemory();
    PyGILState_Release(state);
}

typedef float f32x4 __attribute__((vector_size(16)));
typedef double f64x2 __attribute__((vector_size(16)));
typedef int i32x4 __attribute__((vector_size(16)));

#define T float
#define V f32x4
#define NAME(x) x##_f32
#include "matmul.h"
#undef T
#undef V
#undef NAME

#define T double
#define V f64x2
#define NAME(x) x##_f64
#include "matmul.h"
#undef T
#undef V
#undef NAME

static inline f32x4 all(float x) { return (f32x4){x, x, x, x}; }
static inline f32x4 pick(i32x4 mask, f32x4 yes, f32x4 no)
{
    return (f32x4)((mask & (i32x4)yes) | (~mask & (i32x4)no));
}
static inline f32x4 magnitude(f32x4 x) { return (f32x4)((i32x4)x & 0x7fffffff); }
static inline f32x4 with_sign(f32x4 x, f32x4 of)
{
    return (f32x4)((i32x4)x | ((i32x4)of & (int)0x80000000));
}

/* e^x = 2^n e^r with |r| <= ln(2)/2, e^r by its series fitted to that range. */
static inline f32x4
exp4(f32x4 x)
{
    const f32x4 magic = all(12582912.0f); /* 1.5 * 2^23: adding it rounds to a whole number */
    f32x4 capped = pick(x > 89.0f, all(89.0f), pick(x < -104.0f, all(-104.0f), x));
    f32x4 shifted = capped * 1.44269504f + magic;
    f32x4 n = shifted - magic;
    f32x4 r = (capped - n * 0.693145752f) - n * 1.42860677e-6f;
    f32x4 y = all(1.37805939e-3f);
    y = y * r + 8.37312452e-3f;
    y = y * r + 4.16695364e-2f;
    y = y * r + 1.66664720e-1f;
    y = y * r + 4.99999851e-1f;
    y = y * r + 1.0f;
    y = y * r + 1.0f;
    /* 2^n in two steps, so results near the ends of the range stay right */
    i32x4 power = (i32x4)shifted - (i32x4)magic, half = power >> 1;
    y = y * (f32x4)((half + 127) << 23) * (f32x4)((power - half + 127) << 23);
    return pick(x == x, y, x);
}

/* erf by N. Juffa's two polynomials, within a few units in the last place. */
static inline f32x4
erf4(f32x4 x)
{
    f32x4 t = magnitude(x), s = x * x;
    f32x4 r = t * -1.72853470e-5f + 3.83197126e-4f;
    f32x4 u = t * -3.88396438e-3f + 2.42546219e-2f;
    r = r * s + u;
    r = r * t - 1.06777877e-1f;
    r = r * t - 6.34846687e-1f;
    r = r * t - 1.28717512e-1f;
    r = r * t - t;
    f32x4 far = with_sign(1.0f - exp4(pick(t > 6.0f, all(-40.0f), r)), x);
    f32x4 near = all(-5.96761703e-4f);
    near = near * s + 4.99119423e-3f;
    near = near * s - 2.67681349e-2f;
    near = near * s + 1.12819925e-1f;
    near = near * s - 3.76125336e-1f;
    near = near * s + 1.28379166e-1f;
    near = near * x + x;
    return pick(x == x, pick(t > 0.927734375f, far, near), x);
}

static inline f32x4
tanh4(f32x4 x)
{
    f32x4 t = magnitude(x), s = x * x;
    /* near zero 1 - 2 / (e^2x + 1) loses digits, so use the odd series there */
    f32x4 near = all(-5.70498872745e-3f);
    near = near * s + 2.06390887954e-2f;
    near = near * s - 5.37397155531e-2f;
    near = near * s + 1.33314422036e-1f;
    near = near * s - 3.33332819422e-1f;
    near = near * s * x + x;
    f32x4 far = with_sign(1.0f - 2.0f / (exp4(pick(t > 20.0f, all(20.0f), t) * 2.0f) + 1.0f), x);
    return pick(x == x, pick(t > 0.625f, far, near), x);
}

static inline f32x4
gelu4(f32x4 x)
{
    return x * 0.5f * (1.0f + erf4(x * 0.707106781f));
}

/* d/dx of x P(X < x): the probability itself plus x times the density. The cap
 * keeps the far tail from slowing down on denormal numbers. */
static inline f32x4
gelu_slope4(f32x4 x)
{
    f32x4 power = x * x * -0.5f;
    f32x4 density = exp4(pick(power < -80.0f, all(-80.0f), power)) * 0.398942280f;
    return 0.5f * (1.0f + erf4(x * 0.707106781f)) + x * density;
}

#define ELEMENTWISE(name, fn)                                                                      \
    static void name(char **args, const npy_intp *dims, const npy_intp *steps, void *unused)       \
    {                                                                                              \
        const char *from = args[0];                                                                \
        char *to = args[1];                                                                        \
        npy_intp n = dims[0], i = 0;                                                               \
        if (steps[0] == 4 && steps[1] == 4) {                                                      \
            for (; i + 4 <= n; i += 4) store_f32((float *)to + i, fn(load_f32((const float *)from + i))); \
        }                                                                                          \
        for (; i < n; i += 4) {                                                                    \
            float part[4] = {0};                                                                   \
            int left = n - i < 4 ? (int)(n - i) : 4;                                               \
            for (int j = 0; j < left; j++) part[j] = *(const float *)(from + steps[0] * (i + j));  \
            store_f32(part, fn(load_f32(part)));                                                   \
            for (int j = 0; j < left; j++) *(float *)(to + steps[1] * (i + j)) = part[j];          \
        }                                                                                          \
    }

ELEMENTWISE(exp_loop, exp4)
ELEMENTWISE(tanh_loop, tanh4)
ELEMENTWISE(erf_loop, erf4)
ELEMENTWISE(gelu_loop, gelu4)
ELEMENTWISE(gelu_slope_loop, gelu_slope4)

/* relu(x) is gate(x, x), and its gradient is gate(gradient, x). */
static void
gate_loop(char **args, const npy_intp *dims, const npy_intp *steps, void *unused)
{
    const char *value = args[0], *by = args[1];
    char *to = args[2];
    npy_intp n = dims[0], i = 0;
    if (steps[0] == 4 && steps[1] == 4 && steps[2] == 4) {
        for (; i + 4 <= n; i += 4) {
            f32x4 x = load_f32((const float *)value + i), g = load_f32((const float *)by + i);
            store_f32((float *)to + i, pick(g > 0.0f, x, all(0.0f)));
        }
    }
    for (; i < n; i++) {
        float x = *(const float *)(value + steps[0] * i), g = *(const float *)(by + steps[1] * i);
        *(float *)(to + steps[2] * i) = g > 0 ? x : 0;
    }
}

/* ---- images: x is (n, channels, height, width), all arrays contiguous ------------ */

typedef struct { npy_intp n, c, h, w, oh, ow; int kh, kw, sh, sw; float *x; } Windows;

static int
is_plain(PyArrayObject *a, int type)
{
    return PyArray_TYPE(a) == type && PyArray_IS_C_CONTIGUOUS(a) && PyArray_ISALIGNED(a);
}

static int
windows(Windows *w, PyArrayObject *x, int kh, int kw, int sh, int sw)
{
    if (PyArray_NDIM(x) != 4 || !is_plain(x, NPY_FLOAT) || kh < 1 || kw < 1 || sh < 1 || sw < 1
        || PyArray_DIM(x, 2) < kh || PyArray_DIM(x, 3) < kw) {
        PyErr_SetString(PyExc_ValueError, "expected contiguous float32 images larger than the window");
        return -1;
    }
    const npy_intp *d = PyArray_DIMS(x);
    *w = (Windows){d[0], d[1], d[2], d[3], (d[2] - kh) / sh + 1, (d[3] - kw) / sw + 1, kh, kw, sh, sw, PyArray_DATA(x)};
    return 0;
}

static int
same_length(PyArrayObject *a, int type, npy_intp size)
{
    if (is_plain(a, type) && PyArray_SIZE(a) == size) return 1;
    PyErr_SetString(PyExc_ValueError, "an array has the wrong type or size");
    return 0;
}

/* One row per window of x: copies x into rows, or adds rows back into x. */
static PyObject *
patches(PyObject *args, int back)
{
    PyArrayObject *x, *rows;
    int kh, kw, sh, sw;
    Windows w;
    if (!PyArg_ParseTuple(args, "O!O!iiii", &PyArray_Type, &x, &PyArray_Type, &rows, &kh, &kw, &sh, &sw)
        || windows(&w, x, kh, kw, sh, sw) < 0
        || !same_length(rows, NPY_FLOAT, w.n * w.oh * w.ow * w.c * kh * kw)) {
        return NULL;
    }
    float *row = PyArray_DATA(rows);
    for (npy_intp i = 0; i < w.n; i++) {
        for (npy_intp u = 0; u < w.oh; u++) {
            for (npy_intp v = 0; v < w.ow; v++) {
                float *corner = w.x + ((i * w.c * w.h) + u * sh) * w.w + v * sw;
                for (npy_intp c = 0; c < w.c; c++, corner += w.h * w.w) {
                    for (int j = 0; j < kh; j++, row += kw) {
                        float *line = corner + j * w.w;
                        if (back) for (int k = 0; k < kw; k++) line[k] += row[k];
                        else for (int k = 0; k < kw; k++) row[k] = line[k];
                    }
                }
            }
        }
    }
    Py_RETURN_NONE;
}

static PyObject *take_patches(PyObject *self, PyObject *args) { return patches(args, 0); }
static PyObject *add_patches(PyObject *self, PyObject *args) { return patches(args, 1); }

/* The largest value of each window, and where it is in its (height x width) plane. */
static PyObject *
max_pool(PyObject *self, PyObject *args)
{
    PyArrayObject *x, *values, *places;
    int kh, kw, sh, sw;
    Windows w;
    if (!PyArg_ParseTuple(args, "O!O!O!iiii", &PyArray_Type, &x, &PyArray_Type, &values, &PyArray_Type, &places,
                          &kh, &kw, &sh, &sw)
        || windows(&w, x, kh, kw, sh, sw) < 0
        || !same_length(values, NPY_FLOAT, w.n * w.c * w.oh * w.ow)
        || !same_length(places, NPY_INT32, w.n * w.c * w.oh * w.ow)) {
        return NULL;
    }
    float *value = PyArray_DATA(values);
    npy_int32 *place = PyArray_DATA(places);
    for (npy_intp p = 0; p < w.n * w.c; p++) {
        const float *plane = w.x + p * w.h * w.w;
        for (npy_intp u = 0; u < w.oh; u++) {
            for (npy_intp v = 0; v < w.ow; v++) {
                npy_intp corner = u * sh * w.w + v * sw, at = corner;
                float best = plane[corner];
                for (int j = 0; j < kh; j++) {
                    for (int k = 0; k < kw; k++) {
                        npy_intp here = corner + j * w.w + k;
                        if (plane[here] > best || (plane[here] != plane[here] && best == best)) {
                            best = plane[here];
                            at = here;
                        }
                    }
                }
                *value++ = best;
                *place++ = (npy_int32)at;
            }
        }
    }
    Py_RETURN_NONE;
}

/* ---- memory ----

   A tensor and its backward function hold each other, so a finished training
   step is garbage that only Python's cycle collector can free. The collector
   counts objects, not bytes: a few hundred small ones can hold a gigabyte, and
   a phone doesn't have many of those. So NumPy's allocator gets a counter,
   and once enough has piled up it asks for a collection, which Python runs
   between two bytecodes. */

#define SLACK ((size_t)96 << 20)

static PyDataMem_Handler *inner;
static size_t live, kept;
static int asked;

static int
collect(void *unused)
{
    PyGC_Collect();
    kept = live;
    asked = 0;
    return 0;
}

static void
grew(size_t size)
{
    live += size;
    size_t slack = kept / 4 > SLACK ? kept / 4 : SLACK;
    if (!asked && live > kept + slack && Py_AddPendingCall(collect, NULL) == 0) asked = 1;
}

static void *
counted_malloc(void *unused, size_t size)
{
    void *p = inner->allocator.malloc(inner->allocator.ctx, size);
    if (p) grew(size);
    return p;
}

static void *
counted_calloc(void *unused, size_t n, size_t size)
{
    void *p = inner->allocator.calloc(inner->allocator.ctx, n, size);
    if (p) grew(n * size);
    return p;
}

static void *
counted_realloc(void *unused, void *p, size_t size)
{
    return inner->allocator.realloc(inner->allocator.ctx, p, size);
}

static void
counted_free(void *unused, void *p, size_t size)
{
    inner->allocator.free(inner->allocator.ctx, p, size);
    live -= size < live ? size : live;
}

static PyDataMem_Handler counted = {
    "counted", 1, {NULL, counted_malloc, counted_calloc, counted_realloc, counted_free}};

static int
count_memory(void)
{
    PyObject *before = PyDataMem_GetHandler();
    if (!before) return -1;
    inner = PyCapsule_GetPointer(before, "mem_handler");
    if (!inner) return -1;  /* `before` stays referenced: arrays go through it from now on */
    PyObject *capsule = PyCapsule_New(&counted, "mem_handler", NULL);
    if (!capsule) return -1;
    PyObject *old = PyDataMem_SetHandler(capsule);
    Py_DECREF(capsule);
    Py_XDECREF(old);
    return old ? 0 : -1;
}

static PyMethodDef methods[] = {
    {"take_patches", take_patches, METH_VARARGS, "take_patches(x, rows, kh, kw, sh, sw): x's windows into rows."},
    {"add_patches", add_patches, METH_VARARGS, "add_patches(x, rows, kh, kw, sh, sw): rows back into x."},
    {"max_pool", max_pool, METH_VARARGS, "max_pool(x, values, places, kh, kw, sh, sw)"},
    {NULL, NULL, 0, NULL},
};

/* ---- the module ----------------------------------------------------------------- */

static int
add_function(PyObject *module, const char *name, PyUFuncGenericFunction *loop, int inputs, const char *doc)
{
    static const char types[] = {NPY_FLOAT, NPY_FLOAT, NPY_FLOAT};
    static void *data[] = {NULL};
    PyObject *fn = PyUFunc_FromFuncAndData(loop, data, types, 1, inputs, 1, PyUFunc_None, name, doc, 0);
    return fn ? PyModule_Add(module, name, fn) : -1;
}

static int
swap_loop(PyObject *numpy, const char *name, PyUFuncGenericFunction loop, int type)
{
    PyObject *fn = PyObject_GetAttrString(numpy, name);
    if (!fn) return -1;
    int signature[3] = {type, type, type};
    PyUFuncGenericFunction old;
    int failed = PyUFunc_ReplaceLoopBySignature((PyUFuncObject *)fn, loop, signature, &old);
    Py_DECREF(fn);
    if (failed) PyErr_Format(PyExc_ImportError, "no loop to replace in numpy.%s", name);
    return failed ? -1 : 0;
}

static int
start(PyObject *module)
{
    import_array1(-1);
    import_umath1(-1);
    static PyUFuncGenericFunction erf[] = {erf_loop}, gelu[] = {gelu_loop}, slope[] = {gelu_slope_loop};
    static PyUFuncGenericFunction gate[] = {gate_loop};
    if (add_function(module, "erf", erf, 1, "The error function.") < 0
        || add_function(module, "gelu", gelu, 1, "x times the chance that a standard normal is below x.") < 0
        || add_function(module, "gelu_slope", slope, 1, "The derivative of gelu.") < 0
        || add_function(module, "gate", gate, 2, "gate(x, by): x where by is positive, else 0.") < 0) {
        return -1;
    }
    PyObject *numpy = PyImport_ImportModule("numpy");
    if (!numpy) return -1;
    int failed = swap_loop(numpy, "matmul", matmul_f32, NPY_FLOAT) < 0
        || swap_loop(numpy, "matmul", matmul_f64, NPY_DOUBLE) < 0
        || swap_loop(numpy, "exp", exp_loop, NPY_FLOAT) < 0
        || swap_loop(numpy, "tanh", tanh_loop, NPY_FLOAT) < 0;
    Py_DECREF(numpy);
    return failed || count_memory() < 0 ? -1 : 0;
}

static PyModuleDef_Slot slots[] = {{Py_mod_exec, start}, {0, NULL}};
static struct PyModuleDef definition = {
    PyModuleDef_HEAD_INIT, "wasm_loops", "Faster loops for NumPy in the browser.", 0, methods, slots, NULL, NULL, NULL};

PyMODINIT_FUNC
PyInit_wasm_loops(void)
{
    return PyModuleDef_Init(&definition);
}
